# SPDX-License-Identifier: BSD-3-Clause
"""Regression test for #3683: the DIG query is held inside Cue's trained logU range.

With ``neb_dig_frac`` free, the DIG branch evaluates the backend at
``neb_logU + neb_dig_delta_logU``. The registry priors put 62.5% of that query
mass below Cue's trained range ``CUE_TRAINED_LOG_U = (-4, -1)`` (Li et al. 2025,
arXiv:2405.04598, Table 1), where the network is pure extrapolation. The owner
ruling (2026-12-10) is to hold the DIG query at the trained edge on every path
and to publish the held share as ``neb_dig_clamped_frac``.

The HII query is not clamped and is not tested here.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri import (
    DEFAULT,
    FREE,
    Fixed,
    Observation,
    Photometry,
    SEDModel,
    Uniform,
    WavePrecomp,
    load_ssp_data,
)
from tengri.components.nebular.cue import CUE_TRAINED_LOG_U, CueBackend
from tengri.components.nebular.dig import mix_dig_grid_reconstruction
from tengri.components.nebular.nebular_grid_precompute import (
    precompute_nebular_grid,
    reconstruct_nebular_phot,
)

pytestmark = pytest.mark.regression_bug

_DATA = Path(__file__).resolve().parents[3] / "data"
_SSP_PATH = _DATA / "fsps_prsc_miles_chabrier.h5"
_BANDS = ["galex_fuv", "galex_nuv", "des_g", "des_r", "des_i", "des_z", "wise_w1", "wise_w2"]


def _require_data():
    if not _SSP_PATH.is_file() or not (_DATA / "cue_weights.npz").is_file():
        pytest.skip("Cue weights or SSP fixture missing")


def _cue_model(*, approx=None, bands=None):
    """Cue with ``neb_logU``, ``neb_dig_frac`` and ``neb_dig_delta_logU`` all free."""
    _require_data()
    kwargs = dict(
        ssp_data=load_ssp_data(str(_SSP_PATH)),
        observation=Observation(photometry=Photometry.from_names(bands or _BANDS[:3])),
        sfh={"type": "dpl", "all_params": Fixed(DEFAULT)},
        dust_attenuation=None,
        neb={
            "type": "cue",
            "ionizing_combine": "composite",
            "all_params": Fixed(DEFAULT),
            "logU": Uniform(-4.0, -1.0),
            "dig_frac": FREE,
            "dig_delta_logU": Uniform(-4.0, 0.0),
        },
        redshift=Fixed(0.05),
    )
    if approx is not None:
        kwargs["approx"] = approx
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return SEDModel.build(**kwargs)


@pytest.fixture(scope="module")
def cue_model():
    return _cue_model()


def _point(model, frac, logu, delta):
    p = dict(model.spec.sample(jax.random.PRNGKey(0)))
    p["neb_dig_frac"] = jnp.float64(frac)
    p["neb_logU"] = jnp.float64(logu)
    p["neb_dig_delta_logU"] = jnp.float64(delta)
    return p


def _state(model, frac, logu, delta):
    return model.predict_state(_point(model, frac, logu, delta))


def _sed_sum(model, frac, logu, delta):
    return float(np.sum(np.asarray(_state(model, frac, logu, delta).derived["sed_nebular"])))


def test_out_of_range_dig_query_matches_trained_edge(cue_model):
    """DIG-only at query -6.5 is the backend at the trained edge -4, within 10x."""
    clamped = _sed_sum(cue_model, 1.0, -3.5, -3.0)  # DIG query -6.5, held to -4
    edge = _sed_sum(cue_model, 1.0, -4.0, 0.0)  # DIG query exactly -4
    ratio = clamped / edge
    print(f"clamped/edge ratio (query -6.5 vs -4) = {ratio!r}")
    assert np.isfinite(clamped)
    assert 0.1 < ratio < 10.0, f"DIG query at -6.5 not held: ratio {ratio!r}"
    assert clamped == pytest.approx(edge, rel=1e-12)


def test_published_clamp_is_nonzero_when_held(cue_model):
    st = _state(cue_model, 1.0, -3.5, -3.0)
    assert float(st.derived["neb_dig_clamped_frac"]) == pytest.approx(1.0)


def test_in_range_dig_query_is_unchanged_and_unpublished(cue_model, monkeypatch):
    """DIG query -3.5 is inside [-4, -1]: the clamp changes nothing and publishes 0.

    The reference is the same model built with the clamp disabled
    (``CueBackend.trained_log_u`` patched to None), so the check is exact and does not
    depend on a stored number from an older model version.
    """
    st = _state(cue_model, 0.4, -2.5, -1.0)
    total = float(np.sum(np.asarray(st.derived["sed_nebular"])))
    assert float(st.derived["neb_dig_clamped_frac"]) == 0.0
    held_out = _sed_sum(cue_model, 1.0, -3.5, -3.0)  # DIG query -6.5, clamped

    with monkeypatch.context() as mp:
        mp.setattr(CueBackend, "trained_log_u", None)
        raw_model = _cue_model()
        raw_total = _sed_sum(raw_model, 0.4, -2.5, -1.0)
        # Positive control: the patch must reach the raw build, or the equality is vacuous.
        assert _sed_sum(raw_model, 1.0, -3.5, -3.0) != held_out
    assert total == raw_total


def test_gradient_wrt_dig_delta_is_finite_at_clamped_query(cue_model):
    base = _point(cue_model, 1.0, -3.5, -3.0)

    def total(delta):
        p = dict(base, neb_dig_delta_logU=delta)
        return jnp.sum(cue_model.predict_state(p).derived["sed_nebular"])

    grad = np.asarray(jax.grad(total)(jnp.float64(-3.0)))
    assert np.all(np.isfinite(grad)), "clamped DIG gradient is not finite"
    assert np.any(grad != 0.0), (
        "an identically zero gradient would mean the straight-through clamp cut the DIG "
        "offset's signal"
    )


def test_grid_axis_stops_at_trained_edge_and_grid_read_matches_exact():
    """The composite grid never builds a logU node below the trained edge (-4)."""
    _require_data()
    model = _cue_model(approx=WavePrecomp(), bands=_BANDS)
    lw = np.array([4861.0, 5007.0, 6563.0])
    table = precompute_nebular_grid(model, lw, n_grid=14)
    assert table.trained_log_u == CUE_TRAINED_LOG_U
    ax = np.asarray(table.axes[table.axis_names.index("neb_logU")])
    assert ax.min() >= CUE_TRAINED_LOG_U[0] - 1e-12

    p = _point(model, 0.5, -3.5, -3.0)
    st = model.predict_state(p)
    exact = np.asarray(st.derived["nebular_phot_lnu_precomp"])
    grid = np.asarray(
        mix_dig_grid_reconstruction(
            reconstruct_nebular_phot,
            float(np.asarray(st.derived["log_nion"])),
            p,
            table,
            neb_dig_frac=p["neb_dig_frac"],
            neb_dig_delta_logU=p["neb_dig_delta_logU"],
        )
    )
    rel = np.max(np.abs(grid - exact) / np.maximum(np.abs(exact), 1e-300))
    assert rel < 3e-2, f"clamped grid read off by {rel:.2e}"


_CAPTURE_BANDS = ["galex_fuv", "des_g", "wise_w1"]
_CAPTURE_LW = np.array([6562.8, 5006.8, 4861.3])


def _default_cue_model(logu=None):
    _require_data()
    neb = {"type": "cue", "ionizing_combine": "composite", "all_params": Fixed(DEFAULT)}
    if logu is not None:
        neb["logU"] = logu
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return SEDModel.build(
            ssp_data=load_ssp_data(str(_SSP_PATH)),
            observation=Observation(photometry=Photometry.from_names(_CAPTURE_BANDS)),
            sfh={"type": "dpl", "all_params": Fixed(DEFAULT)},
            dust_attenuation=None,
            neb=neb,
            redshift=Fixed(0.05),
        )


def _default_outputs(m):
    """SED sum, photometry and line fluxes of a default Cue model at its default point."""
    st = m.predict_state({})
    sed_sum = float(np.sum(np.asarray(st.derived["sed_nebular"])))
    phot = np.asarray(m.predict_photometry({}))
    lines = np.asarray(m.predict_line_fluxes({}, target_wavelengths=_CAPTURE_LW, redden=False))
    return st, sed_sum, phot, lines


def test_default_cue_in_range_is_unchanged_by_the_clamp(monkeypatch):
    """Default Cue, HII logU inside [-4, -1], DIG off: the clamp changes nothing.

    The reference is the same default model built with the clamp disabled, compared
    bit for bit on the SED, the photometry and the line fluxes.
    """
    st, sed_sum, phot, lines = _default_outputs(_default_cue_model())
    assert float(st.derived["neb_logU_clamped"]) == 0.0

    with monkeypatch.context() as mp:
        mp.setattr(CueBackend, "trained_log_u", None)
        _, raw_sum, raw_phot, raw_lines = _default_outputs(_default_cue_model())
    assert sed_sum == raw_sum
    assert phot.tolist() == raw_phot.tolist()
    assert lines.tolist() == raw_lines.tolist()


def test_hii_out_of_range_logu_matches_trained_edge():
    """HII logU -5 is held to -4: same output, and the HII clamp is published as 1."""
    m = _default_cue_model(logu=Uniform(-5.0, -1.0))

    def state(logu):
        p = dict(m.spec.sample(jax.random.PRNGKey(0)))
        p["neb_logU"] = jnp.float64(logu)
        return m.predict_state(p)

    below, edge = state(-5.0), state(-4.0)
    assert float(below.derived["neb_logU_clamped"]) == 1.0
    assert float(edge.derived["neb_logU_clamped"]) == 0.0
    sum_below = float(np.sum(np.asarray(below.derived["sed_nebular"])))
    sum_edge = float(np.sum(np.asarray(edge.derived["sed_nebular"])))
    assert np.isfinite(sum_below)
    assert sum_below == pytest.approx(sum_edge, rel=1e-12, abs=0.0)


def _phot_point(model, logu):
    p = dict(model.spec.sample(jax.random.PRNGKey(0)))
    p["neb_logU"] = jnp.float64(logu)
    return p


def test_grid_hii_read_below_edge_is_held_and_matches_exact():
    """HII logU -5 reads the grid at the edge: equal to -4, and within tolerance of exact."""
    _require_data()
    model = _cue_model(approx=WavePrecomp(), bands=_BANDS)
    lw = np.array([4861.0, 5007.0, 6563.0])
    table = precompute_nebular_grid(model, lw, n_grid=14)
    assert "neb_logU" in table.axis_names

    def grid_read(logu):
        p = _phot_point(model, logu)
        log_nion = float(np.asarray(model.predict_state(p).derived["log_nion"]))
        return np.asarray(reconstruct_nebular_phot(log_nion, p, table))

    below, edge = grid_read(-5.0), grid_read(-4.0)
    assert np.allclose(below, edge, rtol=1e-12, atol=0.0)

    exact = np.asarray(
        model.predict_state(_phot_point(model, -5.0)).derived["nebular_phot_lnu_precomp"]
    )
    rel = np.max(np.abs(below - exact) / np.maximum(np.abs(exact), 1e-300))
    assert rel < 3e-2, f"HII-held grid read off the exact path by {rel:.2e}"


def test_degenerate_trained_logu_range_drops_the_axis_and_matches_the_edge():
    """A prior wholly below the trained range collapses to the edge: no logU axis."""
    _require_data()
    neb = {
        "type": "cue",
        "ionizing_combine": "composite",
        "all_params": Fixed(DEFAULT),
        "logU": Uniform(-5.0, -4.5),  # wholly below the trained [-4, -1]; within [-5, 0]
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = SEDModel.build(
            ssp_data=load_ssp_data(str(_SSP_PATH)),
            observation=Observation(photometry=Photometry.from_names(_BANDS)),
            sfh={"type": "dpl", "all_params": Fixed(DEFAULT)},
            dust_attenuation=None,
            neb=neb,
            redshift=Fixed(0.05),
            approx=WavePrecomp(),
        )
    lw = np.array([4861.0, 5007.0, 6563.0])
    table = precompute_nebular_grid(model, lw, n_grid=14)
    assert "neb_logU" not in table.axis_names, table.axis_names
    assert np.all(np.isfinite(np.asarray(table.log_phot_per_qh)))

    p = _phot_point(model, -4.8)
    log_nion = float(np.asarray(model.predict_state(p).derived["log_nion"]))
    grid = np.asarray(reconstruct_nebular_phot(log_nion, p, table))
    exact_edge = np.asarray(
        model.predict_state(_phot_point(model, -4.0)).derived["nebular_phot_lnu_precomp"]
    )
    rel = np.max(np.abs(grid - exact_edge) / np.maximum(np.abs(exact_edge), 1e-300))
    assert np.all(np.isfinite(grid))
    assert rel < 3e-2, f"collapsed-axis grid read off the edge by {rel:.2e}"


def _cue_model_with_precomp(*, grid: bool):
    """Cue with HII logU, DIG fraction and DIG offset free; the FeaturePrecomp grid if asked."""
    from tengri import FeaturePrecomp

    _require_data()
    approx = (WavePrecomp(), FeaturePrecomp()) if grid else WavePrecomp()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return SEDModel.build(
            ssp_data=load_ssp_data(str(_SSP_PATH)),
            observation=Observation(photometry=Photometry.from_names(_BANDS)),
            sfh={"type": "dpl", "all_params": Fixed(DEFAULT)},
            dust_attenuation=None,
            neb={
                "type": "cue",
                "ionizing_combine": "composite",
                "all_params": Fixed(DEFAULT),
                "logU": Uniform(-5.0, -1.0),
                "dig_frac": FREE,
                "dig_delta_logU": Uniform(-4.0, 0.0),
            },
            redshift=Fixed(0.05),
            approx=approx,
        )


@pytest.mark.parametrize("grid", [False, True], ids=["exact", "grid"])
def test_published_shares_come_from_the_raw_query(grid):
    """HII -5 and DIG query -6.5: both held; the shares are the raw-input values, on both paths."""
    model = _cue_model_with_precomp(grid=grid)
    p = dict(model.spec.sample(jax.random.PRNGKey(0)))
    p["neb_logU"] = jnp.float64(-5.0)
    p["neb_dig_frac"] = jnp.float64(0.3)
    p["neb_dig_delta_logU"] = jnp.float64(-1.5)
    st = model.predict_state(p)
    assert float(st.derived["neb_logU_clamped"]) == 1.0
    assert float(st.derived["neb_dig_clamped_frac"]) == 0.3


def _max_rel(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-300)))


def _cue_logu_model(logu, *, grid: bool):
    """Cue with ``neb_logU`` set to ``logu`` (a float is Fixed, a prior is free), DIG off."""
    from tengri import FeaturePrecomp

    _require_data()
    approx = (WavePrecomp(), FeaturePrecomp()) if grid else WavePrecomp()
    neb_logu = Fixed(logu) if isinstance(logu, float) else logu
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return SEDModel.build(
            ssp_data=load_ssp_data(str(_SSP_PATH)),
            observation=Observation(photometry=Photometry.from_names(_BANDS)),
            sfh={"type": "dpl", "all_params": Fixed(DEFAULT)},
            dust_attenuation=None,
            neb={
                "type": "cue",
                "ionizing_combine": "composite",
                "all_params": Fixed(DEFAULT),
                "logU": neb_logu,
            },
            redshift=Fixed(0.05),
            approx=approx,
        )


_GRID_LW = np.array([4861.0, 5007.0, 6563.0])


def test_grid_without_logu_axis_reads_the_trained_edge(monkeypatch):
    """neb_logU Fixed(-5), DIG off, no logU axis: the grid reads the trained edge, not -5.

    The exact path at the edge (-4) is the reference. The unclamped exact value at -5
    (``CueBackend.trained_log_u`` patched to None) is the raw value the grid must not
    reproduce. The grid read must sit far closer to the edge than the raw value does.
    """
    from tengri.components.nebular.cue import CueBackend

    exact_edge = np.asarray(
        _cue_logu_model(-4.0, grid=False).predict_state({}).derived["nebular_phot_lnu_precomp"]
    )
    with monkeypatch.context() as mp:
        mp.setattr(CueBackend, "trained_log_u", None)
        exact_raw = np.asarray(
            _cue_logu_model(-5.0, grid=False).predict_state({}).derived["nebular_phot_lnu_precomp"]
        )
    grid_model = _cue_logu_model(-5.0, grid=True)
    table = precompute_nebular_grid(grid_model, _GRID_LW, n_grid=14)
    assert "neb_logU" not in table.axis_names, table.axis_names
    log_nion = float(np.asarray(grid_model.predict_state({}).derived["log_nion"]))
    grid_read = np.asarray(reconstruct_nebular_phot(log_nion, {}, table))

    d_raw = _max_rel(exact_raw, exact_edge)
    d_grid = _max_rel(grid_read, exact_edge)
    assert d_raw > 1e-3, f"raw -5 and edge -4 must differ to tell them apart: {d_raw:.2e}"
    assert d_grid < 0.1 * d_raw, (
        f"grid read at -5 is {d_grid:.2e} from the edge; the raw value is {d_raw:.2e}"
    )


def test_collapsed_logu_prior_grid_reads_the_edge(monkeypatch):
    """Prior Uniform(-5, -4.5), wholly below the trained range: no axis, reads the edge.

    The exact path at the reader's query -4.8 is held to -4, the reference. The
    unclamped exact value at -4.8 is the raw value the grid must not reproduce.
    """
    from tengri.components.nebular.cue import CueBackend

    prior = Uniform(-5.0, -4.5)
    grid_model = _cue_logu_model(prior, grid=True)
    table = precompute_nebular_grid(grid_model, _GRID_LW, n_grid=14)
    assert "neb_logU" not in table.axis_names, table.axis_names
    assert np.all(np.isfinite(np.asarray(table.log_phot_per_qh)))

    p = dict(grid_model.spec.sample(jax.random.PRNGKey(0)))
    p["neb_logU"] = jnp.float64(-4.8)
    log_nion = float(np.asarray(grid_model.predict_state(p).derived["log_nion"]))
    grid_read = np.asarray(reconstruct_nebular_phot(log_nion, p, table))

    exact_edge = np.asarray(
        _cue_logu_model(-4.0, grid=False).predict_state({}).derived["nebular_phot_lnu_precomp"]
    )
    with monkeypatch.context() as mp:
        mp.setattr(CueBackend, "trained_log_u", None)
        raw_model = _cue_logu_model(prior, grid=False)
        raw_p = dict(raw_model.spec.sample(jax.random.PRNGKey(0)))
        raw_p["neb_logU"] = jnp.float64(-4.8)
        exact_raw = np.asarray(raw_model.predict_state(raw_p).derived["nebular_phot_lnu_precomp"])

    d_raw = _max_rel(exact_raw, exact_edge)
    d_grid = _max_rel(grid_read, exact_edge)
    assert np.all(np.isfinite(grid_read))
    assert d_raw > 1e-3, f"raw -4.8 and edge -4 must differ to tell them apart: {d_raw:.2e}"
    assert d_grid < 0.1 * d_raw, (
        f"collapsed grid read is {d_grid:.2e} from the edge; the raw value is {d_raw:.2e}"
    )

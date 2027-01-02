# SPDX-License-Identifier: BSD-3-Clause
"""Per-age Cue grid read at the model level (#3573): the history dependence is carried.

A model with the per-age grid attached must answer, at a grid node, what its exact per-age
path answers for the same gas parameters, for each star formation history: the nebular
band photometry and the emission-line fluxes agree to the factorization bound. And the
three histories must read differently from one another, so the read is not history-blind.

Data-gated on the bare FSPS SSP (skips where absent).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tengri import (
    DEFAULT,
    Fixed,
    Observation,
    Photometry,
    SEDModel,
    Uniform,
    WavePrecomp,
    load_ssp_data,
)

pytestmark = pytest.mark.conservation

_BARE = "data/fsps_prsc_miles_chabrier.h5"
_CUE = "data/cue_weights.npz"
_BANDS = ["galex_nuv", "des_g", "des_r", "des_i", "des_z", "wise_w1"]
_K = 5
_WL = np.asarray([4862.68, 5008.24, 6564.61])
_NODES = 3
#: The three histories of the claim, as (tau_main_gyr, age_main_frac, age_bq_gyr, r_sfr).
_HISTORIES = {
    "constant": (10.0, 0.9, 0.1, 1.0),
    "burst3_on_old": (1.0, 0.9, 0.003, 10.0),
    "quenched30": (3.0, 0.9, 0.03, 0.0),
}
_TOL = 1e-3


def _require():
    for f in (_BARE, _CUE):
        if not Path(f).is_file():
            pytest.skip(f"missing {f}")


def _model(ssp, history, *, bands=_BANDS, line_fluxes=None):
    tau, age_frac, age_bq, r_sfr = history
    return SEDModel.build(
        ssp_data=ssp,
        observation=Observation(photometry=Photometry.from_names(bands), line_fluxes=line_fluxes),
        approx=WavePrecomp(n_subbands=_K),
        redshift=Fixed(0.15),
        sfh={
            "type": "delayed_bq",
            "all_params": Fixed(DEFAULT),
            "log_total_mass": 10.0,
            "tau_main_gyr": tau,
            "age_main_frac": age_frac,
            "age_bq_gyr": age_bq,
            "r_sfr": r_sfr,
        },
        met={"type": "delta", "logzsol": Uniform(-1.0, 0.2)},
        dust_attenuation={
            "type": "two_component",
            "law": "calzetti",
            "all_params": Fixed(DEFAULT),
            "tau_bc": 0.5,
            "tau_diff": 0.3,
        },
        dust_emission={"type": "dale2014", "all_params": Fixed(DEFAULT)},
        neb={
            "type": "cue",
            "ionizing_combine": "per_age",
            "all_params": Fixed(DEFAULT),
            "neb_logU": Uniform(-3.5, -2.0),
            "neb_logZ_gas": Uniform(-1.0, 0.2),
        },
    )


@pytest.fixture(scope="module")
def pairs():
    """Per history: the exact per-age model and the same model with the grid attached."""
    _require()
    ssp = load_ssp_data(_BARE)
    out = {}
    for name, history in _HISTORIES.items():
        grid = _model(ssp, history)
        grid.enable_fast_nebular(_WL, n_grid=_NODES)
        out[name] = (_model(ssp, history), grid)
    return out


@pytest.fixture(scope="module")
def node(pairs):
    """The grid node the reads are compared at: the middle node on every gas axis."""
    table = pairs["constant"][1]._nebular_grid_table
    return {name: float(ax[1]) for name, ax in zip(table.axis_names, table.axes, strict=True)}


def _observables_state(model, params):
    """The state the photometry kernel reads: the grid branch is taken only here."""
    return model.predict_state(params, observables_only=True)


def _nebular_bands(model, params):
    return np.asarray(_observables_state(model, params).derived["nebular_phot_lnu_precomp"])


def test_grid_branch_is_the_one_read(pairs, node):
    """The comparison is not the exact path twice: the grid zeroes the continuum it replaces."""
    exact, grid = pairs["constant"]
    assert not np.any(np.asarray(_observables_state(grid, node).derived["sed_nebular"]))
    assert np.any(np.asarray(_observables_state(exact, node).derived["sed_nebular"]))


def _lines(model, params):
    return np.asarray(model.predict_line_fluxes(params, target_wavelengths=_WL))


@pytest.mark.parametrize("history", list(_HISTORIES))
def test_grid_read_matches_the_exact_per_age_path_at_a_node(pairs, node, history):
    exact, grid = pairs[history]
    assert grid._nebular_grid_table.per_age_u is not None
    bands_grid = _nebular_bands(grid, node)
    bands_exact = _nebular_bands(exact, node)
    np.testing.assert_allclose(bands_grid, bands_exact, rtol=_TOL, atol=0, err_msg="bands")
    lines_exact = _lines(exact, node)
    judged = lines_exact > 0.03 * np.max(lines_exact)
    lines_grid = _lines(grid, node)
    np.testing.assert_allclose(
        lines_grid[judged], lines_exact[judged], rtol=_TOL, atol=0, err_msg="lines"
    )


def test_the_three_histories_read_differently(pairs, node):
    """The grid read follows the history: the bands move by far more than the bound."""
    bands = {h: _nebular_bands(pairs[h][1], node) for h in _HISTORIES}
    ref = bands["constant"]
    for other in ("burst3_on_old", "quenched30"):
        moved = np.max(np.abs(bands[other] - ref) / np.abs(ref))
        assert moved > 10.0 * _TOL, (other, moved)


def _cue_model(ssp, *, combine="per_age", redshift=None):
    if redshift is None:
        redshift = Fixed(0.15)
    return SEDModel.build(
        ssp_data=ssp,
        observation=Observation(photometry=Photometry.from_names(_BANDS)),
        approx=WavePrecomp(n_subbands=_K),
        redshift=redshift,
        sfh={
            "type": "delayed_bq",
            "all_params": Fixed(DEFAULT),
            "log_total_mass": 10.0,
        },
        dust_attenuation={
            "type": "two_component",
            "law": "calzetti",
            "all_params": Fixed(DEFAULT),
            "tau_bc": 0.5,
            "tau_diff": 0.3,
        },
        neb={
            "type": "cue",
            "ionizing_combine": combine,
            "all_params": Fixed(DEFAULT),
            "neb_logU": Uniform(-3.5, -2.0),
        },
    )


def _recorded_top_up(model):
    """Run the fitter's FeaturePrecomp top-up on ``model`` and return its recorded reason."""
    from tengri.forward.sed_model import FeaturePrecomp
    from tengri.inference.fitter import _try_feature_top_up

    _try_feature_top_up(model, (*model.approx_configs, FeaturePrecomp()))
    decline = model.band_table_decline("approx", "feature_precomp")
    return None if decline is None else decline.reason


def test_young_old_declines_with_a_recorded_reason():
    _require()
    model = _cue_model(load_ssp_data(_BARE), combine="young_old")
    reason = _recorded_top_up(model)
    assert reason is not None and "young_old" in reason


def test_free_redshift_declines_before_the_chain_is_built(monkeypatch):
    """The refusal reads the model's settings; it must not pay for the component chain first."""
    _require()
    model = _cue_model(load_ssp_data(_BARE), redshift=Uniform(0.05, 0.3))
    from tengri.components.nebular import nebular_grid_per_age
    from tengri.config.exceptions import PrecomputeRefusal

    setups = []
    monkeypatch.setattr(
        nebular_grid_per_age, "make_per_age_setup", lambda *a, **k: setups.append(1)
    )
    chains = []
    build_chain = type(model)._build_component_chain
    monkeypatch.setattr(
        type(model), "_build_component_chain", lambda m: chains.append(1) or build_chain(m)
    )
    with pytest.raises(PrecomputeRefusal, match="free redshift"):
        model.enable_fast_nebular([6564.6])
    assert chains == [] and setups == []
    reason = _recorded_top_up(model)
    assert reason is not None and "free redshift" in reason


def test_engaged_per_age_grid_records_its_bytes(pairs):
    from tengri.forward.precompute_report import precompute_engagement_report

    _, grid = pairs["constant"]
    facts = precompute_engagement_report(grid).observed_facts
    assert facts["per_age_grid_bytes"] == grid._nebular_grid_table.per_age_bytes
    assert facts["per_age_grid_bytes"] > 0


def test_a_lines_only_window_gathers_no_channel_factors(pairs, node):
    """The line read takes the line field alone: the per-age U factor never enters the graph."""
    import dataclasses

    import jax
    import jax.numpy as jnp

    from tengri.components.nebular.nebular_grid_per_age_read import LINES, per_age_window

    table = pairs["constant"][1]._nebular_grid_table
    shares = jnp.zeros(table.per_age_u.shape[-2])

    def lines_of(u):
        read = dataclasses.replace(table, per_age_u=u)
        return per_age_window(read, node, shares, frozenset({LINES})).log_line_per_qh

    closed = jax.make_jaxpr(lines_of)(table.per_age_u).jaxpr
    u_var = closed.invars[0]
    used = any(v is u_var for eqn in closed.eqns for v in eqn.invars)
    assert not used, "the lines-only window gathered the per-age U factors"


def test_the_per_age_line_gradient_is_at_least_2x_cheaper_than_the_exact_path():
    """Compiled gradient FLOPs of the line fit: the grid read against the exact per-age path.

    Measured 277.5x in this test (exact 1,079,517,056, grid 3,889,750 FLOPs, the line
    likelihood's gradient with the state-free grid read); the bound 194 is that
    measurement with a 30% margin. Wall time is a smaller factor on the photometry+line
    bench (per-age, value+grad: 2.7 ms against 9.2 ms exact), so this asserts FLOPs only.
    """
    _require()
    from tests.contract.test_feature_precomp_api import (
        BANDS,
        _line_data,
        _line_waves,
        _loss_grad_flops,
    )

    ssp = load_ssp_data(_BARE)

    def fit_model(*, grid):
        model = _model(ssp, _HISTORIES["constant"], bands=BANDS, line_fluxes=_line_data())
        if grid:
            model.enable_fast_nebular(_line_waves(), n_grid=_NODES)
        return model

    exact = _loss_grad_flops(fit_model(grid=False), fit_approx=WavePrecomp())
    fast = _loss_grad_flops(fit_model(grid=True), fit_approx="auto")
    assert exact / fast > 194.0, f"grid line gradient {fast:.3g} FLOPs vs exact {exact:.3g}"


def test_per_age_window_value_and_gradient_are_finite(pairs, node):
    """The per-age read is differentiable in the history shares: finite value and gradient."""
    import jax
    import jax.numpy as jnp

    from tengri.components.nebular.nebular_grid_per_age_read import per_age_window

    table = pairs["constant"][1]._nebular_grid_table
    n_age = table.per_age_u.shape[-2]

    def loss(log_shares):
        win = per_age_window(table, node, log_shares)
        return jnp.sum(win.log_phot_per_qh) + jnp.sum(win.log_line_per_qh)

    log_shares = jnp.linspace(-4.0, 0.0, n_age)
    value, grad = jax.value_and_grad(loss)(log_shares)
    # grad-assert: finite-only — the value is a sum of log10 offsets, so zero is no claim here
    assert np.isfinite(float(value))
    assert np.all(np.isfinite(np.asarray(grad)))
    assert np.any(np.asarray(grad) != 0.0)


def test_centroid_ratio_derivative_matches_the_quotient_rule_in_float64():
    """The custom tangent of ``prod / sub`` agrees with JAX's quotient rule (float64)."""
    import jax
    import jax.numpy as jnp
    from jax.test_util import check_grads

    from tengri.utils.scale import centroid_ratio

    prod = jnp.array([0.3, 1.7, 2.2])
    sub = jnp.array([0.9, 0.4, 3.1])
    fallback = jnp.array([5.0, 5.0, 5.0])
    check_grads(centroid_ratio, (prod, sub, fallback), order=1, modes=("fwd", "rev"))
    ref = jax.grad(lambda s: jnp.sum(jnp.where(s > 0, 2.0 / s, 5.0)))(sub)
    got = jax.grad(lambda s: jnp.sum(centroid_ratio(jnp.full(3, 2.0), s, fallback)))(sub)
    np.testing.assert_allclose(got, ref, rtol=1e-12)


def test_centroid_ratio_dead_xray_chunk_uses_fallback_not_zero():
    """An X-ray chunk with no nebular flux keeps a positive node wavelength.

    The X-ray bands sit below the nebular SED grid, so their exact sub-band
    flux and wavelength moment are both zero; the per-age reconstruction can
    leave positive noise in the flux with the moment at zero. The node must
    fall back to the band centroid, not ``0 / noise = 0`` Angstrom (which the
    dust screen then evaluates at lambda=0). The live chunk is untouched.
    """
    import jax.numpy as jnp

    from tengri.utils.scale import centroid_ratio

    # Live optical chunk, then the dead xray_soft / xray_hard chunks (rest-frame
    # fallback centroids 12.19 A and 2.80 A).
    prod = jnp.array([5.5e3 * 1.0e-13, 0.0, 0.0])
    sub = jnp.array([1.0e-13, 4.0e-20, 3.0e-20])
    fallback = jnp.array([5500.0, 12.19, 2.80])
    nodes = np.asarray(centroid_ratio(prod, sub, fallback))
    assert np.all(np.isfinite(nodes)) and np.all(nodes > 0.0)
    np.testing.assert_allclose(nodes, [5500.0, 12.19, 2.80])


def test_subnormal_subband_gives_a_finite_float32_gradient_matching_float64():
    """A float32 sub-band whose square underflows keeps a finite gradient and its value."""
    import jax
    import jax.numpy as jnp

    from tengri.utils.scale import centroid_ratio

    def run(dtype):
        with jax.enable_x64(dtype == jnp.float64):
            prod = jnp.asarray([3.0e-20, 1.0e-3], dtype=dtype)
            sub = jnp.asarray([1.0e-20, 1.0e-3], dtype=dtype)
            fb = jnp.zeros(2, dtype=dtype)

            def f(p, s):
                return jnp.sum(centroid_ratio(p, s, fb) * jnp.asarray([1.0, 2.0], dtype))

            val, (gp, gs) = jax.value_and_grad(f, argnums=(0, 1))(prod, sub)
            return np.asarray(val), np.asarray(gp), np.asarray(gs)

    v32, gp32, gs32 = run(jnp.float32)
    v64, gp64, gs64 = run(jnp.float64)
    assert np.all(np.isfinite(gp32)) and np.all(np.isfinite(gs32))
    np.testing.assert_allclose(v32, v64, rtol=1e-5)
    np.testing.assert_allclose(gp32, gp64, rtol=1e-4, atol=1e-30)
    np.testing.assert_allclose(gs32, gs64, rtol=1e-3, atol=1e-6)

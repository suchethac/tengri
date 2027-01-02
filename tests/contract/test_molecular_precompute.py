# SPDX-License-Identifier: BSD-3-Clause
"""The ``molecular`` group on the WavePrecomp photometry path (#4000, PR B2a).

The H2 component publishes ``line_contrib_phot_lnu_precomp`` by integrating its rendered
line SED through each filter, the way the reference line contributor does, so a photometry
model built with ``approx=WavePrecomp()`` must agree with the exact-path model's
photometry, and every ``mol_h2_`` parameter must keep a finite, non-zero gradient on the
LUT path. The bands are chosen so the lines fall inside them at z = 0: ``miri_f1280w``
(11.09-14.61 um) contains S(2) at 12.28 um and ``miri_f1800w`` (15.03-21.03 um) contains
S(1) at 17.03 um; ``sdss_g``/``sdss_r`` carry only continuum.
"""

from __future__ import annotations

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
    WavePrecomp,
    load_ssp,
)

pytestmark = pytest.mark.contract

Z = 0.0
BANDS = ["sdss_g", "sdss_r", "miri_f1280w", "miri_f1800w"]
S2_UM, S1_UM = 12.28, 17.03  # vacuum wavelengths of H2 S(2) and S(1) [um], z = 0

#: Relative tolerance of the LUT photometry against the exact path, rounded up from the
#: measured maximum relative difference of 9.36e-5 (sdss_g; the mid-IR bands agree to
#: 5.6e-6) at the pinned parameters below.
LUT_TOL = 1e-3

_H2_BLOCK = {"type": "powerlaw", "all_params": FREE}
_PARAMS = {
    "mol_h2_log_mass": 8.0,
    "mol_h2_slope": 4.0,
    "mol_h2_log_density": 5.0,
    "mol_h2_log_h_ratio": -1.0,
    "mol_h2_opr_frac": 0.5,
    "mol_h2_tau_si": 1.0,
}
_MOL = tuple(_PARAMS)


@pytest.fixture(scope="module")
def models():
    ssp = load_ssp("fsps_prsc_miles_chabrier")
    observation = Observation(photometry=Photometry.from_names(BANDS))
    kw = dict(
        ssp_data=ssp,
        observation=observation,
        sfh={
            "type": "delayed",
            "all_params": Fixed(DEFAULT),
            "tau_gyr": 1.0,
            "log_total_mass": 10.0,
        },
        dust_attenuation={
            "type": "two_component",
            "law": "power_law",
            "all_params": Fixed(DEFAULT),
            "tau_bc": 1.2,
            "tau_diff": 0.6,
        },
        neb={
            "type": "cue",
            "ionizing_combine": "per_age",
            "all_params": Fixed(DEFAULT),
            "logU": -2.5,
        },
        redshift=Fixed(Z),
        molecular={"h2": _H2_BLOCK},
    )
    return SEDModel.build(**kw), SEDModel.build(**kw, approx=WavePrecomp())


def test_the_lines_reach_the_bands_they_were_chosen_for():
    """The pinned bands must actually contain S(1) and S(2) at z = 0, or the test is void."""
    from tengri.observation.filters import load_filter

    for name, line_um in (("miri_f1280w", S2_UM), ("miri_f1800w", S1_UM)):
        curve = load_filter(name)
        wave = np.asarray(curve.wave, dtype=float)
        transmission = np.asarray(curve.trans, dtype=float)
        inside = (wave > line_um * 1e4) & (transmission > 0.0)
        assert inside.any(), f"{name} does not cover {line_um} um"


def test_the_wave_precomp_photometry_matches_the_exact_path(models):
    exact, lut = models
    e = np.asarray(exact.predict_photometry(_PARAMS), dtype=np.float64)
    l = np.asarray(lut.predict_photometry(_PARAMS), dtype=np.float64)
    np.testing.assert_allclose(l, e, rtol=LUT_TOL, err_msg=f"{BANDS}: {l / e}")


def test_the_h2_lines_really_reach_the_lut_photometry(models):
    """Without the group the mid-IR bands must drop: a zero line_contrib passes vacuously."""
    ssp = load_ssp("fsps_prsc_miles_chabrier")
    observation = Observation(photometry=Photometry.from_names(BANDS))
    kw = dict(
        ssp_data=ssp,
        observation=observation,
        sfh={
            "type": "delayed",
            "all_params": Fixed(DEFAULT),
            "tau_gyr": 1.0,
            "log_total_mass": 10.0,
        },
        dust_attenuation={
            "type": "two_component",
            "law": "power_law",
            "all_params": Fixed(DEFAULT),
            "tau_bc": 1.2,
            "tau_diff": 0.6,
        },
        neb={
            "type": "cue",
            "ionizing_combine": "per_age",
            "all_params": Fixed(DEFAULT),
            "logU": -2.5,
        },
        redshift=Fixed(Z),
        molecular={"h2": {"type": "none"}},
        approx=WavePrecomp(),
    )
    without = np.asarray(SEDModel.build(**kw).predict_photometry({}), dtype=np.float64)
    _, with_h2 = models
    with_l = np.asarray(with_h2.predict_photometry(_PARAMS), dtype=np.float64)
    mid_ir = slice(BANDS.index("miri_f1280w"), BANDS.index("miri_f1800w") + 1)
    assert np.all(with_l[mid_ir] > 1.05 * without[mid_ir]), "the H2 lines did not reach W bands"


def test_the_published_band_table_has_one_value_per_filter(models):
    _, lut = models
    derived = lut.predict(_PARAMS)._ensure_state().derived
    table = np.asarray(derived["line_contrib_phot_lnu_precomp"], dtype=np.float64)
    assert table.shape == (len(BANDS),)
    assert np.all(np.isfinite(table))
    # The mid-IR bands carry the lines and the optical ones carry none of them.
    assert table[BANDS.index("miri_f1280w")] > 0.0
    assert table[BANDS.index("miri_f1800w")] > 0.0
    assert np.all(table[:2] == 0.0)


def test_the_band_table_carries_the_silicate_screen(models):
    """The band tables must sit behind the silicate screen: the tau_si = 1 / 0 ratio of the
    mid-IR contribution is the silicate transmission, an absolute-scale anchor the
    exact-vs-LUT comparison alone cannot give (both sides share ``_line_sed``)."""
    from tengri.components.molecular import H2_K_RATIO, silicate_log_transmission

    _, lut = models
    table = {
        tau: np.asarray(
            lut.predict({**_PARAMS, "mol_h2_tau_si": tau})
            ._ensure_state()
            .derived["line_contrib_phot_lnu_precomp"],
            dtype=np.float64,
        )
        for tau in (0.0, 1.0)
    }
    transmission = np.asarray(silicate_log_transmission(1.0, H2_K_RATIO, "screen"))
    # Each band integrates several lines whose transmissions differ, so the band ratio is
    # bounded by the smallest and largest single-line transmission, not equal to one.
    lo, hi = 10.0 ** np.array([transmission.min(), transmission.max()])
    for i in (2, 3):
        ratio = table[1.0][i] / table[0.0][i]
        assert lo < ratio < hi, f"{BANDS[i]}: band ratio {ratio} outside [{lo}, {hi}]"
    # The screen must bite: skipping it would give a ratio of 1.
    assert table[1.0][3] / table[0.0][3] < 0.9


def test_every_mol_h2_parameter_has_a_finite_nonzero_gradient_on_the_lut_path(models):
    _, lut = models

    def objective(p):
        return jnp.sum(jnp.log(lut.predict_photometry(p)))

    grad = jax.grad(objective)(_PARAMS)
    for name in _MOL:
        g = float(np.asarray(grad[name]))
        assert np.isfinite(g), name
        assert g != 0.0, name


@pytest.mark.parametrize("mode", ["wave", "spectrum"])
def test_apply_renders_the_h2_lines_once_per_traced_call(mode, monkeypatch):
    """The precompute tables reuse the line SED ``predict`` already rendered.

    ``apply`` used to call ``_line_sed`` a second time on the same ``state.wave`` for the
    band or spectrum table, rendering the same eight lines twice per call. Count the
    renderer during one traced ``apply`` under ``WavePrecomp`` and the equivalent
    ``spec_eff_waves`` state: exactly one render.
    """
    import tengri.components.molecular.h2_model as h2_model
    from tengri.components.molecular import H2SEDComponent
    from tengri.protocols.component import ForwardState
    from tengri.utils.band_projection import BandSpec
    from tengri.utils.filter_convention import FilterConvention

    component = H2SEDComponent()
    component.precompute()
    wave = jnp.linspace(1.0e4, 4.0e5, 500)
    params = {
        "mol_h2_log_mass": 8.0,
        "mol_h2_slope": 4.0,
        "mol_h2_log_density": 5.0,
        "mol_h2_log_h_ratio": -1.0,
        "mol_h2_opr_frac": 0.5,
        "mol_h2_tau_si": 1.0,
        "redshift": 0.0,
    }
    fw_host = [np.array([1.1e5, 1.3e5, 1.5e5]), np.array([1.5e5, 1.7e5, 1.9e5])]
    ft_host = [np.array([0.5, 0.9, 0.4]), np.array([0.3, 1.0, 0.2])]
    if mode == "wave":
        derived = {
            "filter_eff_waves": jnp.array([1.3e5, 1.7e5]),
            "phot_filter_waves_padded": jnp.asarray(fw_host),
            "phot_filter_trans_padded": jnp.asarray(ft_host),
            "phot_band_spec": BandSpec(
                filters=(fw_host, ft_host),
                convention=FilterConvention.BESSELL,
                n_subbands=0,
                lyc_gate=False,
            ),
        }
    else:
        derived = {"spec_eff_waves": jnp.linspace(1.0e5, 3.0e5, 200)}

    calls = []

    def counting(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    real = h2_model.render_nebular_lines
    monkeypatch.setattr(h2_model, "render_nebular_lines", counting)
    state = ForwardState(wave=wave, sed_intrinsic=jnp.ones_like(wave), derived=derived)
    jax.jit(lambda p: component.apply(state, p))(params)
    assert len(calls) == 1, f"{mode}: rendered the H2 lines {len(calls)} times, expected 1"

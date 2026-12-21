# SPDX-License-Identifier: BSD-3-Clause
"""U3 slice 1: ``SEDModel.build(cosmology=)``, default Planck18.

A model carries one flat w0waCDM cosmology and uses it for every distance it computes; two
models that differ only in it must predict different photometry, on the exact path and under
the LUT path, in one process (no table cached under Planck18 may be reused). The default is
bit-identical to a model built before the knob existed.
"""

from __future__ import annotations

import numpy as np
import pytest

import tengri
from tengri import DEFAULT, Fixed, Observation, Photometry, WavePrecomp
from tengri.cosmology import PLANCK18, CosmoParams

pytestmark = pytest.mark.contract

OTHER = CosmoParams(
    Om0=0.25, w0=-1.0, wa=0.0, h=0.72, Tcmb0=2.7255, Neff=3.046, m_nu_eV=(0.0, 0.0, 0.06)
)
_SFH = {
    "type": "const",
    "all_params": Fixed(DEFAULT),
    "start_gyr": Fixed(1.0),
    "end_gyr": Fixed(0.0),
}


@pytest.fixture(scope="module")
def ssp():
    return tengri.load_ssp("fsps_prsc_miles_chabrier", download=False)


def _build(ssp, approx=None, **kw):
    obs = Observation(photometry=Photometry.from_names(["sdss_g", "sdss_r", "sdss_i"]))
    return tengri.SEDModel.build(
        ssp_data=ssp,
        observation=obs,
        sfh=_SFH,
        redshift=Fixed(0.3),
        neb={"type": "none"},
        approx=approx,
        **kw,
    )


@pytest.mark.parametrize("approx", [None, WavePrecomp()], ids=["exact", "wave_lut"])
def test_two_cosmologies_in_one_process_predict_different_photometry(ssp, approx):
    base = _build(ssp, approx)
    other = _build(ssp, approx, cosmology=OTHER)
    f0 = np.asarray(base.predict_photometry({}))
    f1 = np.asarray(other.predict_photometry({}))
    assert not np.allclose(f0, f1, rtol=1e-3, atol=0.0)
    # Built after the Planck18 model, the other model still answers for ITS distance:
    # the flux ratio is the squared distance ratio (same SED, same redshift).
    from tengri.cosmology import luminosity_distance

    ratio = (
        float(luminosity_distance(0.3, cosmo=PLANCK18))
        / float(luminosity_distance(0.3, cosmo=OTHER))
    ) ** 2
    np.testing.assert_allclose(f1 / f0, ratio, rtol=2e-3)


@pytest.mark.parametrize("approx", [None, WavePrecomp()], ids=["exact", "wave_lut"])
def test_default_is_bit_identical_to_explicit_planck18(ssp, approx):
    a = np.asarray(_build(ssp, approx).predict_photometry({}))
    b = np.asarray(_build(ssp, approx, cosmology=PLANCK18).predict_photometry({}))
    np.testing.assert_array_equal(a, b)


def test_cosmology_is_part_of_the_compile_signature_only_when_not_default(ssp):
    default = _build(ssp)
    assert default.compile_signature() == _build(ssp, cosmology=PLANCK18).compile_signature()
    assert default.compile_signature() != _build(ssp, cosmology=OTHER).compile_signature()


def test_summary_states_the_cosmology_and_the_observation_nuisances(ssp):
    text = _build(ssp).summary()
    assert "Cosmology:   Planck18" in text
    assert "lsf_scale=1 (fixed)" in text and "line_flux_scaling=1 (fixed)" in text
    assert "custom" in _build(ssp, cosmology=OTHER).summary()


def test_a_non_cosmology_value_is_refused(ssp):
    with pytest.raises(TypeError, match="CosmoParams"):
        _build(ssp, cosmology="planck18")


def test_fast_nebular_refuses_a_non_default_cosmology(ssp):
    # The grid bakes Planck18 distances (slice 2); a refusal beats a silently wrong table.
    with pytest.raises(NotImplementedError, match="Planck18"):
        _build(ssp, cosmology=OTHER).enable_fast_nebular([5000.0])


# ── slice 2: the age-anchored quantities follow the model's cosmology ──────────────────────


def _dpl(ssp, **kw):
    obs = Observation(photometry=Photometry.from_names(["sdss_g", "sdss_r"]))
    return tengri.SEDModel.build(
        ssp_data=ssp,
        observation=obs,
        sfh={"type": "dpl", "all_params": Fixed(DEFAULT), "age_frac": Fixed(0.5)},
        redshift=Fixed(0.3),
        neb={"type": "none"},
        **kw,
    )


def test_an_age_frac_prior_resolves_against_the_models_cosmology(ssp):
    """age-anchored prior bounds follow the model's cosmology: frac * age_at_z(z, cosmo)."""
    from tengri.cosmology import age_at_z

    for cosmo in (PLANCK18, OTHER):
        model = _dpl(ssp, cosmology=cosmo)
        gyr = model.predict_state({}).derived["sfh_timing_gyr"]
        (name,) = [k for k in gyr if "age" in k]
        np.testing.assert_allclose(
            float(gyr[name]), 0.5 * float(age_at_z(0.3, cosmo=cosmo)), rtol=1e-6
        )
    a = float(_dpl(ssp).predict_state({}).derived["sfh_timing_gyr"][name])
    b = float(_dpl(ssp, cosmology=OTHER).predict_state({}).derived["sfh_timing_gyr"][name])
    assert abs(a - b) > 1e-3 * a


def test_the_spec_and_the_model_share_one_cosmology(ssp):
    from tengri import Parameters
    from tengri.forward.sed_model import SEDModel

    spec = _dpl(ssp, cosmology=OTHER).spec
    assert spec.cosmology is OTHER
    assert SEDModel(spec, ssp).cosmology is OTHER  # the model reads the spec's
    with pytest.raises(ValueError, match="conflicts with the cosmology"):
        SEDModel(spec, ssp, cosmology=PLANCK18)
    assert Parameters(redshift=0.1).cosmology is PLANCK18


def test_the_parameters_cache_key_changes_only_for_a_non_default_cosmology(ssp):
    default = _dpl(ssp).spec
    assert default.cache_key() == _dpl(ssp, cosmology=PLANCK18).spec.cache_key()
    assert default.cache_key() != _dpl(ssp, cosmology=OTHER).spec.cache_key()


def test_the_translate_timing_route_uses_the_specs_cosmology(ssp):
    from tengri.cosmology import age_at_z
    from tengri.parameters.timing import timing_frac_params
    from tengri.parameters.translate import _apply_timing_frac

    model = _dpl(ssp, cosmology=OTHER)
    assert timing_frac_params(model._param_map)["sfh_dpl_age_frac"] == "sfh_dpl_age_gyr"
    frac_name, gyr_name = "sfh_dpl_age_frac", "sfh_dpl_age_gyr"
    gyr_internal = model._param_map[gyr_name][0]
    internal = {"redshift": 0.3}
    _apply_timing_frac(internal, {frac_name: 0.5}, model._param_map, model.spec)
    scale = model._param_map[gyr_name][1]
    np.testing.assert_allclose(
        internal[gyr_internal] / scale, 0.5 * float(age_at_z(0.3, cosmo=OTHER)), rtol=1e-6
    )


def test_the_stellar_cosmology_is_derived_from_the_models_never_independent(ssp):
    from tengri.components.stellar.component import StellarSEDComponentConfig

    def stellar_config(model):
        return next(
            c.config for c in model._build_component_chain()
            if isinstance(getattr(c, "config", None), StellarSEDComponentConfig)
        )  # fmt: skip

    model = _dpl(ssp, cosmology=OTHER)
    assert stellar_config(model).cosmology == OTHER
    assert model.spec.cosmology == OTHER and model.cosmology == OTHER
    # The default model's stellar config carries None (Planck18), which keeps its cache key.
    assert stellar_config(_dpl(ssp)).cosmology is None
    # A chain whose stellar component was built with another cosmology is refused.
    from tengri.forward.component_factory import build_components

    bad = build_components(ssp_data=ssp, cosmology=PLANCK18 if model.cosmology is OTHER else OTHER)
    with pytest.raises(ValueError, match="derived from the model's"):
        model._check_chain_cosmology(bad)


# ── slice 2b: IGM damping wing, simulate, measure ──────────────────────────────────────────


def test_the_patchy_igm_damping_wing_uses_the_cosmology_it_is_given():
    import jax.numpy as jnp

    from tengri.components.igm.igm import igm_absorption

    wave = jnp.linspace(8000.0, 12000.0, 40)
    kw = dict(igm_x_HI=0.5, igm_bubble_mpc=1.0, igm_patchy=True, igm_model="inoue")
    default = igm_absorption(wave, 7.0, **kw)
    np.testing.assert_array_equal(default, igm_absorption(wave, 7.0, cosmo=PLANCK18, **kw))
    other = igm_absorption(wave, 7.0, cosmo=OTHER, **kw)
    assert not np.allclose(np.asarray(default), np.asarray(other), rtol=1e-6, atol=0.0)


def test_simulate_and_measure_take_the_models_distance(ssp):
    from tengri.cosmology import luminosity_distance
    from tengri.measure import line_flux

    model = _build(ssp, cosmology=OTHER)
    assert model._dl_cm_kw({"redshift": 0.3})["dl_cm"] == pytest.approx(
        float(luminosity_distance(0.3, cosmo=OTHER)), rel=1e-12
    )
    assert _build(ssp)._dl_cm_kw({"redshift": 0.3}) == {}
    assert callable(line_flux)


def test_simulate_photometry_follows_cosmo(synthetic_ssp):
    import jax.numpy as jnp

    from tengri import load_filter_set
    from tengri.analysis.simulate import photometry_from_sfh
    from tengri.cosmology import age_at_z, luminosity_distance

    filters = load_filter_set(["sdss_r"])
    t = jnp.linspace(0.5, 10.0, 50)
    sfr = jnp.exp(-t / 3.0) + 0.01
    kw = dict(log_z=-0.3, redshift=0.3, apply_igm=False, t_obs_gyr=9.0)
    base = photometry_from_sfh(t, sfr, synthetic_ssp, filters, **kw)["flux"]
    assert float(
        photometry_from_sfh(t, sfr, synthetic_ssp, filters, cosmo=PLANCK18, **kw)["flux"][0]
    ) == float(base[0])
    other = photometry_from_sfh(t, sfr, synthetic_ssp, filters, cosmo=OTHER, **kw)["flux"]
    ratio = (float(luminosity_distance(0.3)) / float(luminosity_distance(0.3, cosmo=OTHER))) ** 2
    np.testing.assert_allclose(float(other[0]) / float(base[0]), ratio, rtol=1e-6)
    # With no explicit t_obs the observation age is age_at_z(z, cosmo): a different SED too.
    free = dict(log_z=-0.3, redshift=0.3, apply_igm=False)
    a = float(photometry_from_sfh(t, sfr, synthetic_ssp, filters, **free)["flux"][0])
    b = float(photometry_from_sfh(t, sfr, synthetic_ssp, filters, cosmo=OTHER, **free)["flux"][0])
    assert float(age_at_z(0.3)) != float(age_at_z(0.3, cosmo=OTHER))
    assert abs(b / a - ratio) > 1e-9


def test_measure_from_prediction_uses_the_models_distance(ssp):
    from tengri import measure
    from tengri.cosmology import luminosity_distance

    def hbeta(model):
        return float(measure.from_prediction(model.predict({}), lines=["Halpha"])["Halpha"])

    base, other = hbeta(_build(ssp)), hbeta(_build(ssp, cosmology=OTHER))
    ratio = (float(luminosity_distance(0.3)) / float(luminosity_distance(0.3, cosmo=OTHER))) ** 2
    np.testing.assert_allclose(other / base, ratio, rtol=2e-3)

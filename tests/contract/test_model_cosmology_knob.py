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


# ── nebular grid: the distance divisor is taken with the model's cosmology ─────────────────

_NEB_BANDS = ["des_g", "des_r", "des_i"]
_NEB_LINES = ("Halpha", "Hbeta", "OIII_5007")


def _fast_neb_model(cosmology=None, fast=True, combine=None):
    import warnings
    from pathlib import Path

    from tengri import FREE, Uniform, WavePrecomp
    from tengri.components.stellar.sps.dsps_wrapper import load_ssp_data
    from tengri.observation.line_flux_data import LineFluxData

    if not (
        Path("data/fsps_prsc_miles_chabrier.h5").is_file()
        and Path("data/cue_weights.npz").is_file()
    ):
        pytest.skip("bare SSP or Cue weights not present")
    lines = LineFluxData.from_dict({n: (1e-16, 1e-17) for n in _NEB_LINES})
    obs = Observation(photometry=Photometry.from_names(_NEB_BANDS), line_fluxes=lines)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = tengri.SEDModel.build(
            ssp_data=load_ssp_data("data/fsps_prsc_miles_chabrier.h5"),
            observation=obs,
            sfh={"type": "dpl", "all_params": FREE},
            neb={
                "type": "cue",
                "all_params": Fixed(DEFAULT),
                "logU": Uniform(-4.0, -1.0),
                **({} if combine is None else {"ionizing_combine": combine}),
            },
            redshift=Fixed(0.15),
            approx=WavePrecomp(),
            **({} if cosmology is None else {"cosmology": cosmology}),
        )
    if fast:
        model.enable_fast_nebular(lines.wavelengths, n_grid=8)
    return model, lines.wavelengths


@pytest.mark.parametrize("combine", [None, "composite"], ids=["per_age", "composite"])
def test_the_fast_nebular_grid_follows_the_models_cosmology(combine):
    import jax

    base, wave = _fast_neb_model(combine=combine)
    same, _ = _fast_neb_model(PLANCK18, combine=combine)
    other, _ = _fast_neb_model(OTHER, combine=combine)
    # default: the stored table carries no cosmology, and is identical to an explicit Planck18
    assert (
        base._nebular_grid_table.cosmology is None and same._nebular_grid_table.cosmology is None
    )
    np.testing.assert_array_equal(
        np.asarray(base._nebular_grid_table.log_line_per_qh),
        np.asarray(same._nebular_grid_table.log_line_per_qh),
    )
    assert other._nebular_grid_table.cosmology == OTHER
    # The fast grid reproduces the EXACT line fluxes of its own model, whatever the cosmology:
    # a grid divided by the wrong distance would be off by the d_L ratio squared (about 12 %
    # here). The two cosmologies also give different fluxes (age and distance both move).
    p = dict(base.spec.sample(jax.random.PRNGKey(1)))
    exact_other = _fast_neb_model(OTHER, fast=False, combine=combine)[0]
    fe = np.asarray(exact_other.predict_line_fluxes(p, target_wavelengths=wave, redden=True))
    ff = np.asarray(other.predict_line_fluxes(p, target_wavelengths=wave, redden=True))
    np.testing.assert_allclose(ff, fe, rtol=5e-2)
    f0 = np.asarray(base.predict_line_fluxes(p, target_wavelengths=wave, redden=True))
    assert not np.allclose(ff, f0, rtol=1e-2, atol=0.0)
    # the models are distinct compile keys and the tables are two separate objects
    assert base.compile_signature() != other.compile_signature()
    assert base._nebular_grid_table is not other._nebular_grid_table


def test_the_free_redshift_wave_table_follows_the_models_cosmology(ssp, tmp_path, monkeypatch):
    """The WavePrecomp z-table bakes d_L(z) (``log10_flux_scale_table``): it must be the model's.

    The persistent z-table cache is on, in a fresh directory: the second model must not be handed
    the first one's Planck18 entry.
    """
    monkeypatch.delenv("TENGRI_DISABLE_PRECOMP_CACHE", raising=False)
    monkeypatch.setenv("TENGRI_PRECOMP_CACHE_DIR", str(tmp_path))
    import jax.numpy as jnp

    from tengri import Uniform
    from tengri.cosmology import luminosity_distance

    def free_z(cosmology=None):
        obs = Observation(photometry=Photometry.from_names(["sdss_g", "sdss_r", "sdss_i"]))
        return tengri.SEDModel.build(
            ssp_data=ssp,
            observation=obs,
            sfh=_SFH,
            redshift=Uniform(0.1, 0.5),
            neb={"type": "none"},
            approx=WavePrecomp(),
            **({} if cosmology is None else {"cosmology": cosmology}),
        )

    params = {"redshift": jnp.asarray(0.3)}
    f0 = np.asarray(free_z().predict_photometry(params))
    f1 = np.asarray(free_z(OTHER).predict_photometry(params))
    ratio = (float(luminosity_distance(0.3)) / float(luminosity_distance(0.3, cosmo=OTHER))) ** 2
    np.testing.assert_allclose(f1 / f0, ratio, rtol=3e-3)


def test_the_photometric_ztable_bakes_the_given_cosmology_and_keys_its_cache_on_it(
    tmp_path, monkeypatch
):
    """``log10_flux_scale_table`` carries d_L(z): other cosmology, other table and cache entry."""
    import jax.numpy as jnp

    from tengri.components.stellar.sps.dsps_wrapper import SSPData
    from tengri.components.stellar.sps.precompute import precompute_photometry_ztable
    from tengri.cosmology import luminosity_distance
    from tengri.utils.filter_convention import FilterConvention

    monkeypatch.delenv("TENGRI_DISABLE_PRECOMP_CACHE", raising=False)
    monkeypatch.setenv("TENGRI_PRECOMP_CACHE_DIR", str(tmp_path))
    rng = np.random.default_rng(7)
    ssp_data = SSPData(
        ssp_wave=jnp.linspace(3000.0, 10000.0, 60),
        ssp_flux=jnp.asarray(np.abs(rng.standard_normal((2, 6, 60))) * 1e-3 + 1e-5),
        ssp_lg_age_gyr=jnp.linspace(-1.0, 1.0, 6),
        ssp_lgmet=jnp.array([-1.0, 0.0]),
    )
    waves = [jnp.linspace(4000.0, 5000.0, 20)]
    trans = [jnp.ones(20) * 0.5]
    kw = dict(n_z=4, z_min=0.1, z_max=0.4, convention=FilterConvention.BESSELL)
    default = precompute_photometry_ztable(ssp_data, waves, trans, **kw)
    # Planck18 explicitly: the same cache entry and the same table
    explicit = precompute_photometry_ztable(ssp_data, waves, trans, cosmo=PLANCK18, **kw)
    np.testing.assert_array_equal(
        np.asarray(default.log10_flux_scale_table), np.asarray(explicit.log10_flux_scale_table)
    )
    other = precompute_photometry_ztable(ssp_data, waves, trans, cosmo=OTHER, **kw)
    z = np.asarray(default.z_grid)

    def _dl(zi, cosmo):
        return float(luminosity_distance(float(zi), cosmo=cosmo))

    expected = [
        2.0 * np.log10(_dl(zi, PLANCK18) / _dl(zi, OTHER))
        for zi in z
    ]  # fmt: skip
    delta = np.asarray(other.log10_flux_scale_table) - np.asarray(default.log10_flux_scale_table)
    np.testing.assert_allclose(delta, expected, atol=1e-9)
    assert len(list(tmp_path.glob("ztable_*.npz"))) == 2  # one entry per cosmology


def test_the_public_grid_reader_divides_by_its_tables_cosmology_and_matches_the_exact_model():
    """``reconstruct_nebular_lines`` (a composite grid): table cosmology in, exact fluxes out."""
    import dataclasses

    import jax

    from tengri.components.nebular.nebular_grid_precompute import reconstruct_nebular_lines
    from tengri.cosmology import luminosity_distance

    fast, wave = _fast_neb_model(OTHER, combine="composite")
    exact = _fast_neb_model(OTHER, fast=False, combine="composite")[0]
    table = fast._nebular_grid_table
    p = dict(fast.spec.sample(jax.random.PRNGKey(2)))
    nion = float(np.sum(np.asarray(fast.predict_state(p).derived["nion"])))
    mine = np.asarray(reconstruct_nebular_lines(nion, p, 0.15, table))
    truth = np.asarray(exact.predict_line_fluxes(p, target_wavelengths=wave, redden=False))
    np.testing.assert_allclose(mine, truth, rtol=5e-2)
    # a table that claimed Planck18 would divide by the wrong distance
    planck = np.asarray(
        reconstruct_nebular_lines(nion, p, 0.15, dataclasses.replace(table, cosmology=None))
    )
    ratio = (float(luminosity_distance(0.15)) / float(luminosity_distance(0.15, cosmo=OTHER))) ** 2
    np.testing.assert_allclose(mine / planck, ratio, rtol=1e-6)

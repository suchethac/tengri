# SPDX-License-Identifier: BSD-3-Clause
"""Age-binned shock attenuation is shared by the continuum, lines, and energy budget."""

import jax.numpy as jnp
import numpy as np
import pytest

pytestmark = pytest.mark.contract


def _model_wave_refusing(screen):
    """The shock model built with ``approx=WavePrecomp()``."""
    from tengri import DEFAULT, Fixed, Observation, Photometry, SEDModel, WavePrecomp, load_ssp

    return SEDModel.build(
        ssp_data=load_ssp("fsps_prsc_miles_chabrier"),
        observation=Observation(photometry=Photometry.from_names(["sdss_g", "sdss_r", "sdss_i"])),
        sfh={
            "type": "delayed",
            "all_params": Fixed(DEFAULT),
            "tau_gyr": 1.0,
            "log_total_mass": 10.0,
        },
        dust_attenuation={
            "type": "age_binned",
            "shock_screen": screen,
            "screens": [
                {"law": "power_law", "window_log_yr": (None, 7.0)},
                {"law": "power_law", "window_log_yr": (None, None)},
            ],
            "all_params": Fixed(DEFAULT),
        },
        neb={"type": "cue", "all_params": Fixed(DEFAULT)},
        shock={"type": "mappings", "frac": Fixed(0.5), "all_params": Fixed(DEFAULT)},
        redshift=Fixed(0.1),
        approx=WavePrecomp(),
    )


def _model_free_tau():
    """Same model with the diffuse screen's tau (``dust_tau_1``) drawn from a prior."""
    from tengri import DEFAULT, Fixed, Observation, Photometry, SEDModel, Uniform, load_ssp

    return SEDModel.build(
        ssp_data=load_ssp("fsps_prsc_miles_chabrier"),
        observation=Observation(photometry=Photometry.from_names(["sdss_g", "sdss_r", "sdss_i"])),
        sfh={
            "type": "delayed",
            "all_params": Fixed(DEFAULT),
            "tau_gyr": 1.0,
            "log_total_mass": 10.0,
        },
        dust_attenuation={
            "type": "age_binned",
            "shock_screen": "diffuse",
            "screens": [
                {"law": "power_law", "window_log_yr": (None, 7.0)},
                {"law": "power_law", "window_log_yr": (None, None)},
            ],
            "dust_tau_1": Uniform(0.0, 3.0, default=0.3),
        },
        neb={"type": "cue", "all_params": Fixed(DEFAULT)},
        shock={"type": "mappings", "frac": Fixed(0.5), "all_params": Fixed(DEFAULT)},
        redshift=Fixed(0.1),
    )


HALPHA = 6564.61
C_AA = 2.99792458e18


def _model(screen):
    from tengri import DEFAULT, Fixed, Observation, Photometry, SEDModel, load_ssp

    return SEDModel.build(
        ssp_data=load_ssp("fsps_prsc_miles_chabrier"),
        observation=Observation(photometry=Photometry.from_names(["sdss_g", "sdss_r", "sdss_i"])),
        sfh={
            "type": "delayed",
            "all_params": Fixed(DEFAULT),
            "tau_gyr": 1.0,
            "log_total_mass": 10.0,
        },
        dust_attenuation={
            "type": "age_binned",
            "shock_screen": screen,
            "screens": [
                {"law": "power_law", "window_log_yr": (None, 7.0)},
                {"law": "power_law", "window_log_yr": (None, None)},
            ],
            "all_params": Fixed(DEFAULT),
        },
        neb={"type": "cue", "all_params": Fixed(DEFAULT)},
        shock={"type": "mappings", "frac": Fixed(0.5), "all_params": Fixed(DEFAULT)},
        redshift=Fixed(0.1),
    )


def _state(screen):
    return _model(screen).predict_state({})


def test_shock_sed_and_catalog_take_the_configured_screen():
    """Shock continuum and lines use the corresponding age-endpoint transmission."""
    from tengri.components.dust.age_binned import AgeBinnedDustComponent

    models = {screen: _model(screen) for screen in ("diffuse", "birth_cloud", "none")}
    states = {screen: model.predict_state({}) for screen, model in models.items()}
    model = models["diffuse"]
    comp = next(c for c in model._build_component_chain() if isinstance(c, AgeBinnedDustComponent))
    params = model.spec.get_fixed_values()
    state = states["diffuse"]
    younger = state.derived["age_boundary_younger_fraction"]
    fractions = comp._interval_fractions(younger, state.derived["lnu_age"].shape[0])
    sed_shock = state.derived["sed_shock"]
    transmission_age = comp.compute_transmission(params, state.wave, younger)

    for screen, row in (("diffuse", -1), ("birth_cloud", 0), ("none", None)):
        transmission = jnp.ones_like(state.wave) if row is None else transmission_age[row]
        difference = states[screen].sed_intrinsic - states["none"].sed_intrinsic
        expected = sed_shock * (transmission - 1.0)
        atol = float(jnp.max(jnp.abs(sed_shock))) * 1e-12
        np.testing.assert_allclose(difference, expected, rtol=1e-9, atol=atol)
    assert np.any(np.asarray(states["diffuse"].sed_intrinsic - states["none"].sed_intrinsic) != 0)

    from tengri.components.dust._age_mixture import nebular_interval_weights

    for screen, st in states.items():
        d = st.derived
        i = int(np.argmin(np.abs(np.asarray(d["line_waves"]) - HALPHA)))
        line_wave = jnp.asarray([float(d["line_waves"][i])])  # the catalog's own wavelength
        comp_s = next(
            c
            for c in models[screen]._build_component_chain()
            if isinstance(c, AgeBinnedDustComponent)
        )
        transmission = (
            1.0
            if screen == "none"
            else float(comp_s._shock_transmission(params, line_wave, fractions)[0])
        )
        total = 10.0 ** float(d["log_line_lums_attenuated"][i])
        neb = 10.0 ** float(d["log_line_lums_nebular"][i])
        neb_t = comp_s._nebular_transmission(
            params,
            line_wave,
            nebular_interval_weights(d, fractions),
        )[0]
        shock = 10.0 ** float(d["log_shock_line_lums"][i])
        np.testing.assert_allclose(total - neb * float(neb_t), shock * transmission, rtol=1e-8)


def test_shock_absorption_contributes_to_energy_budget():
    diffuse, none = _state("diffuse"), _state("none")
    model = _model("diffuse")
    from tengri.components.dust.age_binned import AgeBinnedDustComponent

    comp = next(c for c in model._build_component_chain() if isinstance(c, AgeBinnedDustComponent))
    params = model.spec.get_fixed_values()
    younger = diffuse.derived["age_boundary_younger_fraction"]
    fractions = comp._interval_fractions(younger, diffuse.derived["lnu_age"].shape[0])
    transmission = comp._shock_transmission(params, diffuse.wave, fractions)
    wave = np.asarray(diffuse.wave)
    nu = C_AA / wave
    expected = -np.trapezoid(
        np.asarray(diffuse.derived["sed_shock"]) * (1.0 - np.asarray(transmission)), nu
    )
    delta = float(diffuse.derived["L_absorbed"] - none.derived["L_absorbed"])
    assert expected > 0
    np.testing.assert_allclose(delta, expected, rtol=1e-6)


def test_invalid_shock_screen_is_rejected():
    with pytest.raises(ValueError):
        _model("bogus")


def test_waveprecomp_shock_model_refuses_loudly():
    """``WavePrecomp`` with an age-binned shock model raises, not a wrong-screen band.

        The component has no precompute LUT (#2528): ``SEDModel.build`` refuses
        ``approx=WavePrecomp()`` at construction, for every ``shock_screen`` --
        including shock models, where the observation's band-integrated shock
        screen (#1434) would otherwise silently substitute the two-component's.
        So there is no WavePrecomp-vs-exact photometry drift to bound (the
    drift bound in tests/contract/test_precomp_channel_drift.py measures
    two_component); measured max relative difference over sdss gri: none, the
    build never produces photometry.
    """
    from tengri.config.exceptions import PrecomputeRefusal

    for screen in ("diffuse", "birth_cloud", "none"):
        with pytest.raises(PrecomputeRefusal):
            _model_wave_refusing(screen)


def test_diffuse_optical_depth_gradient_through_shock_model():
    """Photometry is finite and differentiable in ``dust_tau_1`` with a shock on."""
    import jax

    model = _model_free_tau()
    params = {k: jnp.asarray(v) for k, v in model.spec.sample(jax.random.PRNGKey(0)).items()}
    assert "dust_tau_1" in params

    def objective(p):
        return 1e27 * jnp.sum(jnp.asarray(model.predict_photometry(p)))

    grad = jax.grad(objective)(params)
    tau = float(grad["dust_tau_1"])
    assert np.isfinite(tau)
    assert tau != 0.0


def test_float32_photometry_matches_float64():
    """Float32 build reproduces the float64 photometry within 5e-3."""
    import jax

    with jax.default_device(None), jax.enable_x64(False):
        model32 = _model("diffuse")
        p32 = np.asarray(model32.predict_photometry({}))
    p64 = np.asarray(_model("diffuse").predict_photometry({}))
    assert np.all(np.isfinite(p32))
    assert np.all(p32 > 0)
    np.testing.assert_allclose(p32, p64, rtol=5e-3)

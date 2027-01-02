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
        neb={"type": "cue", "ionizing_combine": "per_age", "all_params": Fixed(DEFAULT)},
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
        neb={"type": "cue", "ionizing_combine": "per_age", "all_params": Fixed(DEFAULT)},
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
        neb={"type": "cue", "ionizing_combine": "per_age", "all_params": Fixed(DEFAULT)},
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
            else float(comp_s._shock_transmission(params, line_wave, d["ssp_ages_yr"])[0])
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
    transmission = comp._shock_transmission(params, diffuse.wave, diffuse.derived["ssp_ages_yr"])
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


# One Calzetti screen whose window covers every SSP age (oldest node: log age ~10.1).
_COVERING_WINDOWS = [(None, None), (0.0, 11.0), (0.0, 10.5)]


def _model_window(windows, screen, sfh=None):
    """A bright absolute-luminosity shock behind Calzetti screens on ``windows``."""
    from tengri import DEFAULT, Fixed, Observation, Photometry, SEDModel, load_ssp

    return SEDModel.build(
        ssp_data=load_ssp("fsps_prsc_miles_chabrier"),
        observation=Observation(photometry=Photometry.from_names(["sdss_g", "sdss_r", "sdss_i"])),
        sfh=sfh
        or {
            "type": "delayed",
            "all_params": Fixed(DEFAULT),
            "tau_gyr": 1.0,
            "log_total_mass": 10.0,
        },
        dust_attenuation={
            "type": "age_binned",
            "shock_screen": screen,
            "screens": [{"law": "calzetti", "window_log_yr": w} for w in windows],
            "all_params": Fixed(DEFAULT),
        },
        neb={"type": "cue", "ionizing_combine": "per_age", "all_params": Fixed(DEFAULT)},
        shock={
            "type": "mappings",
            "norm": "lhalpha",
            "log_lhalpha": Fixed(43.0),
            "all_params": Fixed(DEFAULT),
        },
        redshift=Fixed(0.1),
    )


def _shock_transmissions(windows, screen, sfh=None):
    """Continuum and line shock transmission, read off the predicted state.

    The unscreened run of the same model removes everything but the shock:
    ``T = 1 + (screened - unscreened) / shock``.
    """
    on = _model_window(windows, screen, sfh).predict_state({})
    off = _model_window(windows, "none", sfh).predict_state({})
    shock = np.asarray(on.derived["sed_shock"], dtype=np.float64)
    bright = shock > 1e-3 * shock.max()
    delta = np.asarray(on.sed_intrinsic, np.float64) - np.asarray(off.sed_intrinsic, np.float64)
    continuum = 1.0 + delta[bright] / shock[bright]

    line = np.asarray(on.derived["log_shock_line_lums"], np.float64)
    strong = np.isfinite(line) & (line > line[np.isfinite(line)].max() - 2.0)
    lum = [
        10.0 ** (np.asarray(s.derived["log_line_lums_attenuated"], np.float64)[strong] - 40.0)
        for s in (on, off)
    ]
    lines = 1.0 + (lum[0] - lum[1]) / 10.0 ** (line[strong] - 40.0)
    assert bright.any() and strong.any()
    return continuum, lines


@pytest.mark.regression_bug
@pytest.mark.parametrize("x64", [True, False], ids=["float64", "float32"])
@pytest.mark.parametrize("screen", ["diffuse", "birth_cloud"])
def test_window_covering_every_age_screens_the_shock_like_an_open_one(screen, x64):
    """A finite upper edge beyond the oldest SSP age changes nothing (#4494).

    At z = 0.1 the oldest SSP nodes are older than the galaxy and hold no stars.
    """
    import jax

    rtol = 1e-9 if x64 else 1e-3
    with jax.enable_x64(x64):
        reference = _shock_transmissions([_COVERING_WINDOWS[0]], screen)
        assert all(np.all(t < 0.95) for t in reference)
        for window in _COVERING_WINDOWS[1:]:
            for got, want in zip(_shock_transmissions([window], screen), reference):
                np.testing.assert_allclose(got, want, rtol=rtol)


@pytest.mark.regression_bug
def test_birth_cloud_shock_screen_survives_quenching():
    """The young window screens the shock when no young stars exist (#4494)."""
    from tengri import DEFAULT, Fixed

    quenched = {
        "type": "trunc_exp",
        "all_params": Fixed(DEFAULT),
        "end_gyr": 1.0,
        "age_gyr": 8.0,
        "log_total_mass": 10.0,
    }
    windows = [(None, 7.0), (None, None)]
    got = _shock_transmissions(windows, "birth_cloud", quenched)
    want = _shock_transmissions(windows, "birth_cloud")
    for g, w in zip(got, want):
        np.testing.assert_allclose(g, w, rtol=1e-9)


@pytest.mark.regression_bug
def test_shock_is_unscreened_at_an_age_no_window_covers():
    """A screen that ends at 1 Gyr is no diffuse screen, and still a birth-cloud one."""
    for t in _shock_transmissions([(0.0, 9.0)], "diffuse"):
        np.testing.assert_allclose(t, 1.0, rtol=1e-9)
    for t in _shock_transmissions([(0.0, 9.0)], "birth_cloud"):
        assert np.all(t < 0.95)

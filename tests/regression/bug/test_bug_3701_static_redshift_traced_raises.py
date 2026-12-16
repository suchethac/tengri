# SPDX-License-Identifier: BSD-3-Clause
"""A traced redshift with no ``resample_z_ref`` raises instead of deciding at z = 0 (#3701).

The resampling mode (point or flux-conserving) is decided before tracing. With a traced
redshift the decision has no value to read, and ``static_redshift`` used to return 0.0
silently, so ``Observation.observe_spectrum`` and ``Observation.predict`` chose the mode
at z = 0. A reference redshift passed as ``resample_z_ref`` is the explicit decision.
"""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri import Observation, Spectroscopy
from tengri.config.exceptions import ParameterError
from tengri.protocols.component import ForwardState

pytestmark = pytest.mark.regression_bug

DL = 3.086e27
Z = 0.4


def _observation():
    """Spectroscopy on 20 A pixels, wider than the 1 A model grid, so ``auto`` can integrate."""
    return Observation(
        spectroscopy=Spectroscopy(wave_obs=jnp.arange(5000.0, 6000.0, 20.0), resample="auto")
    )


def _rest_grid():
    return jnp.arange(3000.0, 5000.0, 1.0)


def _sed_result():
    wave = _rest_grid()
    sed = 1e20 * jnp.exp(-0.5 * ((wave - 4000.0) / 3.0) ** 2) + 1e19
    return SimpleNamespace(wavelength=wave * (1.0 + Z), sed=sed)


def _state():
    wave = _rest_grid()
    sed = 1e20 * jnp.exp(-0.5 * ((wave - 4000.0) / 3.0) ** 2) + 1e19
    return ForwardState(wave=wave, sed_intrinsic=sed)


def test_observe_spectrum_traced_z_without_reference_raises():
    obs = _observation()
    result = _sed_result()

    @jax.jit
    def call(z):
        return obs.observe_spectrum(result, z, DL)

    with pytest.raises(ParameterError, match="resample_z_ref"):
        call(Z)


def test_observe_spectrum_traced_z_with_reference_matches_eager():
    obs = _observation()
    result = _sed_result()

    @jax.jit
    def call(z):
        return obs.observe_spectrum(result, z, DL, resample_z_ref=Z)

    eager = obs.observe_spectrum(result, Z, DL)
    np.testing.assert_allclose(call(Z), eager, rtol=1e-6)


def test_observation_predict_traced_z_without_reference_raises():
    obs = _observation()
    state = _state()

    @jax.jit
    def call(z):
        return obs.predict(state, {"redshift": z}, dl_cm=DL)["spec_fnu"]

    with pytest.raises(ParameterError, match="resample_z_ref"):
        call(Z)


def test_observation_predict_traced_z_with_reference_matches_eager():
    obs = _observation()
    state = _state()

    @jax.jit
    def call(z):
        return obs.predict(state, {"redshift": z}, dl_cm=DL, resample_z_ref=Z)["spec_fnu"]

    eager = obs.predict(state, {"redshift": Z}, dl_cm=DL)["spec_fnu"]
    np.testing.assert_allclose(call(Z), eager, rtol=1e-6)


# ── callers that decide at the model's reference, not at the traced redshift ──


def _spectra_model(ssp, redshift, wave_obs, resample="auto"):
    from tengri import DEFAULT, Fixed, SEDModel, Uniform

    obs = Observation(spectroscopy=Spectroscopy(wave_obs=wave_obs, resample=resample))
    return SEDModel.build(
        ssp_data=ssp,
        observation=obs,
        redshift=redshift,
        sfh={"type": "dpl", "all_params": Fixed(DEFAULT), "log_total_mass": Uniform(9, 11)},
        dust_attenuation={"type": "none"},
        neb={"type": "none"},
    )


def _posterior(model, n=3):
    from tengri.inference.posterior import Posterior

    draws = jax.vmap(model.spec.sample)(jax.random.split(jax.random.PRNGKey(0), n))
    draws = {k: v for k, v in draws.items() if k in model.spec.free_params}
    return Posterior(
        samples=draws,
        params={k: v[0] for k, v in draws.items()},
        method="map",
        wall_time_s=0.0,
        diagnostics={},
        _model=model,
    )


# 20 A pixels are finer than the 70 A model grid of ``synthetic_ssp`` (point), 120 A
# pixels are coarser (flux-conserving): the two decisions the reference has to reach.
@pytest.mark.parametrize("pixel", [20.0, 120.0])
@pytest.mark.parametrize("redshift", ["fixed", "free"])
def test_posterior_spectra_auto_decides_at_the_model_reference(synthetic_ssp, redshift, pixel):
    from tengri import Fixed, Uniform

    z = Fixed(0.3) if redshift == "fixed" else Uniform(0.2, 0.4)
    wave_obs = jnp.arange(5000.0, 7000.0, pixel)
    model = _spectra_model(synthetic_ssp, z, wave_obs)
    post = _posterior(model)

    spectra = np.asarray(post.spectra())

    assert spectra.shape == (3, len(wave_obs))
    assert np.all(np.isfinite(spectra))
    assert np.all(spectra > 0.0)
    # The model's own path decides at the same reference, so a posterior spectrum is
    # the model's spectrum for that draw.
    free = {k: v[1] for k, v in post.samples.items()}
    np.testing.assert_allclose(
        spectra[1], np.asarray(model.predict_spectrum(free)), rtol=1e-6, atol=0.0
    )


def test_posterior_spectra_of_a_forward_model_equal_the_wrapped_sed(synthetic_ssp):
    """A posterior fitted through ``ForwardModel`` decides at the wrapped SED's reference."""
    from tengri import ForwardModel, Uniform

    wave_obs = jnp.arange(5000.0, 7000.0, 20.0)
    model = _spectra_model(synthetic_ssp, Uniform(0.2, 0.4), wave_obs)
    forward = ForwardModel.build(sed=model, observation=model.observation)
    wrapped = np.asarray(_posterior(forward).spectra())
    assert np.all(np.isfinite(wrapped)) and wrapped.max() > 0.0
    np.testing.assert_allclose(wrapped, np.asarray(_posterior(model).spectra()), rtol=1e-12)


def _traced_grid_observation():
    return Observation(
        spectroscopy=Spectroscopy(wave_obs=jnp.arange(5000.0, 6000.0, 20.0), resample="auto")
    )


def _jit_with_traced_grid(obs, **decision):
    """``observe_spectrum`` where the wavelength grid is ``w * (1 + z)`` of the traced ``z``."""
    w = _rest_grid()

    @jax.jit
    def call(z):
        result = SimpleNamespace(wavelength=w * (1.0 + z), sed=_sed_result().sed)
        return obs.observe_spectrum(result, z, DL, **decision)

    return call


@pytest.mark.parametrize("pixel_decision", [False, True])
def test_observe_spectrum_traced_grid_with_conserving_matches_eager(pixel_decision):
    obs = _traced_grid_observation()
    call = _jit_with_traced_grid(obs, conserving=pixel_decision)

    eager = obs.observe_spectrum(_sed_result(), Z, DL, conserving=pixel_decision)

    np.testing.assert_allclose(call(Z), eager, rtol=1e-6)


def test_observe_spectrum_conserving_overrides_the_auto_decision():
    obs = _traced_grid_observation()
    point = obs.observe_spectrum(_sed_result(), Z, DL, conserving=False)
    conserving = obs.observe_spectrum(_sed_result(), Z, DL, conserving=True)

    assert np.max(np.abs(point - conserving)) / float(np.max(point)) > 1e-4


def test_observe_spectrum_traced_grid_with_reference_only_raises():
    obs = _traced_grid_observation()

    with pytest.raises(ParameterError, match="conserving"):
        _jit_with_traced_grid(obs, resample_z_ref=Z)(Z)


@pytest.mark.parametrize("mode", ["point", "conserving"])
def test_observe_spectrum_traced_grid_explicit_mode_needs_no_reference(mode):
    obs = Observation(
        spectroscopy=Spectroscopy(wave_obs=jnp.arange(5000.0, 6000.0, 20.0), resample=mode)
    )
    call = _jit_with_traced_grid(obs, resample_z_ref=Z)

    np.testing.assert_allclose(call(Z), obs.observe_spectrum(_sed_result(), Z, DL), rtol=1e-6)


@pytest.mark.parametrize("mode", ["point", "conserving"])
def test_spectrum_from_sfh_traced_redshift_with_explicit_mode_does_not_raise(synthetic_ssp, mode):
    from tengri.analysis.simulate import spectrum_from_sfh

    t = jnp.linspace(0.5, 10.0, 50)
    sfr = jnp.exp(-t / 3.0) + 0.01
    wave_obs = jnp.linspace(4000.0, 9000.0, 150)

    @jax.jit
    def call(z):
        return spectrum_from_sfh(
            t, sfr, synthetic_ssp, wave_obs, redshift=z, resample=mode, apply_igm=False
        )["flux"]

    flux = np.asarray(call(0.3))

    assert flux.shape == (150,)
    assert np.all(np.isfinite(flux))
    eager = spectrum_from_sfh(
        t, sfr, synthetic_ssp, wave_obs, redshift=0.3, resample=mode, apply_igm=False
    )["flux"]
    np.testing.assert_allclose(flux, eager, rtol=1e-6)


def _photometric_spectroscopic_model(ssp):
    from tengri import DEFAULT, Fixed, Photometry, SEDModel, Uniform
    from tengri.observation.photometry import FilterCurve

    def tophat(center):
        wave = jnp.linspace(center * 0.84, center * 1.16, 40)
        trans = jnp.sin(jnp.linspace(0.0, jnp.pi, 40)) * 0.6
        return FilterCurve(wave=wave, trans=trans, name=f"b{int(center)}")

    obs = Observation(
        photometry=Photometry(filters=tuple(tophat(c) for c in (4800.0, 6200.0, 7600.0))),
        spectroscopy=Spectroscopy(wave_obs=jnp.arange(5000.0, 7000.0, 120.0), resample="auto"),
    )
    model = SEDModel.build(
        ssp_data=ssp,
        observation=obs,
        redshift=Uniform(0.2, 0.4),
        sfh={"type": "dpl", "all_params": Fixed(DEFAULT), "log_total_mass": Uniform(9, 11)},
        dust_attenuation={"type": "none"},
        neb={"type": "none"},
    )
    params = model.spec.sample(jax.random.PRNGKey(0))
    return model, {k: v for k, v in params.items() if k in model.spec.free_params}


def test_photometry_via_state_jit_with_a_spectroscopy_channel_and_free_redshift(synthetic_ssp):
    model, params = _photometric_spectroscopic_model(synthetic_ssp)

    # The path the jitted loss takes (inference/jit_engine.py).
    jitted = np.asarray(jax.jit(model._photometry_via_state)(params))

    assert np.all(np.isfinite(jitted))
    np.testing.assert_allclose(jitted, np.asarray(model._photometry_via_state(params)), rtol=1e-6)


def test_forward_model_predict_observables_jit_with_free_redshift(synthetic_ssp):
    from tengri import ForwardModel

    model, params = _photometric_spectroscopic_model(synthetic_ssp)
    forward = ForwardModel.build(sed=model, observation=model.observation)

    out = jax.jit(forward.predict_observables)(params)

    assert np.all(np.isfinite(np.asarray(out["spec_fnu"])))
    np.testing.assert_allclose(
        out["spec_fnu"], forward.predict_observables(params)["spec_fnu"], rtol=1e-6
    )


class _RecordingChild:
    """A photometry-style observation: ``predict`` takes no resampling keywords."""

    def predict(self, state, params):
        return {"phot_fnu": jnp.ones(2)}


class _RecordingSpectrum:
    def __init__(self):
        self.kwargs = None

    def predict(self, state, params, *, resample_z_ref=None, conserving=None):
        self.kwargs = {"resample_z_ref": resample_z_ref, "conserving": conserving}
        return {"spec_fnu": jnp.ones(3)}


def test_joint_observation_hands_the_resampling_decision_to_children_that_take_it():
    from tengri.observation.joint_observation import JointObservation

    spectrum = _RecordingSpectrum()
    joint = JointObservation(_RecordingChild(), spectrum)

    out = joint.predict(_state(), {"redshift": Z}, resample_z_ref=0.2)

    assert set(out) == {"phot_fnu", "spec_fnu"}
    assert spectrum.kwargs == {"resample_z_ref": 0.2, "conserving": None}


def test_fiber_observation_hands_the_resampling_decision_to_the_wrapped_observation():
    from tengri.observation.fiber_spectroscopy import FiberSpectroscopyObservation

    spectrum = _RecordingSpectrum()
    fiber = FiberSpectroscopyObservation(observation=spectrum, fiber_radius_arcsec=1.0)

    with pytest.raises(ValueError, match="SpatialModel"):
        fiber.predict(_state(), {"redshift": Z}, conserving=True)

    assert spectrum.kwargs == {"resample_z_ref": None, "conserving": True}


def test_joint_observation_with_a_real_observation_under_jit():
    from tengri.observation.joint_observation import JointObservation

    joint = JointObservation(_observation())
    state = _state()

    @jax.jit
    def call(z):
        return joint.predict(state, {"redshift": z}, dl_cm=DL, resample_z_ref=Z)["spec_fnu"]

    np.testing.assert_allclose(
        call(Z), _observation().predict(state, {"redshift": Z}, dl_cm=DL)["spec_fnu"], rtol=1e-6
    )

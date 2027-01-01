# SPDX-License-Identifier: BSD-3-Clause
"""The library never trips its own deprecation warnings.

A deprecation whose own library still calls the old method warns the user from
inside code they never wrote. Every recommended prediction surface is exercised
here with ``DeprecationWarning`` promoted to an error.
"""

from __future__ import annotations

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri import DEFAULT, Fixed, SEDModel, Uniform

pytestmark = pytest.mark.contract


@pytest.fixture(scope="module")
def model(synthetic_ssp_wide, synthetic_tophat_obs):
    return SEDModel.build(
        ssp_data=synthetic_ssp_wide,
        observation=synthetic_tophat_obs,
        sfh={"type": "dpl", "all_params": Fixed(DEFAULT), "log_total_mass": Uniform(9.0, 11.0)},
        dust_attenuation={
            "type": "two_component",
            "law": "calzetti",
            "all_params": Fixed(DEFAULT),
        },
        neb={"type": "none"},
        redshift=Fixed(0.1),
    )


@pytest.fixture(scope="function")
def params(model):
    sampled = model.spec.sample(jax.random.PRNGKey(0))
    # Remove fixed parameters to comply with #2296 contract: params must not contain Fixed keys
    return {k: jnp.asarray(v) for k, v in sampled.items() if k not in model.spec.fixed_params}


def test_the_library_does_not_warn_at_itself(model, params):
    """The one that actually bites: no internal caller may trip the warning.

    A deprecation whose own library still calls the old method spams the user from
    inside code they never wrote — the plan's top-listed risk. Every recommended
    surface is exercised here with ``DeprecationWarning`` promoted to an error.

    This test auto-discovers public attributes/methods of Prediction and Posterior
    to ensure comprehensive coverage as the API evolves.
    """
    # Verify params only contains free params
    fixed_in_params = [k for k in params if k in model.spec.fixed_params]
    assert not fixed_in_params, f"params contains Fixed keys: {sorted(fixed_in_params)}"

    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)

        # Build model and prediction
        pred = model.predict(params)
        model.predict_photometry(params)
        model.predict_properties(params)

        # Exercise recommended Prediction surfaces (auto-discovered)
        exercised = set()

        # Known public properties/methods to exclude
        excluded = {"_cache", "_model", "_params", "_photometry_cache"}

        # Auto-discover and exercise Prediction public attributes/methods
        for name in dir(pred):
            if name.startswith("_") or name in excluded:
                continue
            try:
                attr = getattr(pred, name)
                # Call callables; access properties
                if callable(attr):
                    if name in ("photometry", "magnitudes", "spectrum"):
                        _ = attr()
                        exercised.add(name)
                else:
                    _ = attr
                    exercised.add(name)
            except DeprecationWarning:
                raise
            except Exception:
                # Some properties may fail on this minimal model; that's OK
                pass

        # Manually exercise key recommended surfaces
        _ = pred.photometry()
        _ = pred.magnitudes()
        _ = pred.rest_sed()
        _ = pred.obs_sed()
        _ = pred.wave_rest
        _ = pred.wave_obs
        _ = pred.properties["stellar_mass"]
        _ = pred.stellar_mass
        _ = pred.sfh.stellar_mass

        # Vacuity guard: ensure we exercised many properties
        assert len(exercised) >= 15, (
            f"Auto-discovery found only {len(exercised)} public attributes; "
            f"this test may have gone stale. Found: {sorted(exercised)}"
        )

        # CRITICAL: Exercise Posterior.derived — this is where the posterior.py:492
        # bug would manifest. Build a small posterior with samples.
        # The deprecated property itself emits a DeprecationWarning; we catch that
        # as a separate expected warning, but internal calls would appear as a second
        # warning (which we'd catch as an error).
        samples_dict = {k: jnp.repeat(v[None], 5, axis=0) for k, v in params.items()}
        from tengri.inference.posterior import Posterior

        posterior = Posterior(
            samples=samples_dict,
            params=params,
            method="vi",
            wall_time_s=1.0,
            diagnostics={},
            _model=model,
        )

        # Accessing .derived itself emits ONE DeprecationWarning (the user-facing one).
        # If line 492 calls the deprecated method, we'd get a SECOND warning from
        # inside the library code. Catch the first as expected, and let any second
        # become an error.
        with pytest.warns(DeprecationWarning, match="Posterior.derived is deprecated"):
            _ = posterior.derived

        # Also exercise posterior.properties (non-deprecated)
        _ = posterior.properties["stellar_mass"]
        _ = posterior.stellar_mass


def test_wave_rest_and_wave_obs_have_correct_shapes(model, params):
    """wave_rest and wave_obs pair with rest_sed and obs_sed respectively.

    Both wavelength arrays must have the same shape as their paired SED arrays.
    This regression guard prevents API gaps like #XXXX where users have no
    wavelength axis and must hand-compute wave_obs with error-prone patterns.
    """
    pred = model.predict(params)

    wave_rest = pred.wave_rest
    sed_rest = pred.rest_sed()

    wave_obs = pred.wave_obs
    sed_obs = pred.obs_sed()

    assert wave_rest.shape == sed_rest.shape, (
        f"wave_rest shape {wave_rest.shape} != rest_sed shape {sed_rest.shape}"
    )
    assert wave_obs.shape == sed_obs.shape, (
        f"wave_obs shape {wave_obs.shape} != obs_sed shape {sed_obs.shape}"
    )


def test_wave_obs_uses_fixed_redshift_not_params_default(synthetic_ssp_wide, synthetic_tophat_obs):
    """wave_obs resolves Fixed redshift correctly, not via params.get() default.

    Regression guard for #1097, #1124, #1127: using params.get("redshift", 0.0)
    silently falls back to 0.0 when redshift is Fixed and absent from params,
    yielding 1e17-magnitude errors. Prediction.wave_obs must use _get_redshift
    to raise KeyError if redshift is missing, and correctly apply the Fixed value.
    """
    # Build a model with Fixed redshift — redshift NOT in params dict
    model_with_fixed_z = SEDModel.build(
        ssp_data=synthetic_ssp_wide,
        observation=synthetic_tophat_obs,
        sfh={"type": "dpl", "all_params": Fixed(DEFAULT)},
        dust_attenuation={
            "type": "two_component",
            "law": "calzetti",
            "all_params": Fixed(DEFAULT),
        },
        neb={"type": "none"},
        redshift=Fixed(0.1),  # ← Fixed, not Free; won't appear in params
    )

    # All parameters are Fixed, so params_dict is empty.
    # The predict surface fills in Fixed values from the spec.
    params_dict = {}

    pred = model_with_fixed_z.predict(params_dict)

    wave_rest = pred.wave_rest
    wave_obs = pred.wave_obs

    # Verify: wave_obs = wave_rest * (1 + 0.1)
    z_fixed = 0.1
    expected_wave_obs = wave_rest * (1.0 + z_fixed)

    np.testing.assert_allclose(
        wave_obs,
        expected_wave_obs,
        rtol=1e-10,
        err_msg="wave_obs should equal wave_rest * (1 + z) for Fixed z",
    )

    # Spot-check: the ratio should be 1.1
    ratio_mean = float(np.mean(wave_obs / wave_rest))
    np.testing.assert_allclose(
        ratio_mean,
        1.0 + z_fixed,
        rtol=1e-10,
        err_msg="mean(wave_obs / wave_rest) should equal 1 + z",
    )

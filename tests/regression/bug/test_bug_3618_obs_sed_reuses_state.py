# SPDX-License-Identifier: BSD-3-Clause
"""Regression test for #3618 item 3: ``Prediction.obs_sed()`` reuses cached state.

Before the fix, ``Prediction._obs_sed_on`` called
``SEDModel._predict_obs_sed(self._params)``, re-running the whole forward
chain (``predict_state`` included) on every call, while ``_rest_sed_on``
right above it reused the cached :class:`ForwardState` and cost nothing
after the first call.

The fix splits the observed-frame post-processing (redshift, IGM/DLA
transmission, Milky Way foreground) into
``SEDModel._obs_sed_from_rest(rest_wave, rest_sed, params)`` and feeds it
the Prediction's cached state, so ``rest_sed()`` plus any number of
``obs_sed()`` calls cost one forward pass in total, and the numbers stay
bit-identical to the full recomputation.

The explicit-grid comparison resamples the model-grid result with the same
``jnp.interp`` call ``pred.obs_sed(wave)`` documents. It deliberately does
NOT compare against ``_predict_obs_sed(params, wave=...)``: that deprecated
argument takes a *rest*-frame grid, so the rest SED is interpolated before
the IGM transmission is evaluated — a different computation from
interpolating the final observed-frame SED (measured up to 11% relative
difference near the Lyman-alpha forest at z=3 on a coarse grid), not a
rounding difference.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import tengri
from tengri import FREE, Observation, Photometry, SEDModel

pytestmark = pytest.mark.regression_bug

_BANDS = ["galex_fuv", "des_g"]

# (id, build kwargs). The DLA and patchy sub-blocks free their parameters, so
# spec.sample supplies their values along with the redshift.
_CASES = [
    ("no_igm", {"igm": {"type": "none"}}),
    ("igm_inoue", {"igm": {"type": "inoue"}}),
    ("igm_dla", {"igm": {"type": "inoue", "dla": {"all_params": FREE}}}),
    ("patchy_igm", {"igm": {"type": "inoue", "patchy": True, "all_params": FREE}}),
    (
        "mw_foreground",
        {"igm": {"type": "none"}, "foreground": {"law": "cardelli", "ebmv_mw": 0.1}},
    ),
]


@pytest.fixture(scope="module")
def ssp():
    return tengri.load_ssp("mist_c3k_hr_chabrier_wNE")


@pytest.fixture(scope="module")
def obs():
    return Observation(photometry=Photometry.from_names(_BANDS))


def _build_model(ssp, obs, **overrides):
    config = {
        "sfh": {"type": "const", "all_params": FREE, "log_total_mass": 10.0},
        "dust_attenuation": {
            "law": "power_law",
            "type": "two_component",
            "all_params": FREE,
            "tau_diff": 0.0,
            "tau_bc": 0.0,
        },
        "neb": {"type": "ssp"},
        "redshift": FREE,
    }
    config.update(overrides)
    return SEDModel.build(ssp_data=ssp, observation=obs, **config)


@pytest.mark.parametrize("name, build_kwargs", _CASES)
def test_obs_sed_matches_full_recomputation(ssp, obs, name, build_kwargs):
    """pred.obs_sed() is bit-identical to the full recomputation, on the
    model grid and through an explicit observed-frame wavelength grid."""
    model = _build_model(ssp, obs, **build_kwargs)
    params = dict(model.spec.sample(jax.random.PRNGKey(0)))
    pred = model.predict(params)

    legacy = model._predict_obs_sed(pred._params)
    np.testing.assert_array_equal(pred.obs_sed(), legacy.sed)

    wave_obs = np.logspace(3.0, 5.0, 100)
    resampled = jnp.interp(wave_obs, legacy.wavelength, legacy.sed)
    np.testing.assert_array_equal(pred.obs_sed(wave_obs), resampled)

    # An absorption case must not be vacuous: IGM/DLA (and the MW
    # foreground) multiply the rest-frame SED, so at least one grid point
    # must move. The no-IGM case has an all-ones transmission and is
    # excluded.
    if name not in ("no_igm",):
        sed_rest = np.asarray(pred.rest_sed())
        sed_obs = np.asarray(pred.obs_sed())
        assert not np.array_equal(sed_obs, sed_rest), (
            f"{name}: observed-frame SED equals the rest-frame SED exactly; "
            "the absorption the case is meant to exercise did not engage"
        )


def test_obs_sed_reuses_state(ssp, obs):
    """rest_sed() + obs_sed() + obs_sed() + obs_sed(grid): one predict_state."""
    model = _build_model(ssp, obs, igm={"type": "inoue"})
    params = dict(model.spec.sample(jax.random.PRNGKey(0)))
    params["redshift"] = 3.0

    original_predict_state = model.predict_state
    calls = []

    def counting_predict_state(p, *args, **kwargs):
        calls.append(1)
        return original_predict_state(p, *args, **kwargs)

    model.predict_state = counting_predict_state
    try:
        pred = model.predict(params)
        sed_rest = pred.rest_sed()
        sed_obs = pred.obs_sed()
        sed_obs_again = pred.obs_sed()
        sed_grid = pred.obs_sed(np.logspace(3.0, 5.0, 100))
    finally:
        model.predict_state = original_predict_state

    # All four calls return arrays on consistent axes.
    assert np.asarray(sed_obs).shape == np.asarray(sed_rest).shape
    assert np.array_equal(np.asarray(sed_obs), np.asarray(sed_obs_again))
    assert np.asarray(sed_grid).shape == (100,)

    assert len(calls) == 1, (
        f"predict_state ran {len(calls)} times for rest_sed() + three "
        "obs_sed() calls; obs_sed() must reuse the Prediction's cached "
        "forward state (#3618)"
    )


def test_missing_dla_key_still_raises_on_active_branch(ssp, obs):
    """A dla_* key missing from the params dict still raises KeyError.

    The public path cannot hit this (resolve_fixed_params merges the Fixed
    values into Prediction._params), so the guard is exercised on the obs
    seam itself: a complete dict with one dla_* key removed. The shared
    igm_absorption_for_component helper would silently default instead,
    which is why the explicit key reads stay in _obs_sed_from_rest.
    """
    model = _build_model(ssp, obs, igm={"type": "inoue", "dla": True})
    params = dict(model.spec.sample(jax.random.PRNGKey(0)))
    pred = model.predict(params)

    partial = dict(pred._params)
    del partial["dla_temp"]
    with pytest.raises(KeyError, match="dla_temp"):
        model._predict_obs_sed(partial)

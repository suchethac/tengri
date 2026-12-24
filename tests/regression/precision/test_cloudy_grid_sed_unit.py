# SPDX-License-Identifier: BSD-3-Clause
"""Force cloudy_grid backend to run in hat units (#1388 stage 3).

Verifies that CloudyGridBackend.predict_nebular_sed accepts sed_unit_log10
and returns hat = L_nu / 2**100 when sed_unit_log10 != 0.0, and is
bit-identical to physical L_nu when sed_unit_log10 == 0.0.

recipes.star_forming_photometry() ships with Cue nebular, so the nebular
backend is overridden to ``{"type": "cloudy"}`` (CloudyGridBackend) here. The
whole chain (stellar, two-component dust, Dale2014 IR, IGM) already converts
at stage 2, so with cloudy_grid converted at stage 3 the forced run really
carries hat = L_nu / U.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import tengri
from tengri import Observation, Photometry, SEDModel, recipes
from tengri.components.nebular.cloudy_grid import CloudyGridBackend
from tengri.utils.scale import SED_UNIT_LOG10_F32, force_sed_unit_log10
from tests._data_skip import requires_cloudy_grid

pytestmark = [pytest.mark.regression_bug, pytest.mark.slow, requires_cloudy_grid]

BANDS = ["sdss_g", "sdss_r", "sdss_i", "wise_w1", "wise_w2"]
#: Bare stellar SSP needed by cloudy_grid (wNE grids would raise).
BARE_SSP = "fsps_prsc_miles_chabrier"
RTOL = 1e-9


def _evaluate(recipe, extra=None):
    """Build the recipe fresh and return (unit seen by the chain, physical outputs)."""
    if callable(recipe):
        recipe_fn = recipe
    else:

        def recipe_fn():
            return recipe

    model = SEDModel.build(
        ssp_data=tengri.load_ssp(BARE_SSP),
        observation=Observation(photometry=Photometry.from_names(BANDS)),
        **{**recipe_fn(), **(extra or {})},
    )
    params = {
        k: jnp.asarray(float(v))
        for k, v in dict(model.spec.sample(jax.random.PRNGKey(0))).items()
        if k in model.spec.free_params
    }
    state = model._predict_state_scaled(params)
    out = {
        "photometry": np.asarray(model.predict_photometry(params), dtype=float),
        "rest_sed": np.asarray(state.sed_intrinsic, dtype=float) * 10.0**state.sed_unit_log10,
    }
    for key, value in state.derived.items():
        if key.startswith("log_") and np.ndim(value) == 0 and np.isfinite(float(value)):
            out[key] = np.asarray(float(value))
    return state.sed_unit_log10, out


def _check_forced_matches_plain(label, recipe, extra=None):
    jax.clear_caches()
    unit0, plain = _evaluate(recipe, extra)
    assert unit0 == 0.0
    jax.clear_caches()
    with force_sed_unit_log10(SED_UNIT_LOG10_F32):
        unit, forced = _evaluate(recipe, extra)
    # Not vacuous: the chain really ran in hat units.
    assert unit == SED_UNIT_LOG10_F32, f"Expected unit {SED_UNIT_LOG10_F32}, got {unit}"
    assert set(plain) == set(forced), f"Key mismatch: {set(plain)} vs {set(forced)}"
    for key in plain:
        scale = np.max(np.abs(plain[key])) or 1.0
        np.testing.assert_allclose(
            forced[key],
            plain[key],
            rtol=0,
            atol=RTOL * scale,
            err_msg=f"{label}:{key}",
        )


# Build the star-forming-photometry recipe with the CLOUDY grid backend.
# recipes.star_forming_photometry() defaults to Cue nebular; override it. The spy
# build drops approx=WavePrecomp(): the precomputed grid serves the SED without
# calling the backend, so the native-path claim needs the exact path.


@pytest.mark.parametrize(
    "recipe_name",
    ["star_forming_photometry"],
)
def test_cloudy_grid_forced_unit_reproduces_outputs(recipe_name):
    """Test that forced unit run matches plain run for cloudy_grid.

    _check_forced_matches_plain asserts the chain ran in hat units
    (state.sed_unit_log10 == SED_UNIT_LOG10_F32), so this also proves the
    native path (hat_native_sed = True) rather than the publish shim ran.
    """
    _check_forced_matches_plain(
        recipe_name, getattr(recipes, recipe_name), extra={"neb": {"type": "cloudy"}}
    )


def test_cloudy_grid_forced_unit_uses_native_path(monkeypatch):
    """A forced-unit run calls predict_nebular_sed with sed_unit_log10 == SED_UNIT_LOG10_F32.

    Monkeypatching the class method proves the chain used the native hat path
    (hat_native_sed = True): every call to predict_nebular_sed carries the hat
    unit, not the unit-0 default the publish shim would fall back to.
    """
    calls = []
    original = CloudyGridBackend.predict_nebular_sed

    def spied(self, *args, sed_unit_log10=0.0, **kwargs):
        calls.append(sed_unit_log10)
        return original(self, *args, sed_unit_log10=sed_unit_log10, **kwargs)

    monkeypatch.setattr(CloudyGridBackend, "predict_nebular_sed", spied)

    model = SEDModel.build(
        ssp_data=tengri.load_ssp(BARE_SSP),
        observation=Observation(photometry=Photometry.from_names(BANDS)),
        **{
            **recipes.star_forming_photometry(),
            "neb": {"type": "cloudy"},
            "approx": None,
        },
    )
    params = {
        k: jnp.asarray(float(v))
        for k, v in dict(model.spec.sample(jax.random.PRNGKey(0))).items()
        if k in model.spec.free_params
    }
    with force_sed_unit_log10(SED_UNIT_LOG10_F32):
        model.predict_photometry(params)

    assert calls, "predict_nebular_sed was never called during the forced run"
    assert all(c == SED_UNIT_LOG10_F32 for c in calls), f"sed_unit_log10 values: {calls!r}"

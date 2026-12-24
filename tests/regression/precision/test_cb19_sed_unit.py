# SPDX-License-Identifier: BSD-3-Clause
"""Force SED unit to float32 for the cb19 backend (#1388 stage 3).

The CB_19 nebular backend declares ``hat_native_sed``: under
``force_sed_unit_log10`` its ``predict_nebular_sed`` receives ``sed_unit_log10``
and folds 2**-100 into the conversion constant itself, instead of the publish
shim dividing a physical L_nu after the fact. The first test uses the same
``_evaluate`` / ``_check_forced_matches_plain`` pattern as
``test_sed_unit_forced_consistency.py`` with ``neb={'type': 'cb19'}``; the
second spies on the backend method to prove the native hat path ran.

The build grammar does not forward ``ionizing_source_warning`` /
``continuum_warning`` to CB19Backend (groups.py `_NEB_TYPE_SPECIFIC_KEYS`
accepts only ``grid`` for type cb19), so those constructor knobs cannot be set
from ``neb``; the two CB19 warnings they gate are filtered at module scope.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import tengri
from tengri import Fixed, Observation, Photometry, SEDModel, recipes
from tengri.components.nebular.cloudy_cb19 import CB19Backend
from tengri.parameters.sentinels import DEFAULT
from tengri.utils.scale import SED_UNIT_LOG10_F32, force_sed_unit_log10

pytestmark = [
    pytest.mark.regression_bug,
    pytest.mark.filterwarnings("ignore:CB19Backend:UserWarning"),
]

BANDS = ["sdss_g", "sdss_r", "sdss_i", "wise_w1", "wise_w2"]
#: One bare-stellar SSP for every build (the check does not depend on it).
BARE_SSP = "fsps_prsc_miles_chabrier"
RTOL = 1e-9


def _evaluate(recipe, extra=None):
    """Build the recipe fresh and return (unit seen by the chain, physical outputs)."""
    recipe_dict = {**getattr(recipes, recipe)()}
    recipe_dict["neb"] = {"type": "cb19", "all_params": Fixed(DEFAULT)}
    # Fixed redshift: the recipe's free redshift is irrelevant here and a fixed
    # z keeps the build small.
    recipe_dict["redshift"] = Fixed(0.01)
    model = SEDModel.build(
        ssp_data=tengri.load_ssp(BARE_SSP),
        observation=Observation(photometry=Photometry.from_names(BANDS)),
        **{**recipe_dict, **(extra or {})},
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
    assert unit0 == 0.0, f"{label}: unit0 should be 0.0, got {unit0}"
    jax.clear_caches()
    with force_sed_unit_log10(SED_UNIT_LOG10_F32):
        unit, forced = _evaluate(recipe, extra)
    # Not vacuous: the chain really ran in hat units.
    assert unit == SED_UNIT_LOG10_F32, (
        f"{label}: unit should be {SED_UNIT_LOG10_F32} when forced, got {unit}"
    )
    assert set(plain) == set(forced), f"{label}: key sets differ"
    for key in plain:
        scale = np.max(np.abs(plain[key])) or 1.0
        np.testing.assert_allclose(
            forced[key], plain[key], rtol=0, atol=RTOL * scale, err_msg=f"{label}:{key}"
        )


# ── Test 1: forced unit reproduces the unit-zero outputs #####################


@pytest.mark.parametrize("recipe_name", ["star_forming_photometry"])
def test_cb19_sed_unit_forced_consistency(recipe_name):
    """Force float32 SED unit and verify physical outputs are unchanged."""
    _check_forced_matches_plain(recipe_name, recipe_name)


# ── Test 2: spy that predict_nebular_sed runs in the native hat path #########


def test_cb19_predict_nebular_sed_receives_sed_unit_log10(monkeypatch):
    """The native path runs: predict_nebular_sed itself gets the unit.

    Proves the backend folds 2**-100 into the conversion constant, rather than
    the publish shim in the nebular component dividing by 2**100 afterwards
    (the shim only runs when ``sed_unit_log10`` never reaches the backend).
    """
    received = []
    original = CB19Backend.predict_nebular_sed

    def spy(self, *args, **kwargs):
        received.append(kwargs.get("sed_unit_log10", 0.0))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(CB19Backend, "predict_nebular_sed", spy)

    jax.clear_caches()
    with force_sed_unit_log10(SED_UNIT_LOG10_F32):
        unit, _ = _evaluate("star_forming_photometry")

    assert unit == SED_UNIT_LOG10_F32
    assert received, "predict_nebular_sed was not called"
    assert all(u == SED_UNIT_LOG10_F32 for u in received), (
        f"predict_nebular_sed received sed_unit_log10={received}, expected "
        f"{SED_UNIT_LOG10_F32} every call. A 0.0 entry means the publish shim "
        f"(divide by 2**100 after the fact) ran instead of the native hat path."
    )

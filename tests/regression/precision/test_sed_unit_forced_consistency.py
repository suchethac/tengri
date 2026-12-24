# SPDX-License-Identifier: BSD-3-Clause
"""The float32 SED unit changes no physical output (#1388, stage 2).

In float32 the SED arrays are carried as ``hat = L_nu / U`` with ``U = 2**100`` so reverse-mode
cotangents stay O(1). Scaling by a power of two is exact, so a float64 run with the unit
*forced* must reproduce the unit-0 outputs to rounding: photometry, the public rest-frame SED
and every published log10 quantity. A component that creates a physical L_nu without converting
it, or a consumer that forgets to add the unit back, breaks this immediately (by 30 dex).

The unit is switched on only when every component of the chain declares ``supports_sed_unit``;
a model with an unconverted component (AGN, radio, X-ray, shock: stage 3) keeps unit 0.0 and its
exact pre-#1388 arithmetic, which the second test pins.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import tengri
from tengri import Observation, Photometry, SEDModel, recipes
from tengri.config.exceptions import TengriIOError
from tengri.utils.scale import SED_UNIT_LOG10_F32, force_sed_unit_log10

pytestmark = [pytest.mark.regression_bug, pytest.mark.slow]

BANDS = ["sdss_g", "sdss_r", "sdss_i", "wise_w1", "wise_w2"]
#: Recipes whose whole chain (stellar, nebular, dust, dust IR, IGM) converts at stage 2.
CONVERTED = (
    "star_forming_photometry",
    "quiescent_z0",
    "dust_demo",
    "high_z",
    "mock_recovery_minimal",
    "photoz",
    "stochastic_sfh_jwst",
)
#: Recipes with a component that still creates a physical L_nu (stage 3).
UNCONVERTED = ("agn_panchromatic", "composable_agn")
#: One bare-stellar grid for every recipe (Cue needs it; the check does not depend on it).
BARE_SSP = "fsps_prsc_miles_chabrier"
RTOL = 1e-9


def grid_is_missing(exc):
    """Whether ``exc`` reports a data grid that is not on disk.

    The Synthesizer line grids (``unified_agn``) raise ``TengriIOError`` when they are absent,
    every other grid ``FileNotFoundError``. A malformed grid is also a ``TengriIOError``; it is
    a failure, not a missing file.
    """
    return isinstance(exc, FileNotFoundError) or (
        isinstance(exc, TengriIOError) and "not found" in str(exc)
    )


def build_or_skip(groups):
    """Build a model on the bare grid, skipping the test when a data grid is not on disk."""
    try:
        return SEDModel.build(
            ssp_data=tengri.load_ssp(BARE_SSP),
            observation=Observation(photometry=Photometry.from_names(BANDS)),
            **groups,
        )
    except (FileNotFoundError, TengriIOError) as exc:
        if not grid_is_missing(exc):
            raise
        pytest.skip(f"a data grid is not on disk: {str(exc).splitlines()[0]}")


#: Converted components that no shipped recipe carries without an unconverted one (radio sits
#: beside AGN in both AGN recipes): each is added to a converted recipe here (#1388 stage 3).
#: SF radio takes casey2012 dust emission, which carries no radio of its own (the recipe's
#: dale2014 embeds an SF radio continuum, and the build refuses the double count).
_NO_RADIO_IR = {"dust_emission": {"type": "casey2012"}}
COMPONENT_CASES = {
    "radio_bell2003": (
        "star_forming_photometry",
        {**_NO_RADIO_IR, "radio": {"sf": {"type": "bell2003"}}},
    ),
    "radio_delvecchio2021": (
        "star_forming_photometry",
        {**_NO_RADIO_IR, "radio": {"sf": {"type": "delvecchio2021"}}},
    ),
    # X-ray binaries and hot gas scale with the SFR and the stellar mass; no AGN corona here.
    "xray_simple": ("star_forming_photometry", {"xray": {"type": "simple"}}),
    # The SEDModelComponent subclasses: the base hands them the unit (#1388 stage 3).
    # (RadioPowerLawSEDComponent is not reachable from the grammar; its unit is the
    # radio_total kernel's, pinned in test_radio_kernels_sed_unit.py.)
    "xray_aird": ("star_forming_photometry", {"xray": {"type": "xray_aird"}}),
    "radio_mccheyne2022": (
        "star_forming_photometry",
        {**_NO_RADIO_IR, "radio": {"sf": {"type": "mccheyne2022"}}},
    ),
    # Shock forms its SED and WavePrecomp band table in the state's unit (#1388 stage 3):
    # the relative (frac) and the absolute (lhalpha) normalizations.
    "shock_frac": ("star_forming_photometry", {"shock": {"frac": 0.1}}),
    "shock_lhalpha": (
        "star_forming_photometry",
        {"shock": {"norm": "lhalpha", "log_lhalpha": 40.0}},
    ),
}


def _evaluate(recipe, extra=None):
    """Build the recipe fresh and return (unit seen by the chain, physical outputs)."""
    model = build_or_skip({**getattr(recipes, recipe)(), **(extra or {})})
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


@pytest.mark.parametrize(
    ("exc", "missing"),
    [
        (FileNotFoundError("SSP file 'x.h5' not found."), True),
        (TengriIOError("Synthesizer AGN NLR grid 'x.hdf5' not found."), True),
        (TengriIOError("SSP file 'x.h5' has an unrecognized metallicity_axis='y'."), False),
        (ValueError("not found"), False),
    ],
)
def test_only_a_missing_grid_skips(exc, missing, monkeypatch):
    """A missing grid skips the test; a malformed one, or any other error, fails it."""

    def raise_it(*args, **kwargs):
        raise exc

    monkeypatch.setattr(tengri, "load_ssp", raise_it)
    with pytest.raises(pytest.skip.Exception if missing else type(exc)):
        build_or_skip({})


def _check_forced_matches_plain(label, recipe, extra=None):
    jax.clear_caches()
    unit0, plain = _evaluate(recipe, extra)
    assert unit0 == 0.0
    jax.clear_caches()
    with force_sed_unit_log10(SED_UNIT_LOG10_F32):
        unit, forced = _evaluate(recipe, extra)
    # Not vacuous: the chain really ran in hat units.
    assert unit == SED_UNIT_LOG10_F32
    assert set(plain) == set(forced)
    for key in plain:
        scale = np.max(np.abs(plain[key])) or 1.0
        np.testing.assert_allclose(
            forced[key], plain[key], rtol=0, atol=RTOL * scale, err_msg=f"{label}:{key}"
        )


@pytest.mark.parametrize("recipe", CONVERTED)
def test_forced_unit_reproduces_the_unit_zero_outputs(recipe):
    _check_forced_matches_plain(recipe, recipe)


@pytest.mark.parametrize("case", sorted(COMPONENT_CASES))
def test_forced_unit_reproduces_the_unit_zero_outputs_with_the_component(case):
    recipe, extra = COMPONENT_CASES[case]
    _check_forced_matches_plain(case, recipe, extra)


@pytest.mark.parametrize("recipe", UNCONVERTED)
def test_a_chain_with_an_unconverted_component_keeps_unit_zero(recipe):
    jax.clear_caches()
    with force_sed_unit_log10(SED_UNIT_LOG10_F32):
        unit, _ = _evaluate(recipe)
    assert unit == 0.0

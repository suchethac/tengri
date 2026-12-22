# SPDX-License-Identifier: BSD-3-Clause
"""The state ``predict_state`` returns is physical, whatever the float32 unit does inside (#1388).

In float32 the SED arrays travel the component chain as ``hat = L_nu / 2**100``. Forcing the unit
on in float64 must change no published number (the scaling is exact), and the keys that carry it
are read from the units each key declares (``orchestrator._CANONICAL_UNITS``), so a new SED key is
covered the day it is registered. Without that, ``state_to_ionizing_quantities`` read ``xi_ion``
as ``inf`` and ``state_to_radio_quantities`` read ``L_1.4GHz`` 2**100 too small in float32.
"""

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import tengri
from tengri import Observation, Photometry, SEDModel, recipes
from tengri.config.exceptions import TengriIOError
from tengri.forward._physical_state import carries_sed_unit, sed_unit_keys
from tengri.forward.orchestrator import _CANONICAL_UNITS
from tengri.protocols.derived_state import DerivedState
from tengri.utils.scale import SED_UNIT_LOG10_F32, force_sed_unit_log10

pytestmark = [pytest.mark.regression_bug, pytest.mark.slow]

BANDS = ["sdss_g", "sdss_r", "sdss_i", "wise_w1", "wise_w2"]
BARE_SSP = "fsps_prsc_miles_chabrier"
RECIPES = [n for n in dir(recipes) if not n.startswith("_") and callable(getattr(recipes, n))]
_ROOT = Path(__file__).resolve().parents[3]
_CACHE: dict = {}


def _array(value):
    """``value`` as a float array, or None when it is not numeric (a BandSpec, a string)."""
    try:
        return np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        return None


def _floor(values):
    """Absolute tolerance: a physical 1e-281 is a subnormal hat 1e-311 and rounds to 0."""
    finite = np.abs(values[np.isfinite(values)]) if values.size else values
    return 1e-20 * float(np.max(finite)) if finite.size else 0.0


def _evaluate(recipe, forced):
    """(scaled, published) state of a freshly built recipe, with or without the unit forced."""
    key = (recipe, forced)
    if key not in _CACHE:
        jax.clear_caches()

        def run():
            model = SEDModel.build(
                ssp_data=tengri.load_ssp(BARE_SSP),
                observation=Observation(photometry=Photometry.from_names(BANDS)),
                **getattr(recipes, recipe)(),
            )
            sample = dict(model.spec.sample(jax.random.PRNGKey(0)))
            params = {
                k: jnp.asarray(float(v)) for k, v in sample.items() if k in model.spec.free_params
            }
            return model._predict_state_scaled(params), model.predict_state(params)

        try:
            if forced:
                with force_sed_unit_log10(SED_UNIT_LOG10_F32):
                    _CACHE[key] = run()
            else:
                _CACHE[key] = run()
        except TengriIOError as exc:
            pytest.skip(
                f"{recipe}: a data grid it needs is not on disk: {str(exc).splitlines()[0]}"
            )
    return _CACHE[key]


def _state_arrays(state):
    """Every numeric derived key plus the two top-level SEDs of ``state``, by name."""
    out = {k: _array(v) for k, v in state.derived.items()}
    for name in ("sed_intrinsic", "sed_attenuated"):
        if getattr(state, name) is not None:
            out[name] = _array(getattr(state, name))
    return {k: v for k, v in out.items() if v is not None}


@pytest.mark.parametrize("recipe", RECIPES)
def test_published_state_equals_the_unit_zero_state(recipe):
    _, plain = _evaluate(recipe, False)
    _, forced = _evaluate(recipe, True)
    assert forced.sed_unit_log10 == 0.0
    a, b = _state_arrays(plain), _state_arrays(forced)
    assert set(a) == set(b)
    for key in a:
        np.testing.assert_allclose(
            b[key], a[key], rtol=1e-12, atol=_floor(a[key]), equal_nan=True, err_msg=key
        )


@pytest.mark.parametrize("recipe", RECIPES)
def test_the_keys_that_carry_the_unit_are_exactly_the_declared_ones(recipe):
    plain_scaled, _ = _evaluate(recipe, False)
    scaled, _ = _evaluate(recipe, True)
    if scaled.sed_unit_log10 == 0.0:
        pytest.skip(f"{recipe}: a component of the chain does not carry the unit yet")
    a, b = _state_arrays(plain_scaled), _state_arrays(scaled)
    for key in a:
        if not (np.all(np.isfinite(a[key])) and np.any(a[key] != 0)):
            continue  # nothing to measure on a zero or non-finite array
        measured = bool(
            np.allclose(b[key], a[key] * 2.0**-100, rtol=1e-12, atol=_floor(a[key]) * 2.0**-100)
        )
        declared = key in ("sed_intrinsic", "sed_attenuated") or carries_sed_unit(key)
        assert measured == declared, f"{key}: measured scaled={measured}, declared={declared}"


def test_the_unit_is_live_on_most_recipes():
    live = []
    for recipe in RECIPES:
        try:
            if _evaluate(recipe, True)[0].sed_unit_log10 != 0.0:
                live.append(recipe)
        except pytest.skip.Exception:
            continue
    assert len(live) >= 7, f"only {live} carry the unit; the equality tests would be vacuous"


def test_every_spectral_key_is_classified_as_carried_or_physical():
    """A new L_nu-valued key must be classified, or the published state would leave it scaled."""
    from tengri.forward.orchestrator import _SED_UNIT_CARRIED, _SED_UNIT_PHYSICAL_SPECTRAL

    spectral = {k for k, u in _CANONICAL_UNITS.items() if u in ("erg/s/Hz", "erg*Angstrom/s/Hz")}
    assert not _SED_UNIT_CARRIED & _SED_UNIT_PHYSICAL_SPECTRAL
    unclassified = spectral - _SED_UNIT_CARRIED - _SED_UNIT_PHYSICAL_SPECTRAL
    assert not unclassified, (
        f"add to _SED_UNIT_CARRIED or _SED_UNIT_PHYSICAL_SPECTRAL: {unclassified}"
    )
    fields = set(DerivedState.field_names())
    assert fields >= (_SED_UNIT_CARRIED | _SED_UNIT_PHYSICAL_SPECTRAL)
    for key in fields:
        if "lnu" in key or key.startswith("sed_"):
            assert key in _CANONICAL_UNITS, f"{key} has no entry in orchestrator._CANONICAL_UNITS"
    assert set(sed_unit_keys()) == _SED_UNIT_CARRIED & fields


_CHILD = textwrap.dedent(
    """
    import json, sys, warnings
    warnings.simplefilter("ignore")
    import jax, jax.numpy as jnp, numpy as np
    import tengri
    from tengri import Observation, Photometry, SEDModel, recipes
    spec = json.load(open(sys.argv[1]))
    assert jnp.result_type(float) == jnp.float32
    model = SEDModel.build(
        ssp_data=tengri.load_ssp(spec["ssp"]),
        observation=Observation(photometry=Photometry.from_names(spec["bands"])),
        **getattr(recipes, spec["recipe"])(),
    )
    p = {k: jnp.asarray(v, dtype=jnp.float32) for k, v in spec["params"].items()}
    state = model.predict_state(p)
    assert state.sed_unit_log10 == 0.0
    sed = np.asarray(state.sed_intrinsic)
    print(json.dumps({
        "xi_ion": float(model.predict_ionizing_quantities(p).xi_ion),
        "sed_sum": float(np.sum(sed.astype(np.float64))),
        "finite": bool(np.all(np.isfinite(sed))),
    }))
    """
)


def test_float32_published_values_are_finite_and_right(tmp_path):
    """The float32 xi_ion is finite and equals the float64 one (inf with the unit left in)."""
    recipe = "star_forming_photometry"
    jax.clear_caches()
    model = SEDModel.build(
        ssp_data=tengri.load_ssp(BARE_SSP),
        observation=Observation(photometry=Photometry.from_names(BANDS)),
        **getattr(recipes, recipe)(),
    )
    sample = dict(model.spec.sample(jax.random.PRNGKey(0)))
    params = {k: float(v) for k, v in sample.items() if k in model.spec.free_params}
    jp = {k: jnp.asarray(v) for k, v in params.items()}
    xi64 = float(model.predict_ionizing_quantities(jp).xi_ion)
    sed64 = float(np.sum(np.asarray(model.predict_state(jp).sed_intrinsic, dtype=float)))
    spec_file = tmp_path / "spec.json"
    spec_file.write_text(
        json.dumps({"recipe": recipe, "ssp": BARE_SSP, "bands": BANDS, "params": params})
    )
    env = {"JAX_ENABLE_X64": "0", "JAX_PLATFORMS": "cpu", "PATH": "/usr/bin:/bin"}

    env = {**os.environ, **env}
    done = subprocess.run(
        [sys.executable, "-c", _CHILD, str(spec_file)],
        capture_output=True,
        text=True,
        timeout=900,
        cwd=_ROOT,
        env=env,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    out = json.loads(done.stdout.strip().splitlines()[-1])
    assert out["finite"] and np.isfinite(out["xi_ion"]), out
    assert out["xi_ion"] > 0 and out["sed_sum"] > 0, out
    # Measured: 9.6e-6 (xi_ion) and 3.2e-6 (sed_sum) on CPU.
    np.testing.assert_allclose(out["xi_ion"], xi64, rtol=1e-4)
    np.testing.assert_allclose(out["sed_sum"], sed64, rtol=1e-4)


_KEYS_CHILD = textwrap.dedent(
    """
    import json, sys, warnings
    warnings.simplefilter("ignore")
    import jax, jax.numpy as jnp, numpy as np
    import tengri
    from tengri import Observation, Photometry, SEDModel, recipes
    from tengri.config.exceptions import TengriIOError
    from tengri.forward.orchestrator import _SED_UNIT_CARRIED
    assert jnp.result_type(float) == jnp.float32
    bands = json.loads(sys.argv[2])
    out = {}
    for name in json.loads(sys.argv[1]):
        try:
            model = SEDModel.build(
                ssp_data=tengri.load_ssp(sys.argv[3]),
                observation=Observation(photometry=Photometry.from_names(bands)),
                **getattr(recipes, name)(),
            )
        except TengriIOError as exc:
            out[name] = {"skipped": str(exc).splitlines()[0]}
            continue
        sample = dict(model.spec.sample(jax.random.PRNGKey(0)))
        p = {k: jnp.asarray(float(v), dtype=jnp.float32) for k, v in sample.items()
             if k in model.spec.free_params}
        state = model.predict_state(p)
        arrays = {k: v for k, v in state.derived.items()}
        arrays["sed_intrinsic"] = state.sed_intrinsic
        rows, bad = {}, []
        for key, value in arrays.items():
            try:
                a = np.asarray(value)
            except Exception:
                continue
            if a.dtype != np.float32 or a.size == 0:
                continue
            finite = np.isfinite(a)
            top = float(np.max(np.abs(a[finite]))) if finite.any() else None
            rows[key] = top
            spectral = key in _SED_UNIT_CARRIED and key != "L_age" or key == "sed_intrinsic"
            overflow = bool(np.isnan(a).any() or np.isposinf(a).any())
            if spectral and not finite.all():
                bad.append([key, "spectral key is not finite"])
            elif overflow:
                companion = state.derived.get("log_" + key)
                if companion is None:
                    bad.append([key, "overflows float32 and has no log_ companion"])
                else:
                    c = np.asarray(companion)
                    if np.isnan(c).any() or np.isposinf(c).any():
                        bad.append([key, "log_ companion is not finite"])
        out[name] = {"max": rows, "bad": bad}
    print("RESULT " + json.dumps(out))
    """
)


def test_float32_published_keys_are_finite_or_have_a_finite_log_companion():
    """No published key silently becomes inf in float32, on every recipe.

    A spectral key (L_nu, erg/s/Hz) is at most ~1e32 and must be finite. A luminosity in erg/s
    (``L_age``, ``L_ir``, ``L_absorbed``, ``L_agn_bol``, ``nion``, ``line_lums``) reaches 1e43 to
    1e49 and is ``inf`` in float32 exactly as it was before the unit existed; each must then have
    a finite ``log_<key>`` companion to read instead. The measured maximum per key is in the
    assertion message of a failure.
    """
    env = {**os.environ, "JAX_ENABLE_X64": "0", "JAX_PLATFORMS": "cpu"}
    done = subprocess.run(
        [sys.executable, "-c", _KEYS_CHILD, json.dumps(RECIPES), json.dumps(BANDS), BARE_SSP],
        capture_output=True,
        text=True,
        timeout=3000,
        cwd=_ROOT,
        env=env,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    line = next(x for x in done.stdout.splitlines() if x.startswith("RESULT "))
    result = json.loads(line[len("RESULT ") :])
    built = {k: v for k, v in result.items() if "bad" in v}
    assert len(built) >= 8, f"too few recipes built: {sorted(built)}"
    problems = {k: v["bad"] for k, v in built.items() if v["bad"]}
    assert not problems, json.dumps(problems, indent=1)

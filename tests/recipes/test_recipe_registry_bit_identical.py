# SPDX-License-Identifier: BSD-3-Clause
"""Recipe registry (D13 S1): every recipe is unchanged, and the registry reaches the same objects.

The golden files in ``tests/recipes/golden/`` were generated on origin/main, before the registry
existed. ``regenerate()`` rebuilds them; it is run only by hand, never by the test.

Three checks per recipe:
(a) the canonical structure of the recipe dict equals the golden structure (exact JSON equality);
(b) the registry entry is the same function object as ``recipes.<name>``, and ``recipe(name)``
    returns the same dict;
(c) ``predict_photometry`` at the midpoint of each free Uniform prior equals the golden values
    exactly (``np.array_equal``).

The canonical form avoids ``repr`` (memory addresses) and maps every value to a tagged,
repr-free tree.
"""

from __future__ import annotations

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import tengri  # noqa: F401  (tengri before jax)
from tengri import Observation, Photometry, recipes
from tengri.components.stellar.sps.dsps_wrapper import SSPData
from tengri.parameters.priors import Fixed, Uniform
from tengri.parameters.sentinels import _Sentinel
from tengri.utils.physics_constants import LOG10_ZSUN

GOLDEN = Path(__file__).parent / "golden"
STRUCTURE = GOLDEN / "recipes_structure.json"
PREDICTIONS = GOLDEN / "recipes_predictions.npz"


def canon(value):
    """A repr-free, JSON-able tree for a recipe value."""
    if isinstance(value, dict):
        return {str(k): canon(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
    if isinstance(value, (list, tuple)):
        return [canon(v) for v in value]
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return float(value)
    if isinstance(value, _Sentinel):
        return ["SENTINEL", repr(value)]
    if isinstance(value, Fixed):
        return ["Fixed", canon(dict(vars(value)))]
    if isinstance(value, Uniform):
        return ["Uniform", float(value.lo), float(value.hi)]
    if isinstance(value, np.ndarray):
        return ["ndarray", str(value.dtype), value.tolist()]
    if hasattr(value, "__dict__"):
        return [type(value).__qualname__, canon(dict(vars(value)))]
    raise TypeError(f"no canonical form for {type(value).__qualname__}")


def _ssp() -> SSPData:
    wave = jnp.linspace(100.0, 10000.0, 200)
    ages = jnp.linspace(-1.0, 1.14, 20)
    flux = jnp.abs(jax.random.normal(jax.random.PRNGKey(123), (3, 20, 200))) * 1e-3 + 1e-5
    flux = flux * (1e-12 / float(jnp.max(flux)))
    lgmet = jnp.array([-1.5, -0.5, 0.0]) + LOG10_ZSUN
    return SSPData(ssp_wave=wave, ssp_flux=flux, ssp_lg_age_gyr=ages, ssp_lgmet=lgmet)


def _obs() -> Observation:
    return Observation(photometry=Photometry.from_names(["sdss_g", "sdss_r", "wise_w1"]))


def _predict(name: str):
    """predict_photometry at the free-prior midpoints; (values, None) or (None, reason)."""
    from tengri import ForwardModel, SEDModel

    obs = _obs()
    spec = getattr(recipes, name)()
    sed = SEDModel.build(ssp_data=_ssp(), observation=obs, **spec)
    free = sorted(sed.spec.free_params)
    params = {}
    for p in free:
        dist = sed.spec.get_distribution(p)
        if not isinstance(dist, Uniform):
            return None, f"free {p!r} has a non-Uniform prior ({type(dist).__name__})"
        params[p] = 0.5 * (float(dist.lo) + float(dist.hi))
    fwd = ForwardModel.build(sed=sed, observation=obs)
    return np.asarray(fwd.predict_photometry(params)), None


def regenerate(out_dir: Path = GOLDEN) -> None:
    """Rebuild the golden files (by hand: run this file as a script)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    structure = {name: canon(getattr(recipes, name)()) for name in recipes.__all__}
    (out_dir / "recipes_structure.json").write_text(
        json.dumps(structure, indent=1, sort_keys=True) + "\n"
    )
    arrays, skipped = {}, {}
    for name in recipes.__all__:
        values, reason = _predict(name)
        if reason is not None:
            skipped[name] = reason
        else:
            arrays[name] = values
    np.savez(out_dir / "recipes_predictions.npz", **arrays)
    (out_dir / "recipes_skipped.json").write_text(
        json.dumps(skipped, indent=1, sort_keys=True) + "\n"
    )


def _golden_json(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


_GOLDEN_STRUCTURE = _golden_json(STRUCTURE)
_SKIPPED = _golden_json(GOLDEN / "recipes_skipped.json")
_GOLDEN_PREDICTIONS = np.load(PREDICTIONS) if PREDICTIONS.exists() else {}


@pytest.mark.parametrize("name", list(recipes.__all__))
def test_structure_matches_origin_main(name):
    assert json.loads(json.dumps(canon(getattr(recipes, name)()))) == _GOLDEN_STRUCTURE[name]


@pytest.mark.parametrize("name", list(recipes.__all__))
def test_registry_entry_is_the_same_recipe(name):
    from tengri.recipes import RECIPES, recipe

    assert RECIPES[name] is getattr(recipes, name)
    assert canon(recipe(name)) == canon(getattr(recipes, name)())


@pytest.mark.parametrize("name", list(recipes.__all__))
def test_predict_photometry_bit_identical(name):
    if name in _SKIPPED:
        pytest.skip(f"golden not generated: {_SKIPPED[name]}")
    values, reason = _predict(name)
    assert reason is None, reason
    assert np.array_equal(values, _GOLDEN_PREDICTIONS[name]), name


def test_unknown_recipe_name_raises():
    from tengri.recipes import recipe

    with pytest.raises(KeyError, match="no_such_recipe"):
        recipe("no_such_recipe")


if __name__ == "__main__":
    regenerate()

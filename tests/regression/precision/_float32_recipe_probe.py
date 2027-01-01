# SPDX-License-Identifier: BSD-3-Clause
"""Subprocess probe for ``test_float32_all_recipes.py`` (#1388, #3852).

``python _float32_recipe_probe.py <recipe> default`` builds the recipe in whatever float
precision the process was started with (``JAX_ENABLE_X64`` set before Python starts) and
evaluates it with every free parameter at its declared default (the middle of the prior where
none is declared). ``python _float32_recipe_probe.py <recipe> draw <params.json>`` evaluates it
at one draw from the prior instead: the file is written from ``PRNGKey(0)`` if it is missing, so
the float64 run writes it and the float32 run reads the same numbers.
``python _float32_recipe_probe.py <recipe> z10.37`` is the ``default`` point at that redshift.
It prints one JSON line: the log10 band fluxes, the finite published ``log_*`` keys,
``d log(sum F) / d log_total_mass`` by forward mode (``jvp``) and by reverse mode (``grad``), and
the reverse-mode derivative with respect to every free parameter (``grads``).
"""

import json
import pathlib
import sys

import jax
import jax.numpy as jnp
import numpy as np

import tengri
from tengri import Observation, Photometry, SEDModel, recipes

BANDS = ["sdss_u", "sdss_g", "sdss_r", "sdss_i", "sdss_z", "wise_w1", "wise_w2"]
BARE_SSP = "fsps_prsc_miles_chabrier"


# Recipes whose docstring requires a bare-stellar SSP (Cue nebular backend); every other recipe
# runs on the default grid.
BARE_RECIPES = frozenset(
    {"agn_panchromatic", "composable_agn", "quiescent_z0", "stochastic_sfh_jwst", "unified_agn"}
)


def _ssp_for(recipe):
    return (
        tengri.load_ssp(BARE_SSP)
        if recipe in BARE_RECIPES
        else tengri.load_ssp("mist_c3k_hr_chabrier_wNE")
    )


def _default_value(dist):
    """The declared default, or the middle of the prior's support when it declares none."""
    return float(dist.default if dist.default is not None else 0.5 * (dist.lo + dist.hi))


def main(recipe, mode, params_path=None):
    obs = Observation(photometry=Photometry.from_names(BANDS))
    model = SEDModel.build(
        ssp_data=_ssp_for(recipe), observation=obs, **getattr(recipes, recipe)()
    )
    if mode == "default" or mode.startswith("z"):
        params = {
            k: _default_value(model.spec.get_distribution(k)) for k in model.spec.free_params
        }
        if mode != "default":
            params = {**params, "redshift": float(mode[1:])}
    else:
        path = pathlib.Path(params_path)
        if not path.exists():
            sample = dict(model.spec.sample(jax.random.PRNGKey(0)))
            path.write_text(
                json.dumps({k: float(v) for k, v in sample.items() if k in model.spec.free_params})
            )
        params = json.loads(path.read_text())
    mass_keys = [k for k in params if k.endswith("log_total_mass")]
    dtype = jnp.asarray(0.0).dtype
    p = {k: jnp.asarray(v, dtype) for k, v in params.items()}

    def log_total(q):
        return jnp.log(jnp.sum(jnp.asarray(model.predict_photometry(q))))

    out = {"dtype": str(dtype), "mass_keys": mass_keys}
    out["log10_flux"] = np.log10(np.asarray(model.predict_photometry(p), dtype=float)).tolist()
    derived = model.predict_state(p).derived
    out["log_keys"] = {
        k: float(v)
        for k, v in derived.items()
        if k.startswith("log_") and np.ndim(v) == 0 and np.isfinite(float(v))
    }
    if mass_keys:
        key = mass_keys[0]
        tangent = {k: jnp.ones_like(v) if k == key else jnp.zeros_like(v) for k, v in p.items()}
        out["jvp"] = float(jax.jvp(log_total, (p,), (tangent,))[1])
        out["grads"] = {k: float(v) for k, v in jax.grad(log_total)(p).items()}
        out["grad"] = out["grads"][key]
    print("PROBE_JSON " + json.dumps(out))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)

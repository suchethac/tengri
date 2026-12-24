# SPDX-License-Identifier: BSD-3-Clause
"""Every model family runs in float64 and then in float32 within one process (#3095).

Loaders cache their tables as numpy arrays for the life of the process. A device copy made under
float64 must not be handed to a later float32 computation: XLA refuses the call (``expected
parameter 1 ... f32[36] but got ... f64[36]``), or the dtypes mix silently. JAX does this by
itself: ``jnp.asarray(table)`` without a dtype returns a numpy object in the dtype of its first
conversion (measured on 0.11 and 0.12.1). ``tengri.utils.host_array.device_table`` states the
dtype. A loader or a registry may also cache a device array. ``tools/check_host_tables.py`` sees
only tables built with ``host_array`` and loaders called in the same function. This test finds a
stale table wherever it travels.

Neither the loader caches nor ``jax.clear_caches()`` may be cleared between the two passes: the
stale conversion is what the test looks for. The GRAHSP kernels have their own file,
``tests/regression/bug/test_bug_3086_grahsp_templates_across_x64_states.py``.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax._src import source_info_util

import tengri
from tengri import DEFAULT, Fixed, Observation, Photometry, SEDModel, recipes
from tengri.config.exceptions import TengriIOError
from tests.contract._jaxpr_consts import _iter_sub_jaxprs

pytestmark = [pytest.mark.regression_bug, pytest.mark.slow]

BANDS = ["galex_nuv", "sdss_r", "wise_w1", "wise_w3", "herschel_100"]
RECIPES = (
    "agn_panchromatic",
    "composable_agn",
    "dust_demo",
    "high_z",
    "mock_recovery_minimal",
    "photoz",
    "quiescent_z0",
    "star_forming_photometry",
    "stochastic_sfh_jwst",
    "unified_agn",
)
DUST_TEMPLATES = (
    "dale2014",
    "draine_li2007",
    "draine_li2014",
    "schreiber2016",
    "schreiber2018",
    "themis",
    "bosa",
    "dh02_ce01",
    "astrodust",
)
#: Resampled in float64 in both precision modes, then cast: the per-H values (1e-45 to 1e-31)
#: underflow in float32 (#3773). The trace check does not apply; the others do.
FLOAT64_BY_DESIGN = {"astrodust"}
OTHER_GRIDS = {
    # WG00 has no band tables: the exact path replaces the recipe's WavePrecomp.
    "wg00": {
        "dust_attenuation": {"type": "wg00", "all_params": Fixed(DEFAULT), "tau_v": 0.5},
        "approx": None,
    },
    "shock_mappings": {"shock": {"type": "mappings", "all_params": Fixed(DEFAULT), "frac": 0.5}},
    "shock_flury2025": {
        "shock": {"type": "flury2025", "all_params": Fixed(DEFAULT), "frac": 0.5},
    },
    "h2_silicate": {
        "molecular": {"h2": {"type": "powerlaw", "all_params": Fixed(DEFAULT), "tau_si": 1.0}},
    },
}
AGN_DISCS = ("powerlaw", "adaf", "kubota_done", "multicolor")
#: An AGN model selected as one block, with its own normalization constants (#4481).
AGN_TYPES = ("grahsp",)


def _groups(family, name):
    """The ``SEDModel.build`` groups of one case."""
    if family == "recipe":
        return getattr(recipes, name)()
    groups = {"sfh": {"type": "dpl", "all_params": Fixed(DEFAULT)}, "redshift": Fixed(0.1)}
    if family == "dust":
        return {
            **recipes.star_forming_photometry(),
            "dust_emission": {"type": name, "all_params": Fixed(DEFAULT)},
            "redshift": Fixed(0.1),  # WISE W3 and Herschel 100 um see the template
        }
    if family == "grid":
        return {**recipes.star_forming_photometry(), **OTHER_GRIDS[name], "redshift": Fixed(0.1)}
    if family == "agn_type":
        agn = {"type": name, "all_params": Fixed(DEFAULT)}
        return {**groups, "neb": {"type": "none"}, "agn": agn}
    return {
        **groups,
        "neb": {"type": "none"},
        "agn": {"type": "composable", "disc": {"type": name}, "all_params": Fixed(DEFAULT)},
    }


def _float64_values(closed):
    """Every float64 constant or intermediate in a traced computation, nested calls included."""
    found, pending, seen = [], [closed.jaxpr], set()
    while pending:
        jaxpr = pending.pop()
        if id(jaxpr) in seen:
            continue
        seen.add(id(jaxpr))
        found += [f"constant {v.aval}" for v in jaxpr.constvars if _is_float64(v)]
        for eqn in jaxpr.eqns:
            if any(_is_float64(v) for v in (*eqn.invars, *eqn.outvars)):
                found.append(f"{eqn.primitive.name} {source_info_util.summarize(eqn.source_info)}")
            for param in eqn.params.values():
                pending += _iter_sub_jaxprs(param)
    return found


def _is_float64(var):
    return getattr(var.aval, "dtype", None) == np.float64


def _evaluate(groups, x64, values=None):
    """Build and evaluate one model.

    Returns (parameter values, photometry, state leaves, float64 values in the photometry trace).
    """
    dtype = jnp.float64 if x64 else jnp.float32
    with jax.enable_x64(x64):
        model = SEDModel.build(
            ssp_data=tengri.load_ssp("fsps_prsc_miles_chabrier"),
            observation=Observation(photometry=Photometry.from_names(BANDS)),
            **groups,
        )
        if values is None:
            values = {
                k: np.asarray(v, np.float64)
                for k, v in model.spec.sample(jax.random.PRNGKey(0)).items()
            }
        params = {k: jnp.asarray(v, dtype=dtype) for k, v in values.items()}
        photometry = model.predict_photometry(params)
        state = model.predict_state(params)
        leaves = {"sed": state.sed_observed, **dict(state.derived)}
        traced = _float64_values(jax.make_jaxpr(model.predict_photometry)(params))
        return values, photometry, leaves, traced


@pytest.mark.parametrize(
    ("family", "name"),
    [
        *(("recipe", n) for n in RECIPES),
        *(("dust", n) for n in DUST_TEMPLATES),
        *(("agn_disc", n) for n in AGN_DISCS),
        *(("agn_type", n) for n in AGN_TYPES),
        *(("grid", n) for n in OTHER_GRIDS),
    ],
)
def test_float32_after_float64_in_one_process(family, name):
    try:
        values, phot64, _, traced64 = _evaluate(_groups(family, name), True)
    except (FileNotFoundError, TengriIOError) as exc:
        if isinstance(exc, TengriIOError) and "not found" not in str(exc):
            raise
        pytest.skip(f"a data grid is not on disk: {str(exc).splitlines()[0]}")
    _, phot32, leaves, traced32 = _evaluate(_groups(family, name), False, values)

    assert phot32.dtype == jnp.float32
    stale = [k for k, v in leaves.items() if getattr(v, "dtype", None) == np.float64]
    assert not stale, f"float64 values in a float32 state: {stale}"
    # JAX casts most stale tables to float32 where they meet float32 data, so the outputs above
    # can look right. The trace shows them. The float64 pass proves that the search finds float64.
    assert traced64
    assert name in FLOAT64_BY_DESIGN or not traced32, (
        f"float64 values inside the float32 photometry: {traced32[:10]}"
    )
    phot32, phot64 = np.asarray(phot32, np.float64), np.asarray(phot64)
    assert np.all(np.isfinite(phot64)) and np.any(phot64 != 0.0)
    # Measured: 1.0e-4 at most (composable_agn), 3.2e-5 for the next. The absolute term covers a
    # band beyond the Lyman limit at the drawn redshift: ~1e-56, which float32 cannot represent.
    np.testing.assert_allclose(phot32, phot64, rtol=1e-3, atol=1e-6 * phot64.max())

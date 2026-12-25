# SPDX-License-Identifier: BSD-3-Clause
"""Every recipe, and every composable disc block, in a pure float32 process (#1388, #3852).

Each recipe is built in a subprocess started with ``JAX_ENABLE_X64=0`` and again with
``JAX_ENABLE_X64=1`` (``_float32_recipe_probe.py``), at two parameter points: every free
parameter at its declared default, and one draw from the prior (``PRNGKey(0)``, the float64
run writes it, the float32 run reads it). Per recipe and point:

* (a) the log10 band fluxes and the published ``log_*`` keys agree to 1e-4 dex. Bands whose
  float64 flux is below ``FLOOR_LOG10_FLUX`` are not representable in float32 (the F_nu
  floor is 1.2e-38) and are not compared; the count compared is asserted, and the excluded
  bands are named in the failure message;
* (b) ``d log(sum F) / d log_total_mass`` agrees to 1e-3, by forward mode (``jvp``) and by
  reverse mode (``grad``) separately: forward mode is exact in float32, reverse mode is not
  where the absorbed-luminosity cotangent leaves float32's window (#1388);
* (c) the reverse-mode derivative with respect to every free parameter agrees to 1e-3, beside
  an absolute allowance of 1e-6 of the largest one (#3432). ``photoz`` is also taken at
  z = 10.37, where d/dz was NaN in float32.

The expected failures are the explicit table ``XFAIL`` below, each with its measured value;
a strict xfail goes red when the float32 seam is fixed. ``unified_agn`` needs Synthesizer AGN
grids that are not shipped; it is listed in ``UNTESTABLE`` and a guard fails if a recipe is in
neither list. Every composable disc block is also built and evaluated once (#3852).
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import tengri

pytestmark = [pytest.mark.regression_bug, pytest.mark.slow]

PROBE = Path(__file__).with_name("_float32_recipe_probe.py")
REPO = Path(__file__).resolve().parents[3]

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
)
UNTESTABLE = {
    "unified_agn": "needs the Synthesizer AGN NLR grid (synthesizer-download --agn-test-grids)",
}
POINTS = ("default", "draw")

#: log10 of the smallest normal float32 (1.2e-38) with a decade of margin.
FLOOR_LOG10_FLUX = -37.0
#: Bands (of 7: sdss ugriz, wise w1 w2) above the floor in float64, measured per (recipe, point);
#: a comparison must keep all of them, so it cannot pass on fewer bands than it has now.
MIN_BANDS_COMPARED = {
    ("agn_panchromatic", "default"): 7,
    ("agn_panchromatic", "draw"): 7,
    ("composable_agn", "default"): 7,
    ("composable_agn", "draw"): 7,
    ("dust_demo", "default"): 7,
    ("dust_demo", "draw"): 7,
    ("high_z", "default"): 4,
    ("high_z", "draw"): 3,
    ("mock_recovery_minimal", "default"): 7,
    ("mock_recovery_minimal", "draw"): 7,
    ("photoz", "default"): 5,
    ("photoz", "draw"): 2,
    ("quiescent_z0", "default"): 7,
    ("quiescent_z0", "draw"): 7,
    ("star_forming_photometry", "default"): 7,
    ("star_forming_photometry", "draw"): 6,
    ("stochastic_sfh_jwst", "default"): 5,
    ("stochastic_sfh_jwst", "draw"): 2,
}
DEX_ATOL = 1e-4
GRAD_RTOL = 1e-3
#: Absolute allowance on a derivative, as a fraction of the recipe's largest one.
GRAD_FLOOR = 1e-6

#: (recipe, point, check) -> reason with the measured value. Everything else must pass.
XFAIL = {}


def _run_probe(recipe, point, x64, params_path):
    env = {**os.environ, "JAX_ENABLE_X64": "1" if x64 else "0", "JAX_PLATFORMS": "cpu"}
    argv = [sys.executable, str(PROBE), recipe, point]
    if point == "draw":
        argv.append(str(params_path))
    done = subprocess.run(argv, env=env, cwd=REPO, capture_output=True, text=True, timeout=900)
    lines = [ln for ln in done.stdout.splitlines() if ln.startswith("PROBE_JSON ")]
    assert lines, f"probe failed ({recipe}, {point}, x64={x64}):\n{done.stderr[-1500:]}"
    return json.loads(lines[-1][len("PROBE_JSON ") :])


@pytest.fixture(scope="module")
def probes(tmp_path_factory):
    cache = {}

    def get(recipe, point):
        if (recipe, point) not in cache:
            params = tmp_path_factory.mktemp(recipe) / "params.json"
            f64 = _run_probe(recipe, point, True, params)
            f32 = _run_probe(recipe, point, False, params)
            assert f32["dtype"] == "float32" and f64["dtype"] == "float64"
            cache[(recipe, point)] = (f32, f64)
        return cache[(recipe, point)]

    return get


def _param(recipe, point, check):
    reason = XFAIL.get((recipe, point, check))
    marks = (
        [pytest.mark.xfail(strict=True, raises=AssertionError, reason=reason)] if reason else []
    )
    return pytest.param(recipe, point, marks=marks, id=f"{recipe}-{point}")


def _cases(check):
    return [_param(r, p, check) for r in RECIPES for p in POINTS]


def test_every_recipe_is_tested_or_listed_untestable():
    names = {row["name"] for row in tengri.list_recipes()}
    assert names == set(RECIPES) | set(UNTESTABLE), (
        f"untested recipes: {sorted(names - set(RECIPES) - set(UNTESTABLE))}; "
        f"stale entries: {sorted((set(RECIPES) | set(UNTESTABLE)) - names)}"
    )
    assert set(MIN_BANDS_COMPARED) == {(r, p) for r in RECIPES for p in POINTS}


@pytest.mark.parametrize(("recipe", "point"), _cases("values"))
def test_values_in_log_space(probes, recipe, point):
    f32, f64 = probes(recipe, point)
    ref = np.asarray(f64["log10_flux"], dtype=float)
    got = np.asarray(f32["log10_flux"], dtype=float)
    compared = ref > FLOOR_LOG10_FLUX
    excluded = [i for i, ok in enumerate(compared) if not ok]
    assert compared.sum() >= MIN_BANDS_COMPARED[(recipe, point)], (
        f"only {int(compared.sum())} bands above the float32 floor; excluded bands {excluded}"
    )
    assert np.all(np.isfinite(got[compared])), f"non-finite float32 flux; excluded {excluded}"
    assert np.all(10.0 ** got[compared] > 0.0), f"zero linear flux in float32; excluded {excluded}"
    worst = float(np.max(np.abs(got[compared] - ref[compared])))
    assert worst <= DEX_ATOL, f"bands off by {worst:.2e} dex (excluded bands {excluded})"
    assert set(f32["log_keys"]) == set(f64["log_keys"])
    off = {k: abs(f32["log_keys"][k] - f64["log_keys"][k]) for k in f64["log_keys"]}
    bad = {k: v for k, v in off.items() if v > DEX_ATOL}
    assert not bad, f"published keys off by more than {DEX_ATOL} dex: {bad}"


def _gradient_cases(check):
    return [_param(r, p, check) for r in RECIPES for p in POINTS if r != "dust_demo"]


def test_dust_demo_has_no_free_mass(probes):
    f32, f64 = probes("dust_demo", "default")
    assert f32["mass_keys"] == [] and f64["mass_keys"] == []


@pytest.mark.parametrize(("recipe", "point"), _gradient_cases("jvp"))
def test_forward_mode_mass_derivative(probes, recipe, point):
    f32, f64 = probes(recipe, point)
    assert np.isfinite(f32["jvp"]) and f32["jvp"] != 0
    np.testing.assert_allclose(f32["jvp"], f64["jvp"], rtol=GRAD_RTOL)


@pytest.mark.parametrize(("recipe", "point"), _gradient_cases("grad"))
def test_reverse_mode_mass_derivative(probes, recipe, point):
    f32, f64 = probes(recipe, point)
    assert np.isfinite(f32["grad"]) and f32["grad"] != 0
    np.testing.assert_allclose(f32["grad"], f64["grad"], rtol=GRAD_RTOL)


@pytest.mark.parametrize(
    ("recipe", "point"),
    [*_gradient_cases("grads"), pytest.param("photoz", "z10.37", id="photoz-z10.37")],
)
def test_reverse_mode_derivative_of_every_free_parameter(probes, recipe, point):
    f32, f64 = probes(recipe, point)
    assert f32["grads"].keys() == f64["grads"].keys()
    names = sorted(f64["grads"])
    got = np.asarray([f32["grads"][n] for n in names])
    ref = np.asarray([f64["grads"][n] for n in names])
    assert np.all(np.isfinite(ref)) and np.any(ref != 0)
    allowed = GRAD_RTOL * np.abs(ref) + GRAD_FLOOR * np.max(np.abs(ref))
    # ``not <=`` also catches a NaN.
    wrong = {n: (g, r) for n, g, r, a in zip(names, got, ref, allowed) if not abs(g - r) <= a}
    assert not wrong, f"(float32, float64) derivatives that differ: {wrong}"


# Every composable disc block (#3852): built and evaluated once at agn_log_lbol 11, where the
# Richards 2006 integral (1.3e46) overflowed float32 to inf and zeroed the disc.
DISCS = (
    "adaf",
    "adaf_lopez2024",
    "grahsp_netzer",
    "grahsp_sbpl",
    "kd18_agnfitter",
    "kd18_agnfitter_warmindex",
    "kubota_done",
    "multicolor",
    "powerlaw",
    "qsogen",
    "relagn",
    "richards2006",
    "schartmann2005",
    "schartmann2005_skirtor_atten",
    "skirtor",
    "slone_netzer",
)
DISC_RTOL = 1e-3


def _disc_sed(name, dtype):
    from tengri.components.agn.blocks.runner import composable_agn_l_nu

    wave = jnp.asarray(np.geomspace(100.0, 3.0e4, 400), dtype)
    return np.asarray(
        composable_agn_l_nu(
            wave,
            jnp.asarray(11.0, dtype),
            agn_disc_block=name,
            agn_nlr_block="none",
            agn_blr_block="none",
            agn_feii_block="none",
            agn_torus_block="none",
            agn_attenuation_block="none",
        ),
        dtype=float,
    )


def test_every_disc_block_is_listed():
    from tengri.components.agn.blocks._protocol import AGN_BLOCKS

    registered = set(AGN_BLOCKS["disc"]) - {"none"}
    assert registered == set(DISCS), (
        f"unlisted: {sorted(registered - set(DISCS))}; stale: {sorted(set(DISCS) - registered)}"
    )


@pytest.mark.parametrize("disc", DISCS)
def test_disc_block_is_finite_and_matches_float64(disc):
    with jax.enable_x64(True):
        ref = _disc_sed(disc, jnp.float64)
    with jax.enable_x64(False):
        got = _disc_sed(disc, jnp.float32)
    assert np.all(np.isfinite(got)), f"{disc}: non-finite in float32"
    assert got.max() > 0.0, f"{disc}: all zeros in float32 (peak float64 {ref.max():.3e})"
    bright = ref > 1e-6 * ref.max()
    rel = np.abs(got[bright] / ref[bright] - 1.0)
    assert rel.max() <= DISC_RTOL, f"{disc}: max relative difference {rel.max():.2e}"

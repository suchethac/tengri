# SPDX-License-Identifier: BSD-3-Clause
"""Synthesizer AGN line models are finite in a process that starts in float32 (#4469).

The grid files store the black hole mass in kg (about 1e38) and the line floor is 1e-99.
Neither fits in float32, so converting them after they became arrays gave an infinite mass
axis and NaN line luminosities. The precision is fixed when Python starts, so each arm is
its own interpreter: same script, same synthetic grids, ``JAX_ENABLE_X64`` 0 or 1.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from tests._synthesizer_grid import write_synthesizer_agn_grids

pytestmark = pytest.mark.regression_bug

_BLOCKS = ("synthesizer", "synthesizer_spectra")

_SCRIPT = r"""
import json, sys, warnings
warnings.simplefilter("ignore")
import jax
import jax.numpy as jnp
import numpy as np
from tengri import DEFAULT, Fixed, Observation, Photometry, SEDModel, Uniform, load_ssp_data
from tengri.components.agn.nlr_cloudy import get_synthesizer_blr_backend
from tengri.components.agn.nlr_cloudy import get_synthesizer_nlr_backend

ssp = load_ssp_data(sys.argv[1])
grids = sys.argv[2]
out = {"x64": bool(jax.config.jax_enable_x64)}

FREED = {"logU": (-2.0, -1.0), "logZ": (-3.0, -2.0)}
for block in sys.argv[3:]:
    regions = {
        r: {
            "type": block,
            "all_params": Fixed(DEFAULT),
            **{f"agn_{r}_{k}": Uniform(*v) for k, v in FREED.items()},
        }
        for r in ("nlr", "blr")
    }
    model = SEDModel.build(
        ssp_data=ssp,
        observation=Observation(photometry=Photometry.from_names(["sdss_u", "sdss_r", "sdss_i"])),
        sfh={"type": "delayed", "all_params": Fixed(DEFAULT), "log_total_mass": 8.0},
        dust_attenuation={
            "type": "two_component", "law": "calzetti", "all_params": Fixed(DEFAULT)
        },
        agn={
            "type": "composable",
            "disc": {
                "type": "multicolor",
                "all_params": Fixed(DEFAULT),
                "agn_log_mbh": Uniform(8.0, 9.0),
            },
            **regions,
            "all_params": Fixed(DEFAULT),
            "agn_log_lbol": Uniform(12.2, 12.8),
            "norm": "independent",
        },
        redshift=Fixed(0.05),
    )
    point = {
        name: jnp.asarray(lo + 0.37 * (hi - lo))
        for name in model.spec.free_params
        for lo, hi in [model.spec.get_distribution(name).bounds]
    }
    mags = lambda p: jnp.log10(model.predict_photometry(p))
    flux = model.predict_photometry(point)
    jac = jax.jacfwd(mags)(point)
    grad = jax.grad(lambda p: jnp.sum(mags(p)))(point)
    out[block] = {
        "dtype": str(flux.dtype),
        "flux": np.asarray(flux, float).tolist(),
        "jac": {k: np.asarray(v, float).tolist() for k, v in jac.items()},
        "grad": {k: float(v) for k, v in grad.items()},
    }

def floats(backend):
    fields = {**vars(backend), **vars(backend.grid)}
    is_float = lambda v: jnp.issubdtype(getattr(v, "dtype", int), jnp.floating)
    return {k: v for k, v in fields.items() if is_float(v)}

# The backends the models above cached belong to this process's precision. The other
# precision must get its own, and going back must not change the first.
own = jnp.zeros(()).dtype
out["order"] = {}
for region, get in (("nlr", get_synthesizer_nlr_backend), ("blr", get_synthesizer_blr_backend)):
    path = f"{grids}/test_grid_agn-{region}.hdf5"
    first = get(path)
    with jax.enable_x64(not out["x64"]):
        other = get(path)
        other_dtypes = sorted({str(v.dtype) for v in floats(other).values()})
        other_again = get(path) is other
    out["order"][region] = {
        "own": sorted({str(v.dtype) for v in floats(first).values()}),
        "other": other_dtypes,
        "cached": bool(get(path) is first and other_again),
        "nonfinite": sorted(
            k for b in (first, other) for k, v in floats(b).items()
            if not np.isfinite(np.asarray(v)).all()
        ),
    }
print("RESULT " + json.dumps(out))
"""


def _run(x64: str, grids: Path, ssp: Path) -> dict:
    import tengri

    env = {
        **os.environ,
        "JAX_ENABLE_X64": x64,
        "JAX_PLATFORMS": "cpu",
        "TENGRI_SYNTHESIZER_AGN_GRID_DIR": str(grids),
        "TENGRI_DISABLE_JAX_CACHE": "1",
        "TENGRI_DISABLE_PRECOMP_CACHE": "1",
        "PYTHONPATH": str(Path(tengri.__file__).parents[1]),
    }
    done = subprocess.run(
        [sys.executable, "-c", _SCRIPT, str(ssp), str(grids), *_BLOCKS],
        env=env,
        capture_output=True,
        text=True,
        timeout=1500,
    )
    assert done.returncode == 0, done.stderr[-3000:]
    line = next(s for s in done.stdout.splitlines() if s.startswith("RESULT "))
    return json.loads(line.removeprefix("RESULT "))


@pytest.fixture(scope="module")
def arms(tmp_path_factory):
    grids = write_synthesizer_agn_grids(tmp_path_factory.mktemp("synthesizer"))
    root = Path(__file__).resolve().parents[3]
    ssp = root / "data/ssp_prsc_miles_chabrier_wNE_logGasU-3.0_logGasZ0.0.h5"
    single, double = (_run(x64, grids, ssp) for x64 in ("0", "1"))
    assert (single["x64"], double["x64"]) == (False, True)
    return single, double


@pytest.mark.parametrize("block", _BLOCKS)
def test_photometry_matches_float64(arms, block):
    single, double = (arm[block] for arm in arms)
    assert (single["dtype"], double["dtype"]) == ("float32", "float64")
    assert np.isfinite(single["flux"]).all()
    assert (np.asarray(single["flux"]) > 0.0).all()
    # Measured: 5.5e-6 (synthesizer), 7.5e-6 (synthesizer_spectra).
    np.testing.assert_allclose(single["flux"], double["flux"], rtol=2e-5, atol=0.0)


@pytest.mark.parametrize("block", _BLOCKS)
def test_gradients_match_float64_and_respond(arms, block):
    """Every line parameter of both regions has a live gradient of the right size."""
    single, double = (arm[block] for arm in arms)
    assert set(double["jac"]) == {
        "agn_log_mbh",
        "agn_log_lbol",
        *(f"agn_{r}_{k}" for r in ("nlr", "blr") for k in ("logU", "logZ")),
    }
    for name, reference in double["jac"].items():
        scale = np.max(np.abs(reference))
        assert scale > 0.0, name
        np.testing.assert_allclose(
            single["jac"][name], reference, rtol=0.0, atol=1e-4 * scale, err_msg=name
        )
        # Reverse mode sums the bands, so it is judged against the sum of their sizes.
        total = np.sum(np.abs(reference))
        np.testing.assert_allclose(
            single["grad"][name], double["grad"][name], rtol=0.0, atol=3e-4 * total, err_msg=name
        )


@pytest.mark.parametrize("region", ["nlr", "blr"])
def test_each_precision_keeps_its_own_grid(arms, region):
    """Loading in one precision first does not decide the precision of the other."""
    for arm, own, other in zip(arms, ("float32", "float64"), ("float64", "float32"), strict=True):
        got = arm["order"][region]
        assert got == {"own": [own], "other": [other], "cached": True, "nonfinite": []}

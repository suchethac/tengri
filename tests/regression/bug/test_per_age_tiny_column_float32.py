# SPDX-License-Identifier: BSD-3-Clause
"""A per-age channel near the smallest float32 values keeps its digits (#4603).

The per-age factorization scales a channel by its share-weighted mean, which can lie eight
orders below the channel's peak over ages. The age factor then reaches about 1e9 and the
channel factor falls as far below the channel. For an ultraviolet line in the far tail of a
band (about 2e-38 per photon) that partner was subnormal in float32, its lost digits came back
multiplied by the age factor, and the build refused the table.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np
import pytest

from tengri._data_setup import find_data_str
from tengri.components.nebular.nebular_grid_per_age import PER_AGE_BOUND, compress_per_age

pytestmark = pytest.mark.regression_bug

_N_AGE, _N_CH = 40, 60
_TINY = float(np.finfo(np.float32).tiny)

_BUILD = """
import json, sys
import tengri
import jax, numpy as np
from tengri import (DEFAULT, FREE, FeaturePrecomp, Fixed, Observation, Photometry, SEDModel,
                    Uniform, WavePrecomp)

model = SEDModel.build(
    ssp_data=tengri.load_ssp_data(sys.argv[1]),
    observation=Observation(photometry=Photometry.from_names(["galex_fuv", "sdss_u", "sdss_r"])),
    redshift=Fixed(0.1),
    sfh={"type": "delayed", "all_params": Fixed(DEFAULT)},
    neb={"type": "cue", "ionizing_combine": "per_age", "all_params": FREE,
         "fesc": Uniform(0.0, 1.0), "fesc_lya": Fixed(DEFAULT)},
    approx=(WavePrecomp(), FeaturePrecomp()),
)
served = model.nebular_grid_can_serve_photometry()
base = {k: float(v) for k, v in json.loads(sys.argv[2]).items()} or {
    k: float(v) for k, v in model.spec.sample(jax.random.PRNGKey(0)).items()}
bands = [np.asarray(model.predict_photometry({**base, "neb_logU": u, "neb_fesc": f}),
                    float).tolist() for u, f in ((-3.6, 0.0), (-2.7, 0.3), (-2.1, 0.0))]
print("RESULT" + json.dumps({"x64": bool(jax.config.jax_enable_x64), "served": bool(served),
                             "params": base, "bands": bands}))
"""


def _tiny_column_matrix():
    """Channels whose share-weighted mean lies far below their peak, one of them near tiny."""
    rng = np.random.default_rng(4603)
    age = np.linspace(0.0, 1.0, _N_AGE)[:, None]
    m = 10.0 ** (8.0 * age * rng.uniform(0.8, 1.0, _N_CH)) * rng.lognormal(size=(_N_AGE, _N_CH))
    m *= 1e-27 / m.max(axis=0)
    m[:, 7] *= 2.0 * _TINY / m[:, 7].max()
    q = 10.0 ** (-20.0 * age[:, 0])
    return m, q / q.sum()


def test_a_channel_near_the_smallest_float32_is_reconstructed():
    m, q = _tiny_column_matrix()
    uf, vf = compress_per_age(m, q, rank=_N_AGE)
    resid = np.abs(m - uf.astype(np.float64) @ vf.astype(np.float64)).max(axis=0)
    worst = resid / m.max(axis=0)
    assert worst.max() < 1e-4, (int(worst.argmax()), worst.max())


def _build(x64: str, params: dict | None = None) -> dict:
    env = {**os.environ, "JAX_ENABLE_X64": x64, "JAX_PLATFORMS": "cpu"}
    ssp = find_data_str("fsps_prsc_miles_chabrier.h5")
    run = subprocess.run(
        [sys.executable, "-c", _BUILD, ssp, json.dumps(params or {})],
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert run.returncode == 0, run.stderr[-3000:]
    line = next(x for x in run.stdout.splitlines() if x.startswith("RESULT"))
    return json.loads(line[len("RESULT") :])


def test_the_table_builds_in_float32_and_its_bands_match_float64():
    """The build raises when the table is refused, so a returned model carries the table."""
    f32 = _build("0")
    f64 = _build("1", f32["params"])
    assert (f32["x64"], f64["x64"]) == (False, True)
    assert f32["served"] and f64["served"]
    assert np.all(np.asarray(f64["bands"]) > 0)
    np.testing.assert_allclose(f32["bands"], f64["bands"], rtol=PER_AGE_BOUND)

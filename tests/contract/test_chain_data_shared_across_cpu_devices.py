# SPDX-License-Identifier: BSD-3-Clause
"""Chains on separate CPU devices read one copy of the data."""

import os
import subprocess
import sys

import pytest

pytestmark = pytest.mark.contract

# A fresh process: peak memory is per process, and the device count is fixed at start-up.
_SCRIPT = """
import resource, sys
import jax, jax.numpy as jnp, numpy as np
import tengri
from tengri.inference.backends.mcmc._shared import _one_chain_per_device

def peak():
    unit = 1 if sys.platform == "darwin" else 1024
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * unit

devices = tuple(jax.devices())
assert len(devices) == 4, devices
table = jnp.arange(2**25, dtype=jnp.float64)  # 256 MiB
small = jnp.arange(4.0)
chains = jnp.arange(4)

def one_chain(i, data):
    return data["table"][i * 7] + data["small"][i]

run = _one_chain_per_device(one_chain, devices, (0, None))
data = {"table": table, "small": small}
run(chains, {"table": table[:2**18], "small": small})  # first use of the runtime
before = peak()
for _ in range(3):
    out = np.asarray(run(chains, data))
print((peak() - before) / table.nbytes)
np.testing.assert_array_equal(out, 8.0 * np.arange(4))
np.testing.assert_array_equal(table[-3:], np.arange(2**25 - 3, 2**25))
"""


def test_broadcast_data_is_not_copied_to_every_cpu_device():
    env = {"JAX_PLATFORMS": "cpu", "TENGRI_HOST_DEVICES": "4", "XLA_FLAGS": ""}
    done = subprocess.run(
        [sys.executable, "-c", _SCRIPT],
        env={**os.environ, **env},
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    copies = float(done.stdout.split()[-1])
    assert copies < 0.5, f"the calls added {copies:.1f} copies of the table"

# SPDX-License-Identifier: BSD-3-Clause
"""TENGRI_HOST_DEVICES is honoured, or refused loudly; never dropped silently.

The device count is fixed when JAX initializes its backend. ``import blackjax`` (or any
JAX operation) before ``import tengri`` starts it, and the request used to be ignored
without a word, so four NUTS chains ran vmapped on one device. Each case runs in a fresh
interpreter, because the backend can be initialized only once per process.
"""

import os
import subprocess
import sys

import pytest

pytestmark = pytest.mark.contract


def _run(code: str, host_devices: str | None) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if k not in ("XLA_FLAGS", "TENGRI_HOST_DEVICES")}
    env["JAX_PLATFORMS"] = "cpu"
    if host_devices is not None:
        env["TENGRI_HOST_DEVICES"] = host_devices
    return subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=300
    )


def test_request_is_honoured_when_tengri_comes_first():
    out = _run("import tengri, jax; print(jax.device_count())", "4")
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.strip().splitlines()[-1] == "4"


def test_request_after_backend_start_raises_naming_the_fix():
    out = _run("import jax, jax.numpy as jnp; jnp.ones(1); import tengri", "4")
    assert out.returncode != 0
    assert "TengriError" in out.stderr
    assert "Import tengri before blackjax or any JAX operation" in out.stderr
    assert "--xla_force_host_platform_device_count=4" in out.stderr


def test_no_request_never_raises_after_backend_start():
    out = _run("import jax, jax.numpy as jnp; jnp.ones(1); import tengri; print('ok')", None)
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.strip().splitlines()[-1] == "ok"

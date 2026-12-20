# SPDX-License-Identifier: BSD-3-Clause
"""The use-case child environment forwards the caller's JAX backend choices."""

from __future__ import annotations

import subprocess
import sys

from tests.integration.use_cases.run import _child_env


def test_child_env_forwards_jax_platforms_and_keeps_overrides(monkeypatch):
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setenv("XLA_FLAGS", "--xla_cpu_enable_fast_math=false")
    env = _child_env("/tmp/x")
    assert env["JAX_PLATFORMS"] == "cpu"
    assert env["XLA_FLAGS"] == "--xla_cpu_enable_fast_math=false"
    assert env["JAX_ENABLE_X64"] == "1"
    assert env["TENGRI_JAX_CACHE_DIR"] == "/tmp/x"


def test_child_backend_follows_forwarded_platforms():
    result = subprocess.run(
        [sys.executable, "-c", "import jax; print(jax.default_backend())"],
        env=_child_env("/tmp/x"),
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == "cpu"

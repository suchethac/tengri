# SPDX-License-Identifier: BSD-3-Clause
"""Multi-chain layout: CPU default host devices, the "auto" resolver, and sequential draws.

Three groups. (a) ``import tengri`` requests ``min(4, cores)`` host CPU devices unless told
otherwise, and never raises for that default. (b) ``_resolve_chain_parallel`` maps ``"auto"``
to ``"pmap"``, ``"sequential"`` or ``"vmap"`` by device count and backend. (c) the
``"sequential"`` layout draws the same per-chain NUTS samples as ``"vmap"``.
"""

from __future__ import annotations

import os
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri.inference.backends.mcmc._shared import _resolve_chain_parallel, _vmap_chains
from tengri.inference.backends.mcmc.chain_program import (
    NUTS,
    NUTSSamplerConfig,
    bind_logdensity,
    sample_chain,
)
from tengri.inference.backends.mcmc.nuts import (
    _nuts_block_fn,
    _nuts_full_block_fn,
    _nuts_scan_arrays,
)

pytestmark = pytest.mark.contract


def _run_child(code: str, host_devices: str | None) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if k not in ("XLA_FLAGS", "TENGRI_HOST_DEVICES")}
    env["JAX_PLATFORMS"] = "cpu"
    if host_devices is not None:
        env["TENGRI_HOST_DEVICES"] = host_devices
    return subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=300
    )


# (a) default host-device request, in fresh interpreters ------------------------------------


def test_default_request_gives_min_four_or_cores_devices():
    out = _run_child("import tengri, jax; print(jax.device_count())", None)
    assert out.returncode == 0, out.stderr[-2000:]
    assert int(out.stdout.strip().splitlines()[-1]) == min(4, os.cpu_count() or 1)


def test_opt_out_with_one_host_device():
    out = _run_child("import tengri, jax; print(jax.device_count())", "1")
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.strip().splitlines()[-1] == "1"


def test_default_request_never_raises_after_backend_start():
    code = (
        "import jax, jax.numpy as jnp; jnp.ones(1); import tengri, jax; print(jax.device_count())"
    )
    out = _run_child(code, None)
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.strip().splitlines()[-1] == "1"


_CHILD_COUNT = "import tengri, jax; print(jax.device_count())"


def _grandchild_counts(explicit: str) -> tuple[int, int]:
    """Parent imports tengri with no request, then a child with ``explicit`` inherits env."""
    parent = (
        "import os, subprocess, sys\n"
        "import tengri, jax\n"
        "print(jax.device_count())\n"
        "env = dict(os.environ)\n"
        f"env['TENGRI_HOST_DEVICES'] = {explicit!r}\n"
        f"child = subprocess.run([sys.executable, '-c', {_CHILD_COUNT!r}], env=env,\n"
        "    capture_output=True, text=True, check=True)\n"
        "print(child.stdout.strip())\n"
    )
    out = _run_child(parent, None)
    assert out.returncode == 0, out.stderr[-2000:]
    lines = out.stdout.strip().splitlines()
    return int(lines[0]), int(lines[-1])


@pytest.mark.skipif((os.cpu_count() or 1) < 2, reason="the default is min(4, cores) > 1")
def test_explicit_one_in_child_of_defaulted_parent_gives_one_device():
    parent_default, child = _grandchild_counts("1")
    assert parent_default == min(4, os.cpu_count() or 1)
    assert child == 1


@pytest.mark.skipif((os.cpu_count() or 1) < 2, reason="the default is min(4, cores) > 1")
def test_explicit_two_in_child_of_defaulted_parent_gives_two_devices():
    parent_default, child = _grandchild_counts("2")
    assert parent_default == min(4, os.cpu_count() or 1)
    assert child == 2


# (b) the resolver ---------------------------------------------------------------------------


def _fake_platform(monkeypatch, *, n_devices: int, backend: str) -> None:
    monkeypatch.setattr(jax, "device_count", lambda: n_devices)
    monkeypatch.setattr(jax, "default_backend", lambda: backend)


def test_auto_picks_pmap_when_enough_cpu_devices(monkeypatch):
    _fake_platform(monkeypatch, n_devices=4, backend="cpu")
    assert _resolve_chain_parallel("auto", 4) == "pmap"


def test_auto_picks_sequential_on_cpu_with_too_few_devices(monkeypatch):
    _fake_platform(monkeypatch, n_devices=1, backend="cpu")
    assert _resolve_chain_parallel("auto", 4) == "sequential"


def test_auto_picks_vmap_on_accelerator_with_too_few_devices(monkeypatch):
    _fake_platform(monkeypatch, n_devices=1, backend="gpu")
    assert _resolve_chain_parallel("auto", 4) == "vmap"


def test_explicit_layouts_are_returned_as_given(monkeypatch):
    _fake_platform(monkeypatch, n_devices=1, backend="cpu")
    assert _resolve_chain_parallel("sequential", 4) == "sequential"
    assert _resolve_chain_parallel("vmap", 4) == "vmap"


def test_explicit_pmap_with_enough_devices(monkeypatch):
    _fake_platform(monkeypatch, n_devices=4, backend="cpu")
    assert _resolve_chain_parallel("pmap", 4) == "pmap"


def test_explicit_pmap_without_devices_names_sequential_on_cpu(monkeypatch):
    _fake_platform(monkeypatch, n_devices=1, backend="cpu")
    with pytest.raises(ValueError, match="sequential"):
        _resolve_chain_parallel("pmap", 4)


def test_unknown_layout_raises(monkeypatch):
    _fake_platform(monkeypatch, n_devices=4, backend="cpu")
    with pytest.raises(ValueError, match="sequential"):
        _resolve_chain_parallel("parallel", 4)


# (c) sequential draws equal vmap draws ------------------------------------------------------

N_DIM = 4
N_CHAINS = 2
SCALES = jnp.array([1.0, 2.0, 0.5, 1.5])
PARAMS = (jnp.asarray(0.3), SCALES**2)
CFG = NUTSSamplerConfig(max_doublings=6)
START = jnp.full((N_DIM,), 0.1)
KEY = jax.random.PRNGKey(7)


def _target(position, data_args):
    return -0.5 * jnp.sum((position / data_args) ** 2)


def _init(p):
    return NUTS.init(p, bind_logdensity(_target, SCALES), None, CFG)


def _scan_form(state, keys):
    return _nuts_scan_arrays(sample_chain(NUTS, state, keys, _target, SCALES, PARAMS, CFG))


def _run(layout: str, *, block: bool, n_iter: int = 40, n_burnin: int = 10):
    extra = (
        {
            "chain_block_fn": _nuts_block_fn(_target, CFG),
            "chain_full_block_fn": _nuts_full_block_fn(_target, CFG),
            "block_args": (SCALES, PARAMS),
        }
        if block
        else {}
    )
    return _vmap_chains(
        _init,
        None if block else _scan_form,
        init_flat=START,
        chain_key=KEY,
        n_chains=N_CHAINS,
        n_iter=n_iter,
        n_burnin=n_burnin,
        chain_parallel=layout,
        **extra,
    )


@pytest.mark.parametrize("block", [False, True], ids=["scan", "block"])
def test_sequential_draws_match_vmap(block):
    ref = jax.tree_util.tree_leaves(_run("vmap", block=block))
    seq = jax.tree_util.tree_leaves(_run("sequential", block=block))
    assert len(ref) == len(seq)
    for r, s in zip(ref, seq, strict=True):
        assert r.shape == s.shape
        np.testing.assert_allclose(np.asarray(s), np.asarray(r), rtol=1e-10, atol=1e-12)

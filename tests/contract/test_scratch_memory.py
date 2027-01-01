# SPDX-License-Identifier: BSD-3-Clause
"""Every fit surface samples with scratch arrays that are returned at once (#4579)."""

from __future__ import annotations

import dataclasses
import json
import os
import platform
import subprocess
import sys

import jax
import numpy as np
import pytest

from tengri.utils import scratch_memory

pytestmark = pytest.mark.contract

on_glibc = pytest.mark.skipif(platform.libc_ver()[0] != "glibc", reason="glibc's allocator only")

# Allocates 100 KB blocks with C malloc and reports the share that has its own mapping
# (bit 0x2 of the chunk size, which glibc stores in the word before the block). The blocks are
# kept: glibc maps a block only when its heap has no free space for it.
_PROBE = """
import ctypes, json, threading
from tengri.utils.scratch_memory import bounded_scratch_memory
libc = ctypes.CDLL(None)
libc.malloc.restype = ctypes.c_void_p
libc.malloc.argtypes = [ctypes.c_size_t]

def mapped_share(size=100_000, n=200):
    blocks = [libc.malloc(size) for _ in range(n)]
    return sum(bool(ctypes.c_size_t.from_address(b - 8).value & 2) for b in blocks) / n

out = {"before": mapped_share(n=3_000)}  # also uses up the space freed during the import
with bounded_scratch_memory():
    out["inside"] = mapped_share()
    with bounded_scratch_memory():
        pass
    out["after_nested"] = mapped_share()
out["after"] = mapped_share()
try:
    with bounded_scratch_memory():
        raise KeyError
except KeyError:
    out["after_error"] = mapped_share()
entered, leave = threading.Event(), threading.Event()

def other_fit():
    with bounded_scratch_memory():
        entered.set()
        leave.wait()

thread = threading.Thread(target=other_fit)
with bounded_scratch_memory():
    thread.start()
    entered.wait()
out["other_thread_still_fitting"] = mapped_share()
leave.set()
thread.join()
out["all_threads_done"] = mapped_share()
print(json.dumps(out))
"""


def _probe(**env) -> dict:
    unset = ("MALLOC_MMAP_THRESHOLD_", "GLIBC_TUNABLES")
    base = {k: v for k, v in os.environ.items() if k not in unset}
    run = subprocess.run(
        [sys.executable, "-c", _PROBE],
        env={**base, "JAX_PLATFORMS": "cpu", **env},
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(run.stdout.splitlines()[-1])


@on_glibc
def test_medium_blocks_are_mapped_only_while_a_fit_runs():
    share = _probe()
    during = ("inside", "after_nested", "other_thread_still_fitting")
    # The few blocks that fit into the free end of the heap are not mapped.
    assert min(share[k] for k in during) > 0.95, share
    outside = ("before", "after", "after_error", "all_threads_done")
    assert {k: share[k] for k in outside} == dict.fromkeys(outside, 0.0)


@on_glibc
@pytest.mark.parametrize(
    "env",
    [
        {"MALLOC_MMAP_THRESHOLD_": "1000000"},
        {"GLIBC_TUNABLES": "glibc.malloc.mmap_threshold=1000000"},
    ],
    ids=["variable", "tunable"],
)
def test_a_threshold_set_by_the_user_is_kept(env):
    assert set(_probe(**env).values()) == {0.0}


class _Reached(Exception):
    """Raised by a stand-in backend, carrying whether the setting was active."""


def _stand_in(*args, **kwargs):
    raise _Reached(scratch_memory._active > 0)


def _active_in_backend(call) -> bool:
    with pytest.raises(_Reached) as caught:
        call()
    assert scratch_memory._active == 0
    return caught.value.args[0]


@pytest.fixture(scope="module")
def model(synthetic_ssp_wide, synthetic_tophat_obs):
    from tengri import DEFAULT, Fixed, SEDModel, Uniform

    return SEDModel.build(
        ssp_data=synthetic_ssp_wide,
        observation=synthetic_tophat_obs,
        sfh={"type": "dpl", "log_total_mass": Uniform(8, 12), "other_params": Fixed(DEFAULT)},
        redshift=Fixed(0.1),
    )


def test_single_galaxy_fit(model, monkeypatch):
    from tengri.inference import _backend_registry
    from tengri.inference.fitter import Fitter

    entry = _backend_registry._BACKENDS["mcmc_nuts"]
    monkeypatch.setitem(
        _backend_registry._BACKENDS, "mcmc_nuts", dataclasses.replace(entry, runner=_stand_in)
    )
    fitter = Fitter(model, np.full(5, 1e-28), np.full(5, 1e-29))
    assert _active_in_backend(
        lambda: fitter.run("mcmc_nuts", key=jax.random.PRNGKey(0), prewarm=False)
    )


def test_batched_catalog_fit(model, monkeypatch):
    from tengri.inference.catalog_fitter import _CatalogFitterOriginal

    monkeypatch.setattr(_CatalogFitterOriginal, "_run_native_mcmc", _stand_in)
    galaxies = [{"flux_obs": np.full(5, 1e-28), "noise": np.full(5, 1e-29)}] * 2
    catalog = _CatalogFitterOriginal(model, galaxies)
    assert _active_in_backend(lambda: catalog.run("mcmc_nuts", key=jax.random.PRNGKey(0)))


@pytest.mark.parametrize(
    ("method", "engine"),
    [("mcmc_nuts", "run_flat_sampler"), ("mcmc_raytrace", "_run_raytrace")],
)
def test_population_fit(method, engine, monkeypatch):
    from tengri.inference import hierarchical

    owner = hierarchical if engine == "run_flat_sampler" else hierarchical.PopulationFitter
    monkeypatch.setattr(owner, engine, _stand_in)
    population = object.__new__(hierarchical.PopulationFitter)
    population._per_age_defer = False
    population._units_checked = True
    monkeypatch.setattr(population, "_refuse_unknown_kwargs", lambda *a: None)
    monkeypatch.setattr(population, "_refuse_flat_only_channels", lambda *a: None)
    assert _active_in_backend(lambda: population.run(method, key=jax.random.PRNGKey(0)))

# SPDX-License-Identifier: BSD-3-Clause
"""``Fitter`` construction compiles a bounded number of XLA programs.

``Fitter(model, ...)`` with the default ``approx="auto"`` resolves the fit approximation
on a Cue model with a free star-formation history. That runs the nebular shape-drift
probe (#3526): two full forward evaluations of the component chain at build time. The
probe was eager, so every ``jnp`` operation of those two forwards was dispatched as its
own XLA program (about 17 ms each on jax 0.11.1, CPU). It now runs as a jitted kernel.

The count is the funnel ``jax._src.compiler.compile_or_get_cached``, which every ``jit``
and every eager-op dispatch passes through, whether the persistent cache then serves
the executable or not (see ``test_build_compile_budget.py``). The caches are cleared
first, so the count is the cold one a fresh process pays.

Measured on this file's fixture (bare SSP ``fsps_prsc_miles_chabrier``, the Cue recipe,
SDSS ugriz at z = 0.05; jax 0.11.1, CPU; count is the funnel above): 1304 compiles on
the parent commit (aff248c7e), 355 after the probe was jitted, and 277 after the line-IGM
transmission, the line-name lookup and the eline membership were compiled or moved to host
arrays (2026-12-11). The bound is the after-count plus a margin of about 7 %. The quickstart
model on the default SSP shows the same drop in ``jax_log_compiles`` lines: 1066 before,
115 after the probe, 37 after the line-IGM and membership sites.

The guard is a budget, not a target: lower it when another eager evaluation at build
time goes away, and a rise is the regression this file exists to catch.
"""

from __future__ import annotations

import collections
from unittest import mock

import jax
import numpy as np
import pytest

from tests._data_skip import CUE_WEIGHTS, DATA_DIR, requires_cue_weights

pytestmark = pytest.mark.contract

_SSP_PATH = DATA_DIR / "fsps_prsc_miles_chabrier.h5"

#: Cold XLA compiles of ``Fitter(...)`` on the fixture below (measured 277); see the docstring.
FITTER_COMPILE_BUDGET = 297


@pytest.fixture(scope="module")
def _fixture_available():
    if not _SSP_PATH.is_file() or not CUE_WEIGHTS.is_file():
        pytest.skip(f"needs {_SSP_PATH} and {CUE_WEIGHTS}")


def _build_forward():
    from tengri import Fixed, ForwardModel, Observation, Photometry, SEDModel, recipes
    from tengri.components.stellar.sps.dsps_wrapper import load_ssp_data

    ssp = load_ssp_data(str(_SSP_PATH))
    bands = ["sdss_u", "sdss_g", "sdss_r", "sdss_i", "sdss_z"]
    obs = Observation(photometry=Photometry.from_names(bands))
    cfg = recipes.star_forming_photometry()
    cfg["redshift"] = Fixed(0.05)
    sed = SEDModel.build(ssp_data=ssp, observation=obs, **cfg)
    return ForwardModel.build(sed=sed, observation=obs)


def count_fitter_compiles(build):
    """Run ``build()`` on cold caches and return ``(n_compiles, Counter of module names)``."""
    from jax._src import compiler
    from jax._src.lib.mlir import ir

    names: collections.Counter = collections.Counter()
    real = compiler.compile_or_get_cached

    def counting(backend, computation, *args, **kwargs):
        names[ir.StringAttr(computation.operation.attributes["sym_name"]).value] += 1
        return real(backend, computation, *args, **kwargs)

    jax.clear_caches()
    with mock.patch.object(compiler, "compile_or_get_cached", counting):
        build()
    return sum(names.values()), names


@requires_cue_weights
def test_fitter_construction_compiles_within_budget(_fixture_available, monkeypatch, tmp_path):
    from tengri.components.nebular import ionizing_spectrum as ion
    from tengri.inference import Fitter

    # Cue's ionizing table is memoized in-process and on disk; both tiers are cold here,
    # as in test_build_compile_budget.py, so the count does not depend on a warm machine.
    monkeypatch.setattr(ion, "_IONSPEC_TABLE_CACHE", {})
    monkeypatch.setattr(ion, "_ionspec_disk_cache_dir", lambda: tmp_path)
    forward = _build_forward()
    rng = np.random.default_rng(0)
    fnu = np.abs(rng.normal(1.0e-5, 1.0e-6, size=5))
    sigma = 0.1 * fnu

    n, names = count_fitter_compiles(
        lambda: Fitter(forward, data=fnu, noise=sigma, data_type="photometry")
    )
    assert n <= FITTER_COMPILE_BUDGET, (
        f"{n} XLA compiles during Fitter construction against a budget of "
        f"{FITTER_COMPILE_BUDGET}; top modules: {names.most_common(8)}"
    )

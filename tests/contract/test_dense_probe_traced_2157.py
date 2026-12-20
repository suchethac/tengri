# SPDX-License-Identifier: BSD-3-Clause
"""The fused chain runs the dense-mass stability probe the eager entry points run (#2157).

``_shared._stabilize_dense_mass_step`` (#1999) halves a dense-metric step size until a
fixed-key probe of ``STABILITY_PROBE_LENGTH`` trajectories diverges less than half the
time. The eager NUTS, HMC and dynamic HMC entry points call it; ``chain_program.run_chain``,
which the catalog path uses, adapts and samples in one jit and did not. The traced form
must give the same step and the same backoff count as the eager one, run under jit and
vmap, and be wired into ``run_chain`` for dense metrics only.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri.inference.backends.mcmc import _shared, chain_program
from tengri.inference.sampling.families import chain_statics

pytestmark = pytest.mark.contract

_D = 3
#: Unit-Gaussian target. A leapfrog step above 2 is unstable on it; 0.2 is stable.
_STABLE_STEP = 0.2
_UNSTABLE_STEP = 50.0 * _STABLE_STEP


def _ld2(position, data_args):
    """Isotropic Gaussian of standard deviation ``data_args``."""
    return -0.5 * jnp.sum((position / data_args) ** 2)


def _init():
    return jnp.full((_D,), 0.3)


def _cfg(program):
    if program is chain_program.NUTS:
        return chain_program.NUTSConfig(max_doublings=6, use_dense=True, target_accept_rate=0.8)
    return chain_program.HMCConfig(n_leapfrog=8, use_dense=True, target_accept_rate=0.8)


def _eager(program, step):
    """The eager probe on the same target, start and statics."""
    import blackjax

    if program is chain_program.NUTS:
        kernel, init, n = _shared._get_nuts_kernel(), blackjax.nuts.init, 6
    else:
        kernel, init, n = _shared._get_hmc_kernel(), blackjax.hmc.init, 8
    state = init(_init(), lambda p: _ld2(p, 1.0))
    return _shared._stabilize_dense_mass_step(
        kernel, state, _ld2, 1.0, step, jnp.eye(_D), n, sampler_name="test"
    )


@pytest.mark.parametrize("program", [chain_program.NUTS, chain_program.HMC])
@pytest.mark.parametrize("step", [_UNSTABLE_STEP, _STABLE_STEP])
def test_the_traced_probe_matches_the_eager_probe(program, step):
    """Same halved step and same backoff count as ``_stabilize_dense_mass_step``."""
    (traced_step, _), traced_n = chain_program.stabilize_dense_step_traced(
        program, _init(), _ld2, 1.0, (jnp.asarray(step), jnp.eye(_D)), _cfg(program)
    )
    eager_step, eager_n = _eager(program, step)
    assert int(traced_n) == eager_n
    assert float(traced_step) == pytest.approx(float(eager_step), rel=0.0, abs=0.0)
    if step == _UNSTABLE_STEP:
        assert eager_n > 0, "probe setup failed: the 50x step did not diverge"
    else:
        assert eager_n == 0, "probe setup failed: the stable step was halved"


def test_the_traced_probe_runs_under_jit_and_vmap():
    """One compiled probe per galaxy scale; a narrower target needs more halvings."""
    cfg = _cfg(chain_program.NUTS)

    def one(scale):
        (step, _), n = chain_program.stabilize_dense_step_traced(
            chain_program.NUTS,
            _init() * scale,
            _ld2,
            scale,
            (jnp.asarray(_UNSTABLE_STEP), jnp.eye(_D)),
            cfg,
        )
        return step, n

    scales = jnp.asarray([1.0, 0.1])
    steps, counts = jax.jit(jax.vmap(one))(scales)
    for i, scale in enumerate(np.asarray(scales)):
        step_i, n_i = one(float(scale))
        assert float(steps[i]) == float(step_i)
        assert int(counts[i]) == int(n_i)
    assert int(counts[1]) > int(counts[0])


def test_the_probe_is_a_no_op_for_a_diagonal_metric():
    cfg = chain_program.NUTSConfig(max_doublings=6, use_dense=False, target_accept_rate=0.8)
    params = (jnp.asarray(_UNSTABLE_STEP), jnp.ones(_D))
    out, n = chain_program.stabilize_dense_step_traced(
        chain_program.NUTS, _init(), _ld2, 1.0, params, cfg
    )
    assert int(n) == 0
    assert float(out[0]) == _UNSTABLE_STEP


@pytest.mark.parametrize("family", ["nuts", "hmc", "dynamic_hmc"])
@pytest.mark.parametrize("dense", [True, False])
def test_run_chain_applies_the_probe_to_dense_metrics(monkeypatch, family, dense):
    """With every probe made to fail, a dense run_chain step is the adapted step / 2**8.

    A threshold of 0 makes every probe unstable, so the probe halves the maximum number
    of times; the diagonal run must keep the adapted step. The adapted step comes from
    ``adapt_chain`` on the same keys, which shares ``run_chain``'s adaptation body.
    """
    cfg = {"max_num_doublings": 5, "n_leapfrog": 8, "target_accept_rate": 0.8}
    program, adaptation, statics = chain_statics(family, cfg, dense=dense)
    warmup_key = jax.random.PRNGKey(3)
    init_key = None if program.starts_from_warmup else jax.random.PRNGKey(4)
    chain_keys = jax.random.split(jax.random.PRNGKey(5), 4)

    def ld2(position, data_args):  # fresh identity: no jit-cache hit across settings
        return _ld2(position, data_args)

    adapted = chain_program.adapt_chain(
        program, adaptation, _init(), warmup_key, ld2, 1.0, 30, statics
    )[0]
    monkeypatch.setattr(_shared, "STABILITY_PROBE_DIVERGENCE_THRESHOLD", 0.0)
    jax.clear_caches()
    _, params = chain_program.run_chain(
        program, adaptation, _init(), warmup_key, init_key, chain_keys, ld2, 1.0, 30, statics
    )
    jax.clear_caches()
    factor = 2.0**_shared.STABILITY_PROBE_MAX_BACKOFFS if dense else 1.0
    assert float(params[0]) == pytest.approx(float(adapted[0]) / factor, rel=1e-12, abs=0.0)

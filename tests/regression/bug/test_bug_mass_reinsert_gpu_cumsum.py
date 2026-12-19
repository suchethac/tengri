# SPDX-License-Identifier: BSD-3-Clause
"""The profiled-mass reinsertion builds its CDF without a ``cumsum`` primitive.

On CUDA (jax 0.12.1), ``CatalogFitter`` with ``mcmc_nuts``, 8 galaxies and 200 draws
failed in ``reinsert_profiled_mass`` with ``INTERNAL: Scan cumsum is tiled with size 1
along its scan dimension of size 576 without a loop over the scan dimension``; 100 draws
ran. CI has no GPU, so this pins the workaround structurally: the CDF comes from
``lax.associative_scan``, and the draw equals the ``cumsum`` reference on CPU.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri.inference.mass_profile import (
    _REINSERT_QUAD_NODES,
    _log_quadrature_terms,
    _sample_log_mass,
)
from tengri.parameters.priors import Uniform

pytestmark = pytest.mark.regression_bug

_PRIOR = Uniform(8.0, 12.0)
_ARGS = (8.0, 12.0, _PRIOR, 10.0)


def _draw(key, A, a):
    return _sample_log_mass(key, A, a, *_ARGS)


def test_reinsertion_cdf_has_no_cumsum_primitive():
    """The vmapped draw lowers without ``cumsum``, the op XLA's GPU compiler rejected."""
    keys = jax.random.split(jax.random.PRNGKey(0), 1600)
    A = jnp.full((1600,), 50.0)
    a = jnp.full((1600,), 1.0)
    jaxpr = str(jax.make_jaxpr(jax.vmap(_draw))(keys, A, a))
    assert "cumsum" not in jaxpr


def test_draw_matches_the_cumsum_reference():
    """Same inverse-CDF draw as ``jnp.cumsum``, to round-off."""
    keys = jax.random.split(jax.random.PRNGKey(1), 64)
    A = jnp.linspace(1.0, 400.0, 64)
    a = jnp.linspace(-0.5, 2.0, 64)
    got = np.asarray(jax.vmap(_draw)(keys, A, a))

    def reference(key, A, a):
        u_nodes, log_terms = _log_quadrature_terms(
            A, a, 8.0, 12.0, _PRIOR, 10.0, quad_nodes=_REINSERT_QUAD_NODES
        )
        cdf = jnp.cumsum(jax.nn.softmax(log_terms))
        return jnp.interp(jax.random.uniform(key), cdf / cdf[-1], u_nodes) + 10.0

    want = np.asarray(jax.vmap(reference)(keys, A, a))
    np.testing.assert_allclose(got, want, rtol=0.0, atol=1e-12)

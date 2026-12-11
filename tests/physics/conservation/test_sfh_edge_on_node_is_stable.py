# SPDX-License-Identifier: BSD-3-Clause
"""A binned SFH edge that sits on an SSP age node gets a round-off-independent answer (#3749).

The continuity (binned) SFH is piecewise constant, with a step at every bin edge. Its
cloud-in-cell age weights are built on a dense integrand that is refined around the SSP
nodes and has the edges injected as exact knots (``_inject_edge_knots``). A dense node
that lies within the knot bracket of an edge is moved to one side of that bracket. When
the edge is an SSP node (on the synthetic test grid the default 0.1 Gyr edge is the
youngest node; on the real grid it is an interior node), the grid's copy of the node is
only equal to the edge up to round-off, and which side it was moved to depended on the
sign of that round-off: under the same JAX the eager and jitted paths differed, and
across JAX versions the answer moved by up to 10 percent of the youngest node's weight.
The assignment must not depend on the last bit.

These tests check that (a) the age weights and the formed mass do not change when an
on-node edge is moved by a few ulp (the regression for the flip), (b) an edge that is not
on a node is unaffected, (c) a sweep over every edge within 4 ulp of a node, which must
contain a default edge and an interior node, (d) the on-node result equals the limit from
the side the grid assigns (this test fails if the rule is changed to the upper side), and
(e) the float32 mode still works.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri.components.stellar import component as C
from tengri.components.stellar.sfh.nonparametric import DEFAULT_BIN_EDGES_GYR, continuity

pytestmark = pytest.mark.conservation

_T_OBS_GYR = 13.7
# Non-flat ratios so that the step at each edge is visible in the weights.
_RATIOS = {f"ratio_{i}": r for i, r in enumerate((0.6, -0.4, 0.8, -0.5, 0.3, -0.7))}
_DEFAULT_EDGES = [float(e) for e in DEFAULT_BIN_EDGES_GYR]
# Significant SSP nodes: the bound on node weights is stated only above this share of
# the total, where the relative tolerance means something.
_SIGNIFICANT = 1e-6
_REL_TOL = 1e-12
# Formed mass from the trapezoid of the same integrand (a closure quantity, not the
# normalized weights, which sum to one by construction).
_MASS_REL_TOL = 1e-13
# An edge moved away from a node by this relative amount is outside the knot bracket
# (whose half-width is 1e-6), so the grid is not ambiguous there.
_OFF_NODE_REL = 1e-5
# Limit check: the on-node weights must match the edge-above-node limit to this
# absolute tolerance on each node weight.
_LIMIT_ABS_TOL = 1e-6


def _ssp_ages_yr(ssp):
    return 10.0 ** (jnp.asarray(ssp.ssp_lg_age_gyr) + 9.0)


def _weights(ssp, edges_gyr, *, jitted: bool):
    """Age weights and formed mass of a continuity SFH on ``edges_gyr`` [Gyr], built as the
    batched and per-galaxy paths build them: ``_cic_integrand`` then ``_age_weights_cic``."""
    ages = _ssp_ages_yr(ssp)

    def run(edges):
        kw = dict(_RATIOS, log_total_mass=10.0, bin_edges_gyr=edges)
        age, sfr = C._cic_integrand(ages, continuity, kw, continuity, None, _T_OBS_GYR)
        return C._age_weights_cic(age, sfr, ages, _T_OBS_GYR)

    edges = jnp.asarray(edges_gyr)
    w, mass = jax.jit(run)(edges) if jitted else run(edges)
    return np.asarray(w), float(mass)


def _shift_ulp(x: float, k: int) -> float:
    """``x`` moved by ``k`` float64 ulp (toward +inf for k > 0)."""
    y = float(x)
    for _ in range(abs(k)):
        y = float(np.nextafter(y, np.inf if k > 0 else -np.inf))
    return y


def _ladder(base, edge, new):
    return sorted((set(base) - {edge}) | {new})


def _assert_invariant(ssp, base, edge, *, jitted):
    """Weights and formed mass with ``edge`` moved by -2, -1, +1, +2 ulp are unchanged."""
    ref, mass_ref = _weights(ssp, sorted(base), jitted=jitted)
    significant = ref > _SIGNIFICANT
    for k in (-2, -1, 1, 2):
        moved = _ladder(base, edge, _shift_ulp(edge, k))
        out, mass = _weights(ssp, moved, jitted=jitted)
        rel = np.abs(out[significant] / ref[significant] - 1.0)
        assert rel.max() <= _REL_TOL, (
            f"edge {edge!r} moved by {k:+d} ulp changes a node weight by {rel.max():.3e} "
            f"relative (jitted={jitted})"
        )
        assert abs(mass / mass_ref - 1.0) <= _MASS_REL_TOL, (
            f"edge {edge!r} moved by {k:+d} ulp changes the formed mass by "
            f"{abs(mass / mass_ref - 1.0):.3e} relative (jitted={jitted})"
        )


def _near_node_edges(ssp, candidates, ulps: int = 4):
    """Candidate edges [Gyr] within ``ulps`` float64 ulp of an SSP node in years."""
    nodes_yr = np.asarray(_ssp_ages_yr(ssp))
    out = []
    for e in candidates:
        e_yr = float(e) * 1e9
        if np.min(np.abs(nodes_yr - e_yr)) <= ulps * np.spacing(e_yr):
            out.append(float(e))
    return out


@pytest.mark.parametrize("jitted", [False, True], ids=["eager", "jit"])
def test_on_node_default_edge_is_invariant_to_ulp_perturbation(synthetic_ssp, jitted):
    """The default 0.1 Gyr edge is the youngest SSP node of the synthetic grid; moving it
    by a few ulp must not move any significant node weight or the formed mass. RED before
    the fix under JAX 0.12.1 (jit) and under JAX 0.11.1 (a 1 ulp move flips the side)."""
    _assert_invariant(synthetic_ssp, _DEFAULT_EDGES, 0.1, jitted=jitted)


@pytest.mark.parametrize("jitted", [False, True], ids=["eager", "jit"])
def test_edge_off_the_nodes_is_invariant_to_ulp_perturbation(synthetic_ssp, jitted):
    """Control: an edge 3 percent off the default 0.1 Gyr node is unaffected by ulp moves
    (passes before and after the fix)."""
    off = 0.1 * 1.03
    base = _ladder(_DEFAULT_EDGES, 0.1, off)
    _assert_invariant(synthetic_ssp, base, off, jitted=jitted)


def test_sweep_of_edges_within_four_ulp_of_a_node_is_invariant(synthetic_ssp):
    """Every edge within 4 ulp of an SSP node is stable, with the nodes taken as edges.

    The sweep must reach a default edge by name (0.1 Gyr, the youngest node of this grid)
    and at least one interior node (not the youngest), so it cannot pass by testing only
    nodes at the grid ends."""
    node_gyr = [float(10.0 ** (lg)) for lg in np.asarray(synthetic_ssp.ssp_lg_age_gyr)]
    default_hits = _near_node_edges(synthetic_ssp, _DEFAULT_EDGES[1:-1])
    assert 0.1 in default_hits, "the default 0.1 Gyr edge is no longer within 4 ulp of a node"
    swept = _near_node_edges(synthetic_ssp, node_gyr)
    interior = [e for e in swept if e > min(node_gyr) * (1.0 + 1e-9)]
    assert interior, "no interior node was swept; the sweep would test only the youngest node"
    for edge in sorted(set(default_hits) | set(swept)):
        base = sorted(set(_DEFAULT_EDGES) | {edge})
        _assert_invariant(synthetic_ssp, base, edge, jitted=True)


@pytest.mark.parametrize("jitted", [False, True], ids=["eager", "jit"])
def test_on_node_result_is_the_limit_from_the_side_the_grid_assigns(synthetic_ssp, jitted):
    """The on-node weights equal the weights with the edge moved just above the node.

    The grid's rule places an on-node edge below the edge (the lower side), so the on-node
    answer must match the limit with the edge moved to 0.1 * (1 + 1e-5), outside the 1e-6
    knot bracket, to 1e-6 absolute on each node weight. The upper-side rule would match
    the edge-below limit instead, which differs by about 9e-4 (10 percent of the youngest
    node's weight) on this grid; that is the margin this test pins."""
    on, _ = _weights(synthetic_ssp, _DEFAULT_EDGES, jitted=jitted)
    above = [*_DEFAULT_EDGES[:2], 0.1 * (1.0 + _OFF_NODE_REL), *_DEFAULT_EDGES[3:]]
    limit_above, _ = _weights(synthetic_ssp, above, jitted=jitted)
    assert np.max(np.abs(on - limit_above)) <= _LIMIT_ABS_TOL


def test_float32_on_node_weights_match_float64(synthetic_ssp):
    """The float32 arm builds every input inside ``jax.enable_x64(False)``, as the repo's
    other float32 tests do. The on-node weights agree with float64 to 1e-5 absolute, and
    the bracket is the fixed 1e-6 relative width (about 8 float32 eps)."""
    ref, _ = _weights(synthetic_ssp, _DEFAULT_EDGES, jitted=True)
    with jax.enable_x64(False):
        ages32 = jnp.asarray(10.0 ** (np.asarray(synthetic_ssp.ssp_lg_age_gyr) + 9.0), jnp.float32)
        kw = {k: jnp.asarray(v, jnp.float32) for k, v in _RATIOS.items()}
        kw.update(
            log_total_mass=jnp.asarray(10.0, jnp.float32),
            bin_edges_gyr=jnp.asarray(_DEFAULT_EDGES, jnp.float32),
        )
        age, sfr = C._cic_integrand(ages32, continuity, kw, continuity, None, _T_OBS_GYR)
        w32 = np.asarray(C._age_weights_cic(age, sfr, ages32, _T_OBS_GYR)[0], dtype=float)
    assert np.all(np.isfinite(w32))
    assert np.max(np.abs(w32 - ref)) <= 1e-5

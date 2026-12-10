"""A binned SFH edge that sits on an SSP age node gets a round-off-independent answer (#3749).

The continuity (binned) SFH is piecewise constant, with a step at every bin edge. Its
cloud-in-cell age weights are built on a dense integrand that is refined around the SSP
nodes and has the edges injected as exact knots (``_inject_edge_knots``). A dense node
that lies within the knot bracket of an edge is moved to one side of that bracket. When
the edge is an SSP node (the default 0.1 Gyr edge is the log-age 8 node), the grid's copy
of the node is only equal to the edge up to round-off, and which side it was moved to
depended on the sign of that round-off: under the same JAX the eager and jitted paths
differed, and across JAX versions the answer moved by up to 17 percent in the node-0
weight. The assignment must not depend on the last bit.

These tests check that (a) the age weights do not change when the on-node edge is moved
by a few ulp, (b) an edge that is not on a node is unaffected, (c) every edge within a few
ulp of a node in a sweep is stable, (d) the on-node result equals the limit from the
side the grid assigns, and (e) the float32 mode still works.

Conservation: the weights sum to one, so the SSP age weights carry the whole formed mass.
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
_SUM_TOL = 1e-13
# An edge moved away from a node by this relative amount is outside the knot bracket
# (whose half-width is 1e-6), so the grid is not ambiguous there.
_OFF_NODE_REL = 1e-5


def _ssp_ages_yr(ssp):
    return 10.0 ** (jnp.asarray(ssp.ssp_lg_age_gyr) + 9.0)


def _weights(ssp, edges_gyr, *, jitted: bool):
    """SSP age weights of a continuity SFH on ``edges_gyr`` [Gyr], as the batched and
    per-galaxy paths build them: ``_cic_integrand`` then ``_age_weights_cic``."""
    ages = _ssp_ages_yr(ssp)

    def run(edges):
        kw = dict(_RATIOS, log_total_mass=10.0, bin_edges_gyr=edges)
        age, sfr = C._cic_integrand(ages, continuity, kw, continuity, None, _T_OBS_GYR)
        return C._age_weights_cic(age, sfr, ages, _T_OBS_GYR)[0]

    edges = jnp.asarray(edges_gyr)
    return np.asarray(jax.jit(run)(edges) if jitted else run(edges))


def _shift_ulp(x: float, k: int) -> float:
    """``x`` moved by ``k`` float64 ulp (toward +inf for k > 0)."""
    y = float(x)
    for _ in range(abs(k)):
        y = float(np.nextafter(y, np.inf if k > 0 else -np.inf))
    return y


def _ladder(base, edge, new):
    return sorted((set(base) - {edge}) | {new})


def _assert_invariant(ssp, base, edge, *, jitted):
    """Weights with ``edge`` moved by -2, -1, +1, +2 ulp agree with the unmoved ones."""
    ref = _weights(ssp, sorted(base), jitted=jitted)
    significant = ref > _SIGNIFICANT
    for k in (-2, -1, 1, 2):
        moved = _ladder(base, edge, _shift_ulp(edge, k))
        out = _weights(ssp, moved, jitted=jitted)
        rel = np.abs(out[significant] / ref[significant] - 1.0)
        assert rel.max() <= _REL_TOL, (
            f"edge {edge!r} moved by {k:+d} ulp changes a node weight by {rel.max():.3e} "
            f"relative (jitted={jitted})"
        )
        assert abs(out.sum() - ref.sum()) <= _SUM_TOL
        assert abs(out.sum() - 1.0) <= _SUM_TOL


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
    """The default 0.1 Gyr edge is the log-age 8 node; moving it by a few ulp must not
    move any significant node weight. RED before the fix under JAX 0.12.1 (eager against
    jit) and under JAX 0.11.1 (a 1 ulp move flips the side the node is moved to)."""
    _assert_invariant(synthetic_ssp, _DEFAULT_EDGES, 0.1, jitted=jitted)


@pytest.mark.parametrize("jitted", [False, True], ids=["eager", "jit"])
def test_edge_off_the_nodes_is_invariant_to_ulp_perturbation(synthetic_ssp, jitted):
    """Control: an edge 3 percent off the default 0.1 Gyr node is unaffected by ulp moves
    (passes before and after the fix)."""
    off = 0.1 * 1.03
    base = _ladder(_DEFAULT_EDGES, 0.1, off)
    _assert_invariant(synthetic_ssp, base, off, jitted=jitted)


def test_sweep_of_edges_within_four_ulp_of_a_node_is_invariant(synthetic_ssp):
    """Every edge within 4 ulp of an SSP node is stable: default edges, and every node
    age taken as an edge. The default list must contain at least one such edge, so the
    sweep cannot pass vacuously."""
    node_gyr = [float(10.0 ** (lg)) for lg in np.asarray(synthetic_ssp.ssp_lg_age_gyr)]
    default_hits = _near_node_edges(synthetic_ssp, _DEFAULT_EDGES[1:-1])
    assert default_hits, "no default continuity edge lies within 4 ulp of an SSP node"
    swept = _near_node_edges(synthetic_ssp, node_gyr)
    assert swept
    for edge in sorted(set(default_hits) | set(swept)):
        base = sorted(set(_DEFAULT_EDGES) | {edge})
        _assert_invariant(synthetic_ssp, base, edge, jitted=True)


@pytest.mark.parametrize("jitted", [False, True], ids=["eager", "jit"])
def test_on_node_result_is_the_limit_from_the_side_the_grid_assigns(synthetic_ssp, jitted):
    """The on-node weights equal the weights with the edge moved just above the node.

    Moving the edge off the node by a relative 1e-5 on each side (outside the 1e-6 knot
    bracket) gives two limits. The grid's off-node answer is continuous from above: the
    edge above the node keeps the node on its lower side, and the on-node answer must
    match it to round-off (1e-6 absolute on each node weight). Before the fix the jitted
    on-node answer matched the edge-below limit instead, which differs by 9e-4 (10 percent
    of the node-0 weight) and is further from the dense reference."""
    on = _weights(synthetic_ssp, _DEFAULT_EDGES, jitted=jitted)
    above = [*_DEFAULT_EDGES[:2], 0.1 * (1.0 + _OFF_NODE_REL), *_DEFAULT_EDGES[3:]]
    limit_above = _weights(synthetic_ssp, above, jitted=jitted)
    assert np.max(np.abs(on - limit_above)) <= 1e-6


def test_float32_on_node_weights_are_finite_and_match_float64(synthetic_ssp):
    """The threshold is relative to the edge, so the float32 grid (ulp 1.2e-7) still
    brackets the on-node copy and gives weights that agree with float64 to 1e-5."""
    ref = _weights(synthetic_ssp, _DEFAULT_EDGES, jitted=True)
    with jax.enable_x64(False):
        ages32 = _ssp_ages_yr(synthetic_ssp).astype(jnp.float32)
        kw = dict(
            {k: jnp.float32(v) for k, v in _RATIOS.items()},
            log_total_mass=jnp.float32(10.0),
            bin_edges_gyr=jnp.asarray(_DEFAULT_EDGES, dtype=jnp.float32),
        )
        age, sfr = C._cic_integrand(ages32, continuity, kw, continuity, None, _T_OBS_GYR)
        w32 = np.asarray(C._age_weights_cic(age, sfr, ages32, _T_OBS_GYR)[0], dtype=float)
    assert np.all(np.isfinite(w32))
    assert abs(w32.sum() - 1.0) <= 1e-6
    assert np.max(np.abs(w32 - ref)) <= 1e-5

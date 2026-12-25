# SPDX-License-Identifier: BSD-3-Clause
"""Contract: the WavePrecomp dust energy-balance LUT matches the exact path.

Enabling dust IR re-emission under ``approx=WavePrecomp()`` used to drag the
full-wavelength stellar cube back into every evaluation (it feeds ``L_ir``),
costing ~40x. The model now precomputes the bolometric absorbed luminosity on a
``(tau_bc, tau_diff)`` grid (``energy_balance_precompute``) and contracts it with
the runtime DSPS weights — no per-call spectral cube. The spectral integral is
exact at the grid nodes, so the only approximation is the smooth interpolation in
optical depth; the projected photometry must therefore track the exact full-wave
energy balance to well within the WavePrecomp approximation budget.

CI-runnable on the synthetic wide SSP (no ``data/`` grids needed).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri import (
    DEFAULT,
    Fixed,
    Observation,
    Photometry,
    SEDModel,
    Uniform,
    WavePrecomp,
    builders,
)
from tengri.components.dust.energy_balance_precompute import (
    EnergyBalanceLUT,
    lut_l_absorbed_stellar,
)
from tengri.observation.photometry import FilterCurve
from tengri.profiling import compiled_flops

pytestmark = pytest.mark.contract


def _tophat(center: float, frac: float = 0.16, n: int = 40) -> FilterCurve:
    wave = jnp.linspace(center * (1.0 - frac), center * (1.0 + frac), n)
    trans = jnp.sin(jnp.linspace(0.0, jnp.pi, n)) * 0.6
    return FilterCurve(wave=wave, trans=trans, name=f"b{int(center)}")


def _obs() -> Observation:
    # Optical bands probe the absorbed (energy-balance) light; the far-IR band
    # (100 um) is where the re-emitted dust luminosity lands, so it is the band
    # that actually exercises L_ir.
    centers = (3500.0, 4800.0, 6200.0, 9000.0, 1.0e6)
    return Observation(photometry=Photometry(filters=tuple(_tophat(c) for c in centers)))


def _build(ssp, approx):
    return SEDModel.build(
        ssp_data=ssp,
        observation=_obs(),
        approx=approx,
        sfh=builders.sfh.tsnorm(all_params=Fixed(DEFAULT)),
        dust_attenuation=builders.dust.two_component(
            all_params=Fixed(DEFAULT),
            law="calzetti",
            tau_bc=Uniform(0.0, 1.0),
        ),
        dust_emission=builders.dust.emission.modified_blackbody(all_params=Fixed(DEFAULT)),
        neb=builders.neb.none(),
        redshift=Fixed(0.05),
    )


def test_eb_lut_engages_and_matches_exact(synthetic_ssp_wide):
    """WavePrecomp+IR-emission engages the LUT and tracks the exact energy balance."""
    ssp = synthetic_ssp_wide
    m_lut = _build(ssp, WavePrecomp())
    m_exact = _build(ssp, None)

    # The LUT is precomputed at construction for this (fixed-shape) config.
    assert getattr(m_lut, "_energy_balance_lut_cache", None) is not None

    f_lut = jax.jit(m_lut.predict_photometry)
    f_exact = jax.jit(m_exact.predict_photometry)
    base = m_lut.spec.sample(jax.random.PRNGKey(0))

    worst = 0.0
    for tau in np.linspace(0.0, 1.0, 9):
        p = dict(base)
        p["dust_tau_bc"] = jnp.asarray(float(tau))
        a = np.asarray(f_lut(p))
        b = np.asarray(f_exact(p))
        worst = max(worst, float(np.abs(a - b).max() / np.abs(b).max()))
    # WavePrecomp's own dust-attenuation approximation already sits near ~1%; the
    # energy-balance LUT must not blow past that budget across the tau range.
    assert worst < 0.02, f"EB-LUT vs exact drifted {worst:.3%} (> 2%)"


def test_eb_lut_gradient_is_finite(synthetic_ssp_wide):
    """L_ir flows through the LUT differentiably (the fit path needs gradients)."""
    ssp = synthetic_ssp_wide
    m = _build(ssp, WavePrecomp())
    p = m.spec.sample(jax.random.PRNGKey(2))
    g = jax.jit(jax.grad(lambda q: jnp.sum(m.predict_photometry(q))))(p)
    assert np.all(np.isfinite(np.asarray(g["dust_tau_bc"])))
    assert np.any(np.asarray(g["dust_tau_bc"]) != 0.0), (
        "`np.asarray(g['dust_tau_bc'])` is identically zero — finite is not enough, "
        "a value that has collapsed to zero is as unusable as a NaN one (#2100)"
    )


# ── the interpolation only ever needs four nodes per axis ─────────────────
#
# The cubic read on (tau_bc, tau_diff) touches 4 x 4 nodes of ``G``.
# A *dense* weight vector — zero everywhere except at four nodes per axis —
# would contract the whole optical-depth grid instead: on the shipped
# (15, 93, 24, 24) LUT that is 803,520 multiply-adds to use 22,320 of them.
#
# The dense form was chosen to keep XLA from constant-folding a gather. A
# ``dynamic_slice`` on traced indices cannot be constant-folded, so the
# nodes can be sliced out directly — same arithmetic, 36x less of it.


def _dense_weight_vector_reference(lut, joint_weights, mass_scale, tau_bc, tau_diff):
    """The dense contraction the sparse bracket replaces, written out independently.

    Kept here — rather than imported — so the parity check compares two
    implementations of the cubic read, not one implementation against
    itself.
    """

    def weights(grid, x):
        # Lagrange's formula on the four nodes around x, written over the whole axis:
        # w_j = prod_{m != j} (x - g_m) / (g_j - g_m), with j and m in the stencil.
        n = grid.shape[0]
        x = jnp.clip(x, grid[0], grid[-1])  # hold the edge value beyond the grid (#3611)
        first = jnp.clip(jnp.searchsorted(grid, x, side="right") - 2, 0, n - 4)
        used = (jnp.arange(n) >= first) & (jnp.arange(n) < first + 4)
        pair = used & ~jnp.eye(n, dtype=bool)
        gap = jnp.where(pair, grid[:, None] - grid[None, :], 1.0)
        factors = jnp.where(pair, (x - grid[None, :]) / gap, 1.0)
        return jnp.where(used, jnp.prod(factors, axis=1), 0.0)

    g_interp = jnp.einsum(
        "maij,i,j->ma",
        lut.G,
        weights(lut.tau_bc_grid, tau_bc),
        weights(lut.tau_diff_grid, tau_diff),
    )
    return mass_scale * jnp.sum(joint_weights * (lut.B - g_interp))


def _synthetic_lut(n_met=4, n_age=7, n_bc=24, n_diff=24):
    rng = np.random.default_rng(11)
    return EnergyBalanceLUT(
        B=jnp.asarray(rng.random((n_met, n_age))),
        G=jnp.asarray(rng.random((n_met, n_age, n_bc, n_diff))),
        tau_bc_grid=jnp.linspace(0.0, 4.0, n_bc),
        tau_diff_grid=jnp.sort(jnp.asarray([0.0, *3.0 * rng.random(n_diff - 2), 3.0])),
    )


def _lut_args(lut):
    rng = np.random.default_rng(3)
    joint_weights = jnp.asarray(rng.random(lut.B.shape))
    return joint_weights, jnp.asarray(1.234e40)


# node, midpoint, both edges, and outside the grid on either side. Beyond the
# grid both forms hold the edge node's value (#3611), so the sparse bracket
# must agree with the dense contraction there too.
@pytest.mark.parametrize(
    "tau_bc,tau_diff",
    [
        (4.0 * 7 / 23, 3.0),  # exactly on a node
        (0.5 * (4.0 * 7 / 23 + 4.0 * 8 / 23), 1.0),  # between nodes
        (0.0, 0.0),  # lower edge
        (4.0, 3.0),  # upper edge
        (-0.05, 0.5),  # just below the grid
        (-9.0, 0.5),  # far below: held at the lower edge
        (99.0, 0.5),  # far above: held at the upper edge
        (1.8, 1.0),  # the DESI corner
    ],
)
def test_sparse_bracket_matches_the_dense_weight_vector(tau_bc, tau_diff):
    """The sliced read is an identity on the dense contraction, not an approximation."""
    lut = _synthetic_lut()
    joint_weights, mass_scale = _lut_args(lut)
    args = (joint_weights, mass_scale, jnp.asarray(tau_bc), jnp.asarray(tau_diff))

    got = lut_l_absorbed_stellar(lut, *args)
    want = _dense_weight_vector_reference(lut, *args)

    np.testing.assert_allclose(np.asarray(got), np.asarray(want), rtol=1e-13, atol=0.0)


def test_sparse_bracket_gradient_matches_the_dense_weight_vector():
    lut = _synthetic_lut()
    joint_weights, mass_scale = _lut_args(lut)

    def sparse(tb, td):
        return lut_l_absorbed_stellar(lut, joint_weights, mass_scale, tb, td)

    def dense(tb, td):
        return _dense_weight_vector_reference(lut, joint_weights, mass_scale, tb, td)

    for tau_bc, tau_diff in [(1.8, 1.0), (2.5, 1.2), (0.05, 0.05)]:
        args = (jnp.asarray(tau_bc), jnp.asarray(tau_diff))
        got = jax.grad(sparse, argnums=(0, 1))(*args)
        want = jax.grad(dense, argnums=(0, 1))(*args)
        assert np.all(np.isfinite(np.asarray(got)))
        assert np.any(np.asarray(got) != 0.0), (
            "`np.asarray(got)` is identically zero — finite is not enough, "
            "a value that has collapsed to zero is as unusable as a NaN one (#2100)"
        )
        np.testing.assert_allclose(np.asarray(got), np.asarray(want), rtol=1e-9, atol=0.0)


def test_interpolation_does_not_contract_the_whole_optical_depth_grid():
    """The LUT must cost the 4 x 4 nodes it reads, not every node.

    Compares the shipped kernel's compiled FLOPs against the dense contraction's
    on the *same* LUT, so the bound cannot go stale as grids change — and so a
    revert to the dense form fails this outright rather than merely getting
    slower.
    """
    lut = _synthetic_lut(n_bc=32, n_diff=32)  # 1024 nodes; the cubic read needs 16
    joint_weights, mass_scale = _lut_args(lut)
    args = (jnp.asarray(1.8), jnp.asarray(1.0))

    def flops(fn):
        return compiled_flops(lambda tb, td: fn(lut, joint_weights, mass_scale, tb, td), *args)

    sparse = flops(lut_l_absorbed_stellar)
    dense = flops(_dense_weight_vector_reference)

    # 16 nodes of 1024 -> the sparse form should be far below the dense one.
    # A 5x margin is far looser than the ~64x of the node count, so this fails
    # only on a genuine regression, not on XLA accounting drift.
    assert sparse < dense / 5, (
        f"the optical-depth grid is being contracted whole: {sparse:,.0f} FLOPs "
        f"vs {dense:,.0f} for the dense form (expected roughly dense * 16/1024)"
    )

# SPDX-License-Identifier: BSD-3-Clause
"""Regression: the SKIRTOR disc steps at the torus edge instead of blending (#4093).

One PCHIP in cos i used to blend a dust-free record with an obscured one between the
library's last dust-free inclination node and the torus edge. The disc now follows the
dust-free anisotropy trend up to i = 90 deg - oa (cos_inc = sin(oa)) and drops only
there; values at library nodes are unchanged and the edge node (cos_inc == sin(oa)) stays
obscured.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

pytestmark = pytest.mark.regression_bug


@pytest.fixture
def _skirtor_grid():
    from tengri.components.agn.skirtor import _load_raw_disk_dust_grid

    if _load_raw_disk_dust_grid() is None:
        pytest.skip("raw SKIRTOR disk/dust grid not available")


def _grid():
    from tengri.components.agn.skirtor import _load_raw_disk_dust_grid

    grid = _load_raw_disk_dust_grid()
    assert grid is not None, "raw SKIRTOR disk/dust grid not available"
    return grid


def _node_value(axis, target):
    """Snap *target* to the nearest node of *axis* (guaranteed to be a real node)."""
    return float(axis[int(np.argmin(np.abs(np.asarray(axis) - target)))])


def _base_nodes(grid, has_radius):
    """Node values for tau, p, q, [R] snapped to the grid axes."""
    axes = grid.axes
    tau_node = _node_value(axes[0], 7.0)
    p_node = _node_value(axes[1], 1.0)
    q_node = _node_value(axes[2], 1.0)
    r_node = _node_value(axes[4], 20.0) if has_radius else None
    return tau_node, p_node, q_node, r_node


def _base_kw(tau_node, p_node, q_node, oa_node, r_node, has_radius):
    kw = dict(
        agn_tau_skirtor=tau_node,
        agn_p_skirtor=p_node,
        agn_q_skirtor=q_node,
        agn_oa_skirtor=oa_node,
    )
    if has_radius:
        kw["agn_radius_ratio"] = r_node
    else:
        kw["agn_radius_ratio"] = 20.0
    return kw


def _norm_at(norm, axes, point):
    from tengri.components.agn.skirtor import interp_nd_pchip

    return float(interp_nd_pchip(norm, axes, tuple(point)))


def _point(axes, tau_node, p_node, q_node, oa_node, r_node, has_radius, cos_inc):
    p = [tau_node, p_node, q_node, oa_node]
    if has_radius:
        p.append(r_node)
    p.append(cos_inc)
    return tuple(p)


@pytest.mark.usefixtures("_skirtor_grid")
def test_dust_free_sightlines_follow_anisotropy_law():
    """Between nodes, on dust-free sightlines the disc follows law(mu) up to the edge.

    For oa = 40 (edge at 50 deg) the physical disc ratio disc(i)/disc(0) at 5000 A,
    normalized by its value at i = 40 deg, equals law(i)/law(40) within 0.9 % for
    i = 42.5, 45, 47.5, 49.9 deg (all dust-free). The stored ``incl_native`` is converted
    to the physical scale with the stored inclination norm read off the grid, so the
    norm(0)/norm(i) factor does not masquerade as an anisotropy trend.
    """
    from tengri.components.agn.blocks import resolve_agn_block
    from tengri.components.agn.skirtor import (
        _disc_anisotropy,
        skirtor_disc_dust_ratio,
    )

    grid = _grid()
    disk, dust, _wave_grid, axes, norm, disc_clear, disc_blocked = grid
    del disk, dust, disc_clear, disc_blocked  # the function under test reads the grid itself
    cos_inc_axis = axes[-1]
    oa_axis = axes[3]
    has_radius = len(axes) == 6

    tau_node, p_node, q_node, r_node = _base_nodes(grid, has_radius)
    oa_node = _node_value(oa_axis, 40.0)
    base = _base_kw(tau_node, p_node, q_node, oa_node, r_node, has_radius)

    norm_0 = _norm_at(
        norm, axes, _point(axes, tau_node, p_node, q_node, oa_node, r_node, has_radius, 1.0)
    )
    mu_40 = float(np.cos(np.radians(40.0)))
    norm_40 = _norm_at(
        norm, axes, _point(axes, tau_node, p_node, q_node, oa_node, r_node, has_radius, mu_40)
    )
    law_40 = float(_disc_anisotropy(jnp.asarray(mu_40)))

    wave = jnp.array([5000.0])
    disc = resolve_agn_block("disc", "multicolor")(wave, agn_log_lbol=12.0)
    ext = jnp.ones_like(wave)

    phys = {}
    for i_deg in (40.0, 42.5, 45.0, 47.5, 49.9):
        mu = float(np.cos(np.radians(i_deg)))
        tie = skirtor_disc_dust_ratio(
            wave, disc, ext, agn_cos_inc=mu, incl_wave=jnp.array([5000.0]), **base
        )
        incl = float(np.asarray(tie.incl_ratio)[0])
        norm_i = _norm_at(
            norm, axes, _point(axes, tau_node, p_node, q_node, oa_node, r_node, has_radius, mu)
        )
        phys[i_deg] = incl * norm_i / norm_0

    phys_40 = phys[40.0]
    for i_deg in (42.5, 45.0, 47.5, 49.9):
        mu = float(np.cos(np.radians(i_deg)))
        measured = phys[i_deg] / phys_40
        expected = float(_disc_anisotropy(jnp.asarray(mu))) / law_40
        assert measured == pytest.approx(expected, rel=9e-3), (
            "dust-free disc must follow the anisotropy law up to the torus edge: "
            f"i={i_deg} deg, oa=40 deg: {measured:.4f} vs law ratio {expected:.4f}"
        )


@pytest.mark.usefixtures("_skirtor_grid")
@pytest.mark.parametrize("oa_deg", [20.0, 40.0, 60.0])
def test_node_exact_at_every_inclination_node(oa_deg):
    """At every inclination node, incl_native equals disk[node]/disk[face-on] from the grid.

    The face-on disc is the last cos_inc node (mu = 1); only wavelengths where it is
    positive are compared. rtol 1e-10 (node-exact PCHIP). The record at the edge node is
    obscured, so this covers dust-free and obscured nodes alike.
    """
    from tengri.components.agn.blocks import resolve_agn_block
    from tengri.components.agn.skirtor import skirtor_disc_dust_ratio

    grid = _grid()
    disk, dust, wave_grid, axes, norm, disc_clear, disc_blocked = grid
    del dust, norm, disc_clear, disc_blocked
    cos_inc_axis = axes[-1]
    oa_axis = axes[3]
    has_radius = len(axes) == 6

    tau_node, p_node, q_node, r_node = _base_nodes(grid, has_radius)
    oa_node = _node_value(oa_axis, oa_deg)
    base = _base_kw(tau_node, p_node, q_node, oa_node, r_node, has_radius)

    tau_i = int(np.argmin(np.abs(np.asarray(axes[0]) - tau_node)))
    p_i = int(np.argmin(np.abs(np.asarray(axes[1]) - p_node)))
    q_i = int(np.argmin(np.abs(np.asarray(axes[2]) - q_node)))
    oa_i = int(np.argmin(np.abs(np.asarray(oa_axis) - oa_node)))
    r_i = int(np.argmin(np.abs(np.asarray(axes[4]) - r_node))) if has_radius else None
    base_idx = [tau_i, p_i, q_i, oa_i]
    if has_radius:
        base_idx.append(r_i)

    w_idx = int(np.argmin(np.abs(np.asarray(wave_grid) - 5000.0)))
    faceon_disk = float(disk[tuple([*base_idx, -1, w_idx])])
    if faceon_disk <= 0.0:
        pytest.skip("face-on disc not positive at 5000 A for this grid")

    wave = jnp.array([float(wave_grid[w_idx])])
    disc = resolve_agn_block("disc", "multicolor")(wave, agn_log_lbol=12.0)
    ext = jnp.ones_like(wave)

    for mu_idx in range(cos_inc_axis.shape[0]):
        mu = float(cos_inc_axis[mu_idx])
        tie = skirtor_disc_dust_ratio(wave, disc, ext, agn_cos_inc=mu, **base)
        actual = float(np.asarray(tie.incl_native)[w_idx])
        expected = float(disk[tuple([*base_idx, mu_idx, w_idx])]) / faceon_disk
        assert actual == pytest.approx(expected, rel=1e-10), (
            "incl_native must be node-exact (unchanged at library nodes): "
            f"oa={oa_deg} deg, cos_inc={mu:.6f}: {actual:.6e} vs {expected:.6e}"
        )


@pytest.mark.usefixtures("_skirtor_grid")
def test_step_at_torus_edge():
    """Just below vs just above the edge (oa = 40, edge at 50 deg) the disc drops > 3x.

    At exactly cos_inc = sin(oa) the value equals the obscured node value.
    """
    from tengri.components.agn.blocks import resolve_agn_block
    from tengri.components.agn.skirtor import skirtor_disc_dust_ratio

    grid = _grid()
    disk, dust, wave_grid, axes, norm, disc_clear, disc_blocked = grid
    del disk, dust, norm, disc_clear, disc_blocked
    cos_inc_axis = axes[-1]
    oa_axis = axes[3]
    has_radius = len(axes) == 6

    tau_node, p_node, q_node, r_node = _base_nodes(grid, has_radius)
    oa_node = _node_value(oa_axis, 40.0)
    base = _base_kw(tau_node, p_node, q_node, oa_node, r_node, has_radius)

    wave = jnp.array([5000.0])
    disc = resolve_agn_block("disc", "multicolor")(wave, agn_log_lbol=12.0)
    ext = jnp.ones_like(wave)
    w_idx = int(np.argmin(np.abs(np.asarray(wave_grid) - 5000.0)))

    def incl_at(mu_deg):
        mu = float(np.cos(np.radians(mu_deg)))
        tie = skirtor_disc_dust_ratio(wave, disc, ext, agn_cos_inc=mu, **base)
        return float(np.asarray(tie.incl_native)[w_idx])

    below = incl_at(49.99)
    above = incl_at(50.01)
    assert below / above > 3.0, (
        "the disc must drop across the torus edge (oa=40 deg): "
        f"i=49.99 deg {below:.4e} vs i=50.01 deg {above:.4e}"
    )

    # Exactly at the edge cos_inc = sin(oa): the value equals the obscured node value.
    mu_edge = float(np.sin(np.radians(oa_node)))
    tie_edge = skirtor_disc_dust_ratio(wave, disc, ext, agn_cos_inc=mu_edge, **base)
    edge_value = float(np.asarray(tie_edge.incl_native)[w_idx])
    mu_nodes = np.asarray(cos_inc_axis)
    obscured = mu_nodes[mu_nodes <= mu_edge + 1e-9]
    mu_obs = float(obscured[-1])
    tie_obs = skirtor_disc_dust_ratio(wave, disc, ext, agn_cos_inc=mu_obs, **base)
    obs_value = float(np.asarray(tie_obs.incl_native)[w_idx])
    assert edge_value == pytest.approx(obs_value, rel=1e-6), (
        "at the edge cos_inc = sin(oa) the disc must equal the obscured node value: "
        f"{edge_value:.4e} vs {obs_value:.4e}"
    )


@pytest.mark.usefixtures("_skirtor_grid")
def test_opening_angle_between_nodes():
    """oa = 45 deg (edge at 45 deg): i = 44 deg follows the law, i = 46 deg is obscured.

    i = 44 deg is dust-free: physical disc ratio relative to face-on equals law(mu)
    within 0.9 %. i = 46 deg is obscured and lies below half the law value.
    """
    from tengri.components.agn.blocks import resolve_agn_block
    from tengri.components.agn.skirtor import (
        _disc_anisotropy,
        skirtor_disc_dust_ratio,
    )

    grid = _grid()
    disk, dust, _wave_grid, axes, norm, disc_clear, disc_blocked = grid
    del disk, dust, disc_clear, disc_blocked
    has_radius = len(axes) == 6

    tau_node, p_node, q_node, r_node = _base_nodes(grid, has_radius)
    oa_node = 45.0  # between the 40 and 50 deg library nodes
    base = _base_kw(tau_node, p_node, q_node, oa_node, r_node, has_radius)

    wave = jnp.array([5000.0])
    disc = resolve_agn_block("disc", "multicolor")(wave, agn_log_lbol=12.0)
    ext = jnp.ones_like(wave)

    norm_0 = _norm_at(
        norm, axes, _point(axes, tau_node, p_node, q_node, oa_node, r_node, has_radius, 1.0)
    )

    def physical(i_deg):
        """Physical disc ratio disc(i)/disc(0) at 5000 A (stored-scale norm removed)."""
        mu = float(np.cos(np.radians(i_deg)))
        tie = skirtor_disc_dust_ratio(wave, disc, ext, agn_cos_inc=mu, **base)
        incl = float(np.asarray(tie.incl_ratio)[0])
        norm_i = _norm_at(
            norm, axes, _point(axes, tau_node, p_node, q_node, oa_node, r_node, has_radius, mu)
        )
        return incl * norm_i / norm_0

    measured_44 = physical(44.0)
    expected_44 = float(_disc_anisotropy(jnp.asarray(float(np.cos(np.radians(44.0))))))
    assert measured_44 == pytest.approx(expected_44, rel=9e-3), (
        "dust-free disc just below the edge follows the anisotropy law: "
        f"i=44 deg, oa=45 deg: {measured_44:.4f} vs law {expected_44:.4f}"
    )

    measured_46 = physical(46.0)
    expected_46 = 0.5 * float(_disc_anisotropy(jnp.asarray(float(np.cos(np.radians(46.0))))))
    assert measured_46 < expected_46, (
        "obscured disc just above the edge lies below half the anisotropy law: "
        f"i=46 deg, oa=45 deg: {measured_46:.4f} vs half-law {expected_46:.4f}"
    )


@pytest.mark.usefixtures("_skirtor_grid")
def test_four_tuple_grid_still_works():
    """The legacy 4-field (disk, dust, wave_grid, axes) tuple still builds and yields
    finite, positive R (norm is reported absent, disc_clear/disc_blocked filled from it)."""
    from tengri.components.agn.blocks import resolve_agn_block
    from tengri.components.agn.skirtor import _as_disc_dust_grid, skirtor_disc_dust_ratio

    grid = _grid()
    four_tuple = (grid.disk, grid.dust, grid.wave_grid, grid.axes)
    wrapped = _as_disc_dust_grid(four_tuple)
    assert wrapped.disc_clear is not None and wrapped.disc_blocked is not None

    wave = jnp.logspace(2.5, 6.5, 50)
    disc = resolve_agn_block("disc", "multicolor")(wave, agn_log_lbol=12.0)
    ext = jnp.ones_like(wave)
    tie = skirtor_disc_dust_ratio(wave, disc, ext, agn_cos_inc=0.6, _template=four_tuple)
    r = float(np.asarray(tie.R))
    assert np.isfinite(r) and r > 0.0, f"R must be finite and positive, got {r}"


@pytest.mark.usefixtures("_skirtor_grid")
def test_grad_wrt_cos_inc_finite_and_nonzero():
    """grad of R w.r.t. agn_cos_inc is finite and non-zero at i = 45 deg, oa = 40 deg."""
    from tengri.components.agn.blocks import resolve_agn_block
    from tengri.components.agn.skirtor import _load_raw_disk_dust_grid, skirtor_disc_dust_ratio

    _load_raw_disk_dust_grid()
    wave = jnp.logspace(2.5, 6.5, 50)
    disc = resolve_agn_block("disc", "multicolor")(wave, agn_log_lbol=12.0)
    ext = jnp.ones_like(wave)

    def loss(cos_inc):
        tie = skirtor_disc_dust_ratio(wave, disc, ext, agn_cos_inc=cos_inc, agn_oa_skirtor=40.0)
        return tie.R

    g = float(jax.grad(loss)(jnp.asarray(float(np.cos(np.radians(45.0))))))
    assert np.isfinite(g), f"gradient of R w.r.t. agn_cos_inc must be finite, got {g}"
    assert g != 0.0, f"gradient of R w.r.t. agn_cos_inc must be non-zero, got {g}"


def _component_disc(grid_path, i_deg, oa_deg, wave):
    from tengri.components.agn.skirtor import create_skirtor_components_from_grid

    fn = create_skirtor_components_from_grid(grid_path)
    comp = fn(
        wave,
        agn_log_lbol=12.0,
        agn_tau_skirtor=7.0,
        agn_p_skirtor=1.0,
        agn_q_skirtor=1.0,
        agn_oa_skirtor=oa_deg,
        agn_radius_ratio=20.0,
        agn_cos_inc=float(np.cos(np.radians(i_deg))),
        frac_agn=1.0,
    )
    return float(comp.disk[0]), float(comp.dust[0])


@pytest.mark.usefixtures("_skirtor_grid")
@pytest.mark.parametrize(("oa_deg", "rtol"), [(40.0, 1e-6), (45.0, 1e-3)])
def test_component_reader_steps_at_the_torus_edge(oa_deg, rtol):
    """The separate disc and dust components: the disc steps at the edge, the dust does not.

    From the library's last dust-free node (i = 40 deg for both opening angles) to the edge the
    disc scales as the anisotropy law, and it drops more than threefold across the edge. Between
    library opening angles the 30 deg row takes part, whose dust-free nodes reach past i = 40 deg
    and differ from the law by about 1e-4, hence the wider bound at 45 deg. The
    torus emission at 10 um changes by less than 1 % over the same 0.02 deg, the control that the
    step belongs to the disc.
    """
    from tengri.components.agn.skirtor import _disc_anisotropy, _find_skirtor_grid

    path, wave = _find_skirtor_grid(), jnp.array([5000.0])
    edge = 90.0 - oa_deg
    node = _component_disc(path, 40.0, oa_deg, wave)[0]
    below = _component_disc(path, edge - 0.01, oa_deg, wave)[0]
    above = _component_disc(path, edge + 0.01, oa_deg, wave)[0]
    law = _disc_anisotropy(jnp.cos(jnp.radians(jnp.array([edge - 0.01, 40.0]))))
    assert below / node == pytest.approx(float(law[0] / law[1]), rel=rtol)
    assert below > 3.0 * above

    ir = jnp.array([1.0e5])
    dust_below = _component_disc(path, edge - 0.01, oa_deg, ir)[1]
    dust_above = _component_disc(path, edge + 0.01, oa_deg, ir)[1]
    assert dust_below == pytest.approx(dust_above, rel=9e-3)

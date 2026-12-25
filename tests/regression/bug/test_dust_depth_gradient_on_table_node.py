# SPDX-License-Identifier: BSD-3-Clause
"""The dust energy-balance table is accurate at small depth and smooth on its nodes.

``WavePrecomp`` tabulates the starlight absorbed by dust at 24 optical depths.
Two defects of that table are pinned here:

* The depths were evenly spaced and read linearly, so for a lightly dusty galaxy
  (``tau`` below the first spacing) the absorbed energy, and with it every
  infrared band, came out up to about 20 % too low.
* The interpolation weights used ``abs`` and ``clip``, whose ties gave a wrong
  slope when a depth sat exactly on a node, ``tau = 0`` included.
"""

from __future__ import annotations

import warnings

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
)
from tengri.components.dust.attenuation import chevallard13
from tengri.components.dust.energy_balance_precompute import (
    _contract_bg,
    _interp_bracket,
    nebular_grid_absorbed_log10,
    optical_depth_nodes,
)

pytestmark = pytest.mark.regression_bug

#: Upper prior bounds of the two depths of the model below.
UPPER = {"dust_tau_bc": 4.0, "dust_tau_diff": 3.0}

#: Narrower upper bounds, where the absorbed energy still rises with depth.
NARROW_UPPER = {"dust_tau_bc": 0.5, "dust_tau_diff": 0.5}

#: Bands whose flux at z = 0.1 is mostly dust emission.
DUST_BANDS = ("WISE_WISE_W3", "WISE_WISE_W4", "Herschel_Pacs_green", "Herschel_SPIRE_PSW")

#: Largest error of a dust band from the table [relative].
VALUE_RTOL = 1e-3

#: Largest error of its slope with respect to a depth [relative].
SLOPE_RTOL = 1e-2

#: Largest error of ``d ln(flux) / d(depth)`` where the absorption has saturated [1/depth].
#: Measured at ``tau_diff`` = 3: 1.1e-3 (``calzetti``), 1.8e-3 (``chevallard13``).
SATURATED_SLOPE_ATOL = 2e-3

#: ``chevallard13``: largest ``depth * |slope error| / flux`` between a depth of 1e-4 and
#: the upper prior bound. Measured on delayed star formation histories: 3.3e-3.
CUSP_LAW_SLOPE_ATOL = 4e-3

#: ``chevallard13``: largest error of the slope at exactly zero depth [relative], where the
#: curve has a square-root cusp. Measured: up to 4.3e-2 for a young population.
CUSP_LAW_ZERO_SLOPE_RTOL = 5e-2


def _read(grid, values, x):
    i0, w = _interp_bracket(grid, x)
    return jnp.dot(w, jax.lax.dynamic_slice(values, (i0,), w.shape))


@pytest.mark.parametrize("bounds", [(0.0, 3.0), (0.0, 20.0), (0.01, 4.0), (2.0, 2.5)])
def test_nodes_are_ascending_and_hit_both_ends(bounds):
    nodes = np.asarray(optical_depth_nodes(*bounds, "calzetti"))
    assert nodes.shape == (24,)
    assert (nodes[0], nodes[-1]) == bounds
    assert np.all(np.diff(nodes) > 0.0)


@pytest.mark.parametrize("x64", [True, False], ids=["float64", "float32"])
@pytest.mark.parametrize("n_nodes", [2, 3, 4, 24])
def test_read_reproduces_a_polynomial_and_its_slope(n_nodes, x64):
    """The read is exact, value and slope, up to degree ``min(n_nodes, 4) - 1``.

    Checked on every node (both ends included) and between nodes.
    """
    coef = [0.3, -0.7, 1.1, 0.5][-min(n_nodes, 4) :]
    with jax.enable_x64(x64):
        full = optical_depth_nodes(0.0, 3.0, "calzetti")
        grid = full[jnp.asarray(np.linspace(0, 23, n_nodes).astype(int))]
        x = jnp.concatenate([grid, jnp.linspace(0.0, 3.0, 101)])
        values = jnp.polyval(jnp.asarray(coef), grid)
        got, slope = jax.vmap(jax.value_and_grad(lambda t: _read(grid, values, t)))(x)
    x64_points = np.asarray(x, np.float64)
    tol = 1e-11 if x64 else 1e-4
    np.testing.assert_allclose(got, np.polyval(coef, x64_points), rtol=tol, atol=tol)
    np.testing.assert_allclose(slope, np.polyval(np.polyder(coef), x64_points), rtol=tol, atol=tol)


@pytest.mark.parametrize("x64", [True, False], ids=["float64", "float32"])
@pytest.mark.parametrize("hi", [3.0, 4.0, 10.0])
@pytest.mark.parametrize("opacity", [0.3, 1.0, 5.0])
def test_absorbed_fraction_is_accurate_at_every_depth(opacity, hi, x64):
    """``1 - exp(-k tau)`` is read to 1e-3 of its own value from tau = 1e-4 up."""
    with jax.enable_x64(x64):
        grid = optical_depth_nodes(0.0, hi, "calzetti")
        x = jnp.geomspace(1e-4, hi, 4001)
        got = jax.vmap(lambda t: _read(grid, -jnp.expm1(-opacity * grid), t))(x)
    expected = -np.expm1(-opacity * np.asarray(x, np.float64))
    np.testing.assert_allclose(got, expected, rtol=VALUE_RTOL)


@pytest.mark.parametrize("x64", [True, False], ids=["float64", "float32"])
@pytest.mark.parametrize("hi", [3.0, 4.0, 10.0])
@pytest.mark.parametrize("wave", [1216.0, 1500.0, 3000.0, 5500.0])
def test_absorbed_fraction_of_a_depth_dependent_law_is_accurate(wave, hi, x64):
    """The same bound for ``chevallard13``, whose curve changes with the depth."""
    with jax.enable_x64(x64):
        grid = optical_depth_nodes(0.0, hi, "chevallard13")
        x = jnp.geomspace(1e-4, hi, 4001)

        def absorbed(tau):
            return -jnp.expm1(-tau * chevallard13(jnp.asarray([wave]), tau_v=tau)[0])

        got = jax.vmap(lambda t: _read(grid, jax.vmap(absorbed)(grid), t))(x)
        expected = jax.vmap(absorbed)(x)
    np.testing.assert_allclose(got, expected, rtol=VALUE_RTOL)


@pytest.mark.parametrize("x64", [True, False], ids=["float64", "float32"])
@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("channels", [False, True], ids=["plain", "channels"])
def test_nebular_absorption_slope_is_exact_on_every_node(channels, axis, x64):
    """The nebular grid's absorbed luminosity has the table's slope on each node.

    A table linear in both depths is reproduced exactly, so the slope of
    ``log10 |L|`` is known in closed form everywhere, nodes included.
    """
    coef = (2.0, 3.0)
    with jax.enable_x64(x64):
        nodes = (
            optical_depth_nodes(0.0, 4.0, "calzetti"),
            optical_depth_nodes(0.0, 3.0, "calzetti"),
        )
        table = 1.0 + coef[0] * nodes[0][:, None] + coef[1] * nodes[1][None, :]
        weights = jnp.asarray([0.25, 0.75]) if channels else None
        grid = jnp.stack([table, table]) if channels else table

        def log_absorbed(x):
            depths = [nodes[0][5], nodes[1][5]]
            depths[axis] = x
            return nebular_grid_absorbed_log10(grid, jnp.asarray(0.0), nodes, *depths, weights)[0]

        slopes = np.asarray(jax.vmap(jax.grad(log_absorbed))(nodes[axis]))
        on_axis = np.asarray(jnp.take(table, 5, axis=1 - axis))
    np.testing.assert_allclose(
        slopes, coef[axis] / (on_axis * np.log(10.0)), rtol=1e-10 if x64 else 1e-3
    )


@pytest.mark.parametrize("x64", [True, False], ids=["float64", "float32"])
@pytest.mark.parametrize("over_z", [False, True], ids=["one-curve", "curve-over-z"])
def test_a_screen_that_absorbs_nothing_reads_as_exactly_zero(x64, over_z):
    """Between nodes the read must not turn weight round-off into absorbed energy.

    An old population behind no diffuse dust keeps all its light whatever ``tau_bc`` is;
    float32 round-off of about 1e-7 of the starlight there made its infrared slope change sign.
    """
    with jax.enable_x64(x64):
        nodes = optical_depth_nodes(0.0, 4.0, "calzetti")
        B = jnp.asarray(np.random.default_rng(0).uniform(0.1, 1.0, (3, 7)), dtype=nodes.dtype)
        n = nodes.shape[0]
        G = jnp.broadcast_to(B[..., None, None], (3, 7, n, n))
        ln1pz = jnp.asarray([0.0, 0.5], dtype=nodes.dtype) if over_z else None
        G = jnp.stack([G, G]) if over_z else G
        weights = jnp.ones_like(B) / B.size
        read = jax.vmap(
            lambda t: _contract_bg(
                B, G, nodes, nodes, weights, t, jnp.zeros_like(t), ln1pz, 0.2 if over_z else None
            )
        )
        absorbed = np.asarray(read(jnp.linspace(1e-4, 3.9, 200, dtype=nodes.dtype)))
    np.testing.assert_array_equal(absorbed, 0.0)


@pytest.mark.parametrize("x64", [True, False], ids=["float64", "float32"])
def test_little_absorption_beside_much_unabsorbed_light_keeps_its_value_and_slope(x64):
    """A trace of young stars in thin birth clouds, beside old stars that lose nothing.

    The absorbed energy is far below the float32 round-off of the total starlight, so it
    survives only if the old stars contribute exactly zero, in the value and in the slope.
    """
    young, opacity = 1e-5, 1.3
    with jax.enable_x64(x64):
        nodes = optical_depth_nodes(0.0, 4.0, "calzetti")
        n = nodes.shape[0]
        B = jnp.ones((1, 2), dtype=nodes.dtype)
        kept_young = jnp.broadcast_to(jnp.exp(-opacity * nodes)[:, None], (n, n))
        G = jnp.stack([kept_young, jnp.ones((n, n), dtype=nodes.dtype)])[None]
        weights = jnp.asarray([[young, 1.0 - young]], dtype=nodes.dtype)

        def absorbed(tau_bc):
            return _contract_bg(B, G, nodes, nodes, weights, tau_bc, jnp.zeros_like(tau_bc))

        depths = jnp.asarray([1e-3, 3e-3, 1e-2, 3e-2, 0.1], dtype=nodes.dtype)
        value = np.asarray(jax.vmap(absorbed)(depths), dtype=float)
        slope = float(jax.grad(absorbed)(jnp.zeros((), dtype=nodes.dtype)))
        depths = np.asarray(depths, dtype=float)
    np.testing.assert_allclose(value, -young * np.expm1(-opacity * depths), rtol=VALUE_RTOL)
    assert np.isfinite(slope) and slope != 0.0
    np.testing.assert_allclose(slope, young * opacity, rtol=SLOPE_RTOL)


def _build(ssp, approx, upper, law="calzetti"):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return SEDModel.build(
            ssp_data=ssp,
            observation=Observation(photometry=Photometry.from_names(list(DUST_BANDS))),
            sfh={"type": "const", "all_params": Fixed(DEFAULT)},
            dust_attenuation={
                "type": "two_component",
                **({"law": law} if law == "calzetti" else {"law_bc": "calzetti", "law_diff": law}),
                "tau_bc": Uniform(0.0, upper["dust_tau_bc"]),
                "tau_diff": Uniform(0.0, upper["dust_tau_diff"]),
                "other_params": Fixed(DEFAULT),
            },
            dust_emission={"type": "dale2014", "all_params": Fixed(DEFAULT)},
            neb={"type": "none"},
            redshift=Fixed(0.1),
            approx=approx,
        )


def _table_and_exact(ssp, upper, law="calzetti"):
    """``f(depths) -> (flux, d flux / d depths)`` through the table and through the exact path."""
    table, exact = (_build(ssp, approx, upper, law) for approx in (WavePrecomp(), None))
    assert table._energy_balance_lut_cache is not None, "the table did not engage"

    def pair(model):
        def flux(depths):
            return model.predict_photometry(dict(zip(UPPER, depths, strict=True)))

        return jax.jit(lambda d: (flux(d), jax.jacfwd(flux)(d)))

    return pair(table), pair(exact)


@pytest.fixture(scope="module")
def flux_and_slope(synthetic_ssp_wide):
    return _table_and_exact(synthetic_ssp_wide, UPPER)


@pytest.fixture(scope="module")
def flux_and_slope_narrow(synthetic_ssp_wide):
    return _table_and_exact(synthetic_ssp_wide, NARROW_UPPER)


@pytest.mark.parametrize("depth", [1e-4, 1e-3, 1e-2, 0.05, 0.5])
@pytest.mark.parametrize("name", list(UPPER))
def test_lightly_dusty_infrared_flux_matches_the_exact_path(flux_and_slope, name, depth):
    """One screen at a small depth, the other absent: each dust band to 1e-3."""
    table, exact = flux_and_slope
    depths = jnp.asarray([depth if name == n else 0.0 for n in UPPER])
    np.testing.assert_allclose(table(depths)[0], exact(depths)[0], rtol=VALUE_RTOL)


def _flux_and_slopes_at(pair, name, depth):
    """Flux [n_band] and its slope along ``name``, table then exact; the other screen thin."""
    depths = jnp.asarray([depth if name == n else 0.02 for n in UPPER])
    index = list(UPPER).index(name)
    results = [f(depths) for f in pair]
    return [(np.asarray(flux), np.asarray(jac)[:, index]) for flux, jac in results]


def _assert_slope_matches(pair, name, depth):
    (_, got), (_, expected) = _flux_and_slopes_at(pair, name, depth)
    assert np.all(np.isfinite(got)) and np.all(np.abs(expected) > 0.0)
    np.testing.assert_allclose(got, expected, rtol=SLOPE_RTOL)


@pytest.mark.parametrize("node", [0, 6], ids=["zero", "interior node"])
@pytest.mark.parametrize("name", list(UPPER))
def test_infrared_slope_on_a_node_matches_the_exact_path(flux_and_slope, name, node):
    """d(flux)/d(depth) with the depth exactly on a table node."""
    depth = float(optical_depth_nodes(0.0, UPPER[name], "calzetti")[node])
    _assert_slope_matches(flux_and_slope, name, depth)


@pytest.mark.parametrize("name", list(NARROW_UPPER))
def test_infrared_slope_at_the_upper_bound_matches_the_exact_path(flux_and_slope_narrow, name):
    """The last node, at a depth where the dust still heats up with ``tau``."""
    _assert_slope_matches(flux_and_slope_narrow, name, NARROW_UPPER[name])


@pytest.mark.parametrize("name", list(UPPER))
def test_infrared_slope_at_a_saturated_upper_bound_is_negligible(flux_and_slope, name):
    """All starlight is absorbed there: the slope is ~0, so its error counts against the flux."""
    (_, got), (flux, expected) = _flux_and_slopes_at(flux_and_slope, name, UPPER[name])
    assert np.all(np.isfinite(got)) and np.all(np.abs(expected) > 0.0)
    np.testing.assert_array_less(np.abs(got - expected) / flux, SATURATED_SLOPE_ATOL)


@pytest.mark.parametrize("x64", [True, False], ids=["float64", "float32"])
def test_infrared_flux_and_slope_of_a_depth_dependent_law(synthetic_ssp_wide, x64):
    """``chevallard13`` on the diffuse screen: flux and slope from 0 to the upper bound.

    Its curve has a square-root cusp at zero depth, so the slope there has its own, wider
    bound; the fixed-shape laws above keep theirs.
    """
    with jax.enable_x64(x64):
        table, exact = _table_and_exact(synthetic_ssp_wide, UPPER, law="chevallard13")

        def read(pair, depth):
            flux, jac = pair(jnp.asarray([0.02, depth]))
            return np.asarray(flux, dtype=float), np.asarray(jac, dtype=float)[:, 1]

        for depth in (1e-4, 1e-3, 1e-2, 0.1, 0.5, 1.0, 2.0, 2.5):
            (got, slope), (flux, expected) = read(table, depth), read(exact, depth)
            np.testing.assert_allclose(got, flux, rtol=VALUE_RTOL, err_msg=f"depth {depth}")
            assert np.all(np.isfinite(slope)) and np.all(slope != 0.0)
            np.testing.assert_array_less(
                depth * np.abs(slope - expected) / flux, CUSP_LAW_SLOPE_ATOL, f"depth {depth}"
            )
        upper = UPPER["dust_tau_diff"]
        (got, slope), (flux, expected) = read(table, upper), read(exact, upper)
        np.testing.assert_allclose(got, flux, rtol=VALUE_RTOL)
        assert np.all(np.isfinite(slope)) and np.all(slope != 0.0)
        np.testing.assert_array_less(np.abs(slope - expected) / flux, SATURATED_SLOPE_ATOL)
        (got, slope), (flux, expected) = read(table, 0.0), read(exact, 0.0)
    np.testing.assert_allclose(got, flux, rtol=VALUE_RTOL)
    assert np.all(np.isfinite(slope)) and np.all(slope * expected > 0.0)
    np.testing.assert_allclose(slope, expected, rtol=CUSP_LAW_ZERO_SLOPE_RTOL)

# SPDX-License-Identifier: BSD-3-Clause
"""The X-ray binary and hot-gas terms use one formula in float32 and float64 (#3547, #1388).

The linear reference luminosity ``10**40.28`` erg/s is above the float32 maximum (#1206), so both
terms fold the band integral and the SED unit into the exponent, in either precision. The golden
numbers were produced by the linear float64 formula used before (``wave = geomspace(0.5, 130,
600) A``, indices 40, 200, 420).
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri.components.xray import xray as X

pytestmark = pytest.mark.regression_bug

_WAVE = np.geomspace(0.5, 130.0, 600)
_IDX = [40, 200, 420]

# (sfr, stellar mass, log offset HMXB, log offset LMXB) -> golden L_nu at _IDX [erg/s/Hz]
_GOLDEN_XRB = {
    (1.0, 1e10, 0.0, 0.0): (
        [4.2803276437185593e20, 2.1577968861388934e21, 1.7203527477329001e22],
        [4.458898838586881e21, 1.1693142566360073e22, 3.795526644041854e22],
    ),
    (30.0, 5e10, 0.2, -0.1): (
        [2.035158643209799e22, 1.0259632786665962e23, 8.179726075540935e23],
        [1.770914621634433e22, 4.644096646558075e22, 1.507446989505371e23],
    ),
}
_GOLDEN_HOT = {
    1.0: [271528087720903.53, 1.5148476404013246e20, 4.407704302178546e21],
    30.0: [8145842631627106.0, 4.544542921203974e21, 1.3223112906535637e23],
}
# d/d(sfr, M_star, off_h, off_l) of sum(hmxb) + sum(lmxb) at the first point, and
# d/d(sfr) of sum(hot gas)
_GOLDEN_GRAD = [
    9.235736284889919e24,
    1703015287268868.2,
    2.1266068692411735e25,
    3.9213376136062684e25,
]
_GOLDEN_HOT_GRAD = 1.427899221267522e24


def _xrb(point):
    sfr, mass, off_h, off_l = (jnp.asarray(v) for v in point)
    out = X.xray_xrb_terms(
        jnp.asarray(_WAVE), sfr, mass, log_L_hmxb_offset=off_h, log_L_lmxb_offset=off_l
    )
    return out["hmxb"], out["lmxb"]


@pytest.mark.parametrize("point", sorted(_GOLDEN_XRB))
def test_xrb_float64_matches_the_linear_path(point):
    hmxb, lmxb = _xrb(point)
    want_h, want_l = _GOLDEN_XRB[point]
    np.testing.assert_allclose(np.asarray(hmxb)[_IDX], want_h, rtol=1e-12)
    np.testing.assert_allclose(np.asarray(lmxb)[_IDX], want_l, rtol=1e-12)
    assert np.all(np.asarray(hmxb)[_IDX] > 0) and np.all(np.asarray(lmxb)[_IDX] > 0)


@pytest.mark.parametrize("sfr", sorted(_GOLDEN_HOT))
def test_hotgas_float64_matches_the_linear_path(sfr):
    got = np.asarray(X.xray_hotgas(jnp.asarray(_WAVE), jnp.asarray(sfr)))
    np.testing.assert_allclose(got[_IDX], _GOLDEN_HOT[sfr], rtol=1e-12)


def test_float64_gradients_match_the_linear_path():
    point = (1.0, 1e10, 0.0, 0.0)

    def total(args):
        h, lo = _xrb(args)
        return jnp.sum(h) + jnp.sum(lo)

    grads = jax.grad(total)(tuple(jnp.asarray(v) for v in point))
    np.testing.assert_allclose([float(g) for g in grads], _GOLDEN_GRAD, rtol=1e-12)
    g_hot = jax.grad(lambda s: jnp.sum(X.xray_hotgas(jnp.asarray(_WAVE), s)))(jnp.asarray(1.0))
    np.testing.assert_allclose(float(g_hot), _GOLDEN_HOT_GRAD, rtol=1e-12)


#: Zero, faint and extreme galaxies: (SFR [Msun/yr], stellar mass [Msun]).
_EXTREMES = [(0.0, 0.0), (0.0, 1e12), (1e-4, 1e6), (1.0, 1e10), (3e3, 0.0), (3e3, 1e12)]


def _terms(sfr, mass, off_h=0.0, off_l=0.0):
    wave = jnp.asarray(_WAVE)
    out = X.xray_xrb_terms(wave, sfr, mass, log_L_hmxb_offset=off_h, log_L_lmxb_offset=off_l)
    return {"hmxb": out["hmxb"], "lmxb": out["lmxb"], "hot": X.xray_hotgas(wave, sfr)}


def _values_and_slopes(sfr, mass, x64):
    """Return each term and its forward-mode slopes in (SFR, mass, both offsets)."""
    with jax.enable_x64(x64):
        args = tuple(jnp.asarray(v) for v in (sfr, mass, 0.0, 0.0))
        assert args[0].dtype == (jnp.float64 if x64 else jnp.float32)
        out = (_terms(*args), jax.jacfwd(_terms, argnums=(0, 1, 2, 3))(*args))
        return [np.asarray(leaf, np.float64) for leaf in jax.tree.leaves(out)]


@pytest.mark.parametrize(("sfr", "mass"), _EXTREMES)
def test_float32_matches_float64_in_values_and_slopes(sfr, mass):
    single, double = (_values_and_slopes(sfr, mass, x64) for x64 in (False, True))
    # Each of the three terms has a slope in SFR or in mass, also at zero SFR and mass.
    assert sum(np.all(np.isfinite(leaf)) and np.any(leaf != 0.0) for leaf in double) >= 3
    for got, want in zip(single, double, strict=True):
        # grad-assert: finite-only — a term, or its slope in an offset, is 0 at zero SFR or mass
        assert np.all(np.isfinite(got)) and np.all(np.isfinite(want))
        # Below 1e-6 of the peak the cutoff exponential loses digits in float32.
        np.testing.assert_allclose(got, want, rtol=5e-5, atol=1e-6 * np.max(np.abs(want)))


def test_reverse_mode_matches_float64():
    def grads(x64):
        with jax.enable_x64(x64):

            def total(args):
                return sum(jnp.sum(v) for v in _terms(*args).values())

            args = tuple(jnp.asarray(v) for v in (30.0, 5e10, 0.2, -0.1))
            return [float(g) for g in jax.grad(total)(args)]

    want = grads(True)
    assert all(g > 0 for g in want)
    np.testing.assert_allclose(grads(False), want, rtol=5e-5)


@pytest.mark.parametrize("x64", [True, False])
def test_slope_at_zero_sfr_and_mass_carries_the_sed_unit(x64):
    """Each term is linear in SFR or mass, so its slope at zero equals its slope at any value."""
    unit = 20.0
    with jax.enable_x64(x64):
        wave = jnp.asarray(_WAVE)

        def terms(sfr, mass):
            out = X.xray_xrb_terms(wave, sfr, mass, sed_unit_log10=unit)
            hot = X.xray_hotgas(wave, sfr, sed_unit_log10=unit)
            return out["hmxb"] + hot, out["lmxb"]

        def slopes(sfr, mass):
            args = (jnp.asarray(sfr), jnp.asarray(mass))
            by_sfr = jax.jacfwd(terms, argnums=0)(*args)[0]
            by_mass = jax.jacfwd(terms, argnums=1)(*args)[1]
            return np.asarray(by_sfr), np.asarray(by_mass)

        for at_zero, away in zip(slopes(0.0, 0.0), slopes(1.0, 1e10), strict=True):
            assert np.max(away) > 0
            np.testing.assert_allclose(at_zero, away, rtol=1e-6 if not x64 else 1e-12)


@pytest.mark.parametrize("sed_unit_log10", [0.0, 20.0])
def test_both_precisions_trace_the_same_operations(sed_unit_log10):
    """A second formula for one precision shows up as a different list of operations."""

    def operations(x64):
        with jax.enable_x64(x64):
            wave = jnp.asarray(_WAVE)

            def both(sfr, mass):
                xrb = X.xray_xrb_terms(wave, sfr, mass, sed_unit_log10=sed_unit_log10)
                return xrb, X.xray_hotgas(wave, sfr, sed_unit_log10=sed_unit_log10)

            jaxpr = jax.make_jaxpr(both)(jnp.asarray(1.0), jnp.asarray(1e10))
            return [eqn.primitive.name for eqn in jaxpr.eqns]

    assert operations(False) == operations(True)

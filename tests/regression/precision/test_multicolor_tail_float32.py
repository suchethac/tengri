# SPDX-License-Identifier: BSD-3-Clause
r"""#4162: the multicolor disc's Wien tail must survive float32.

``multicolor_disc`` summed linear per-ring ``B_nu(T) * area`` contributions. In float32 the
Wien exponent ``exp(-h nu / kT)`` underflows in the far UV and the linear products flush to
zero over most of the grid (443 of 800 nodes at the reference luminosity, 55 nodes at
log L_bol = 9), so a float32 zero sat next to positive float64 values and a float32 zero next
to a positive neighbor sends ``loglog_integral`` to its trapezoid branch. Both dtypes now factor
the slowest exponential out of the ring sum and floor the result at the smallest normal.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri.components.agn._lbol_reference import _AGN_LBOL_REF

pytestmark = pytest.mark.regression_bug

_WAVE = np.geomspace(10.0, 1e8, 800)
_LBOLS = (_AGN_LBOL_REF, 9.0)


def _disc(lbol, dtype):
    from tengri.components.agn import disc as D

    return np.asarray(
        D.multicolor_disc(
            jnp.asarray(_WAVE, dtype=dtype),
            lbol,
            agn_log_mbh=7.6,
            agn_a_spin=0.49,
        )
    )


@pytest.mark.parametrize("lbol", _LBOLS)
def test_float32_keeps_positive_tail_and_matches_float64(lbol):
    """Float32 is positive wherever float64 is, finite everywhere, and accurate in the bulk."""
    with jax.enable_x64(True):
        f64 = _disc(lbol, jnp.float64)
    with jax.enable_x64(False):
        f32 = _disc(lbol, jnp.float32)

    assert np.all(np.isfinite(f32)), f"non-finite float32 output at agn_log_lbol={lbol}"

    positive = f64 > 0.0
    assert positive.sum() >= 100, f"only {positive.sum()} positive float64 nodes"
    assert np.all(f32[positive] > 0.0), (
        f"float32 flushed {(f32[positive] <= 0).sum()} of {positive.sum()} "
        f"positive float64 nodes to zero at agn_log_lbol={lbol}"
    )

    strong = f64 > 1e-6 * f64.max()
    rel = np.abs(f32[strong] - f64[strong]) / f64[strong]
    assert rel.max() < 1e-4, f"max relative difference {rel.max():.2e} at agn_log_lbol={lbol}"


@pytest.mark.parametrize("lbol", _LBOLS)
def test_float32_tail_gradient_finite_and_nonzero(lbol):
    """d(sum L_nu[mask])/d(log M_BH) is finite and nonzero in float32."""
    with jax.enable_x64(False):
        mask = jnp.asarray(_WAVE < 1e4, dtype=jnp.float32)

        def _obj(log_mbh):
            from tengri.components.agn import disc as D

            spectrum = D.multicolor_disc(
                jnp.asarray(_WAVE, dtype=jnp.float32),
                lbol,
                agn_log_mbh=log_mbh,
                agn_a_spin=0.49,
            )
            return jnp.sum(spectrum * mask)

        g = np.asarray(jax.grad(_obj)(7.6))
    assert np.isfinite(g) and g != 0, f"gradient {g} at agn_log_lbol={lbol}"


@pytest.mark.parametrize("x64", [False, True])
def test_inclination_gradient_survives_the_edge_on_limit(x64):
    """No NaN at ``agn_cos_inc = 0`` (a ``log(cos_inc)`` gives one) and the linear slope beside it.

    The flux is linear in ``cos_inc``, so its slope next to edge-on is the face-on flux. At
    exactly 0 float32 returns a zero gradient, as before #4162; only the NaN is excluded there.
    """
    from tengri.components.agn import disc as D

    dtype = jnp.float64 if x64 else jnp.float32
    with jax.enable_x64(x64):
        wave = jnp.asarray(_WAVE, dtype)

        def _total(cos_inc):
            return jnp.sum(D.multicolor_disc(wave, 9.0, agn_log_mbh=7.6, agn_cos_inc=cos_inc))

        value, grad_edge = jax.value_and_grad(_total)(jnp.asarray(0.0, dtype))
        grad = float(jax.grad(_total)(jnp.asarray(1e-6, dtype)))
        face_on = float(_total(jnp.asarray(1.0, dtype)))
    assert float(value) == 0.0
    # grad-assert: finite-only — float32 gives 0 at exactly edge-on, on main too
    assert np.isfinite(float(grad_edge))
    assert np.isfinite(grad) and grad > 0.0
    np.testing.assert_allclose(grad, face_on, rtol=1e-5)


@pytest.mark.parametrize("x64", [False, True])
def test_nan_input_is_not_floored_to_a_number(x64):
    """The tail floor must not turn a NaN parameter into a finite spectrum."""
    from tengri.components.agn import disc as D

    dtype = jnp.float64 if x64 else jnp.float32
    with jax.enable_x64(x64):
        out = np.asarray(
            D.multicolor_disc(
                jnp.asarray(_WAVE, dtype), 9.0, agn_log_mbh=jnp.asarray(np.nan, dtype)
            )
        )
    assert np.isnan(out).all()

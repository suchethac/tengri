"""The standardized mass coordinate is exact: it moves the sampler, not the posterior (#3879).

Mass is sampled as ``xi`` in ``z = z*(theta) + s(theta) * xi``, where ``z`` is the mass
prior's standardized latent (``ell = prior.unstandardize(z)``). Integrating the new
log-density over ``xi`` must give back the marginal the existing quadrature computes,
``sqrt(2 pi) * integral(L(ell) p(ell) d ell)``, for every quadratic, including those
whose best fit lies outside the prior or is a non-detection. Because ``s`` varies with
the quadratic, dropping the ``log s`` Jacobian breaks the equality: that is what the
``test_jacobian_is_required`` case pins.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri.inference import mass_profile as mp
from tengri.parameters.priors import Uniform

jax.config.update("jax_enable_x64", True)

LO, HI, ELL_REF = 7.0, 12.0, 9.5
PRIOR = Uniform(LO, HI)

# (A_ref, a_star): sharp and broad, inside the prior, above it, below it, and a
# non-detection. A_ref spans 1e-2..1e6 so s(theta) ranges from ~1 to ~1e-3.
CASES = [
    (1e6, 1.0),
    (1e4, 3.0),
    (1e2, 0.3),
    (1.0, 1.0),
    (1e-2, 1.0),
    (1e-4, 600.0),  # best fit above the upper edge (a = 316), 2.8 sigma past it
    (1e4, 1e-4),  # best fit below the lower edge
    (1e2, -0.5),  # non-detection: a_star <= 0
]


def _log_integral_over_xi(A_ref, a_star, *, drop_jacobian=False):
    """log integral of exp(logp(xi)) d xi by dense trapezoid in xi."""
    xi = jnp.linspace(-40.0, 40.0, 400_001)
    logp = mp._standardized_mass_log_density(A_ref, a_star, 0.0, ELL_REF, xi, PRIOR, LO, HI)
    if drop_jacobian:
        _, s = mp._standardized_mass_center_scale(A_ref, a_star, ELL_REF, PRIOR, LO, HI)
        logp = logp - jnp.log(s)
    dxi = xi[1] - xi[0]
    return jax.scipy.special.logsumexp(logp) + jnp.log(dxi)


def _reference(A_ref, a_star):
    """sqrt(2 pi) * integral(L p d ell): the existing marginal, on a fine ell grid."""
    ell = jnp.linspace(LO, HI, 2_000_001)
    a = 10.0 ** (ell - ELL_REF)
    logt = -0.5 * A_ref * (a - a_star) ** 2 + PRIOR.log_prob(ell)
    return jax.scipy.special.logsumexp(logt) + jnp.log(ell[1] - ell[0]) + 0.5 * jnp.log(2 * jnp.pi)


@pytest.mark.parametrize("A_ref,a_star", CASES)
def test_marginal_over_xi_equals_existing_marginal(A_ref, a_star):
    got = float(_log_integral_over_xi(A_ref, a_star))
    want = float(_reference(A_ref, a_star))
    assert got == pytest.approx(want, abs=2e-4), (A_ref, a_star, got, want)


def test_reference_agrees_with_shipped_quadrature():
    """The fine-grid reference is the quantity the shipped profiled likelihood integrates.

    Only at mass S/N >= 5: at S/N 2-3 the shipped quadrature's window truncates the
    low-mass tail (#3890), which is a defect of the quadrature, not of this reference.
    """
    for A_ref, a_star in [c for c in CASES if c[1] > 0 and c[1] * np.sqrt(c[0]) >= 5]:
        shipped = float(mp._log_mass_integral(A_ref, a_star, LO, HI, PRIOR, ELL_REF))
        want = float(_reference(A_ref, a_star)) - 0.5 * np.log(2 * np.pi)
        assert shipped == pytest.approx(want, abs=1e-3), (A_ref, a_star)


def test_jacobian_is_required():
    """Without log s the theta-dependence of the marginal is wrong across cases."""
    errs = [
        float(_log_integral_over_xi(A, a, drop_jacobian=True)) - float(_reference(A, a))
        for A, a in CASES
    ]
    assert max(errs) - min(errs) > 1.0, errs


@pytest.mark.parametrize("A_ref,a_star", CASES)
def test_scale_bounded_and_center_inside_support(A_ref, a_star):
    z_star, s = mp._standardized_mass_center_scale(A_ref, a_star, ELL_REF, PRIOR, LO, HI)
    assert 0.0 < float(s) <= 1.0
    assert np.isfinite(float(z_star))
    ell = float(PRIOR.unstandardize(z_star))
    assert LO < ell < HI


@pytest.mark.parametrize("A_ref,a_star", CASES)
def test_gradients_finite(A_ref, a_star):
    """theta enters through (A_ref, a_star); the density must be differentiable in both."""

    def f(A, a, xi):
        return mp._standardized_mass_log_density(A, a, 0.0, ELL_REF, xi, PRIOR, LO, HI)

    g = jax.grad(f, argnums=(0, 1, 2))(jnp.asarray(A_ref), jnp.asarray(a_star), jnp.asarray(0.3))
    assert all(np.isfinite(float(x)) for x in g), g


def test_center_is_smooth_through_the_upper_edge():
    """A best fit crossing the prior edge moves z* continuously, with no zero-gradient plateau
    right at the edge (a hard clamp would give d z*/d a_star == 0 just past it)."""
    a_edge = 10.0 ** (HI - ELL_REF)
    a_vals = jnp.array([0.98, 1.0, 1.02]) * a_edge

    def zc(a):
        return mp._standardized_mass_center_scale(1e4, a, ELL_REF, PRIOR, LO, HI)[0]

    z = jax.vmap(zc)(a_vals)
    dz = jax.vmap(jax.grad(zc))(a_vals)
    assert np.all(np.diff(np.asarray(z)) > 0), z
    assert np.all(np.asarray(dz) > 0), dz


def test_ell_mapping_matches_density_input():
    """The ell the sampler reports for (theta, xi) is the ell the density was evaluated at."""
    z_star, s = mp._standardized_mass_center_scale(1e4, 1.2, ELL_REF, PRIOR, LO, HI)
    xi = jnp.array([-2.0, 0.0, 1.5])
    ell = mp._standardized_mass_ell(1e4, 1.2, ELL_REF, xi, PRIOR, LO, HI)
    np.testing.assert_allclose(ell, PRIOR.unstandardize(z_star + s * xi), rtol=0, atol=1e-12)

# SPDX-License-Identifier: BSD-3-Clause
"""The isotropic inclination prior, p(i) proportional to sin i in degrees (#3547 D16).

A free ``agn_inc_deg`` under this prior must give the posterior a free ``agn_cos_inc``
under ``Uniform`` gives, so the push-forward of the standardized latent must be uniform
in cos i, and the density must be the normalized sin i.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import stats

from tengri.parameters.priors import IsotropicInclination

pytestmark = pytest.mark.contract

_N = 200_000


def _pushforward(prior, n=_N, seed=0):
    xi = jax.random.normal(jax.random.PRNGKey(seed), (n,))
    return np.asarray(prior.unstandardize(xi))


@pytest.mark.parametrize("lo, hi", [(0.0, 90.0), (20.0, 70.0)])
def test_pushforward_is_uniform_in_cos_i(lo, hi):
    """cos i of the standardized push-forward is uniform on [cos hi, cos lo]."""
    prior = IsotropicInclination(lo, hi)
    i = _pushforward(prior)
    assert i.min() >= lo and i.max() <= hi
    c_lo, c_hi = np.cos(np.radians(lo)), np.cos(np.radians(hi))
    ks = stats.kstest(np.cos(np.radians(i)), stats.uniform(loc=c_hi, scale=c_lo - c_hi).cdf)
    assert ks.pvalue > 1e-3, ks


@pytest.mark.parametrize("lo, hi", [(0.0, 90.0), (20.0, 70.0)])
def test_density_is_normalized_sin_i(lo, hi):
    """log_prob is log of (pi/180) sin i / (cos lo - cos hi), integrating to 1."""
    prior = IsotropicInclination(lo, hi)
    x = np.linspace(lo, hi, 20_001)
    p = np.exp(np.asarray(prior.log_prob(jnp.asarray(x))))
    assert np.trapezoid(p, x) == pytest.approx(1.0, abs=1e-6)
    expected = (
        (np.pi / 180)
        * np.sin(np.radians(45.0))
        / (np.cos(np.radians(lo)) - np.cos(np.radians(hi)))
    )
    assert float(np.exp(prior.log_prob(45.0))) == pytest.approx(expected, rel=1e-12)
    assert prior.log_prob(hi + 1.0) == -jnp.inf
    assert prior.log_prob(lo - 1.0) == -jnp.inf


def test_sample_matches_the_same_law():
    """sample() draws from the same distribution as the push-forward."""
    prior = IsotropicInclination()
    keys = jax.random.split(jax.random.PRNGKey(1), 20_000)
    draws = np.asarray(jax.vmap(prior.sample)(keys))
    ks = stats.ks_2samp(draws, _pushforward(prior, n=20_000, seed=2))
    assert ks.pvalue > 1e-3, ks


def test_standardize_inverts_unstandardize():
    prior = IsotropicInclination(5.0, 85.0)
    xi = jnp.linspace(-3.0, 3.0, 61)
    np.testing.assert_allclose(prior.standardize(prior.unstandardize(xi)), xi, atol=1e-5)


def test_gradient_is_finite_toward_the_face_on_bound():
    """The half-angle form keeps d i / d xi finite as i approaches 0 deg."""
    prior = IsotropicInclination()
    grad = jax.vmap(jax.grad(lambda z: prior.unstandardize(z)))(jnp.linspace(-8.0, 8.0, 161))
    assert np.all(np.isfinite(np.asarray(grad)))
    assert np.all(np.asarray(grad) >= 0.0)


def test_bounds_are_validated():
    with pytest.raises(ValueError, match="0 <= lo < hi <= 90"):
        IsotropicInclination(30.0, 20.0)
    with pytest.raises(ValueError, match="0 <= lo < hi <= 90"):
        IsotropicInclination(0.0, 120.0)

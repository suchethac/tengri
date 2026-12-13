# SPDX-License-Identifier: BSD-3-Clause
"""#3890: the profiled mass quadrature covers the low-mass tail at moderate S/N.

The window was built in ``ell = log10 M`` by linearizing around ``log10(a_star)``,
but the likelihood is Gaussian in ``M``. At mass S/N 2-3 the masses well below the
best fit keep a likelihood near ``exp(-(S/N)^2 / 2)`` all the way down to the prior's
lower edge, and the linearized window stopped short of them: the marginal was short
by 0.04 nats at S/N 3 and 0.12 at S/N 2, and the conditional re-draw never produced
those masses. Both now integrate down to ``a_star - 8 sigma_a`` (or the prior edge).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri.inference import mass_profile as mp
from tengri.parameters.priors import Uniform

pytestmark = pytest.mark.regression_bug

LO, HI, ELL_REF = 7.0, 12.0, 9.5
PRIOR = Uniform(LO, HI)
SNRS = [0.5, 1.0, 2.0, 2.5, 3.0, 5.0, 10.0, 30.0]


def _fine(A_ref, a_star, n=2_000_001):
    """Exact conditional on a fine ell grid: nodes, log integrand."""
    ell = jnp.linspace(LO, HI, n)
    a = 10.0 ** (ell - ELL_REF)
    return ell, -0.5 * A_ref * (a - a_star) ** 2 + PRIOR.log_prob(ell)


def _exact_log_marginal(A_ref, a_star):
    ell, logt = _fine(A_ref, a_star)
    return float(jax.scipy.special.logsumexp(logt) + jnp.log(ell[1] - ell[0]))


@pytest.mark.parametrize("snr", SNRS)
def test_marginal_matches_exact_at_every_snr(snr):
    a_star = 1.0
    A_ref = (snr / a_star) ** 2
    got = float(mp._log_mass_integral(A_ref, a_star, LO, HI, PRIOR, ELL_REF))
    assert got == pytest.approx(_exact_log_marginal(A_ref, a_star), abs=1e-3), snr


@pytest.mark.parametrize("snr", [2.0, 3.0])
def test_redraw_matches_exact_conditional(snr):
    """The re-drawn masses follow the exact conditional, low-mass tail included."""
    a_star = 1.0
    A_ref = (snr / a_star) ** 2
    keys = jax.random.split(jax.random.PRNGKey(0), 20_000)
    draws = np.asarray(
        jax.vmap(lambda k: mp._sample_log_mass(k, A_ref, a_star, LO, HI, PRIOR, ELL_REF))(keys)
    )
    ell, logt = _fine(A_ref, a_star)
    p = np.asarray(jax.nn.softmax(logt))
    cdf = np.cumsum(p)
    emp = np.searchsorted(np.sort(draws), np.asarray(ell), side="right") / draws.size
    ks = float(np.max(np.abs(emp - cdf)))
    assert ks < 0.02, (snr, ks)
    # The tail the old window cut: masses more than 1 dex below the best fit.
    cut = ELL_REF + np.log10(a_star) - 1.0
    exact_tail = float(cdf[np.searchsorted(np.asarray(ell), cut)])
    assert np.mean(draws < cut) == pytest.approx(exact_tail, abs=0.01), (snr, exact_tail)


@pytest.mark.parametrize("snr", SNRS)
def test_marginal_gradient_finite(snr):
    a_star = 1.0
    A_ref = (snr / a_star) ** 2
    g = jax.grad(lambda A, a: mp._log_mass_integral(A, a, LO, HI, PRIOR, ELL_REF), (0, 1))(
        jnp.asarray(A_ref), jnp.asarray(a_star)
    )
    assert all(np.isfinite(float(x)) for x in g), (
        snr,
        g,
        "a NaN here is the zero-width tail's log(0)",
    )
    assert any(float(x) != 0.0 for x in g), (
        snr,
        g,
        "an identically zero gradient would mean the marginal ignores the quadratic",
    )

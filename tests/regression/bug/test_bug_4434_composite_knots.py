# SPDX-License-Identifier: BSD-3-Clause
"""A composite SFH integrates every member on that member's own knots (#4434).

The knots came from the first member only, read by internal name, so a later ``dpl`` had
no onset knots and a binned member lost its own bin edges. The reference is each member
alone: a composite of equal formed masses has the mean of its members' mean ages.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri.components.stellar.component import (
    StellarSEDComponentConfig,
    _cic_integrand,
    evaluate_sfh,
)

pytestmark = pytest.mark.regression_bug

SSP_AGES_YR = 10.0 ** jnp.linspace(5.5, 10.15, 94)
EDGES_GYR = np.array([0.0, 0.03, 0.1, 0.5, 1.7, 4.0, 8.0, 13.0])
PARAMS = {
    "redshift": 0.05,
    "sfh_dpl_alpha": 2.0,
    "sfh_dpl_beta": 0.1,
    "sfh_dpl_age_frac": 0.55,
    "sfh_delayed_age_frac": 0.35,
    **{f"sfh_cont_ratio_{i}": (-1.0) ** (i + 1) for i in range(6)},
}


def _evaluate(model, params):
    binned = any(name in ("continuity", "dirichlet") for name in np.atleast_1d(model))
    config = StellarSEDComponentConfig(
        sfh_model=model, sfh_bin_edges_gyr=EDGES_GYR if binned else None
    )
    return evaluate_sfh(config, params, SSP_AGES_YR, 256)


def _mean_age_gyr(model, params=PARAMS):
    """Mass-weighted mean lookback age [Gyr] of the integrand the age weights use."""
    b = _evaluate(model, params)
    t, sfr = _cic_integrand(
        SSP_AGES_YR, b.sfh_fn, b.sfh_kwargs, b.sfh_spec_fn, None, float(b.t_obs_gyr)
    )
    return jnp.trapezoid(sfr * t, t) / jnp.trapezoid(sfr, t) / 1e9


@pytest.mark.parametrize(
    "members",
    [
        ("tsnorm", "dpl"),
        ("dpl", "delayed"),
        ("continuity", "delayed"),
        ("continuity", "dirichlet"),
        ("tsnorm", "periodic"),
    ],
)
def test_mean_age_is_the_mean_of_the_members_in_either_order(members):
    masses = {name: _evaluate(name, PARAMS).sfh_kwargs["log_total_mass"] for name in members}
    assert len({float(m) for m in masses.values()}) == 1, "the probe needs equal masses"
    want = np.mean([_mean_age_gyr(name) for name in members])
    for order in (members, members[::-1]):
        np.testing.assert_allclose(_mean_age_gyr(list(order)), want, rtol=0.0, atol=3e-4)


def test_each_member_reads_its_own_age():
    """``dpl`` and ``delayed`` share the internal name ``age``; the knots end at dpl's."""
    b = _evaluate(["dpl", "delayed"], PARAMS)
    knots = np.asarray(b.sfh_fn.member_knots_yr(b.sfh_kwargs))
    np.testing.assert_allclose(knots.max(), 0.55 * float(b.t_obs_gyr) * 1e9, rtol=1e-12)


@pytest.mark.parametrize(
    "members,name",
    [
        (["tsnorm", "dpl"], "sfh_dpl_age_frac"),
        (["continuity", "dirichlet"], "sfh_cont_ratio_1"),
    ],
)
def test_gradient_matches_the_central_difference(members, name):
    """Also where two members share every bin edge, so each knot appears twice."""

    def f(x):
        return _mean_age_gyr(members, {**PARAMS, name: x})

    x, h = PARAMS[name], 1e-4
    central = (f(x + h) - f(x - h)) / (2 * h)
    np.testing.assert_allclose(jax.grad(f)(x), central, rtol=1e-3)


def test_onset_gradient_of_a_later_member_is_its_share():
    """The dpl onset moves a two-member mean age by half of what it moves dpl alone."""

    def slope(model):
        return jax.grad(lambda x: _mean_age_gyr(model, {**PARAMS, "sfh_dpl_age_frac": x}))(
            PARAMS["sfh_dpl_age_frac"]
        )

    np.testing.assert_allclose(slope(["continuity", "dpl"]), 0.5 * slope("dpl"), rtol=1e-3)

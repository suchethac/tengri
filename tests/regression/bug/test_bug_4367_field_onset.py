# SPDX-License-Identifier: BSD-3-Clause
"""A field history keeps its mean history's onset and bin edges (#4367).

The modulated history was interpolated between the field's lookback nodes, so a ``dpl``
onset was placed only to one node spacing and the photometry jumped as it crossed a node.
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
    "sfh_t_gyr": jnp.array([1.0, 3.0, 5.0, 7.0, 12.0]),
    "sfh_sfr": jnp.array([0.0, 4.0, 1.0, 6.0, 0.5]),
    "sfh_field_psd_sigma": 0.4,
    "sfh_field_psd_tau_myr": 300.0,
}
XI = jax.random.normal(jax.random.PRNGKey(4367), (256,))


def _evaluate(model, params, field=True):
    params = {
        k: v for k, v in params.items() if model == "table" or k not in ("sfh_t_gyr", "sfh_sfr")
    }
    config = StellarSEDComponentConfig(
        sfh_model=model,
        sfh_bin_edges_gyr=EDGES_GYR if "continuity" in np.atleast_1d(model) else None,
        field=field,
    )
    return evaluate_sfh(config, params, SSP_AGES_YR, 256)


def _mean_age_gyr(model, params, field=True):
    """Mass-weighted mean lookback age [Gyr] of the integrand the age weights use."""
    b = _evaluate(model, params, field)
    t, sfr = _cic_integrand(
        SSP_AGES_YR, b.age_sfh_fn, b.sfh_kwargs, b.sfh_spec_fn, b.age_tab_lbt_yr, b.t_obs_gyr
    )
    return jnp.trapezoid(sfr * t, t) / jnp.trapezoid(sfr, t) / 1e9


@pytest.mark.parametrize("model", ["dpl", "continuity", "table", ["tsnorm", "dpl"]], ids=str)
def test_a_flat_field_leaves_the_history_alone(model):
    """At xi = 0 the modulation is one constant, which the mass normalization removes."""
    params = {**PARAMS, "sfh_field_xi": jnp.zeros(256)}
    got = _mean_age_gyr(model, params)
    np.testing.assert_allclose(got, _mean_age_gyr(model, params, field=False), rtol=2e-4)


def test_mean_age_is_smooth_as_the_onset_crosses_a_node():
    """41 onsets, 1 % wide, around one node of the field's grid."""
    b = _evaluate("dpl", PARAMS)
    node_gyr = float(b.sfh_lbt_grid[238]) / 1e9
    fracs = jnp.linspace(0.995, 1.005, 41) * node_gyr / float(b.t_obs_gyr)
    ages = jax.lax.map(
        lambda f: _mean_age_gyr("dpl", {**PARAMS, "sfh_field_xi": XI, "sfh_dpl_age_frac": f}),
        fracs,
    )
    steps = np.abs(np.diff(ages))
    assert steps.max() < 2.0 * np.median(steps)


@pytest.mark.parametrize("model", ["dpl", ["tsnorm", "dpl"]], ids=str)
def test_onset_gradient_matches_the_central_difference(model):
    def f(x):
        return _mean_age_gyr(model, {**PARAMS, "sfh_field_xi": XI, "sfh_dpl_age_frac": x})

    x, h = 0.55, 1e-5
    central = (f(x + h) - f(x - h)) / (2 * h)
    np.testing.assert_allclose(jax.grad(f)(x), central, rtol=1e-3)


def test_the_history_is_unchanged_at_the_field_nodes():
    """The published history and the integrand's function agree at the nodes."""
    b = _evaluate("dpl", {**PARAMS, "sfh_field_xi": XI})
    np.testing.assert_allclose(
        b.age_sfh_fn(b.sfh_lbt_grid, **b.sfh_kwargs), b.sfr_history, rtol=1e-12
    )

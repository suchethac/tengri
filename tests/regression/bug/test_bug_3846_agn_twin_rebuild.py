# SPDX-License-Identifier: BSD-3-Clause
"""The AGN recipes rebuild as their tabulated twin, so FeaturePrecomp can verify them (#3846).

Two defects hid behind one broad ``except``: ``composable_agn`` does not rebuild from its own
``to_dict()`` (both ``agn_torus_frac`` and the IR fraction are written explicitly, and the build
refuses that pair), and ``agn_panchromatic``'s twin is refused by the build-time AGN flat check,
which needs runtime arrays a tabulated SFH does not have yet.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri import SEDModel, recipes
from tengri.forward.precompute_report import engagement_reports
from tengri.inference.fitter import Fitter

pytestmark = pytest.mark.regression_bug


@pytest.fixture(scope="module")
def composable(ssp_data_fsps, synthetic_tophat_obs):
    # approx is a build option, not part of the grammar to_dict returns; both sides stay exact.
    groups = {k: v for k, v in recipes.composable_agn().items() if k != "approx"}
    return SEDModel.build(ssp_data=ssp_data_fsps, observation=synthetic_tophat_obs, **groups)


@pytest.fixture(scope="module")
def panchromatic(ssp_data_fsps, synthetic_tophat_obs):
    return SEDModel.build(
        ssp_data=ssp_data_fsps, observation=synthetic_tophat_obs, **recipes.agn_panchromatic()
    )


def test_composable_agn_rebuilds_from_its_own_to_dict(
    composable, ssp_data_fsps, synthetic_tophat_obs
):
    rebuilt = SEDModel.build(
        ssp_data=ssp_data_fsps, observation=synthetic_tophat_obs, **composable.to_dict()
    )
    params = dict(composable.spec.sample(jax.random.PRNGKey(0)))
    np.testing.assert_allclose(
        np.asarray(rebuilt.predict_photometry(params)),
        np.asarray(composable.predict_photometry(params)),
        rtol=1e-12,
    )


def test_agn_panchromatic_tabulated_twin_builds(panchromatic):
    from tengri.components.nebular.nebular_grid_precompute import _tabulated_sfh_twin

    assert isinstance(_tabulated_sfh_twin(panchromatic), SEDModel)


# The two wordings a failed twin rebuild has taken: the nebular-grid probe (#3526) and the
# per-age grid (nebular_grid_per_age.py).
_TWIN_REBUILD_FAILURES = ("building that twin failed", "twin of the model cannot be built")


@pytest.mark.parametrize("recipe", [recipes.agn_panchromatic, recipes.composable_agn])
def test_agn_recipe_decline_does_not_blame_the_twin_build(
    recipe, ssp_data_fsps, synthetic_tophat_obs
):
    fitter = _fitter(recipe(), ssp_data_fsps, synthetic_tophat_obs)
    (report,) = engagement_reports(fitter)
    reason = report.feature_precomp.reason or ""
    assert not any(marker in reason for marker in _TWIN_REBUILD_FAILURES), reason


def _fitter(groups, ssp_data, observation):
    model = SEDModel.build(ssp_data=ssp_data, observation=observation, **groups)
    params = dict(model.spec.sample(jax.random.PRNGKey(1)))
    pred = jnp.asarray(model.predict_photometry(params))
    return Fitter(model, pred, 0.1 * jnp.abs(pred), data_type="photometry")

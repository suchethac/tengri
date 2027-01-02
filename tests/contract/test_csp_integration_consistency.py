# SPDX-License-Identifier: BSD-3-Clause
"""One age integration: the reported mass and the SED share their weights (#1500).

``csp_integration`` once gave the stellar mass a different set of age weights from
the ones the spectrum was built with. The argument is removed; passing it raises.
"""

from __future__ import annotations

import jax
import numpy as np
import pytest

from tengri import FREE, Fixed, SEDModel

pytestmark = pytest.mark.contract


def _model(ssp, obs, **kwargs):
    return SEDModel.build(
        ssp_data=ssp,
        observation=obs,
        sfh={"type": "dpl", "all_params": FREE},
        met={"type": "delta", "logzsol": Fixed(-0.3)},
        redshift=Fixed(0.1),
        igm={"type": "none"},
        **kwargs,
    )


def test_reported_mass_matches_the_sed_path(synthetic_ssp_wide, synthetic_tophat_obs):
    """The reported stellar mass is the sum of the age weights the SED was built from."""
    model = _model(synthetic_ssp_wide, synthetic_tophat_obs)
    params = model.spec.sample(jax.random.PRNGKey(0))
    reported = float(np.asarray(model._predict_sfh_quantities(params).stellar_mass))
    from_state = float(np.sum(np.asarray(model.predict_state(params).derived["age_weights"])))
    np.testing.assert_allclose(reported, from_state, rtol=1e-10)


@pytest.mark.parametrize("value", ["trapz", "dsps_native"])
def test_csp_integration_is_refused(synthetic_ssp_wide, synthetic_tophat_obs, value):
    """The old default raises too, and the message names the replacement."""
    with pytest.raises(TypeError, match=r"csp_integration.*removed.*age_kernel"):
        _model(synthetic_ssp_wide, synthetic_tophat_obs, csp_integration=value)

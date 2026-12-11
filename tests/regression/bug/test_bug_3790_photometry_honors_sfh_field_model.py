# SPDX-License-Identifier: BSD-3-Clause
"""#3790: photometry draws its GP field with the model's ``sfh_field_model``.

The field kernel is one build-time setting. The SFH the photometry is computed
from (the published ``sfr_history``) and ``predict_sfh`` must draw the field
with that kernel, so a model whose kernel is not the default ``drw`` has
photometry that follows its own SFH. Here a 5x-scaled DRW stands in for a
second kernel, and each model's photometry must follow its own SFH.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri import FREE, Fixed, SEDModel, WavePrecomp
from tengri.components.stellar.sfh.gp_sfh import compute_sqrt_power_drw
from tengri.components.stellar.sfh.registry import FIELD_MODEL_REGISTRY, SFH_REGISTRY

pytestmark = pytest.mark.regression_bug

SCALED = "test_scaled_drw"


def _scaled_drw(*args, **kwargs):
    return 5.0 * compute_sqrt_power_drw(*args, **kwargs)


@pytest.fixture
def build(synthetic_ssp_wide, synthetic_tophat_obs, monkeypatch):
    monkeypatch.setitem(FIELD_MODEL_REGISTRY, SCALED, _scaled_drw)

    def _build(kernel, approx):
        monkeypatch.setitem(SFH_REGISTRY["field"].settings, "sfh_field_model", kernel)
        return SEDModel.build(
            ssp_data=synthetic_ssp_wide,
            observation=synthetic_tophat_obs,
            approx=approx,
            sfh={"type": ["dpl", "field"], "all_params": FREE},
            redshift=Fixed(0.1),
        )

    return _build


@pytest.mark.parametrize("approx", [None, WavePrecomp()], ids=["exact", "wave_precomp"])
def test_photometry_follows_the_models_field_kernel(build, approx):
    """Two models differing only in ``sfh_field_model`` have different photometry,
    and each model's photometry is computed from the SFH its ``predict_sfh`` returns."""
    model_drw = build("drw", approx)
    model_scaled = build(SCALED, approx)
    assert model_drw._gp_kernel == "drw"
    assert model_scaled._gp_kernel == SCALED

    params = model_drw.spec.sample(jax.random.PRNGKey(0))
    xi = np.random.default_rng(3).standard_normal(256)
    params = {**params, "sfh_field_xi": jnp.asarray(xi)}

    f_drw = np.asarray(model_drw.predict_photometry(params))
    f_scaled = np.asarray(model_scaled.predict_photometry(params))
    max_reldiff = float(np.max(np.abs(f_drw - f_scaled) / np.abs(f_drw)))
    assert max_reldiff > 1e-6, (
        f"photometry ignores the field kernel (max_reldiff={max_reldiff:.3e})"
    )


@pytest.mark.parametrize("kernel", ["drw", SCALED])
def test_photometry_sfh_is_predict_sfh(build, kernel):
    """The SFH the photometry is computed from equals the SFH ``predict_sfh`` returns."""
    model = build(kernel, None)
    params = model.spec.sample(jax.random.PRNGKey(0))
    params = {**params, "sfh_field_xi": jnp.asarray(np.random.default_rng(3).standard_normal(256))}

    sfr_photometry = np.asarray(model.predict_state(params).derived["sfr_history"])
    sfr_predict = np.asarray(model.predict_sfh(params, grid="native")["sfr_full"])
    np.testing.assert_allclose(sfr_photometry, sfr_predict, rtol=1e-10, atol=0.0)

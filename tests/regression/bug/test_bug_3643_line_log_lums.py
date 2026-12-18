# SPDX-License-Identifier: BSD-3-Clause
"""Regression for #3643 item 5: a float32-safe log carrier for line luminosities."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from tengri import SEDModel, recipes

pytestmark = pytest.mark.regression_bug

_HALPHA_AA = 6564.61


def _model_and_params(ssp_data_fsps):
    model = SEDModel.build(ssp_data=ssp_data_fsps, **recipes.star_forming_photometry())
    return model, model.spec.sample(jax.random.PRNGKey(0))


def test_float64_log_accessors_match_linear(ssp_data_fsps):
    """In float64, ``all_log_lums`` / ``get_log`` reproduce the erg/s values."""
    model, params = _model_and_params(ssp_data_fsps)
    pred = model.predict(params)
    lums = pred.lines.all_lums
    assert lums.size > 0
    assert jnp.all(jnp.isfinite(lums))
    assert jnp.allclose(pred.lines.all_log_lums, jnp.log10(lums), rtol=0, atol=1e-12)
    assert jnp.allclose(
        pred.lines.get_log(_HALPHA_AA), jnp.log10(pred.lines.get(_HALPHA_AA)), rtol=0, atol=1e-12
    )


def test_float32_log_accessors_finite_linear_raises(ssp_data_fsps):
    """In float32 the log carrier stays finite while erg/s accessors raise."""
    with jax.enable_x64(False):
        model, params = _model_and_params(ssp_data_fsps)
        pred = model.predict(params)
        logs = pred.lines.all_log_lums
        assert logs.size > 0
        assert jnp.all(jnp.isfinite(logs))
        assert float(jnp.max(logs)) > 38.53  # overflow is real, not vacuous
        assert jnp.isfinite(pred.lines.get_log(_HALPHA_AA))
        with pytest.raises(ValueError, match="all_log_lums"):
            _ = pred.lines.all_lums
        with pytest.raises(ValueError, match="all_log_lums"):
            _ = pred.lines.get(_HALPHA_AA)

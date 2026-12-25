# SPDX-License-Identifier: BSD-3-Clause
"""Regression for #3643 item 5: a float32-safe log carrier for line luminosities."""

from __future__ import annotations

import warnings

import jax
import jax.numpy as jnp
import pytest

from tengri import SEDModel, recipes
from tengri.forward import prediction as prediction_module, sed_model as sed_model_module
from tengri.forward.component_factory import state_to_emission_lines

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


def _dust_off_model(ssp_data_fsps):
    """Star-forming recipe with dust switched off (no attenuated line catalog)."""
    groups = dict(recipes.star_forming_photometry())
    groups["dust_attenuation"] = {"type": "none"}
    return SEDModel.build(ssp_data=ssp_data_fsps, **groups)


def test_intrinsic_log10_fallback_when_log_line_lums_missing(ssp_data_fsps):
    """_ensure_lines falls back to ``log10(lums)`` when neither log key is present.

    With dust off, ``log_line_lums_attenuated`` is never published. Removing
    ``log_line_lums`` from the derived state handed to ``_ensure_lines`` forces
    the intrinsic-path fallback ``line_log_lums = log10(lums)``.
    """
    model = _dust_off_model(ssp_data_fsps)
    params = model.spec.sample(jax.random.PRNGKey(0))
    pred = model.predict(params)

    orig_ensure = prediction_module.Prediction._ensure_lines

    def _ensure_without_log_lums(self):
        self._ensure_sfh()
        state = self._cache["_state"]
        kept = {k: v for k, v in state.derived.items() if k != "log_line_lums"}
        self._cache["_state"] = state.with_(derived=kept)
        orig_ensure(self)

    prediction_module.Prediction._ensure_lines = _ensure_without_log_lums
    try:
        lums = pred.lines.all_lums
        logs = pred.lines.all_log_lums
    finally:
        prediction_module.Prediction._ensure_lines = orig_ensure

    assert lums.size > 0
    assert jnp.all(jnp.isfinite(lums))
    assert logs.shape == lums.shape
    assert jnp.all(jnp.isfinite(logs))
    assert jnp.allclose(logs, jnp.log10(lums), rtol=0, atol=1e-12)


def test_predict_emission_lines_falls_back_to_log10_attenuated(ssp_data_fsps):
    """predict_emission_lines falls back to ``log10(atten_lums)`` when the attenuated
    catalog is absent.

    A dusty two-component Calzetti model publishes ``log_line_lums_attenuated``.
    Removing it from the derived state forces the ``_attenuate_line_catalog``
    path, so ``all_log_lums`` must equal ``log10(all_lums)`` of the attenuated
    catalog and differ from the intrinsic log luminosities.
    """
    model = SEDModel.build(ssp_data=ssp_data_fsps, **recipes.star_forming_photometry())
    params = model.spec.sample(jax.random.PRNGKey(0))

    # Intrinsic (unattenuated) line luminosities, for the attenuated-vs-intrinsic check.
    intrinsic_state = model.predict_state(params)
    intrinsic_log = jnp.log10(state_to_emission_lines(intrinsic_state).all_lums)

    orig_predict_state = sed_model_module.SEDModel._predict_state_scaled

    def _predict_state_without_attenuated(self, p, *a, **k):
        state = orig_predict_state(self, p, *a, **k)
        derived = dict(state.derived)
        derived.pop("log_line_lums_attenuated", None)
        return state.with_(derived=derived)

    sed_model_module.SEDModel._predict_state_scaled = _predict_state_without_attenuated
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            result = model.predict_emission_lines(params)
    finally:
        sed_model_module.SEDModel._predict_state_scaled = orig_predict_state

    assert result.all_lums.size > 0
    assert jnp.all(jnp.isfinite(result.all_lums))
    assert jnp.allclose(result.all_log_lums, jnp.log10(result.all_lums), rtol=0, atol=1e-12)
    assert jnp.any(jnp.abs(result.all_log_lums - intrinsic_log) > 1e-3)


def test_state_to_emission_lines_log10_fallback(ssp_data_fsps):
    """A state with ``line_lums`` but no ``log_line_lums`` still gives a full log catalog."""
    model = _dust_off_model(ssp_data_fsps)
    state = model.predict_state(model.spec.sample(jax.random.PRNGKey(0)))
    kept = {k: v for k, v in state.derived.items() if k != "log_line_lums"}
    lines = state_to_emission_lines(state.with_(derived=kept))

    assert lines.all_lums.size > 0
    assert lines.all_log_lums.shape == lines.all_lums.shape
    log_halpha = float(lines.get_log(_HALPHA_AA))
    assert log_halpha == pytest.approx(float(jnp.log10(lines.get(_HALPHA_AA))), abs=1e-12)


def test_get_log_without_a_log_catalog_reads_the_linear_one():
    """``EmissionLines`` built without ``all_log_lums`` answers ``get_log`` from ``all_lums``."""
    headline = {
        k: jnp.nan
        for k in prediction_module.EmissionLines._fields
        if k not in ("all_waves", "all_lums", "all_log_lums")
    }
    lines = prediction_module.EmissionLines(
        all_waves=jnp.array([4862.7, _HALPHA_AA]), all_lums=jnp.array([1.0e40, 1.0e41]), **headline
    )
    assert float(lines.get_log(_HALPHA_AA)) == pytest.approx(41.0, abs=1e-12)
    assert jnp.isnan(lines.get_log(9000.0))

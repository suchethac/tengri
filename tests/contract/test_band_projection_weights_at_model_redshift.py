# SPDX-License-Identifier: BSD-3-Clause
"""Band projection at the model's own fixed redshift takes the registered weights.

A model with a ``Fixed`` redshift registers its band weights once at build
(:meth:`BandSpec.register_fixed_weights`). The emitter callers that pass their model's own
redshift say so with ``at_model_redshift=True``, and then ``project_bands`` uses the weights
without reading the redshift's value, so a fit objective (where that value is a tracer) has
no union-grid sort. Every other call keeps the quadrature.
"""

from __future__ import annotations

import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri import DEFAULT, FREE, Fixed, SEDModel, Uniform, WavePrecomp
from tengri.components.lyc import LYMAN_LIMIT_AA
from tengri.utils.band_projection import BandSpec, project_bands

pytestmark = pytest.mark.contract

_SORT = re.compile(r"stablehlo\.sort\b")
_WAVE = np.geomspace(900.0, 60000.0, 2000)
_Z = 0.1
_Z_STEP = 0.5


def _step_sed() -> np.ndarray:
    """SED with a sharp step at the Lyman limit (911.76 A rest)."""
    return np.where(_WAVE < LYMAN_LIMIT_AA, 0.2, 2.0) * (_WAVE / 5000.0) ** -0.3


def _step_spec(lyc_gate: bool) -> BandSpec:
    """Spec whose first band straddles the observed Lyman edge at _Z_STEP."""
    centers = np.array([1400.0, 4000.0, 9000.0])
    filters = [np.linspace(c * 0.7, c * 1.3, 60) for c in centers]
    trans = [
        np.clip(1.0 - np.abs(f - c) / (0.3 * c), 0.0, None)
        for f, c in zip(filters, centers, strict=True)
    ]
    return BandSpec(
        filters=(filters, trans), convention="bessell", n_subbands=None, lyc_gate=lyc_gate
    )


def _build(ssp, obs, redshift):
    """Cue nebular emission behind a two-component screen: the nebular band projection reads z."""
    return SEDModel.build(
        ssp_data=ssp,
        observation=obs,
        approx=WavePrecomp(),
        dust_attenuation={"type": "two_component", "law": "calzetti", "all_params": FREE},
        neb={"type": "cue", "all_params": Fixed(DEFAULT)},
        redshift=redshift,
    )


def _photometry(model, theta):
    return np.asarray(model.predict_photometry(theta))


def _filter_spec() -> BandSpec:
    centers = np.array([1500.0, 4000.0, 9000.0, 30000.0])
    filters = [np.linspace(c * 0.7, c * 1.3, 40) for c in centers]
    trans = [
        np.clip(1.0 - np.abs(f - c) / (0.3 * c), 0.0, None)
        for f, c in zip(filters, centers, strict=True)
    ]
    return BandSpec(
        filters=(filters, trans), convention="bessell", n_subbands=None, lyc_gate=False
    )


def _registered_spec() -> BandSpec:
    spec = _filter_spec()
    spec.register_fixed_weights(_WAVE, _Z)
    return spec


@pytest.fixture
def lookups(monkeypatch):
    """Count the registry lookups in ``project_bands`` and whether each found weights."""
    found = []
    original = BandSpec.registered_weights

    def counting(self, n_wave):
        result = original(self, n_wave)
        found.append(result is not None)
        return result

    monkeypatch.setattr(BandSpec, "registered_weights", counting)
    return found


def test_fit_objective_at_fixed_redshift_uses_weights_and_agrees(
    synthetic_ssp_wide, synthetic_tophat_obs, lookups, monkeypatch
):
    from tengri.inference.context import InferenceContext
    from tengri.inference.fitter import Fitter

    model = _build(synthetic_ssp_wide, synthetic_tophat_obs, Fixed(0.05))
    theta = dict(model.spec.sample(jax.random.PRNGKey(0)))
    truth = _photometry(model, theta)
    flux, noise = jnp.asarray(truth), jnp.asarray(0.05 * truth)

    def objective():
        jax.clear_caches()
        fitter = Fitter(model, flux, noise, data_type="photometry")
        ctx = InferenceContext.from_target(fitter)
        x0 = ctx.initial_params(jax.random.PRNGKey(1))
        return float(ctx.neg_log_posterior_fn(x0, ctx.data_args))

    value_weights = objective()
    assert any(lookups), "the fit objective at a fixed redshift never found the weights"
    monkeypatch.setattr(BandSpec, "registered_weights", lambda self, n_wave: None)
    np.testing.assert_allclose(value_weights, objective(), rtol=1e-12, atol=0.0)


def test_lowered_projection_at_model_redshift_has_no_sort():
    registered = _registered_spec()
    sed = jnp.asarray((_WAVE / 5000.0) ** -1.5)
    wave = jnp.asarray(_WAVE)
    text = (
        jax.jit(lambda L, z: project_bands(L, wave, registered, z, at_model_redshift=True))
        .lower(sed, jnp.asarray(_Z))
        .as_text()
    )
    assert not _SORT.search(text)


def test_other_routes_take_the_quadrature_bit_identically():
    registered = _registered_spec()
    plain = _filter_spec()
    sed = jnp.asarray((_WAVE / 5000.0) ** -1.5)
    wave = jnp.asarray(_WAVE)
    trans = jnp.asarray(0.5 + 0.5 * np.cos(_WAVE / 3000.0))
    cases = (
        {"at_model_redshift": False},
        {"at_model_redshift": True, "node_transmission": trans},
        {"at_model_redshift": True, "select": jnp.asarray([0, 2])},
    )
    for kwargs in cases:
        np.testing.assert_array_equal(
            np.asarray(project_bands(sed, wave, registered, _Z, **kwargs)),
            np.asarray(project_bands(sed, wave, plain, _Z, **kwargs)),
            err_msg=str(kwargs),
        )
    text = (
        jax.jit(lambda L: project_bands(L, wave, registered, _Z, at_model_redshift=False))
        .lower(sed)
        .as_text()
    )
    assert _SORT.search(text)


def test_free_redshift_model_is_unchanged_by_the_registration(
    synthetic_ssp_wide, synthetic_tophat_obs, lookups, monkeypatch
):
    model = _build(synthetic_ssp_wide, synthetic_tophat_obs, Uniform(0.05, 0.3))
    theta = dict(model.spec.sample(jax.random.PRNGKey(0)))
    default = _photometry(model, theta)
    assert lookups and not any(lookups), "a free-redshift model found registered weights"
    monkeypatch.setattr(BandSpec, "registered_weights", lambda self, n_wave: None)
    np.testing.assert_array_equal(default, _photometry(model, theta))


def test_model_at_another_fixed_redshift_matches_a_fresh_build(
    synthetic_ssp_wide, synthetic_tophat_obs
):
    """Each build owns its band spec: a second fixed redshift never reads the first one's."""
    first = _build(synthetic_ssp_wide, synthetic_tophat_obs, Fixed(0.05))
    second = _build(synthetic_ssp_wide, synthetic_tophat_obs, Fixed(0.2))
    fresh = _build(synthetic_ssp_wide, synthetic_tophat_obs, Fixed(0.2))
    theta = dict(second.spec.sample(jax.random.PRNGKey(0)))
    bands_first = first.predict_state(theta).derived["phot_band_spec"]
    bands_second = second.predict_state(theta).derived["phot_band_spec"]
    assert bands_first is not bands_second
    np.testing.assert_allclose(
        _photometry(second, theta), _photometry(fresh, theta), rtol=1e-12, atol=0.0
    )


@pytest.mark.parametrize("lyc_gate", [False, True])
def test_at_model_redshift_matches_generic_on_lyc_step(lyc_gate):
    """Registered weights reproduce the generic gated integral on a Lyman-step SED."""
    spec = _step_spec(lyc_gate)
    edge_obs = LYMAN_LIMIT_AA * (1.0 + _Z_STEP)
    fw = spec.filters[0][0]
    assert fw[0] < edge_obs < fw[-1], "fixture bug: no band straddles the Lyman edge"
    spec.register_fixed_weights(_WAVE, _Z_STEP)
    # Without this, a missing registration falls back to the generic path and passes.
    assert spec.registered_weights(_WAVE.size) is not None
    sed, wave = jnp.asarray(_step_sed()), jnp.asarray(_WAVE)
    fast = np.asarray(project_bands(sed, wave, spec, _Z_STEP, at_model_redshift=True))
    generic = np.asarray(project_bands(sed, wave, spec, _Z_STEP, at_model_redshift=False))
    np.testing.assert_allclose(fast, generic, rtol=1e-12, atol=0.0)


def test_at_model_redshift_honours_lyc_gate():
    """Ignoring the gate would give the same straddling-band result for both specs."""
    ungated = _step_spec(False)
    ungated.register_fixed_weights(_WAVE, _Z_STEP)
    gated = ungated.replace(lyc_gate=True)
    assert gated.registered_weights(_WAVE.size) is not None
    sed, wave = jnp.asarray(_step_sed()), jnp.asarray(_WAVE)
    plain = np.asarray(project_bands(sed, wave, ungated, _Z_STEP, at_model_redshift=True))
    edged = np.asarray(project_bands(sed, wave, gated, _Z_STEP, at_model_redshift=True))
    rel = np.abs(edged[0] - plain[0]) / np.abs(plain[0])
    assert rel > 1e-6, f"lyc_gate had no effect on the straddling band (rel diff {rel})"

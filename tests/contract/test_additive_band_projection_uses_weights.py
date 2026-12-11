# SPDX-License-Identifier: BSD-3-Clause
"""An additive emitter on a fixed redshift projects through the registered band weights.

The weights replace the union-grid sort of the quadrature in the compiled program. They
are used only for a model with a fixed redshift whose spectrum has the registered grid
length; a free-redshift model runs the quadrature route unchanged.
"""

from __future__ import annotations

import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import tengri
import tengri.components._band_projection as band_projection_mod
from tengri import DEFAULT, Fixed, Uniform, WavePrecomp
from tengri.utils.band_projection import BandSpec

pytestmark = pytest.mark.contract

_SORT = re.compile(r"stablehlo\.sort\b")


def _build(ssp, obs, redshift, *, tau_free=False):
    dust = {
        "type": "two_component",
        "law": "calzetti",
        "all_params": Fixed(DEFAULT),
        "tau_diff": Uniform(0.0, 2.0) if tau_free else Fixed(0.0),
        "tau_bc": Fixed(0.0),
    }
    shock = {"norm": "frac", "all_params": Fixed(DEFAULT), "frac": Fixed(0.8)}
    return tengri.SEDModel.build(
        ssp_data=ssp,
        observation=obs,
        approx=WavePrecomp(),
        sfh={"type": "const", "all_params": Fixed(DEFAULT)},
        neb={"type": "none"},
        dust_attenuation=dust,
        shock=shock,
        redshift=redshift,
    )


def _tau_key(theta) -> str:
    return next(k for k in theta if k.endswith("tau_diff"))


@pytest.fixture
def band_calls(monkeypatch):
    """Record, per ``project_bands`` call, whether it received weights."""
    calls = []
    original = band_projection_mod.project_bands

    def counting(*args, **kwargs):
        calls.append(kwargs.get("weights") is not None)
        return original(*args, **kwargs)

    monkeypatch.setattr(band_projection_mod, "project_bands", counting)
    return calls


@pytest.fixture
def quadrature_route(monkeypatch):
    """Bypass the registration so every projection takes the union quadrature."""
    monkeypatch.setattr(BandSpec, "fixed_weights", lambda self, n_wave: None)


def _photometry(model, theta):
    return np.asarray(model.predict_photometry(theta), dtype=np.float64)


def _projection_sort_count(bands, wave) -> int:
    """Sort operations in the lowered projection, with the grid passed as an argument."""

    def project(sed, grid, z):
        return band_projection_mod.project_additive_onto_photometry(
            None, sed, grid, jnp.zeros(1), bands, z
        )

    text = jax.jit(project).lower(jnp.ones_like(wave), wave, jnp.asarray(0.1)).as_text()
    return len(_SORT.findall(text))


def test_fixed_redshift_uses_weights_and_matches_quadrature(
    synthetic_ssp_wide, synthetic_tophat_obs, band_calls, monkeypatch
):
    m = _build(synthetic_ssp_wide, synthetic_tophat_obs, Fixed(0.1))
    theta = dict(m.spec.sample(jax.random.PRNGKey(0)))
    with_weights = _photometry(m, theta)
    assert any(band_calls), "fixed redshift: no projection received the registered weights"
    monkeypatch.setattr(BandSpec, "fixed_weights", lambda self, n_wave: None)
    band_calls.clear()
    quad = _photometry(m, theta)
    assert not any(band_calls)
    np.testing.assert_allclose(with_weights, quad, rtol=1e-12, atol=0.0)


def test_weights_remove_sort_operations_from_the_projection(
    synthetic_ssp_wide, synthetic_tophat_obs, monkeypatch
):
    m = _build(synthetic_ssp_wide, synthetic_tophat_obs, Fixed(0.1))
    theta = dict(m.spec.sample(jax.random.PRNGKey(0)))
    bands = m.predict_state(theta).derived["phot_band_spec"]
    wave = jnp.asarray(m.ssp_data.ssp_wave)
    n_weights = _projection_sort_count(bands, wave)
    monkeypatch.setattr(BandSpec, "fixed_weights", lambda self, n_wave: None)
    n_quad = _projection_sort_count(bands, wave)
    assert n_weights < n_quad, (
        f"stablehlo.sort count with weights {n_weights}, with quadrature {n_quad}"
    )


def test_free_redshift_passes_no_weights_and_is_unchanged(
    synthetic_ssp_wide, synthetic_tophat_obs, band_calls, monkeypatch
):
    m = _build(synthetic_ssp_wide, synthetic_tophat_obs, Uniform(0.05, 0.3))
    theta = dict(m.spec.sample(jax.random.PRNGKey(0)))
    default = _photometry(m, theta)
    assert band_calls and not any(band_calls)
    monkeypatch.setattr(BandSpec, "fixed_weights", lambda self, n_wave: None)
    np.testing.assert_array_equal(default, _photometry(m, theta))


def test_gradient_with_respect_to_tau_agrees(
    synthetic_ssp_wide, synthetic_tophat_obs, monkeypatch
):
    m = _build(synthetic_ssp_wide, synthetic_tophat_obs, Fixed(0.1), tau_free=True)
    theta = dict(m.spec.sample(jax.random.PRNGKey(0)))
    key = _tau_key(theta)

    def grad_tau():
        def total(tau):
            return jnp.sum(m.predict_photometry({**theta, key: tau}))

        return np.asarray(jax.grad(total)(jnp.asarray(theta[key], dtype=jnp.float64)))

    g_weights = grad_tau()
    monkeypatch.setattr(BandSpec, "fixed_weights", lambda self, n_wave: None)
    g_quad = grad_tau()
    np.testing.assert_allclose(g_weights, g_quad, rtol=1e-10, atol=0.0)


def test_gated_spec_uses_registered_weights_and_matches_default_route(band_calls):
    """A Lyman-gated spec on a fixed grid projects through the weights, same as the default."""
    from tengri.components.lyc import LYMAN_LIMIT_AA

    z = 0.1
    wave = np.geomspace(900.0, 60000.0, 2000)
    centers = np.array([1500.0, 4000.0, 9000.0, 30000.0])
    filters = [np.linspace(c * 0.7, c * 1.3, 40) for c in centers]
    trans = [1.0 - np.abs(f - c) / (0.3 * c) for f, c in zip(filters, centers, strict=True)]
    trans = [np.clip(t, 0.0, None) for t in trans]
    bands = BandSpec(
        filters=(filters, trans), convention="bessell", n_subbands=None, lyc_gate=True
    )
    bands.register_fixed_weights(wave, z)
    assert bands.fixed_weights(wave.size) is not None
    assert bands.fixed_weights(wave.size + 1) is None
    smooth = (wave / 5000.0) ** -1.5
    sed = jnp.asarray(np.where(wave < LYMAN_LIMIT_AA, 0.0, smooth))
    wave_j = jnp.asarray(wave)
    eff = jnp.zeros(len(centers))

    with_weights = band_projection_mod.project_additive_onto_photometry(
        None, sed, wave_j, eff, bands, jnp.asarray(z)
    )
    assert any(band_calls), "gated spec on the registered grid: no projection got weights"
    band_calls.clear()
    default = band_projection_mod.project_bands(sed, wave_j, bands, jnp.asarray(z))
    assert not any(band_calls)
    np.testing.assert_allclose(np.asarray(with_weights), np.asarray(default), rtol=1e-12, atol=0.0)

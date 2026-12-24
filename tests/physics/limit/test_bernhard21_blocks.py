# SPDX-License-Identifier: BSD-3-Clause
"""Bernhard+2021 torus blocks: energy conservation, sub-micron cut, silicate off.

Covers the two registered torus blocks ``bernhard21_a`` and ``bernhard21_b``
wrapping ``tengri.components.agn.bernhard21.bernhard21_agn_lnu``:

* energy conservation: integral of L_lambda over all wavelengths equals
  ``agn_torus_frac * 10**agn_log_lbol * L_SUN``;
* exactly zero below 10 000 A and exactly zero at ``agn_torus_frac == 0``,
  with finite gradients;
* ``jax.jit`` and ``jax.vmap`` match eager evaluation;
* silicate off matches the continuum-only evaluation exactly and differs from
  ``log_si_ratio = 0``;
* the names resolve through the torus block registry.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import tengri
from tengri.components.agn.bernhard21 import bernhard21_agn_lnu
from tengri.components.agn.blocks._protocol import AGN_BLOCKS, resolve_agn_block
from tengri.components.agn.blocks.bernhard21_blocks import (
    _SILICATE_OFF,
    _normalization_ratio,
)
from tengri.utils.physics_constants import C_AA, L_SUN

pytestmark = pytest.mark.limit

_WAVE = np.geomspace(1e-4, 1e14, 40000)
_LBOL = 11.0
_FRACS = (0.05, 0.3)
_RTOL_POWER = 1e-3

_TEMPLATES = ("A", "B")
_BLOCK_NAMES = ("bernhard21_a", "bernhard21_b")


def _block(template):
    return AGN_BLOCKS["torus"][f"bernhard21_{template.lower()}"]


def _bolometric_power(l_lambda):
    """Integral over frequency of L_nu = L_lambda * lambda^2 / c [erg/s]."""
    nu = C_AA / _WAVE
    l_nu = np.asarray(l_lambda) * _WAVE**2 / C_AA
    order = np.argsort(nu)
    return float(np.trapezoid(l_nu[order], nu[order]))


@pytest.mark.conservation
@pytest.mark.parametrize("template", _TEMPLATES)
@pytest.mark.parametrize("frac", _FRACS)
def test_torus_reprocesses_declared_fraction(template, frac):
    """The block integrates to agn_torus_frac * 10**agn_log_lbol * L_SUN."""
    fn = _block(template)
    got = _bolometric_power(
        np.asarray(fn(_WAVE, agn_log_lbol=_LBOL, l5100_disc=1.0, agn_torus_frac=frac))
    )
    target = frac * 10.0**_LBOL * L_SUN
    assert got == pytest.approx(target, rel=_RTOL_POWER)


@pytest.mark.bounds
@pytest.mark.parametrize("template", _TEMPLATES)
def test_torus_is_exactly_zero_below_one_micron(template):
    """L_lambda is exactly zero for every wavelength < 10 000 A."""
    fn = _block(template)
    out = np.asarray(fn(_WAVE, agn_log_lbol=_LBOL, l5100_disc=1.0, agn_torus_frac=0.3))
    below = _WAVE < 1.0e4
    np.testing.assert_array_equal(out[below], 0.0)
    assert np.any(out[~below] > 0.0)


@pytest.mark.limit
@pytest.mark.parametrize("template", _TEMPLATES)
def test_torus_is_exactly_zero_at_frac_zero(template):
    """At agn_torus_frac == 0 the SED is exactly zero everywhere."""
    fn = _block(template)
    out = np.asarray(fn(_WAVE, agn_log_lbol=_LBOL, l5100_disc=1.0, agn_torus_frac=0.0))
    np.testing.assert_array_equal(out, 0.0)
    nonzero = np.asarray(fn(_WAVE, agn_log_lbol=_LBOL, l5100_disc=1.0, agn_torus_frac=0.3))
    assert np.max(nonzero) > 0.0


@pytest.mark.gradient
@pytest.mark.parametrize("template", _TEMPLATES)
@pytest.mark.parametrize("frac", (0.0, 0.2))
def test_gradients_finite_at_frac(template, frac):
    """jax.grad wrt agn_torus_frac and agn_log_lbol is finite at frac 0 and 0.2."""
    fn = _block(template)

    def total(wave, lbol, ftor):
        return jnp.sum(fn(wave, agn_log_lbol=lbol, l5100_disc=1.0, agn_torus_frac=ftor))

    # Populate the lazy normalization cache before any tracing.
    _ = fn(_WAVE, agn_log_lbol=_LBOL, l5100_disc=1.0, agn_torus_frac=frac)

    grad_frac = jax.grad(total, argnums=2)(_WAVE, _LBOL, frac)
    grad_lbol = jax.grad(total, argnums=1)(_WAVE, _LBOL, frac)
    assert jnp.isfinite(grad_frac)
    assert jnp.isfinite(grad_lbol)
    if frac > 0.0:
        assert grad_frac > 0.0
        assert grad_lbol > 0.0
    else:
        # grad-assert: finite-only — at agn_torus_frac == 0 the block is the constant 0, so
        # both gradients are exactly zero by construction; finiteness is the claim here.
        assert grad_frac == 0.0
        assert grad_lbol == 0.0


@pytest.mark.parametrize("template", _TEMPLATES)
def test_jit_matches_eager(template):
    """jax.jit of the block matches eager evaluation."""
    fn = _block(template)
    # Eager call populates the lazy normalization cache.
    eager = np.asarray(fn(_WAVE, agn_log_lbol=_LBOL, l5100_disc=1.0, agn_torus_frac=0.2))
    jitted = np.asarray(jax.jit(fn)(_WAVE, agn_log_lbol=_LBOL, l5100_disc=1.0, agn_torus_frac=0.2))
    np.testing.assert_allclose(jitted, eager, rtol=1e-12, atol=0.0)


@pytest.mark.parametrize("template", _TEMPLATES)
def test_vmap_matches_eager(template):
    """jax.vmap over agn_log_lbol matches the eager loop."""
    fn = _block(template)
    lbols = jnp.array([10.5, 11.0, 11.5])
    vmapped = np.asarray(
        jax.vmap(lambda lbol: fn(_WAVE, agn_log_lbol=lbol, l5100_disc=1.0, agn_torus_frac=0.2))(
            lbols
        )
    )
    eager = np.asarray(
        [fn(_WAVE, agn_log_lbol=float(lbol), l5100_disc=1.0, agn_torus_frac=0.2) for lbol in lbols]
    )
    np.testing.assert_allclose(vmapped, eager, rtol=1e-12, atol=0.0)


@pytest.mark.bounds
@pytest.mark.parametrize("template", _TEMPLATES)
def test_silicate_off_matches_continuum_exactly(template):
    """Silicate-off output equals the continuum-only evaluation exactly."""
    fn = _block(template)
    frac = 0.3
    log_l_ir = _LBOL + np.log10(frac) - np.log10(_normalization_ratio(template))
    l_nu = bernhard21_agn_lnu(_WAVE, log_l_ir, _SILICATE_OFF, template=template)
    expected = np.where(_WAVE < 1.0e4, 0.0, l_nu) * C_AA / _WAVE**2
    got = np.asarray(fn(_WAVE, agn_log_lbol=_LBOL, l5100_disc=1.0, agn_torus_frac=frac))
    np.testing.assert_array_equal(got, expected)

    # With the silicate switched on the spectrum must differ.
    l_nu_si = bernhard21_agn_lnu(_WAVE, log_l_ir, 0.0, template=template)
    expected_si = np.where(_WAVE < 1.0e4, 0.0, l_nu_si) * C_AA / _WAVE**2
    assert not np.array_equal(got, expected_si)


@pytest.mark.parametrize("template", _TEMPLATES)
def test_registered_names_resolve(template):
    """bernhard21_a / bernhard21_b resolve through the torus block registry."""
    name = f"bernhard21_{template.lower()}"
    assert name in AGN_BLOCKS["torus"]
    resolved = resolve_agn_block("torus", name)
    assert resolved is _block(template)
    names = [m["name"] for m in tengri.list_agn_blocks(category="torus")]
    assert name in names


@pytest.mark.parametrize("template", _TEMPLATES)
def test_first_call_inside_jit(template):
    """A cold normalization cache is filled correctly when first reached under jax.jit."""
    fn = _block(template)
    eager = np.asarray(fn(_WAVE, agn_log_lbol=_LBOL, l5100_disc=1.0, agn_torus_frac=0.2))
    _normalization_ratio.cache_clear()
    jax.clear_caches()
    cold = np.asarray(
        jax.jit(
            lambda lbol, frac: fn(_WAVE, agn_log_lbol=lbol, l5100_disc=1.0, agn_torus_frac=frac)
        )(_LBOL, 0.2)
    )
    np.testing.assert_allclose(cold, eager, rtol=1e-12, atol=0.0)

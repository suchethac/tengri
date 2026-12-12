# SPDX-License-Identifier: BSD-3-Clause
"""The fixed-grid band weights reproduce the union-quadrature band integral.

``union_quadrature_weights`` turns the per-band union-grid quadrature
(:func:`lnu_filter_integral_batch`) into a matrix ``W`` and a denominator ``D`` with

    (W @ L) / max(D, tiny) == lnu_filter_integral_batch(L, ...)

for every SED ``L`` on the fixed grid. ``project_bands(..., weights=(W, D))`` runs that
product, and its compiled program has no sort and no while loop.
"""

from __future__ import annotations

import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri.observation.photometry import lnu_filter_integral_batch, union_quadrature_weights
from tengri.utils.band_projection import BandSpec, project_bands
from tengri.utils.filter_convention import FilterConvention
from tengri.utils.scale import representable_denominator

pytestmark = pytest.mark.contract

N_NODES = 2000
REDSHIFTS = (0.0, 0.05, 2.0)
CONVENTIONS = (FilterConvention.BESSELL, FilterConvention.ENERGY)
RTOL = 1e-12  # worst observed 1.7e-14 (white-noise SEDs, energy); smooth SEDs 8.7e-16


def _sed_grid() -> np.ndarray:
    """Irregular ascending rest grid, 900 to 60000 A, with locally varying spacing."""
    rng = np.random.default_rng(1212)
    steps = rng.uniform(0.2, 1.8, N_NODES - 1) * (
        1.0 + 0.8 * np.sin(np.linspace(0.0, 9.0, N_NODES - 1)) ** 2
    )
    raw = np.concatenate([[0.0], np.cumsum(steps)])
    return 900.0 + raw * (59100.0 / raw[-1])


def _triangle(x: np.ndarray) -> np.ndarray:
    """Transmission peaked at the middle of ``x`` and zero at both ends."""
    half = 0.5 * (x[-1] - x[0])
    return np.clip(1.0 - np.abs(x - 0.5 * (x[0] + x[-1])) / half, 0.0, None)


def _spec(convention: FilterConvention) -> BandSpec:
    wave = _sed_grid()
    mid_gap = 0.5 * (wave[700] + wave[701])  # narrow band between two SED nodes at z = 0
    narrow = np.array([mid_gap - 1.0, mid_gap, mid_gap + 1.0])
    filters = [
        np.linspace(4000.0, 9000.0, 60),  # broad, inside the grid
        narrow,  # 2 A wide, between two SED nodes at z = 0
        np.linspace(55000.0, 65000.0, 40),  # runs off the red end of the grid at z = 0
        np.linspace(70000.0, 80000.0, 30),  # entirely off the grid at z = 0
        wave[100:160:3].copy(),  # nodes coincide with SED nodes at z = 0 (ties)
        np.linspace(5000.0, 6000.0, 300),  # fine sampling
    ]
    trans = [_triangle(f) for f in filters]
    return BandSpec(
        filters=(filters, trans), convention=convention, n_subbands=None, lyc_gate=False
    )


def _weights(spec: BandSpec, z: float):
    fw, ft = spec.padded()
    wave = _sed_grid()
    matrix, den = union_quadrature_weights(wave, fw, ft, z, spec.convention)
    return wave, fw, ft, matrix, den


def _spectra() -> tuple[list[np.ndarray], list[np.ndarray]]:
    wave = _sed_grid()
    rng = np.random.default_rng(7)
    smooth = [
        (wave / 5000.0) ** -1.5 * (1.0 + 0.4 * np.sin(2.0 * np.pi * wave / period + phase))
        for period, phase in zip(
            rng.uniform(1500.0, 8000.0, 5), rng.uniform(0.0, 6.28, 5), strict=True
        )
    ]
    rough = [rng.standard_normal(N_NODES) for _ in range(5)]
    return smooth, rough


@pytest.mark.parametrize("convention", CONVENTIONS, ids=lambda c: c.value)
def test_weights_match_union_quadrature(convention):
    """(W @ L) / max(D, tiny) equals the JAX union-grid integral, per family.

    Reports the worst relative difference per family (smooth and white-noise SEDs) and
    requires it to be within ``RTOL``. Bands whose reference is exactly 0 must be exactly 0.
    """
    spec = _spec(convention)
    floor = representable_denominator(1e-30)
    smooth, rough = _spectra()
    worst = {"smooth": 0.0, "rough": 0.0}
    for z in REDSHIFTS:
        wave, fw, ft, matrix, den = _weights(spec, z)
        ref_fn = jax.jit(
            lambda L, wave=wave, fw=fw, ft=ft, z=z: lnu_filter_integral_batch(
                L, jnp.asarray(wave), jnp.asarray(fw), jnp.asarray(ft), z, convention
            )
        )
        for family, spectra in (("smooth", smooth), ("rough", rough)):
            for L in spectra:
                ref = np.asarray(ref_fn(jnp.asarray(L)))
                got = (matrix @ L) / np.maximum(den, floor)
                zero = ref == 0.0
                assert np.all(got[zero] == 0.0), (z, family, got[zero])
                nonzero = ~zero
                rel = np.abs(got[nonzero] - ref[nonzero]) / np.abs(ref[nonzero])
                if rel.size:
                    worst[family] = max(worst[family], float(rel.max()))
    assert max(worst.values()) <= RTOL, f"worst relative difference by family: {worst}"


@pytest.mark.parametrize("convention", CONVENTIONS, ids=lambda c: c.value)
@pytest.mark.parametrize("z", REDSHIFTS)
def test_weights_support_is_local(convention, z):
    """Each row is non-zero only on SED nodes that bracket the filter support."""
    spec = _spec(convention)
    wave, fw, _, matrix, _ = _weights(spec, z)
    wave_obs = wave * (1.0 + z)
    n = wave_obs.size
    for k in range(fw.shape[0]):
        valid = fw[k][fw[k] > 0.0]
        lo, hi = valid.min(), valid.max()
        first = max(int(np.searchsorted(wave_obs, lo, side="right")) - 1, 0)
        last = min(int(np.searchsorted(wave_obs, hi, side="left")), n - 1)
        nonzero = np.flatnonzero(matrix[k])
        if nonzero.size:
            assert nonzero.min() >= first, (k, nonzero.min(), first)
            assert nonzero.max() <= last, (k, nonzero.max(), last)
    # The broad band is genuinely sparse, not a dense matrix in disguise.
    assert np.count_nonzero(matrix[0]) < n // 4


@pytest.mark.parametrize("convention", CONVENTIONS, ids=lambda c: c.value)
@pytest.mark.parametrize("node_transmission", [False, True], ids=["plain", "node_trans"])
def test_project_bands_weights_match_default_route(convention, node_transmission):
    """project_bands with weights agrees with the default route: one spectrum and a stack."""
    spec = _spec(convention)
    z = 0.05
    wave, _, _, matrix, den = _weights(spec, z)
    wave_j = jnp.asarray(wave)
    smooth, rough = _spectra()
    trans = jnp.asarray(0.5 + 0.5 * np.cos(wave / 3000.0)) if node_transmission else None
    kwargs = {"node_transmission": trans} if node_transmission else {}

    single = jnp.asarray(smooth[2])
    ref = project_bands(single, wave_j, spec, z, **kwargs)
    got = project_bands(single, wave_j, spec, z, weights=(matrix, den), **kwargs)
    np.testing.assert_allclose(np.asarray(got), np.asarray(ref), rtol=RTOL, atol=0)

    stack = jnp.asarray(np.stack(smooth[:3] + rough[:2]))
    ref_stack = jnp.stack([project_bands(s, wave_j, spec, z, **kwargs) for s in stack])
    got_stack = project_bands(stack, wave_j, spec, z, weights=(matrix, den), **kwargs)
    assert got_stack.shape == (5, spec.n_filters)
    np.testing.assert_allclose(np.asarray(got_stack), np.asarray(ref_stack), rtol=RTOL, atol=0)

    select = jnp.asarray([0, 2, 4])
    ref_sel = project_bands(single, wave_j, spec, z, select=select, **kwargs)
    got_sel = project_bands(
        single, wave_j, spec, z, select=select, weights=(matrix, den), **kwargs
    )
    np.testing.assert_allclose(np.asarray(got_sel), np.asarray(ref_sel), rtol=RTOL, atol=0)


def test_project_bands_weights_reject_wrong_basis_length():
    spec = _spec(FilterConvention.BESSELL)
    wave, _, _, matrix, den = _weights(spec, 0.0)
    with pytest.raises(ValueError, match="does not end in"):
        project_bands(jnp.ones(wave.size + 1), jnp.asarray(wave), spec, 0.0, weights=(matrix, den))


@pytest.mark.parametrize("convention", CONVENTIONS, ids=lambda c: c.value)
def test_gradient_wrt_sed_is_weights_over_denominator(convention):
    """d(bands)/dL is W / max(D, tiny) exactly, and equals the JAX route's gradient."""
    spec = _spec(convention)
    z = 2.0
    wave, _, _, matrix, den = _weights(spec, z)
    wave_j = jnp.asarray(wave)
    L0 = jnp.asarray(_spectra()[0][1])
    floor = representable_denominator(1e-30)

    jac_weighted = jax.jacrev(lambda L: project_bands(L, wave_j, spec, z, weights=(matrix, den)))(
        L0
    )
    jac_default = jax.jacrev(lambda L: project_bands(L, wave_j, spec, z))(L0)
    expected = matrix / np.maximum(den, floor)[:, None]
    np.testing.assert_allclose(np.asarray(jac_weighted), expected, rtol=RTOL, atol=0)
    np.testing.assert_allclose(
        np.asarray(jac_weighted), np.asarray(jac_default), rtol=RTOL, atol=0
    )


@pytest.mark.parametrize("convention", CONVENTIONS, ids=lambda c: c.value)
def test_weighted_program_has_no_sort_or_while(convention):
    """The weighted route lowers with no stablehlo sort or while; the default route has a sort."""
    spec = _spec(convention)
    z = 0.05
    wave, _, _, matrix, den = _weights(spec, z)
    wave_j = jnp.asarray(wave)
    L0 = jnp.asarray(_spectra()[0][0])

    def ops(fn) -> set[str]:
        return set(re.findall(r"stablehlo\.(\w+)", jax.jit(fn).lower(L0).as_text()))

    weighted = ops(lambda L: project_bands(L, wave_j, spec, z, weights=(matrix, den)))
    assert "sort" not in weighted
    assert "while" not in weighted
    control = ops(lambda L: project_bands(L, wave_j, spec, z))
    assert "sort" in control

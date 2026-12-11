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

from tengri.components.lyc import LYMAN_LIMIT_AA
from tengri.observation.photometry import (
    _ascending_padded_filter,
    lnu_filter_integral,
    lnu_filter_integral_batch,
    union_quadrature_weights,
)
from tengri.utils.band_projection import BandSpec, project_bands
from tengri.utils.filter_convention import FilterConvention
from tengri.utils.scale import representable_denominator

pytestmark = pytest.mark.contract

N_NODES = 2000
REDSHIFTS = (0.0, 0.05, 2.0)
CONVENTIONS = (FilterConvention.BESSELL, FilterConvention.ENERGY)
RTOL = 1e-12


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


def _edge_spec(z: float, convention: FilterConvention) -> BandSpec:
    """Filters placed around the observed Lyman limit at redshift ``z``, gate on."""
    edge = LYMAN_LIMIT_AA * (1.0 + z)
    filters = [
        np.linspace(edge * 0.97, edge * 1.03, 25),  # straddles the observed edge
        np.array([edge - 1.0, edge, edge + 1.0]),  # 2 A wide, centered on the edge
        np.linspace(edge * 0.985, edge * 0.995, 12),  # entirely blueward of the edge
        np.linspace(edge * 1.005, edge * 1.02, 12),  # entirely redward of the edge
    ]
    trans = [_triangle(f) for f in filters]
    return BandSpec(
        filters=(filters, trans), convention=convention, n_subbands=None, lyc_gate=True
    )


def _edge_families() -> dict[str, list[np.ndarray]]:
    """Spectra with a real step at the rest Lyman limit, smooth and white-noise."""
    wave = _sed_grid()
    smooth, rough = _spectra()
    blueward = wave < LYMAN_LIMIT_AA
    return {
        "zero_blueward-smooth": [np.where(blueward, 0.0, s) for s in smooth[:2]],
        "zero_blueward-rough": [np.where(blueward, 0.0, r) for r in rough[:2]],
        "zero_redward-smooth": [np.where(blueward, s, 0.0) for s in smooth[:2]],
        "zero_redward-rough": [np.where(blueward, r, 0.0) for r in rough[:2]],
    }


# Worst observed relative difference, edge variant: 4.6e-16 (white-noise SEDs, Bessel);
# smooth SEDs 2.4e-16 to 4.1e-16 across both conventions.
@pytest.mark.parametrize("convention", CONVENTIONS, ids=lambda c: c.value)
def test_edge_weights_match_gated_quadrature(convention):
    """Edge variant equals lnu_filter_integral(has_lyc_edge=True), per band, at each z.

    The worst relative difference per spectrum family is reported in the assertion and
    must be within ``RTOL``; bands whose reference is exactly 0 must be exactly 0.
    """
    floor = representable_denominator(1e-30)
    wave = _sed_grid()
    wave_j = jnp.asarray(wave)
    worst: dict[str, float] = {}
    for z in REDSHIFTS:
        spec = _edge_spec(z, convention)
        fw, ft = spec.padded()
        matrix, den = union_quadrature_weights(wave, fw, ft, z, convention, has_lyc_edge=True)
        bands_ref = []
        for k in range(spec.n_filters):
            fw_a, ft_a = _ascending_padded_filter(jnp.asarray(fw[k]), jnp.asarray(ft[k]))
            bands_ref.append((fw_a, ft_a))
        for family, spectra in _edge_families().items():
            for L in spectra:
                ref = np.array(
                    [
                        float(
                            lnu_filter_integral(
                                jnp.asarray(L),
                                wave_j,
                                fw_a,
                                ft_a,
                                z,
                                convention,
                                has_lyc_edge=True,
                            )
                        )
                        for fw_a, ft_a in bands_ref
                    ]
                )
                got = (matrix @ L) / np.maximum(den, floor)
                zero = ref == 0.0
                assert np.all(got[zero] == 0.0), (z, family, got[zero])
                nonzero = ~zero
                rel = np.abs(got[nonzero] - ref[nonzero]) / np.abs(ref[nonzero])
                if rel.size:
                    worst[family] = max(worst.get(family, 0.0), float(rel.max()))
    assert max(worst.values()) <= RTOL, f"worst relative difference by family: {worst}"


def test_edge_weights_are_bincount_sparse_around_the_edge():
    """Each edge row touches only SED nodes bracketing its band, plus the edge's bracket."""
    z = 0.05
    spec = _edge_spec(z, FilterConvention.BESSELL)
    fw, ft = spec.padded()
    wave = _sed_grid()
    matrix, _ = union_quadrature_weights(
        wave, fw, ft, z, FilterConvention.BESSELL, has_lyc_edge=True
    )
    wave_obs = wave * (1.0 + z)
    for k in range(spec.n_filters):
        valid = fw[k][fw[k] > 0.0]
        lo, hi = valid.min(), valid.max()
        first = max(int(np.searchsorted(wave_obs, lo, side="right")) - 1, 0)
        last = min(int(np.searchsorted(wave_obs, hi, side="left")), wave_obs.size - 1)
        nonzero = np.flatnonzero(matrix[k])
        if nonzero.size:
            assert nonzero.min() >= first and nonzero.max() <= last + 1, (k, first, last)


def test_edge_weighted_program_has_no_sort():
    z = 0.05
    spec = _edge_spec(z, FilterConvention.BESSELL)
    fw, ft = spec.padded()
    wave = _sed_grid()
    matrix, den = union_quadrature_weights(
        wave, fw, ft, z, FilterConvention.BESSELL, has_lyc_edge=True
    )
    wave_j = jnp.asarray(wave)
    text = (
        jax.jit(lambda L: project_bands(L, wave_j, spec, z, weights=(matrix, den)))
        .lower(jnp.ones(wave.size))
        .as_text()
    )
    ops = set(re.findall(r"stablehlo\.(\w+)", text))
    assert "sort" not in ops
    assert "while" not in ops

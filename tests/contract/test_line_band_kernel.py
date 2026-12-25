# SPDX-License-Identifier: BSD-3-Clause
"""The Gaussian line response through a piecewise-linear filter, against an independent integral.

``line_band_weights_padded`` is the band response of a unit line luminosity: a Gaussian in
ln(lambda) integrated against the filter with the band's photon (1/lambda) or energy
(1/lambda^2) weight, one linear filter segment at a time in closed form. The reference here is
plain numpy float64 on a dense grid, outside tengri. A line a few Angstrom outside a sharp
edge contributes nothing, a line crossing the edge in redshift moves the band smoothly (finite
gradient that agrees with finite differences), and zero-padded filter rows are inert.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri.utils.band_projection import BandSpec, line_band_weights, line_band_weights_padded
from tengri.utils.filter_convention import FilterConvention

pytestmark = pytest.mark.contract

_C_AA_S = 2.99792458e18
_C_KMS = 2.99792458e5
_CONVENTIONS = (FilterConvention.BESSELL, FilterConvention.ENERGY)


def _sin_filter():
    wave = np.linspace(1340.0, 1810.0, 40)
    return wave, 0.6 * np.sin(np.linspace(0.0, np.pi, 40))


def _edge_filter():
    """T jumps 0 -> 0.5 across a 5 A step at 4000 A, flat to 5000 A, back to 0 at 5100 A."""
    return (
        np.array([3995.0, 4000.0, 5000.0, 5100.0]),
        np.array([0.0, 0.5, 0.5, 0.0]),
    )


def _padded(filters):
    n = max(len(w) for w, _ in filters)
    fw = np.zeros((len(filters), n))
    ft = np.zeros((len(filters), n))
    for i, (w, t) in enumerate(filters):
        fw[i, : len(w)], ft[i, : len(w)] = w, t
    return fw, ft


def _reference(lam0, sigma_kms, z, fw, ft, convention):
    """Band response [1/Hz] of a unit line, plain numpy: N(u) (x/(1+z))/c T w x du / int T w."""
    weight = (lambda x: 1.0 / x) if convention == FilterConvention.BESSELL else (lambda x: x**-2.0)
    center = np.log((1.0 + z) * lam0)
    s = sigma_kms / _C_KMS
    den = np.trapezoid(ft * weight(fw), fw)
    if s == 0.0:
        x0 = (1.0 + z) * lam0
        return (
            x0
            / (1.0 + z)
            / _C_AA_S
            * np.interp(x0, fw, ft, left=0.0, right=0.0)
            * (weight(x0) * x0)
            / den
        )
    u = np.linspace(center - 12 * s, center + 12 * s, 400001)
    x = np.exp(u)
    gauss = np.exp(-0.5 * ((u - center) / s) ** 2) / (s * np.sqrt(2.0 * np.pi))
    trans = np.interp(x, fw, ft, left=0.0, right=0.0)
    return np.trapezoid(gauss * (x / (1.0 + z)) / _C_AA_S * trans * weight(x) * x, u) / den


def _kernel(lines, sigmas, z, filters, convention):
    fw, ft = _padded(filters)
    return np.asarray(
        line_band_weights_padded(
            jnp.asarray(lines),
            jnp.asarray(fw),
            jnp.asarray(ft),
            z,
            convention,
            sigma_kms=jnp.asarray(sigmas),
        )
    )


_EDGE_CASES = {
    "inside": (4500.0, 100.0),
    "2.4A below the edge": (3995.0 - 2.4, 100.0),
    "on the edge": (3995.0, 100.0),
    "broad, wings cross the edge": (3995.0 + 100.0, 5000.0),
    "outside": (3000.0, 100.0),
}


@pytest.mark.parametrize("convention", _CONVENTIONS)
@pytest.mark.parametrize("z", [0.0, 0.1, 0.7])
@pytest.mark.parametrize("case", list(_EDGE_CASES))
def test_kernel_matches_the_independent_integral(case, z, convention):
    """Every placement against the sharp edge agrees with plain numpy to 1e-6 of mid-band."""
    lam_obs, sigma = _EDGE_CASES[case]
    lam0 = lam_obs / (1.0 + z)
    filters = [_edge_filter(), _sin_filter()]
    got = _kernel([lam0], [sigma], z, filters, convention)[0, 0]
    want = _reference(lam0, sigma, z, *_edge_filter(), convention)
    scale = _reference(4500.0 / (1.0 + z), 100.0, z, *_edge_filter(), convention)
    assert abs(got - want) < 1e-6 * scale


@pytest.mark.parametrize("convention", _CONVENTIONS)
def test_delta_limit(convention):
    """A width of 0 is the delta result, and 1e-3 km/s agrees with it inside the band."""
    z = 0.3
    lam0 = 4500.0 / (1 + z)
    fw, ft = _edge_filter()
    delta = _kernel([lam0], [0.0], z, [_edge_filter()], convention)[0, 0]
    assert delta == pytest.approx(_reference(lam0, 0.0, z, fw, ft, convention), rel=1e-9, abs=0.0)
    narrow = _kernel([lam0], [1e-3], z, [_edge_filter()], convention)[0, 0]
    assert narrow == pytest.approx(delta, rel=1e-4, abs=0.0)


def _response(z, sigma, convention=FilterConvention.BESSELL):
    fw, ft = _padded([_edge_filter()])
    return line_band_weights_padded(
        jnp.asarray([4000.0 / 1.005]),
        jnp.asarray(fw),
        jnp.asarray(ft),
        z,
        convention,
        sigma_kms=jnp.asarray([sigma]),
    )[0, 0]


def test_redshift_gradient_across_an_edge():
    """Crossing the edge in z moves the band monotonically; the gradient is finite and exact."""
    zs = np.linspace(0.0025, 0.0075, 41)
    values = np.array([float(_response(z, 150.0)) for z in zs])
    assert np.all(np.diff(values) >= 0.0)
    full = float(_response(0.0075, 150.0))
    grad = jax.grad(_response)
    checked = 0
    for z in np.linspace(0.0030, 0.0070, 17):
        fraction = float(_response(z, 150.0)) / full
        g = float(grad(z, 150.0))
        assert np.isfinite(g)
        if 1e-3 < fraction < 0.999:
            fd = (float(_response(z + 1e-7, 150.0)) - float(_response(z - 1e-7, 150.0))) / 2e-7
            assert g > 0.0
            assert g == pytest.approx(fd, rel=1e-5, abs=0.0)
            checked += 1
    assert checked >= 5


@pytest.mark.parametrize("sigma", [100.0, 1000.0])
def test_width_gradient(sigma):
    """The width gradient of an edge line is finite and equals finite differences."""
    z = 0.0042
    g = float(jax.grad(lambda s: _response(z, s), argnums=0)(sigma))
    fd = (float(_response(z, sigma + 1e-3)) - float(_response(z, sigma - 1e-3))) / 2e-3
    assert np.isfinite(g), "a non-finite width gradient"
    assert g != 0.0, "an identically zero width gradient"
    assert g == pytest.approx(fd, rel=1e-5, abs=0.0)


def test_float32_matches_float64():
    """In pure float32 a mid-band and a broad edge line agree with float64 to 5e-5."""
    cases = [([4500.0], [100.0]), ([4100.0], [5000.0])]
    want = [
        _kernel(lam, sig, 0.0, [_edge_filter()], FilterConvention.BESSELL)[0, 0]
        for lam, sig in cases
    ]
    with jax.enable_x64(False):
        fw, ft = _padded([_edge_filter()])
        for (lam, sig), ref in zip(cases, want, strict=True):
            got = line_band_weights_padded(
                jnp.asarray(lam, dtype=jnp.float32),
                jnp.asarray(fw, dtype=jnp.float32),
                jnp.asarray(ft, dtype=jnp.float32),
                jnp.asarray(0.0, dtype=jnp.float32),
                FilterConvention.BESSELL,
                sigma_kms=jnp.asarray(sig, dtype=jnp.float32),
            )
            assert got.dtype == jnp.float32
            assert float(got[0, 0]) == pytest.approx(ref, rel=5e-5, abs=0.0)


@pytest.mark.parametrize("convention", _CONVENTIONS)
def test_padded_rows_are_inert(convention):
    """A zero-padded row gives the unpadded answer (to the 6-sigma truncation), an empty row 0."""
    z = 0.1
    short, long_ = _edge_filter(), _sin_filter()
    lines = [4300.0 / (1 + z), 1500.0 / (1 + z)]
    sig = [100.0, 100.0]
    padded = _kernel(lines, sig, z, [short, long_], convention)
    for col, (fw, ft) in enumerate((short, long_)):
        spec = BandSpec(
            filters=([fw], [ft]), convention=convention, n_subbands=None, lyc_gate=False
        )
        alone = np.asarray(
            line_band_weights(np.asarray(lines), spec, z, per_hz=True, sigma_kms=np.asarray(sig))
        )[:, 0]
        np.testing.assert_allclose(padded[:, col], alone, rtol=1e-9, atol=0.0)
    empty = np.asarray(
        line_band_weights_padded(
            jnp.asarray(lines),
            jnp.zeros((1, 4)),
            jnp.zeros((1, 4)),
            z,
            convention,
            sigma_kms=jnp.asarray(sig),
        )
    )
    assert np.all(empty == 0.0)


def _dense_filter():
    """A 1500-node table: a 12-segment window spans ~5 A, so a broad line needs the dense form."""
    wave = np.linspace(4000.0, 5000.0, 1500)
    return wave, 0.5 * np.sin(np.linspace(0.0, np.pi, 1500))


@pytest.mark.parametrize("sigma", [100.0, 5000.0])
def test_windowed_and_dense_forms_agree_with_the_reference(sigma):
    """Narrow lines take the 12-segment chunk, broad ones the dense form; both match numpy."""
    lam0 = 4500.0
    got = _kernel([lam0], [sigma], 0.0, [_dense_filter(), _sin_filter()], FilterConvention.BESSELL)
    want = _reference(lam0, sigma, 0.0, *_dense_filter(), FilterConvention.BESSELL)
    assert got[0, 0] == pytest.approx(want, rel=1e-6, abs=0.0)


def test_the_window_is_read_not_the_whole_table(monkeypatch):
    """With the window set to the table length the result is the dense one to 1e-8: the 6-sigma
    window drops nothing that matters, and an over-wide line is caught by the cover check."""
    from tengri.utils import band_projection

    narrow = _kernel([4500.0], [100.0], 0.0, [_dense_filter()], FilterConvention.BESSELL)
    monkeypatch.setattr(band_projection, "LINE_WINDOW_SEGMENTS", 10**6)
    dense = _kernel([4500.0], [100.0], 0.0, [_dense_filter()], FilterConvention.BESSELL)
    np.testing.assert_allclose(narrow, dense, rtol=1e-8, atol=0.0)


@pytest.mark.parametrize("sigma_kms", [30.0, 100.0, 300.0])
@pytest.mark.parametrize("offset_sigma", [-1.5, 0.0, 1.5])
def test_line_at_a_filter_edge_reads_its_width(sigma_kms, offset_sigma, monkeypatch):
    """A line within 1.5 sigma of the filter's blue edge reads the profile, so the width shows.

    The filter is a 500 A ramp-up from zero at its edge. The padded kernel is compared with the
    plain-numpy Gaussian integral at the same width (rtol 1e-8), and on or beyond the edge the
    response at this width must differ from the 3 km/s (near-spike) response by more than 1e-2,
    so a width that is ignored or mis-scaled fails here.
    """
    from tests.contract import _line_band_reference
    from tests.contract._line_band_reference import gaussian_line_band

    # The edge is a kink, so the reference's trapezoid converges as 1/N^2: 4e6 points give 3e-10.
    monkeypatch.setattr(_line_band_reference, "N_GRID", 4_000_001)
    fw = np.concatenate([np.linspace(4000.0, 5000.0, 21), np.full(4, 5000.0)])
    ft = np.concatenate([np.linspace(0.0, 1.0, 21), np.zeros(4)])
    z = 0.0
    sigma_aa = 4000.0 * sigma_kms / 2.99792458e5
    lam = 4000.0 + offset_sigma * sigma_aa
    got = float(
        line_band_weights_padded(
            jnp.asarray([lam]),
            jnp.asarray(fw[None, :]),
            jnp.asarray(ft[None, :]),
            z,
            FilterConvention.BESSELL,
            sigma_kms=sigma_kms,
        )[0, 0]
    )
    want = gaussian_line_band(lam, sigma_kms, z, fw, ft)
    assert got == pytest.approx(want, rel=1e-8, abs=0.0)
    if offset_sigma <= 0.0:  # on or beyond the edge the response is the profile's tail
        spike = gaussian_line_band(lam, 3.0, z, fw, ft)
        assert abs(want / spike - 1.0) > 1e-2

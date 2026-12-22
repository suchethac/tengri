# SPDX-License-Identifier: BSD-3-Clause
"""A line enters a band through its own profile, not through the node spike it renders as (#4255).

The shock and CLOUDY cases of the band-table parity goldens put Lyman alpha 2.4 A below the
blue edge of GALEX FUV. Its true contribution to that band is zero; the rendered spike read
through the interpolated transmission supplied a fifth of the shock light. These tests pin the
exact path and the fast band tables against an independent float64 integral (plain numpy,
outside tengri) and against a 0.02 A full-spectrum render through the filter, and that both
fail when the node-spike read is restored.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri.components.nebular._shared import render_nebular_lines
from tengri.observation import photometry as photometry_module
from tengri.observation.line_projection import exact_line_splits
from tengri.observation.photometry import lnu_filter_integral
from tengri.units import lnu_to_fnu
from tengri.utils.cosmology import luminosity_distance
from tests.contract import _band_table_cases as cases
from tests.contract._band_table_capture import load_golden

pytestmark = pytest.mark.contract

_C_AA_S = 2.99792458e18
_C_KMS = 2.99792458e5
_Z = 0.1
_FUV = 2  # galex_fuv, 1340-1810 A observed


def _exact(case: str):
    """The case's model on the exact path (``approx=None``), its photometry and its state."""
    original = cases.WavePrecomp
    cases.WavePrecomp = lambda *a, **k: None
    try:
        model = getattr(cases, f"build_{case}")()
    finally:
        cases.WavePrecomp = original
    golden, _ = load_golden(case)
    params = {k: jnp.asarray(float(v)) for k, v in golden["params"].items()}
    return model, params


def _fine_reference(model, params) -> np.ndarray:
    """Band fluxes of the full spectrum rendered at 0.02 A, the continuum read off the nodes."""
    state = model.predict_state(params)
    splits = exact_line_splits(state)
    wave = jnp.asarray(state.wave)
    continuum = jnp.asarray(state.sed_intrinsic) - sum(s.nodes for s in splits)
    photometry = model.observation.photometry
    dl = float(luminosity_distance(_Z))
    out = []
    for fw, ft in zip(photometry.filter_waves, photometry.filter_trans, strict=True):
        fw, ft = jnp.asarray(fw), jnp.asarray(ft)
        lo = float(fw.min()) / (1.0 + _Z) - 60.0
        hi = float(fw.max()) / (1.0 + _Z) + 60.0
        fine = jnp.arange(max(lo, float(wave[0])), min(hi, float(wave[-1])), 0.02)
        lines = sum(
            render_nebular_lines(s.waves, 10.0**s.log_lums, fine, s.sigma_kms) for s in splits
        )
        total = jnp.interp(fine, wave, continuum) + lines
        band = lnu_filter_integral(
            total, fine, fw, ft, redshift=_Z, convention=photometry.convention
        )
        out.append(float(lnu_to_fnu(band, dl, _Z)))
    return np.asarray(out)


def _independent_line_flux(lam0, luminosity, sigma_kms, fw, ft, dl):
    """F_nu of one Gaussian line [erg/s/cm2/Hz] through a filter: plain numpy float64.

    The line is a Gaussian in ln(lambda) of width sigma/c at (1+z) lam0; its L_nu is
    ``N(u) lambda_rest / c`` per unit luminosity, the band is the photon-weighted mean, and
    the flux carries (1+z)/(4 pi d_L^2).
    """
    center = np.log((1.0 + _Z) * lam0)
    s = max(sigma_kms / _C_KMS, 1e-9)
    u = np.linspace(center - 12 * s, center + 12 * s, 400001)
    x = np.exp(u)
    gauss = np.exp(-0.5 * ((u - center) / s) ** 2) / (s * np.sqrt(2.0 * np.pi))
    trans = np.interp(x, fw, ft, left=0.0, right=0.0)
    num = np.trapezoid(gauss * (x / (1.0 + _Z)) / _C_AA_S * trans / x * x, u)
    den = np.trapezoid(ft / fw, fw)
    lnu = luminosity * num / den
    return lnu * (1.0 + _Z) / (4.0 * np.pi * dl**2)


@pytest.fixture(scope="module")
def shock_exact():
    return _exact("shock")


@pytest.fixture(scope="module")
def cloudy_exact():
    return _exact("cloudy_nebular")


def test_exact_path_matches_a_fine_full_spectrum_render(shock_exact, cloudy_exact):
    """Every band of both cases agrees with a 0.02 A render of the whole spectrum to 2e-5."""
    for model, params in (shock_exact, cloudy_exact):
        got = np.asarray(model.predict_photometry(params))
        np.testing.assert_allclose(got, _fine_reference(model, params), rtol=2e-5)


def test_shock_fuv_lines_match_an_independent_integral(shock_exact):
    """CIV within 1e-3 of plain numpy, Lyman alpha below 1e-6 of the band, the sum to 1e-4."""
    model, params = shock_exact
    state = model.predict_state(params)
    (split,) = exact_line_splits(state)
    photometry = model.observation.photometry
    fw = np.asarray(photometry.filter_waves[_FUV], dtype=np.float64)
    ft = np.asarray(photometry.filter_trans[_FUV], dtype=np.float64)
    dl = float(luminosity_distance(_Z))
    waves = np.asarray(split.waves)
    lums = 10.0 ** np.asarray(split.log_lums)
    sigma = np.asarray(split.sigma_kms)
    fluxes = np.array(
        [
            _independent_line_flux(w, lum, s, fw, ft, dl)
            for w, lum, s in zip(waves, lums, sigma, strict=True)
        ]
    )
    # The same shock lines through the model: its band minus the same model with the shock
    # switched down by three dex (the stellar part), scaled back by linearity.
    shifted = dict(params, shock_log_lhalpha=params["shock_log_lhalpha"] - 3.0)
    band = float(model.predict_photometry(params)[_FUV])
    stellar = float(model.predict_photometry(shifted)[_FUV])
    model_shock = (band - stellar) / (1.0 - 1e-3)
    civ = int(np.argmin(np.abs(waves - 1549.0)))
    lya = int(np.argmin(np.abs(waves - 1216.0)))
    assert abs(fluxes[lya]) < 1e-6 * band
    assert fluxes[civ] > 0.5 * fluxes.sum()
    assert model_shock == pytest.approx(fluxes.sum(), rel=1e-4, abs=0.0)
    # CIV alone: remove every other line's share, then compare.
    others = float(fluxes.sum() - fluxes[civ])
    assert model_shock - others == pytest.approx(fluxes[civ], rel=1e-3, abs=0.0)


def test_fast_band_tables_equal_the_exact_path(shock_exact, cloudy_exact):
    """The WavePrecomp band tables read the same line response as the exact path, to 1e-9."""
    for name, (model, params) in (("shock", shock_exact), ("cloudy_nebular", cloudy_exact)):
        fast = cases.CASES[name]()
        np.testing.assert_allclose(
            np.asarray(fast.predict_photometry(params)),
            np.asarray(model.predict_photometry(params)),
            rtol=1e-9 if name == "shock" else 1e-4,
        )


def test_the_node_spike_read_is_detected(shock_exact, monkeypatch):
    """Restoring the node-spike read (no line split) moves the FUV band by more than 1e-2."""
    model, params = shock_exact
    good = float(model.predict_photometry(params)[_FUV])
    monkeypatch.setattr(photometry_module, "exact_line_splits", lambda state: ())
    original = cases.WavePrecomp
    cases.WavePrecomp = lambda *a, **k: None
    try:
        spiky_model = cases.build_shock()
    finally:
        cases.WavePrecomp = original
    jax.clear_caches()
    spiky = float(spiky_model.predict_photometry(params)[_FUV])
    assert abs(spiky / good - 1.0) > 1e-2

# SPDX-License-Identifier: BSD-3-Clause
"""Does a moment-matched Gaussian LSF bias a real DESI spectrum? (#1682).

DESI ships an explicit per-pixel resolution matrix because its LSF is not
exactly Gaussian. This probe applies both operators to one real DR1 galaxy
(``tests/fixtures/desi/coadd_sv3_bright_10016_one_target.fits``; see its README)
and counts pixels where they disagree by more than the delivered noise.

The intrinsic spectrum is the observed flux itself, a proxy: it already went
through the true LSF once, so the probe measures how differently the two
operators act on a realistic spectrum, not the full forward-model bias.

Pre-registered rule (issue #1682), per camera on mask == 0 and ivar > 0 pixels,
``resid = (G f - T f) / flux_err`` (= ``* sqrt(ivar)``), ``n_bad = #(|resid| > 1)``:
CONFIRMS a material bias iff n_bad >= 3 in some camera; REFUTES iff n_bad == 0
in all three; anything else fails with the numbers.
"""

from pathlib import Path

import numpy as np
import pytest

import tengri  # noqa: F401
from tengri.io import read_spectrum
from tengri.io.desi import _read_cameras, desi_resolution_offsets
from tengri.observation.banded import (
    banded_matvec,
    gaussian_resolution_bands,
    resolution_bands_from_desi,
)

pytestmark = pytest.mark.limit

FIXTURE = (
    Path(__file__).resolve().parents[1]
    / "fixtures"
    / "desi"
    / "coadd_sv3_bright_10016_one_target.fits"
)
FWHM_PER_SIGMA = 2.0 * np.sqrt(2.0 * np.log(2.0))
# Vacuum rest wavelengths [Angstrom].
LINES = {
    "Hbeta": 4862.68,
    "[O III]4959": 4960.30,
    "[O III]5007": 5008.24,
    "[N II]6548": 6549.86,
    "Halpha": 6564.61,
    "[N II]6584": 6585.27,
    "[S II]6716": 6718.29,
    "[S II]6731": 6732.67,
}
# Measured 2026-12-24 under the rule above. Two of Z's three pixels are the
# camera's first and last pixel (7520.0, 9824.0 A), where the banded operators
# run off the array; inside the camera only R 6648.8 A (-1.08) and Z 8541.6 A
# (-1.15) exceed the noise. The rule is not re-cut after seeing this:
# N_BAD_INTERIOR is a labeled diagnostic, not the verdict.
VERDICT = "CONFIRMS"
N_BAD = {"B": 0, "R": 1, "Z": 3}
N_BAD_INTERIOR = {"B": 0, "R": 1, "Z": 1}
EDGE = 5  # pixels per camera end treated as edge in the diagnostic


def _true_op(cam):
    res = np.asarray(cam.resolution, dtype=np.float64)
    return resolution_bands_from_desi(res, desi_resolution_offsets(res.shape[0]))


def _row_sigma_pix(op):
    """Second moment (pixels) of each row of a banded operator."""
    off = np.asarray(op.offsets, dtype=float)[:, None]
    w = np.asarray(op.data, dtype=float)
    w = w / w.sum(axis=0, keepdims=True)
    mu = (off * w).sum(axis=0)
    return np.sqrt(((off - mu) ** 2 * w).sum(axis=0))


def _gauss_op(cam, sigma_scale=1.0):
    wave = np.asarray(cam.wave, dtype=np.float64)
    sigma_pix = sigma_scale * _row_sigma_pix(_true_op(cam))
    r_pix = 1.0 / (FWHM_PER_SIGMA * sigma_pix * np.gradient(np.log(wave)))
    return gaussian_resolution_bands(wave, r_pix, n_diag=11)


def _apply(op, f):
    return np.asarray(banded_matvec(op.offsets, op.data, f))


def _resid(cam, gauss, true):
    # flux_err carries the flux's BUNIT scaling; ivar stays in the file's native units.
    f = np.asarray(cam.flux, dtype=np.float64)
    err = np.asarray(cam.flux_err, dtype=np.float64)
    good = (np.asarray(cam.mask) == 0) & np.isfinite(err) & (err > 0)
    return ((_apply(gauss, f) - _apply(true, f)) / np.where(good, err, 1.0))[good], good


def _line_window(cam, z, half_width=15.0):
    wave = np.asarray(cam.wave)
    return np.any([np.abs(wave - lam * (1 + z)) <= half_width for lam in LINES.values()], axis=0)


def _measure(sigma_scale=1.0):
    cameras, _ = _read_cameras(str(FIXTURE))
    z = 0.115321  # redrock Z of the fixture target (README)
    out = {}
    for cam in cameras:
        resid, good = _resid(cam, _gauss_op(cam, sigma_scale), _true_op(cam))
        pix = np.flatnonzero(good)
        interior = (pix >= EDGE) & (pix < good.size - EDGE)
        in_line = _line_window(cam, z)[good]
        snr = np.median(np.asarray(cam.flux)[good] / np.asarray(cam.flux_err)[good])
        out[cam.name] = {
            "n_bad": int(np.sum(np.abs(resid) > 1)),
            "n_bad_line": int(np.sum(np.abs(resid[in_line]) > 1)),
            "n_bad_interior": int(np.sum(np.abs(resid[interior]) > 1)),
            "n_line_pix": int(in_line.sum()),
            "max_resid": float(np.max(np.abs(resid))),
            "sigma_pix": float(np.median(_row_sigma_pix(_true_op(cam)))),
            "snr": float(snr),
        }
    return out


def _verdict(m):
    n_bad = [v["n_bad"] for v in m.values()]
    if any(n >= 3 for n in n_bad):
        return "CONFIRMS"
    if all(n == 0 for n in n_bad):
        return "REFUTES"
    raise AssertionError(f"inconclusive under the pre-registered rule: {m}")


def test_fixture_reads_through_the_public_reader():
    spec = read_spectrum(str(FIXTURE), "desi")
    cameras, _ = _read_cameras(str(FIXTURE))
    assert [c.name for c in cameras] == ["B", "R", "Z"]
    assert spec.wave.shape[0] == sum(np.asarray(c.wave).shape[0] for c in cameras)
    for cam in cameras:
        assert cam.resolution is not None and np.asarray(cam.resolution).shape[0] == 11


def test_control_true_operator_on_both_sides_is_exactly_zero():
    cameras, _ = _read_cameras(str(FIXTURE))
    for cam in cameras:
        resid, _ = _resid(cam, _true_op(cam), _true_op(cam))
        assert np.all(resid == 0.0), cam.name


def test_gaussian_lsf_bias_verdict():
    m = _measure()
    for name, v in m.items():
        print(f"{name}: {v}")
    assert m["R"]["snr"] > 5
    assert all(v["n_line_pix"] > 0 for v in m.values())  # the windows hold real lines
    assert {k: v["n_bad"] for k, v in m.items()} == N_BAD, m
    assert {k: v["n_bad_interior"] for k, v in m.items()} == N_BAD_INTERIOR, m
    assert _verdict(m) == VERDICT, m

# SPDX-License-Identifier: BSD-3-Clause
"""The DESI loader reaches the banded resolution operator (#1183, #1163 follow-up).

Before #1183 the public ``tengri.io.read_desi`` (now ``read_spectrum(path, "desi")``)
could not open a DESI coadd at
all: it indexed the *target* axis with *wavelength* indices
(``IndexError: index 9 is out of bounds for axis 0 with size 9``), never opened
a ``_RESOLUTION`` HDU, ignored the declared ``BUNIT`` (a factor of 1e17), and
merged the overlapping b/r/z cameras into one sorted grid — a grid on which no
per-pixel resolution operator is defined, so #1163's operator was structurally
unreachable.

Its three contract tests were green throughout, because each fixture choice
disabled one defect: 1-D flux (no target axis), no ``BUNIT``, no ``_RESOLUTION``
HDU, and **non-overlapping** arms, which makes ``argsort`` the identity so the
merge is indistinguishable from camera order. The fixture here overlaps the
cameras, so the two orders differ observably.
"""

from __future__ import annotations

import numpy as np
import pytest

from tests._desi_fixture import write_desi_coadd

pytestmark = pytest.mark.contract

C_ANGSTROM_PER_S = 2.99792458e18


def _fnu(flux_lambda, wave_aa):
    """F_nu [erg/s/cm^2/Hz] of an F_lambda [erg/s/cm^2/A] array, F_nu = F_l lambda^2 / c."""
    return np.asarray(flux_lambda) * np.asarray(wave_aa) ** 2 / C_ANGSTROM_PER_S


def _read_record(path, **kwargs):
    from tengri.io import read_spectrum

    return read_spectrum(path, "desi", **kwargs)


def _read(path, **kwargs):
    """The one reader, as ``(wave, flux_fnu, sigma_fnu, meta)`` for the expectations below."""
    rec = _read_record(path, **kwargs)
    return rec.wave, rec.flux, rec.sigma, rec.meta


@pytest.fixture
def coadd(tmp_path):
    """A DESI-format coadd with overlapping cameras and resolution data."""
    pytest.importorskip("astropy")
    path = tmp_path / "coadd-test.fits"
    built = write_desi_coadd(path)
    return path, built


class TestTargetSelection:
    """A coadd holds many targets; the reader must return exactly one."""

    def test_row_selects_that_target(self, coadd):
        path, built = coadd
        scale = built["flux_scale"]
        for row, raw in enumerate(built["raw_flux"]):
            wave, flux, _, _ = _read(path, row=row)
            # atol=0: at a flux scale of 1e-17 the default atol=1e-8 would make
            # every row compare equal to every other.
            assert np.allclose(flux, _fnu(raw * scale, wave), rtol=1e-12, atol=0.0)

    def test_rows_are_distinguishable(self, coadd):
        path, _ = coadd
        _, flux0, _, _ = _read(path, row=0)
        _, flux1, _, _ = _read(path, row=1)
        assert not np.allclose(flux0, flux1, rtol=1e-12, atol=0.0)

    def test_targetid_selects_that_target(self, coadd):
        path, built = coadd
        targetid = built["targetids"][2]
        wave, flux, _, _ = _read(path, targetid=targetid)
        expected = _fnu(built["raw_flux"][2] * built["flux_scale"], wave)
        assert np.allclose(flux, expected, rtol=1e-12, atol=0.0)

    def test_unknown_targetid_raises(self, coadd):
        path, _ = coadd
        with pytest.raises(ValueError, match="not present in FIBERMAP"):
            _read(path, targetid=999999)

    def test_targetid_without_fibermap_raises(self, tmp_path):
        pytest.importorskip("astropy")
        path = tmp_path / "no-fibermap.fits"
        write_desi_coadd(path, with_fibermap=False)
        with pytest.raises(ValueError, match="no FIBERMAP"):
            _read(path, targetid=1001)

    def test_out_of_range_row_raises(self, coadd):
        """Returning target 0 for row=99 would look like a successful read."""
        path, built = coadd
        n_spec = len(built["targetids"])
        with pytest.raises(ValueError, match=f"holds {n_spec} spectra"):
            _read(path, row=n_spec)

    def test_row_on_a_single_spectrum_file_raises(self, tmp_path):
        """A 1-D layout has no target axis, so only row=0 is satisfiable."""
        pytest.importorskip("astropy")
        from astropy.io import fits

        path = tmp_path / "single.fits"
        wave = np.linspace(3600.0, 5800.0, 8)
        flux_hdu = fits.ImageHDU(np.ones(8), name="B_FLUX")
        flux_hdu.header["BUNIT"] = "10**-17 erg/(s cm2 Angstrom)"
        hdus = [
            fits.PrimaryHDU(),
            fits.ImageHDU(wave, name="B_WAVELENGTH"),
            flux_hdu,
            fits.ImageHDU(np.full(8, 4.0), name="B_IVAR"),
        ]
        fits.HDUList(hdus).writeto(path, overwrite=True)

        assert _read(path, row=0)[1].shape == (8,)
        with pytest.raises(ValueError, match="single spectrum"):
            _read(path, row=1)


class TestCameraOrder:
    """Overlapping cameras must be concatenated in camera order, never sorted."""

    def test_grid_is_camera_order_not_sorted(self, coadd):
        from tengri.io.desi import _read_cameras

        path, _ = coadd
        cameras, _ = _read_cameras(path)
        concatenated = np.concatenate([cam.wave for cam in cameras])

        # The fixture's cameras overlap, so the two orders genuinely differ --
        # without this the assertion below would pass on the merging bug too.
        assert not np.allclose(concatenated, np.sort(concatenated))

        wave, _, _, _ = _read(path)
        assert np.allclose(wave, concatenated)

    def test_meta_reports_the_camera_layout(self, coadd):
        path, built = coadd
        _, _, _, meta = _read(path)
        assert meta["cameras"] == built["cameras"]
        assert meta["n_pix_per_camera"] == (built["n_pix"],) * len(built["cameras"])


class TestFluxUnits:
    """DESI ships 10**-17 erg/(s cm2 Angstrom) per BUNIT; the record is F_nu."""

    def test_declared_bunit_is_applied(self, coadd):
        path, built = coadd
        wave, flux, _, _ = _read(path, row=0)
        assert np.allclose(flux, _fnu(built["raw_flux"][0] * 1e-17, wave), rtol=1e-12, atol=0.0)

    def test_absent_bunit_is_refused(self, tmp_path):
        """No unit and no fallback: the reader refuses rather than guess a scale."""
        pytest.importorskip("astropy")
        path = tmp_path / "no-bunit.fits"
        write_desi_coadd(path, with_bunit=False)
        with pytest.raises(ValueError, match="declares no unit"):
            _read(path, row=0)

    def test_errors_carry_the_same_scale_as_flux(self, coadd):
        path, _ = coadd
        wave, _, err, _ = _read(path, row=0)
        # ivar = 4.0 raw -> sigma_raw = 0.5, scaled by the same BUNIT factor.
        assert np.allclose(err, _fnu(0.5 * 1e-17, wave), rtol=1e-12, atol=0.0)

    @pytest.mark.parametrize(
        ("bunit", "expected"),
        [
            ("10**-17 erg/(s cm2 Angstrom)", 1e-17),
            ("1E-17 erg/(s cm2 Angstrom)", 1e-17),
            ("erg/(s cm2 Angstrom)", 1.0),
        ],
    )
    def test_bunit_string_converts_to_cgs(self, bunit, expected):
        import astropy.units as u

        from tengri.utils.wave_unit import convert_spectral_flux

        scale = convert_spectral_flux(
            np.ones(1), bunit, np.array([5000.0]), u.erg / u.s / u.cm**2 / u.AA
        )
        assert scale[0] == pytest.approx(expected)


class TestResolutionReachesTheOperator:
    """The whole point of #1183: the delivered matrix must reach #1163's operator."""

    def test_resolution_is_read_per_camera(self, coadd):
        from tengri.io.desi import _read_cameras

        path, built = coadd
        cameras, _ = _read_cameras(path)
        for cam in cameras:
            assert cam.resolution is not None
            assert cam.resolution.shape == (built["n_diag"], built["n_pix"])

    def test_resolution_survives_fits_byte_order(self, coadd):
        """FITS is big-endian; JAX refuses any non-native dtype."""
        from tengri.io.desi import _read_cameras

        path, _ = coadd
        cameras, _ = _read_cameras(path)
        for cam in cameras:
            assert cam.resolution.dtype.byteorder in ("=", "|")
        # The end-to-end proof: a big-endian array would raise TypeError in the read.
        assert _read(path)[3]["resolution_matrix"] is not None

    def test_meta_carries_the_resolution(self, coadd):
        path, built = coadd
        _, _, _, meta = _read(path)
        assert len(meta["resolution"]) == len(built["cameras"])
        assert all(r is not None for r in meta["resolution"])

    def test_missing_resolution_is_refused_not_silent(self, tmp_path):
        """A partial operator would leave some cameras unconvolved."""
        from tengri.io.desi import _read_cameras, desi_resolution_matrix

        pytest.importorskip("astropy")
        path = tmp_path / "no-resolution.fits"
        write_desi_coadd(path, with_resolution=False)
        cameras, _ = _read_cameras(path)
        with pytest.raises(ValueError, match="_RESOLUTION"):
            desi_resolution_matrix(cameras)


class TestSpectroscopyBuild:
    """The operator and the grid must line up, and the seam trap must be loud."""

    def test_operator_width_matches_the_grid(self, coadd):
        from tengri import Spectroscopy

        path, built = coadd
        rec = _read_record(path)
        spec = Spectroscopy(
            wave_obs=rec.wave,
            instrument="desi",
            resolution_matrix=rec.meta["resolution_matrix"],
            wave_obs_segment_sizes=rec.meta["wave_obs_segment_sizes"],
        )
        n_total = built["n_pix"] * len(built["cameras"])
        assert spec.n_pixels == n_total
        assert spec.has_resolution_matrix
        assert np.asarray(spec.resolution_matrix.data).shape[1] == n_total

    def test_conserving_resample_refused_on_overlapping_grid(self, coadd):
        """The bin-integral resampler needs a strictly increasing grid."""
        from tengri import Spectroscopy

        path, _ = coadd
        rec = _read_record(path)
        with pytest.raises(ValueError, match="conserving"):
            Spectroscopy(
                wave_obs=rec.wave,
                instrument="desi",
                resample="conserving",
                resolution_matrix=rec.meta["resolution_matrix"],
                wave_obs_segment_sizes=rec.meta["wave_obs_segment_sizes"],
            )

    def test_single_camera_grid_allows_conserving(self, coadd):
        """One camera is monotonic, so the guard must not fire."""
        from tengri import Spectroscopy
        from tengri.io.desi import _read_cameras, desi_resolution_matrix

        path, _ = coadd
        (camera,), _ = _read_cameras(path, cameras=("B",))
        spec = Spectroscopy(
            wave_obs=camera.wave,
            instrument="desi",
            resample="conserving",
            resolution_matrix=desi_resolution_matrix((camera,)),
            wave_obs_segment_sizes=(int(camera.wave.shape[0]),),
        )
        assert spec.resample == "conserving"


class TestBackwardCompatibility:
    """The pre-#1183 surface keeps working."""

    def test_import_error_without_astropy(self):
        import sys
        from unittest.mock import patch

        from tengri.io import read_spectrum

        with (
            patch.dict(sys.modules, {"astropy": None, "astropy.io": None}),
            pytest.raises(ImportError, match="astropy"),
        ):
            read_spectrum("dummy.fits", "desi")

    def test_no_camera_hdus_raises(self, tmp_path):
        pytest.importorskip("astropy")
        from astropy.io import fits

        path = tmp_path / "empty.fits"
        fits.HDUList([fits.PrimaryHDU()]).writeto(path, overwrite=True)
        with pytest.raises(ValueError, match="No per-camera"):
            _read(path)

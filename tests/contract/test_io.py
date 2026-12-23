# SPDX-License-Identifier: BSD-3-Clause
"""Contract tests for the one spectrum reader, ``tengri.io.read_spectrum``.

Every test writes a tiny FITS file (or a specutils object) and checks the F_nu record
against a hand-computed value. F_lambda columns use F_nu = F_lambda * lambda^2 / c with
c = 2.99792458e18 Angstrom/s; Jy columns use 1 Jy = 1e-23 erg/s/cm^2/Hz.
"""

from __future__ import annotations

import numpy as np
import pytest

from tengri import Spectroscopy
from tengri.io import (
    GENERIC,
    JWST_NIRSPEC_G140M,
    JWST_NIRSPEC_PRISM,
    SDSS,
    get_instrument,
    read_spectrum,
    registered_instruments,
)

pytestmark = pytest.mark.contract

C_ANGSTROM_PER_S = 2.99792458e18
JY = 1.0e-23
F_LAMBDA_UNIT = "1e-17 erg/(s cm2 Angstrom)"


def _f_nu_from_f_lambda(flux_lambda, wave_aa, scale=1.0e-17):
    return scale * np.asarray(flux_lambda) * np.asarray(wave_aa) ** 2 / C_ANGSTROM_PER_S


def _write(path, columns, header=None):
    from astropy.io import fits

    hdu = fits.BinTableHDU.from_columns(columns)
    for key, value in (header or {}).items():
        hdu.header[key] = value
    fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(path, overwrite=True)
    return str(path)


def _col(name, values, unit=None):
    from astropy.io import fits

    return fits.Column(name=name, format="D", unit=unit, array=np.asarray(values, float))


def _write_sdss(path, *, ivar=(4.0, 1.0, 0.0), flux=(2.0, np.nan, 3.0)):
    loglam = np.log10([4000.0, 5000.0, 6000.0])
    cols = [_col("LOGLAM", loglam), _col("FLUX", flux, F_LAMBDA_UNIT), _col("IVAR", ivar)]
    return _write(path, cols, {"Z": 0.1})


def _write_jwst(path, *, grating="PRISM", unit="Jy", flux=(1.0, 2.0), err=(0.1, 0.1)):
    cols = [
        _col("WAVELENGTH", [1.0, 2.0], "um"),
        _col("FLUX", flux, unit),
        _col("FLUX_ERROR", err, unit),
    ]
    return _write(path, cols, {"GRATING": grating})


def _write_generic(path, *, unit=F_LAMBDA_UNIT, flux=(1.0e-17, 2.0e-17), err=(1e-18, 1e-18)):
    cols = [
        _col("WAVELENGTH", [5000.0, 6000.0], "Angstrom"),
        _col("FLUX", flux, unit),
        _col("ERROR", err, unit),
    ]
    return _write(path, cols)


def _write_desi(path):
    from tests._desi_fixture import write_desi_coadd

    write_desi_coadd(path)
    return str(path)


WRITERS = {
    "sdss": _write_sdss,
    "desi": _write_desi,
    "jwst_nirspec_prism": _write_jwst,
    "jwst_nirspec_g140m": lambda p: _write_jwst(p, grating="G140M"),
    "generic": _write_generic,
}


def test_registry_matches_the_sweep_writers():
    assert set(WRITERS) == set(registered_instruments())


@pytest.mark.parametrize("name", sorted(WRITERS))
def test_every_definition_round_trips_to_a_spectroscopy(name, tmp_path):
    rec = read_spectrum(WRITERS[name](tmp_path / f"{name}.fits"), name)
    assert np.all(np.isfinite(rec.flux))
    assert np.all(rec.sigma > 0.0)
    defn = get_instrument(name)
    kwargs = {}
    if defn.resolution_for(rec.wave) is None and not defn.resolution_from_file:
        kwargs["resolution"] = 1000.0
    if defn.resolution_from_file:
        kwargs["resolution_matrix"] = rec.meta["resolution_matrix"]
        kwargs["wave_obs_segment_sizes"] = rec.meta["wave_obs_segment_sizes"]
    spec = Spectroscopy(wave_obs=rec.wave, instrument=name, **kwargs)
    assert spec.n_pixels == rec.wave.shape[0]


def test_jy_column_converts_to_f_nu(tmp_path):
    rec = read_spectrum(_write_jwst(tmp_path / "j.fits"), JWST_NIRSPEC_PRISM)
    np.testing.assert_allclose(rec.wave, [10000.0, 20000.0])
    np.testing.assert_allclose(rec.flux, [1.0 * JY, 2.0 * JY], rtol=1e-12)
    np.testing.assert_allclose(rec.sigma, [0.1 * JY, 0.1 * JY], rtol=1e-12)


def test_f_lambda_column_converts_to_f_nu(tmp_path):
    rec = read_spectrum(_write_generic(tmp_path / "g.fits"), GENERIC)
    np.testing.assert_allclose(rec.wave, [5000.0, 6000.0])
    expected = _f_nu_from_f_lambda([1.0e-17, 2.0e-17], [5000.0, 6000.0])
    np.testing.assert_allclose(rec.flux, expected, rtol=1e-12)
    np.testing.assert_allclose(rec.sigma, _f_nu_from_f_lambda([1e-18, 1e-18], [5000.0, 6000.0]))


def test_sdss_loglam_and_ivar_give_sigma_and_f_nu(tmp_path):
    rec = read_spectrum(_write_sdss(tmp_path / "s.fits"), SDSS)
    np.testing.assert_allclose(rec.wave, [4000.0, 5000.0, 6000.0], rtol=1e-12)
    expected_flux = _f_nu_from_f_lambda(2.0, 4000.0)
    np.testing.assert_allclose(rec.flux[0], expected_flux, rtol=1e-12)
    # IVAR = 4 gives sigma = 1 / sqrt(4) = 0.5 in F_lambda units.
    np.testing.assert_allclose(rec.sigma[0], _f_nu_from_f_lambda(0.5, 4000.0), rtol=1e-12)
    assert rec.meta["instrument"] == "SDSS"
    assert rec.meta["redshift"] == pytest.approx(0.1)


def test_nan_pixel_and_zero_ivar_are_masked_to_inf(tmp_path):
    rec = read_spectrum(_write_sdss(tmp_path / "s.fits"), SDSS)
    assert rec.flux[1] == 0.0 and np.isinf(rec.sigma[1])  # NaN flux
    assert rec.flux[2] == 0.0 and np.isinf(rec.sigma[2])  # IVAR = 0


def test_column_without_a_unit_needs_a_fallback(tmp_path):
    path = _write_generic(tmp_path / "g.fits", unit=None)
    with pytest.raises(ValueError, match="declares no unit"):
        read_spectrum(path, GENERIC)


def test_grating_mismatch_is_refused(tmp_path):
    path = _write_jwst(tmp_path / "j.fits", grating="G140M")
    with pytest.raises(ValueError, match="expects GRATING"):
        read_spectrum(path, JWST_NIRSPEC_PRISM)


def test_resolution_is_refused_when_the_instrument_states_none(tmp_path):
    path = _write_generic(tmp_path / "g.fits")
    rec = read_spectrum(path, GENERIC)
    with pytest.raises(ValueError, match="defines no spectral resolution"):
        Spectroscopy(wave_obs=rec.wave, instrument=GENERIC)


def test_explicit_resolution_overrides_the_law(tmp_path):
    rec = read_spectrum(_write_jwst(tmp_path / "j.fits", grating="G140M"), JWST_NIRSPEC_G140M)
    spec = Spectroscopy(wave_obs=rec.wave, instrument=JWST_NIRSPEC_G140M, resolution=2700.0)
    assert float(spec.resolution) == 2700.0


def test_spectrum1d_input_gives_the_same_f_nu(tmp_path):
    specutils = pytest.importorskip("specutils")
    import astropy.units as u
    from astropy.nddata import StdDevUncertainty

    spec_1d = specutils.Spectrum1D(
        spectral_axis=np.array([5000.0, 6000.0]) * u.AA,
        flux=np.array([1.0, 2.0]) * u.Jy,
        uncertainty=StdDevUncertainty(np.array([0.1, 0.1])),
    )
    rec = read_spectrum(spec_1d)
    np.testing.assert_allclose(rec.flux, [JY, 2 * JY], rtol=1e-10)
    np.testing.assert_allclose(rec.sigma, [0.1 * JY, 0.1 * JY], rtol=1e-10)


def test_desi_conserving_resample_refused_on_overlapping_cameras(tmp_path):
    rec = read_spectrum(_write_desi(tmp_path / "c.fits"), "desi")
    with pytest.raises(ValueError, match="conserving"):
        Spectroscopy(
            wave_obs=rec.wave,
            instrument="desi",
            resample="conserving",
            resolution_matrix=rec.meta["resolution_matrix"],
            wave_obs_segment_sizes=rec.meta["wave_obs_segment_sizes"],
        )


def test_desi_without_its_resolution_matrix_is_refused(tmp_path):
    rec = read_spectrum(_write_desi(tmp_path / "c.fits"), "desi")
    with pytest.raises(ValueError, match="carries its resolution in the file"):
        Spectroscopy(wave_obs=rec.wave, instrument="desi")


def test_row_is_refused_for_a_single_spectrum_table(tmp_path):
    path = _write_generic(tmp_path / "g.fits")
    with pytest.raises(ValueError, match="single-spectrum"):
        read_spectrum(path, GENERIC, row=1)


@pytest.mark.parametrize(
    "module_path, name",
    [
        ("tengri.io", "read_sdss"),
        ("tengri.io", "read_desi"),
        ("tengri.io", "read_desi_cameras"),
        ("tengri.io", "desi_spectroscopy"),
        ("tengri.io", "read_generic_fits_spectrum"),
        ("tengri.io", "from_spectrum1d"),
        ("tengri.io", "SpectrumTuple"),
        ("tengri.io.desi", "read_desi"),
        ("tengri.io.desi", "read_desi_cameras"),
        ("tengri.io.desi", "desi_spectroscopy"),
    ],
)
def test_retired_io_names_raise_naming_read_spectrum(module_path, name):
    import importlib

    module = importlib.import_module(module_path)
    with pytest.raises(AttributeError, match="read_spectrum"):
        getattr(module, name)


@pytest.mark.parametrize(
    "name",
    ["nirspec_prism", "nirspec_g140m", "constant_r", "desi_like", "from_jwst_x1d", "from_fits"],
)
def test_retired_spectroscopy_factories_raise_naming_read_spectrum(name):
    with pytest.raises(AttributeError, match="read_spectrum"):
        getattr(Spectroscopy, name)

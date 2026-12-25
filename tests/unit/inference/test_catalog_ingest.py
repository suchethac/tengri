# SPDX-License-Identifier: BSD-3-Clause
"""#1317: table -> contiguous validated arrays. Name-matching by
default, explicit units, NaN policy that teaches, censor separate
from presence (spec 6.2-6.3, 9.1)."""

import numpy as np
import pytest


def _phot():
    from tengri.observation import Photometry

    return Photometry.from_names(["sdss_g", "sdss_r"])


def _table(**over):
    base = {
        "sdss_g": np.array([1.0, 2.0]),
        "sdss_g_err": np.array([0.1, 0.1]),
        "sdss_r": np.array([3.0, 4.0]),
        "sdss_r_err": np.array([0.2, 0.2]),
        "z": np.array([0.1, 0.5]),
    }
    base.update(over)
    return base


def test_name_matching_default_and_shapes():
    from tengri.inference.catalog_ingest import ingest_catalog

    ca = ingest_catalog(_table(), photometry=_phot(), flux_unit="cgs_fnu", redshift_col="z")
    assert ca.flux.shape == (2, 2) and ca.noise.shape == (2, 2)
    assert ca.redshift.shape == (2,) and ca.band_names == ("sdss_g", "sdss_r")
    assert bool(ca.presence.all())


def test_rows_ingest_like_columns():
    """A list with one dict per galaxy gives the arrays the same data gives as columns."""
    from tengri.inference.catalog_ingest import ingest_catalog

    columns = _table()
    rows = [{name: column[i] for name, column in columns.items()} for i in range(2)]
    kw = {"photometry": _phot(), "flux_unit": "cgs_fnu", "redshift_col": "z"}
    from_rows, from_columns = ingest_catalog(rows, **kw), ingest_catalog(columns, **kw)
    for field in ("flux", "noise", "redshift", "presence"):
        np.testing.assert_array_equal(getattr(from_rows, field), getattr(from_columns, field))


def test_rows_with_different_columns_are_refused():
    from tengri.inference.catalog_ingest import ingest_catalog

    row = {name: column[0] for name, column in _table().items()}
    short = {name: value for name, value in row.items() if name != "z"}
    with pytest.raises(ValueError, match=r"row 1 and row 0 have different columns: \['z'\]"):
        ingest_catalog([row, short], photometry=_phot(), flux_unit="cgs_fnu")


@pytest.mark.parametrize("table", [[], [1.0, 2.0]])
def test_a_list_that_is_not_rows_is_refused(table):
    from tengri.inference.catalog_ingest import ingest_catalog

    with pytest.raises(TypeError, match="non-empty list of dicts"):
        ingest_catalog(table, photometry=_phot(), flux_unit="cgs_fnu")


def test_missing_named_column_error_lists_candidates():
    from tengri.inference.catalog_ingest import ingest_catalog

    t = _table()
    del t["sdss_r_err"]
    with pytest.raises(ValueError, match="sdss_r_err"):
        ingest_catalog(t, photometry=_phot(), flux_unit="cgs_fnu")


def test_explicit_cols_override_validated_by_count():
    from tengri.inference.catalog_ingest import ingest_catalog

    with pytest.raises(ValueError, match=r"1.*2|2.*1"):
        ingest_catalog(
            _table(),
            photometry=_phot(),
            flux_unit="cgs_fnu",
            flux_cols=["sdss_g"],
            err_cols=["sdss_g_err"],
        )


def test_flux_unit_required_and_converted():
    from tengri.inference.catalog_ingest import ingest_catalog

    with pytest.raises(TypeError):
        ingest_catalog(_table(), photometry=_phot())  # no flux_unit
    mjy = ingest_catalog(_table(), photometry=_phot(), flux_unit="mJy")
    cgs = ingest_catalog(_table(), photometry=_phot(), flux_unit="cgs_fnu")
    np.testing.assert_allclose(mjy.flux, cgs.flux * 1e-26, rtol=1e-12)
    # 1 mJy = 1e-26 erg/s/cm^2/Hz


def test_nan_errors_by_default_and_teaches_missing_mask():
    from tengri.inference.catalog_ingest import ingest_catalog

    t = _table(sdss_r=np.array([3.0, np.nan]))
    with pytest.raises(ValueError, match=r"missing=.mask."):
        ingest_catalog(t, photometry=_phot(), flux_unit="cgs_fnu")
    ca = ingest_catalog(t, photometry=_phot(), flux_unit="cgs_fnu", missing="mask")
    assert not ca.presence[1, 1] and ca.presence.sum() == 3


def test_censor_cols_parallel_channel():
    from tengri.inference.catalog_ingest import ingest_catalog

    t = _table(sdss_g_censor=np.array([0, 1]), sdss_r_censor=np.array([0, 0]))
    ca = ingest_catalog(
        t,
        photometry=_phot(),
        flux_unit="cgs_fnu",
        censor_cols={"sdss_g": "sdss_g_censor", "sdss_r": "sdss_r_censor"},
    )
    assert ca.censor.shape == (2, 2) and ca.censor[1, 0] == 1
    assert bool(ca.presence.all())  # censored != absent (spec 3.3)


def test_ab_mag_conversion_with_error_propagation():
    from tengri.inference.catalog_ingest import ingest_catalog

    t = {
        "sdss_g": np.array([20.0]),
        "sdss_g_err": np.array([0.1]),
        "sdss_r": np.array([21.0]),
        "sdss_r_err": np.array([0.2]),
    }
    from tengri.observation import Photometry

    ca = ingest_catalog(
        t, photometry=Photometry.from_names(["sdss_g", "sdss_r"]), flux_unit="ab_mag"
    )
    fnu = 10 ** (-0.4 * (20.0 + 48.60))
    np.testing.assert_allclose(ca.flux[0, 0], fnu, rtol=1e-6)
    np.testing.assert_allclose(ca.noise[0, 0], fnu * np.log(10) / 2.5 * 0.1, rtol=1e-6)


def test_boolean_censor_rejected():
    """A boolean censor column would launder True->1 (upper limit) past the
    Fitter data_mask guard — reject it at the ingest seam (#1317 review)."""
    from tengri.inference.catalog_ingest import ingest_catalog

    t = _table(gflag=np.array([True, False]), rflag=np.array([False, False]))
    with pytest.raises(ValueError, match="boolean"):
        ingest_catalog(
            t,
            photometry=_phot(),
            flux_unit="cgs_fnu",
            censor_cols={"sdss_g": "gflag", "sdss_r": "rflag"},
        )


def test_garbage_censor_flag_rejected():
    """Flags outside {0, 1, -1} (e.g. -99, 2) are rejected, not silently kept."""
    from tengri.inference.catalog_ingest import ingest_catalog

    t = _table(gflag=np.array([2, -99]), rflag=np.array([0, 0]))
    with pytest.raises(ValueError, match=r"invalid flag"):
        ingest_catalog(
            t,
            photometry=_phot(),
            flux_unit="cgs_fnu",
            censor_cols={"sdss_g": "gflag", "sdss_r": "rflag"},
        )


def test_valid_censor_flags_accepted():
    """The legal flag set {0, 1, -1} still passes and lands as ints."""
    from tengri.inference.catalog_ingest import ingest_catalog

    t = _table(gflag=np.array([0, 1]), rflag=np.array([-1, 0]))
    ca = ingest_catalog(
        t,
        photometry=_phot(),
        flux_unit="cgs_fnu",
        censor_cols={"sdss_g": "gflag", "sdss_r": "rflag"},
    )
    assert ca.censor[1, 0] == 1 and ca.censor[0, 1] == -1
    assert bool(ca.presence.all())  # censored != absent


def test_nonfinite_redshift_rejected():
    """A NaN/inf redshift becomes a NaN loss with no trail — reject at the seam."""
    from tengri.inference.catalog_ingest import ingest_catalog

    with pytest.raises(ValueError, match="non-finite"):
        ingest_catalog(
            _table(z=np.array([np.nan, 0.5])),
            photometry=_phot(),
            flux_unit="cgs_fnu",
            redshift_col="z",
        )


def test_negative_redshift_rejected():
    """A negative redshift is unphysical — reject it."""
    from tengri.inference.catalog_ingest import ingest_catalog

    with pytest.raises(ValueError, match=r">= 0|negative"):
        ingest_catalog(
            _table(z=np.array([0.1, -0.5])),
            photometry=_phot(),
            flux_unit="cgs_fnu",
            redshift_col="z",
        )


def test_zero_error_on_finite_flux_refused_under_error():
    """A finite flux with error 0 is refused and the message names the cell."""
    from tengri.inference.catalog_ingest import ingest_catalog

    t = _table(sdss_r_err=np.array([0.2, 0.0]))
    with pytest.raises(ValueError, match=r"row\(s\) \[1\], band\(s\) \[1\]") as exc:
        ingest_catalog(t, photometry=_phot(), flux_unit="cgs_fnu")
    assert "must be positive" in str(exc.value)
    assert "missing='mask'" in str(exc.value)


def test_negative_error_refused_under_error_asks_for_a_declaration():
    """An undeclared negative error is refused by the PR's refusal, naming the declaration."""
    from tengri.inference.catalog_ingest import ingest_catalog

    t = _table(sdss_r_err=np.array([0.2, -0.1]))
    with pytest.raises(ValueError, match="negative error") as exc:
        ingest_catalog(t, photometry=_phot(), flux_unit="cgs_fnu")
    assert "sdss_r_err" in str(exc.value)
    assert "Declare the convention" in str(exc.value)


def test_nonpositive_error_masked_as_absent_under_mask():
    from tengri.inference.catalog_ingest import ingest_catalog

    t = _table(sdss_r=np.array([3.0, 4.0]), sdss_r_err=np.array([0.2, 0.0]))
    ca = ingest_catalog(t, photometry=_phot(), flux_unit="cgs_fnu", missing="mask")
    assert not ca.presence[1, 1]
    assert ca.flux[1, 1] == 0.0 and ca.noise[1, 1] == 0.0
    assert ca.presence.sum() == 3
    np.testing.assert_array_equal(ca.flux[:, 0], [1.0, 2.0])
    np.testing.assert_array_equal(ca.noise[:, 0], [0.1, 0.1])
    assert ca.presence[0, 1] and ca.flux[0, 1] == 3.0 and ca.noise[0, 1] == 0.2


def test_negative_error_refused_under_mask_asks_for_a_declaration():
    """An undeclared negative error is refused under mask too; it is not an absent band."""
    from tengri.inference.catalog_ingest import ingest_catalog

    t = _table(sdss_g_err=np.array([-0.1, 0.1]))
    with pytest.raises(ValueError, match="negative error") as exc:
        ingest_catalog(t, photometry=_phot(), flux_unit="cgs_fnu", missing="mask")
    assert "sdss_g_err" in str(exc.value)
    assert "Declare the convention" in str(exc.value)


def test_nan_error_still_refused_under_mask():
    from tengri.inference.catalog_ingest import ingest_catalog

    t = _table(sdss_r_err=np.array([np.nan, 0.2]))
    with pytest.raises(ValueError, match="always an error"):
        ingest_catalog(t, photometry=_phot(), flux_unit="cgs_fnu", missing="mask")


@pytest.mark.parametrize("flag", ["none", "noscaling", "full"])
def test_lim_flag_keeps_zero_and_negative_error_convention(flag):
    """With lim_flag set, zero and negative errors are not refused at ingestion."""
    from tengri.inference.catalog_ingest import ingest_catalog

    t = _table(sdss_g_err=np.array([0.0, -0.1]))
    ca = ingest_catalog(t, photometry=_phot(), flux_unit="cgs_fnu", lim_flag=flag)
    assert not ca.presence[0, 0]
    if flag == "none":
        assert ca.censor is None and not ca.presence[1, 0]
    else:
        assert ca.presence[1, 0] and ca.censor[1, 0] == 1
        np.testing.assert_allclose(ca.noise[1, 0], 0.1)


def test_nonpositive_error_refused_for_magnitude_input():
    from tengri.inference.catalog_ingest import ingest_catalog
    from tengri.observation import Photometry

    t = {
        "sdss_g": np.array([20.0, 20.0]),
        "sdss_g_err": np.array([0.1, 0.0]),
        "sdss_r": np.array([21.0, 21.0]),
        "sdss_r_err": np.array([0.2, 0.2]),
    }
    phot = Photometry.from_names(["sdss_g", "sdss_r"])
    with pytest.raises(ValueError, match=r"band\(s\) \[0\]"):
        ingest_catalog(t, photometry=phot, flux_unit="ab_mag")

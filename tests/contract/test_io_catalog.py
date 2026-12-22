# SPDX-License-Identifier: BSD-3-Clause
"""Tests for tengri.io.load_catalog."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.contract


def _bands(table):
    """Band names of a load_catalog table: the flux columns, not the error or censor ones."""
    return sorted(
        k for k in table if not k.endswith(("_err", "_censor")) and k not in ("redshift", "id")
    )


# load_catalog needs pandas for CSV/TSV ingestion. Skip the whole module
# when pandas is unavailable (e.g. minimal CI dependency closures) rather
# than failing every test with ImportError.
pytest.importorskip("pandas")

from tengri.config.exceptions import ParameterError
from tengri.io import load_catalog


@pytest.fixture
def small_csv(tmp_path: Path) -> Path:
    p = tmp_path / "tiny.csv"
    p.write_text(
        "id,redshift,flux_sdss_g,flux_err_sdss_g,flux_sdss_r,flux_err_sdss_r\n"
        "1,0.10,1.2,0.1,2.5,0.15\n"
        "2,0.55,0.8,0.08,1.4,0.12\n"
        "3,1.20,0.4,0.05,0.9,0.10\n"
    )
    return p


def test_csv_round_trip(small_csv: Path) -> None:
    cat = load_catalog(small_csv, flux_unit="mJy")
    assert len(cat["redshift"]) == 3
    np.testing.assert_allclose(cat["redshift"], [0.10, 0.55, 1.20])
    assert sorted(_bands(cat)) == ["sdss_g", "sdss_r"]
    np.testing.assert_allclose(cat["sdss_g"], [1.2, 0.8, 0.4])
    np.testing.assert_allclose(cat["sdss_r_err"], [0.15, 0.12, 0.10])


def test_alternate_err_convention(tmp_path: Path) -> None:
    """Recognize band-suffixed error columns: <band>_err."""
    p = tmp_path / "alt.csv"
    p.write_text("id,z,flux_jwst_f200w,jwst_f200w_err\n1,3.5,12.3,0.6\n2,4.0,9.1,0.5\n")
    cat = load_catalog(p, flux_unit="mJy")
    assert "jwst_f200w" in _bands(cat)
    np.testing.assert_allclose(cat["jwst_f200w_err"], [0.6, 0.5])


def test_missing_err_columns_are_dropped_on_opt_in(tmp_path: Path) -> None:
    """A flux column without a matching error column is dropped only when asked (#3285)."""
    p = tmp_path / "partial.csv"
    p.write_text("z,flux_a,flux_err_a,flux_b\n0.1,1.0,0.1,2.0\n0.2,0.9,0.1,1.8\n")
    with pytest.warns(UserWarning, match="'b'"):
        cat = load_catalog(p, flux_unit="mJy", allow_unpaired_bands=True)
    assert "a" in _bands(cat)
    assert "b" not in _bands(cat)


def test_no_flux_columns_raises(tmp_path: Path) -> None:
    p = tmp_path / "bad.csv"
    p.write_text("id,redshift\n1,0.1\n2,0.2\n")
    with pytest.raises(ValueError, match="No flux"):
        load_catalog(p, flux_unit="mJy")


def test_explicit_redshift_col(tmp_path: Path) -> None:
    p = tmp_path / "z_named.csv"
    p.write_text(
        "obj_id,redshift_used,z_phot,flux_x,flux_err_x\nA,0.30,0.31,1.0,0.1\nB,0.50,0.49,2.0,0.2\n"
    )
    cat = load_catalog(p, flux_unit="mJy", redshift_col="redshift_used")
    np.testing.assert_allclose(cat["redshift"], [0.30, 0.50])


def test_explicit_redshift_col_missing(tmp_path: Path) -> None:
    p = tmp_path / "z_named.csv"
    p.write_text("z,flux_x,flux_err_x\n0.1,1.0,0.1\n")
    with pytest.raises(KeyError, match="not in"):
        load_catalog(p, flux_unit="mJy", redshift_col="not_a_col")


def test_ambiguous_redshift_column_raises(tmp_path: Path) -> None:
    """A table with multiple redshift candidates and no redshift_col raises."""
    p = tmp_path / "ambig.csv"
    p.write_text("z_spec,z_phot,flux_x,flux_err_x\n0.1,0.11,1.0,0.1\n")
    # Named in table order (z_spec first), not in the detection priority (z_phot first).
    with pytest.raises(ParameterError, match=r"Several redshift columns found \(z_spec, z_phot\)"):
        load_catalog(p, flux_unit="mJy")


def test_ambiguous_redshift_column_resolved(tmp_path: Path) -> None:
    """A table with multiple redshift candidates reads the specified one."""
    p = tmp_path / "ambig.csv"
    p.write_text("z_spec,z_phot,flux_x,flux_err_x\n0.1,0.11,1.0,0.1\n")
    cat = load_catalog(p, flux_unit="mJy", redshift_col="z_spec")
    np.testing.assert_allclose(cat["redshift"], [0.1])
    cat = load_catalog(p, flux_unit="mJy", redshift_col="z_phot")
    np.testing.assert_allclose(cat["redshift"], [0.11])


def test_single_redshift_candidate_auto_detects(tmp_path: Path) -> None:
    """A table with only one candidate still auto-detects."""
    p = tmp_path / "single.csv"
    p.write_text("z_phot,flux_x,flux_err_x\n0.11,1.0,0.1\n")
    cat = load_catalog(p, flux_unit="mJy")
    np.testing.assert_allclose(cat["redshift"], [0.11])


def test_unsupported_format(tmp_path: Path) -> None:
    p = tmp_path / "wat.parquet"
    p.write_text("z,flux_x\n0.1,1.0\n")
    with pytest.raises(ValueError, match="Unsupported"):
        load_catalog(p, flux_unit="mJy")


def test_missing_file() -> None:
    with pytest.raises(FileNotFoundError):
        load_catalog("/nonexistent/path/galaxies.csv", flux_unit="mJy")

# SPDX-License-Identifier: BSD-3-Clause
"""A loaded table records its flux unit, and Catalog refuses a different one.

Without this, an mJy table opened as ``cgs_fnu`` is read 1e26 times too large with no
error. The unit rides on the table as an attribute, so it is not a column.
"""

import numpy as np
import pytest

from tengri.inference.catalog import Catalog
from tengri.io import load_catalog
from tengri.utils.catalog_status import declared_flux_unit

pytestmark = pytest.mark.contract


def _write(tmp_path):
    path = tmp_path / "cat.csv"
    path.write_text("flux_sdss_g,flux_err_sdss_g\n2.0,0.1\n3.0,0.1\n")
    return path


def test_load_catalog_records_the_flux_unit_it_read(tmp_path):
    """The unit the caller named is carried on the table, and is not a column."""
    pytest.importorskip("pandas")
    table = load_catalog(_write(tmp_path), flux_unit="mJy")
    assert declared_flux_unit(table) == "mJy"
    assert set(table) == {"sdss_g", "sdss_g_err"}


def test_catalog_refuses_a_flux_unit_that_differs_from_the_table(tmp_path):
    """An mJy table given as cgs_fnu raises before any value is converted or read."""
    pytest.importorskip("pandas")
    table = load_catalog(_write(tmp_path), flux_unit="mJy")
    with pytest.raises(ValueError, match="flux_unit='mJy'"):
        Catalog(None, table, flux_unit="cgs_fnu")


def test_a_plain_table_without_a_recorded_unit_is_not_refused():
    """A hand-built dict has no unit to check: declared_flux_unit returns None."""
    assert declared_flux_unit({"sdss_g": np.array([1.0])}) is None

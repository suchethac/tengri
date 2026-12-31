# SPDX-License-Identifier: BSD-3-Clause
"""A column list that gives one position another position's default name is refused (#4233).

``flux_cols``, ``err_cols`` and ``line_err_cols`` are bound by position, so the Observation's
own names in another order stored every flux in the wrong band without a message.

``line_cols`` is bound by position too; the observation's line names live outside
``ingest_catalog``, so its refusal is issued by ``Catalog`` itself (#4347).
"""

import numpy as np
import pytest

from tengri import DEFAULT, FREE, Fixed, ForwardModel, Observation, SEDModel
from tengri.config.exceptions import ParameterError
from tengri.inference.catalog import Catalog
from tengri.inference.catalog_ingest import ingest_catalog
from tengri.observation import LineFluxData, Photometry

pytestmark = pytest.mark.regression_bug

BANDS = ["jwst_f115w", "jwst_f150w", "miri_f770w"]
LINE_NAMES = ["halpha_f", "hbeta_f"]


@pytest.fixture
def phot():
    """Photometry object with three bands."""
    return Photometry.from_names(BANDS)


@pytest.fixture
def table():
    """A table with columns in the same order as the photometry names, plus
    free-form columns and two emission-line columns."""
    return {
        "jwst_f115w": np.array([1.0, 2.0, 3.0]),
        "jwst_f150w": np.array([4.0, 5.0, 6.0]),
        "miri_f770w": np.array([7.0, 8.0, 9.0]),
        "jwst_f115w_err": np.array([0.1, 0.1, 0.1]),
        "jwst_f150w_err": np.array([0.1, 0.1, 0.1]),
        "miri_f770w_err": np.array([0.1, 0.1, 0.1]),
        "MY_FLUX_1": np.array([1.0, 2.0, 3.0]),
        "MY_FLUX_2": np.array([4.0, 5.0, 6.0]),
        "MY_FLUX_3": np.array([7.0, 8.0, 9.0]),
        "MY_FLUX_1_ERR": np.array([0.1, 0.1, 0.1]),
        "MY_FLUX_2_ERR": np.array([0.1, 0.1, 0.1]),
        "MY_FLUX_3_ERR": np.array([0.1, 0.1, 0.1]),
        "halpha_f": np.array([11.0, 12.0, 13.0]),
        "hbeta_f": np.array([21.0, 22.0, 23.0]),
        "halpha_f_err": np.array([0.1, 0.1, 0.1]),
        "hbeta_f_err": np.array([0.1, 0.1, 0.1]),
    }


def _ingest(phot, table, **kw):
    base = dict(
        flux_cols=list(BANDS),
        err_cols=[f"{name}_err" for name in BANDS],
    )
    base.update(kw)
    return ingest_catalog(table, photometry=phot, flux_unit="uJy", **base)


# ---- line_cols through Catalog(...): the observation's line names are not ----
# ---- visible to ingest_catalog, so Catalog carries the refusal (#4347)  ----


@pytest.fixture
def fwd_lines(synthetic_ssp_wide, simple_observation):
    """3-band forward model whose Observation carries two line fluxes."""
    line_data = LineFluxData(
        names=("halpha_f", "hbeta_f"),
        fluxes=np.array([1e-15, 4e-16]),
        errors=np.array([1e-16, 4e-17]),
        wavelengths=np.array([6564.61, 4862.68]),
    )
    obs = Observation(photometry=simple_observation.photometry, line_fluxes=line_data)
    model = SEDModel.build(
        ssp_data=synthetic_ssp_wide,
        observation=obs,
        sfh={"type": "dpl", "all_params": FREE},
        dust_attenuation={
            "law": "power_law",
            "type": "two_component",
            "all_params": Fixed(DEFAULT),
            "tau_bc": 0.5,
        },
        neb={"type": "none"},
        redshift=Fixed(DEFAULT),
    )
    return ForwardModel.build(sed=model, observation=obs)


@pytest.fixture
def line_catalog_table():
    """A two-galaxy table for ``fwd_lines``: band columns in the observation's
    names, line columns in the observation's line names, and free-form ones."""
    return {
        "band_0": np.array([1.0, 2.0]),
        "band_1": np.array([4.0, 5.0]),
        "band_2": np.array([7.0, 8.0]),
        "band_0_err": np.full(2, 0.1),
        "band_1_err": np.full(2, 0.1),
        "band_2_err": np.full(2, 0.1),
        "halpha_f": np.array([11.0, 12.0]),
        "hbeta_f": np.array([21.0, 22.0]),
        "halpha_f_err": np.full(2, 0.1),
        "hbeta_f_err": np.full(2, 0.1),
        "MY_LINE_1": np.array([11.0, 12.0]),
        "MY_LINE_2": np.array([21.0, 22.0]),
        "MY_LINE_1_err": np.full(2, 0.1),
        "MY_LINE_2_err": np.full(2, 0.1),
    }


def _catalog(fwd_lines, table, **kw):
    base = dict(
        flux_cols=["band_0", "band_1", "band_2"],
        err_cols=["band_0_err", "band_1_err", "band_2_err"],
    )
    base.update(kw)
    return Catalog(fwd_lines, table, flux_unit="cgs_fnu", **base)


def test_catalog_refuses_permuted_line_cols(fwd_lines, line_catalog_table):
    """``Catalog(...)`` refuses line_cols that give one line position another
    position's default name (the observation's own line names swapped), and the
    message does not suggest omitting line_cols: that raises."""
    with pytest.raises(ParameterError) as excinfo:
        _catalog(fwd_lines, line_catalog_table, line_cols=["hbeta_f", "halpha_f"])
    message = str(excinfo.value)
    assert "line_cols is bound by position" in message, message
    assert "position 0 reads 'hbeta_f' instead of 'halpha_f'" in message, message
    assert "observation order" in message.lower(), message
    assert "omit" not in message, message


def test_catalog_line_cols_observation_order_accepted(fwd_lines, line_catalog_table):
    """Line columns in observation order are accepted and stored per line."""
    cat = _catalog(fwd_lines, line_catalog_table, line_cols=["halpha_f", "hbeta_f"])
    line_flux = np.asarray(cat._catalog_arrays.line_flux_obs)[0]
    assert dict(zip(fwd_lines.observation.line_fluxes.names, line_flux)) == {
        "halpha_f": 11.0,
        "hbeta_f": 21.0,
    }


def test_catalog_free_form_line_cols_any_order_accepted(fwd_lines, line_catalog_table):
    """Free-form line column names bind by position in any order; the guard
    refuses only a name that is another position's default."""
    cat = _catalog(
        fwd_lines,
        line_catalog_table,
        line_cols=["MY_LINE_2", "MY_LINE_1"],
        line_err_cols=["MY_LINE_2_err", "MY_LINE_1_err"],
    )
    line_flux = np.asarray(cat._catalog_arrays.line_flux_obs)[0]
    assert dict(zip(fwd_lines.observation.line_fluxes.names, line_flux)) == {
        "halpha_f": 21.0,
        "hbeta_f": 11.0,
    }


# ---- Sweep: every positional sibling refuses a permuted list ----


@pytest.mark.parametrize(
    "kwarg,bad_cols,given_at_zero,expected_at_zero",
    [
        pytest.param(
            "flux_cols",
            ["miri_f770w", "jwst_f115w", "jwst_f150w"],
            "miri_f770w",
            "jwst_f115w",
            id="flux_cols",
        ),
        pytest.param(
            "err_cols",
            ["miri_f770w_err", "jwst_f115w_err", "jwst_f150w_err"],
            "miri_f770w_err",
            "jwst_f115w_err",
            id="err_cols",
        ),
        pytest.param(
            "line_err_cols",
            ["hbeta_f_err", "halpha_f_err"],
            "hbeta_f_err",
            "halpha_f_err",
            id="line_err_cols",
        ),
    ],
)
def test_positional_sweep_permuted_raises(
    phot, table, kwarg, bad_cols, given_at_zero, expected_at_zero
):
    """Permuted names at any positional argument raise ``ParameterError`` and the
    message names both the column given and the band expected at that position."""
    kw = {}
    if kwarg.startswith("line_"):
        kw["line_cols"] = list(LINE_NAMES)
    kw[kwarg] = bad_cols
    with pytest.raises(ParameterError) as excinfo:
        _ingest(phot, table, **kw)
    message = str(excinfo.value)
    assert kwarg in message, message
    assert f"position 0 reads {given_at_zero!r} instead of {expected_at_zero!r}" in message
    assert "observation order" in message.lower(), message


# ---- Acceptance ----


def test_flux_cols_observation_order_accepted_and_stored_in_right_bands(phot, table):
    """Observation order (the default names) is accepted and stored per band."""
    out = _ingest(phot, table)
    fluxes = np.asarray(out.flux)[0]
    assert dict(zip(phot.names, fluxes / 1e-29)) == {
        "jwst_f115w": 1.0,
        "jwst_f150w": 4.0,
        "miri_f770w": 7.0,
    }


def test_free_form_names_accepted(phot, table):
    """Free-form column names are accepted, including a list that mixes a
    free-form name with correct names at their own positions."""
    out = _ingest(
        phot,
        table,
        flux_cols=["MY_FLUX_1", "jwst_f150w", "MY_FLUX_3"],
        err_cols=["MY_FLUX_1_ERR", "jwst_f150w_err", "MY_FLUX_3_ERR"],
    )
    fluxes = np.asarray(out.flux)[0]
    assert dict(zip(phot.names, fluxes / 1e-29)) == {
        "jwst_f115w": 1.0,
        "jwst_f150w": 4.0,
        "miri_f770w": 7.0,
    }


def test_line_columns_observation_order_accepted(phot, table):
    """Line columns in observation order are accepted and stored per line."""
    out = _ingest(phot, table, line_cols=list(LINE_NAMES))
    line_flux = np.asarray(out.line_flux_obs)[0]
    assert dict(zip(LINE_NAMES, line_flux)) == {"halpha_f": 11.0, "hbeta_f": 21.0}


def test_one_free_form_error_column_may_serve_every_band(phot, table):
    """A repeated free-form name is not evidence of a wrong order."""
    out = _ingest(phot, table, err_cols=["MY_FLUX_1_ERR"] * 3)
    np.testing.assert_allclose(np.asarray(out.noise)[0], 0.1e-29)


def test_repeating_another_bands_default_is_refused(phot, table):
    with pytest.raises(ParameterError, match="position 1 reads 'jwst_f115w'"):
        _ingest(phot, table, flux_cols=["jwst_f115w", "jwst_f115w", "miri_f770w"])


def test_too_long_list_keeps_the_count_message(phot, table):
    with pytest.raises(ValueError, match=r"flux_cols count \(4\)"):
        _ingest(phot, table, flux_cols=["miri_f770w", *BANDS])


# ---- The refusal also reaches a caller of Catalog(...) ----


@pytest.fixture
def sed_3band(synthetic_ssp_wide, simple_observation):
    """Synthetic 3-band SEDModel (bands ``band_0``, ``band_1``, ``band_2``)."""
    return SEDModel.build(
        ssp_data=synthetic_ssp_wide,
        observation=simple_observation,
        sfh={"type": "dpl", "all_params": FREE},
        dust_attenuation={
            "law": "power_law",
            "type": "two_component",
            "all_params": Fixed(DEFAULT),
            "tau_bc": 0.5,
        },
        neb={"type": "none"},
        redshift=Fixed(DEFAULT),
    )


@pytest.fixture
def fwd_3band(sed_3band, simple_observation):
    return ForwardModel.build(sed=sed_3band, observation=simple_observation)


def test_catalog_caller_refuses_permuted_flux_cols(fwd_3band):
    """``Catalog(...)`` refuses a permuted ``flux_cols`` list just like
    ``ingest_catalog`` (it forwards the argument unchanged)."""
    table = {
        "band_0": np.ones(2),
        "band_1": np.full(2, 2.0),
        "band_2": np.full(2, 3.0),
        "band_0_err": np.full(2, 0.1),
        "band_1_err": np.full(2, 0.1),
        "band_2_err": np.full(2, 0.1),
    }
    with pytest.raises(ParameterError) as excinfo:
        Catalog(
            fwd_3band,
            table,
            flux_unit="cgs_fnu",
            flux_cols=["band_2", "band_1", "band_0"],
            err_cols=["band_2_err", "band_1_err", "band_0_err"],
        )
    message = str(excinfo.value)
    assert "band_2" in message and "band_0" in message


@pytest.mark.parametrize("swapped", ["flux_cols", "err_cols"])
def test_catalog_refuses_permuted_columns(sed_3band, swapped):
    """``Catalog(...)`` refuses a permuted ``flux_cols`` list just like
    ``ingest_catalog`` (it forwards the argument unchanged)."""
    columns = {
        "flux_cols": ["band_0", "band_1", "band_2"],
        "err_cols": ["band_0_err", "band_1_err", "band_2_err"],
    }
    row = {name: 1.0 for names in columns.values() for name in names}
    columns[swapped] = columns[swapped][::-1]

    # For Catalog, we create a table with a single row.
    table = {name: np.array([val]) for name, val in row.items()}

    with pytest.raises(ParameterError, match=f"{swapped} is bound by position"):
        Catalog(
            ForwardModel.build(sed=sed_3band),
            table,
            flux_unit="cgs_fnu",
            **columns,
        )

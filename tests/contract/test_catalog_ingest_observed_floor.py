# SPDX-License-Identifier: BSD-3-Clause
"""Contract: the ``observed_relative_error`` ingest option is retired (D8 B2).

The observed-flux floor it applied at ingestion (CIGALE ``additionalerror``,
Boquien et al. 2019, A&A 622, A103, pcigale ``_add_model_error``) is now one
declaration on the model's Observation,
``NoiseModel(calibration_floor=f, scale='observed')``, scored inside the
likelihood on the detected bands. Passing the old keyword to either entry
point raises a ``TypeError`` naming that replacement; no alias exists. The
equivalence of the declaration with a pre-inflated error is pinned in
``tests/contract/test_observed_floor_equivalence.py``.
"""

import numpy as np
import pytest

pytestmark = pytest.mark.contract

_REPLACEMENT = "NoiseModel(calibration_floor=f, scale='observed')"


def _phot():
    from tengri.observation import Photometry

    return Photometry.from_names(["sdss_g", "sdss_r", "sdss_i"])


def _table():
    return {
        "sdss_g": np.array([4.0]),
        "sdss_g_err": np.array([0.4]),
        "sdss_r": np.array([2.0]),
        "sdss_r_err": np.array([0.2]),
        "sdss_i": np.array([6.0]),
        "sdss_i_err": np.array([0.6]),
    }


def test_ingest_catalog_refuses_the_retired_keyword():
    from tengri.inference.catalog_ingest import ingest_catalog

    with pytest.raises(TypeError) as excinfo:
        ingest_catalog(_table(), photometry=_phot(), flux_unit="mJy", observed_relative_error=0.1)
    assert _REPLACEMENT in str(excinfo.value)


def test_catalog_refuses_the_retired_keyword(synthetic_ssp_wide, simple_observation):
    """``Catalog(..., observed_relative_error=)`` raises at construction, before ingestion."""
    from tengri import DEFAULT, Catalog, Fixed, ForwardModel, SEDModel, WavePrecomp

    fwd = ForwardModel.build(
        sed=SEDModel.build(
            ssp_data=synthetic_ssp_wide,
            observation=simple_observation,
            sfh={"type": "dpl", "all_params": Fixed(DEFAULT)},
            neb={"type": "none"},
            redshift=Fixed(DEFAULT),
            approx=WavePrecomp(catalog_z_range=(0.01, 2.0)),
        ),
        observation=simple_observation,
    )
    with pytest.raises(TypeError) as excinfo:
        Catalog(fwd, _table(), flux_unit="mJy", observed_relative_error=0.1)
    assert _REPLACEMENT in str(excinfo.value)


def test_default_ingest_leaves_the_errors_unchanged():
    """Without any floor option the noise arrays are the table's own (the default path)."""
    from tengri.inference.catalog_ingest import ingest_catalog

    ca = ingest_catalog(_table(), photometry=_phot(), flux_unit="mJy")
    np.testing.assert_allclose(ca.noise[0, 0], 0.4e-26, rtol=1e-12)
    np.testing.assert_allclose(ca.noise[0, 2], 0.6e-26, rtol=1e-12)


def test_detected_band_with_zero_error_is_refused_not_floored():
    """The ingest floor used to lift a zero error on a detected band; now ingestion refuses it.

    The likelihood-side floor cannot repair a zero measurement error at ingestion, so the
    band is refused under ``missing="error"`` and marked absent under ``missing="mask"``.
    """
    from tengri.inference.catalog_ingest import ingest_catalog

    table = _table()
    table["sdss_r_err"] = np.array([0.0])
    with pytest.raises(ValueError, match="Non-positive error with finite flux"):
        ingest_catalog(table, photometry=_phot(), flux_unit="mJy")
    masked = ingest_catalog(table, photometry=_phot(), flux_unit="mJy", missing="mask")
    assert not bool(np.asarray(masked.presence)[0, 1])

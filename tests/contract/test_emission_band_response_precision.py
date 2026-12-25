# SPDX-License-Identifier: BSD-3-Clause
"""The dust infrared band table is built, or refused, alike in float32 and float64 (#4477).

The build evaluates each emitter at two luminosities, 1 and 1e44 erg/s, and keeps a
per-filter table only when the spectrum scales between them. 1e44 is ``inf`` in float32,
so in that mode every emitter used to be refused and each call integrated the filters.
"""

import jax
import numpy as np
import pytest

from tengri import DEFAULT, Fixed, Observation, Photometry, SEDModel, WavePrecomp
from tengri.forward.precompute.band_table import BandTable
from tengri.parameters.groups import _standalone_dust_emission_types

pytestmark = pytest.mark.contract

#: Emitters whose spectral shape depends on the luminosity: no per-filter constant exists.
SHAPE_DEPENDS_ON_LUMINOSITY = {"bosa", "dh02_ce01"}

#: ``draine2021_pah`` reads a template file that is not distributed with the package.
EMISSION_TYPES = sorted(set(_standalone_dust_emission_types()) - {"draine2021_pah"})


def _table_and_photometry(ssp, emission_type, x64):
    """Band-table entry and photometry [erg/s/cm2/Hz], built and called in one precision."""
    with jax.enable_x64(x64):
        model = SEDModel.build(
            ssp_data=ssp,
            observation=Observation(
                photometry=Photometry.from_names(["sdss_r", "wise_w3", "wise_w4"])
            ),
            approx=WavePrecomp(),
            redshift=Fixed(0.1),
            sfh={"type": "delayed", "all_params": Fixed(DEFAULT)},
            dust_attenuation={
                "type": "two_component",
                "law": "calzetti",
                "all_params": Fixed(DEFAULT),
            },
            dust_emission={"type": emission_type, "all_params": Fixed(DEFAULT)},
        )
        photometry = np.asarray(model.predict_photometry({}))
        entries = [
            slots["emission_band_response"]
            for slots in model._band_tables.values()
            if "emission_band_response" in slots
        ]
    assert len(entries) == 1, f"expected one emission_band_response entry, found {len(entries)}"
    return entries[0], photometry


@pytest.mark.parametrize("emission_type", EMISSION_TYPES)
def test_float32_and_float64_make_the_same_band_table(synthetic_ssp_wide, emission_type):
    entry64, photometry64 = _table_and_photometry(synthetic_ssp_wide, emission_type, True)
    entry32, photometry32 = _table_and_photometry(synthetic_ssp_wide, emission_type, False)

    assert photometry32.dtype == np.float32, "the float32 arm did not run in float32"
    assert type(entry32) is type(entry64)
    np.testing.assert_allclose(photometry32, photometry64, rtol=1e-4)

    if emission_type in SHAPE_DEPENDS_ON_LUMINOSITY:
        assert "not homogeneous" in entry64.reason
        assert entry32.reason == entry64.reason
        return
    assert isinstance(entry64, BandTable)
    for key in ("values", "rest_values"):
        # A modified blackbody is ~1e-220 in the optical bands, which float32 stores as 0.
        np.testing.assert_allclose(
            np.asarray(entry32.arrays[key]),
            np.asarray(entry64.arrays[key]),
            rtol=1e-4,
            atol=np.finfo(np.float32).tiny,
        )

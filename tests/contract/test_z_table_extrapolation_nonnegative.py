# SPDX-License-Identifier: BSD-3-Clause
"""Linear continuation of the shipped z-tables stays non-negative past the table (#3078).

``interp_z_table(..., extrapolate=True)`` continues the end cell linearly for half a
cell. The value there is ``1.5 * v_end - 0.5 * v_next``, so a response turns negative
only when its end node is below a third of its neighbor. This checks the tables a real
model builds: dust infrared, radio and X-ray band responses, and the emitters'
reference amplitudes.
"""

from __future__ import annotations

import numpy as np
import pytest

from tengri import DEFAULT, Fixed, Observation, Photometry, SEDModel, Uniform, WavePrecomp
from tengri.components._z_response import interp_z_table
from tengri.forward.precompute.band_table import arrays_of
from tests._data_skip import DATA_DIR

pytestmark = pytest.mark.contract

_SSP_PATH = DATA_DIR / "fsps_prsc_miles_chabrier.h5"
_BANDS = ["galex_nuv", "sdss_r", "wise_w1", "wise_w3", "wise_w4", "herschel_250", "xray_soft"]

#: Allowed dip below zero relative to the column's peak over redshift. The worst shipped
#: column (AGN radio in wise_w1 past z = 10) dips to -3.8e-14 against a peak of 1.7e21.
_DIP_REL_TOL = 1e-12


def _outside_values(nodes, values) -> np.ndarray:
    """Read ``values`` half a cell past each end of ``nodes``, through the shipped reader."""
    nodes = np.asarray(nodes)
    z_out = np.expm1([1.5 * nodes[0] - 0.5 * nodes[1], 1.5 * nodes[-1] - 0.5 * nodes[-2]])
    table = {"ln1pz": nodes, "values": values}
    return np.stack([np.asarray(interp_z_table(table, z, extrapolate=True)) for z in z_out])


def _stays_nonnegative(values, outside) -> bool:
    """Whether ``outside`` is >= 0 up to a relative dip of its own column's peak."""
    return bool(np.all(outside >= -_DIP_REL_TOL * np.max(values, axis=0)))


@pytest.fixture(scope="module", params=["dale2014_cigale", "casey2012"])
def free_z_model(request):
    """A free-redshift WavePrecomp model with dust infrared, radio and X-ray emission."""
    if not _SSP_PATH.is_file():
        pytest.skip(f"needs {_SSP_PATH}")
    from tengri.components.stellar.sps.dsps_wrapper import load_ssp_data

    return SEDModel.build(
        ssp_data=load_ssp_data(str(_SSP_PATH)),
        observation=Observation(photometry=Photometry.from_names(_BANDS)),
        sfh={"type": "delayed", "all_params": Fixed(DEFAULT)},
        dust_attenuation={
            "type": "two_component",
            "law": "calzetti",
            "all_params": Fixed(DEFAULT),
        },
        dust_emission={"type": request.param, "all_params": Fixed(DEFAULT)},
        radio={
            "sf": {"type": "bell2003"},
            "agn": {"type": "powerlaw"},
            "all_params": Fixed(DEFAULT),
        },
        xray={"type": "simple", "all_params": Fixed(DEFAULT)},
        neb={"type": "none"},
        redshift=Uniform(0.01, 10.0),
        approx=WavePrecomp(n_z=60, z_min=0.01, z_max=10.0),
    )


@pytest.mark.parametrize(
    ("component", "table_name", "keys"),
    [
        ("dust_emission", "emission_band_response", ("values",)),
        ("radio", "term_band_response", ("R", "S_ref")),
        ("xray", "term_band_response", ("R", "S_ref")),
    ],
)
def test_shipped_tables_stay_nonnegative_past_the_ends(free_z_model, component, table_name, keys):
    """Every tabulated response is finite and >= -1e-12 x column peak past both ends."""
    table = arrays_of(free_z_model.band_table(component, table_name))
    assert table is not None, f"{component}: no {table_name} was built"
    for key in keys:
        values = np.asarray(table[key])
        assert np.any(values > 0.0), f"{component}.{key} is all zero: nothing is checked"
        outside = _outside_values(table["ln1pz"], values)
        assert np.all(np.isfinite(outside)), f"{component}.{key}: non-finite past the table"
        assert _stays_nonnegative(values, outside), (
            f"{component}.{key} dips below -1e-12 x column peak past the table "
            f"(min {outside.min():.3e} at {np.unravel_index(outside.argmin(), outside.shape)})"
        )


def test_a_steep_end_cell_is_seen_as_negative():
    """An end node at a tenth of its neighbor continues to 1.5 * 0.1 - 0.5 = -0.35, a violation."""
    values = np.ones((5, 1))
    values[-1] = 0.1
    outside = _outside_values(np.linspace(0.0, 1.0, 5), values)
    np.testing.assert_allclose(outside[:, 0], [1.0, -0.35], rtol=1e-12)
    assert not _stays_nonnegative(values, outside)

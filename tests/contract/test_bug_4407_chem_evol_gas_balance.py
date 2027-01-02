# SPDX-License-Identifier: BSD-3-Clause
"""The ``chem_evol`` metallicity solves the gas and metal balance (#4407).

The reference integrates dMg = -(1-R+eta) psi dt and d(Z Mg) = [y(1-R) - Z(1-R+eta)] psi dt
step by step. The formula in use before left out the gas an outflow removes, which made the
metallicity 1.5 to 5.7 times too low for eta between 0.5 and 5.
"""

import warnings

import jax.numpy as jnp
import numpy as np
import pytest

from tengri import Fixed, Observation, Parameters, Photometry, SEDModel, Uniform
from tengri.components.stellar.sfh.chemical_evolution import (
    closed_box_metallicity,
    present_day_logzsol,
)
from tengri.utils.physics_constants import Z_SUN

pytestmark = pytest.mark.contract

_T = np.linspace(0.0, 1.0e10, 4001)  # cosmic time [yr]
_HISTORIES = {
    "constant": np.ones_like(_T),
    "old": np.exp(-_T / 1.0e9),
    "young": np.exp(_T / 2.0e9),
}


def _integrated_metallicity(psi, y, eta, f0, ret):
    """Z at each step from a midpoint integration in formed mass."""
    dm = np.concatenate([[0.0], psi[1:] * np.diff(_T)])
    lost = 1.0 - ret + eta
    gas = f0 * lost * dm.sum() / (1.0 - f0)
    metals, z = 0.0, []
    for step in dm:
        rate = y * (1.0 - ret) - lost * metals / gas
        mid = (metals + 0.5 * step * rate) / (gas - 0.5 * step * lost)
        metals += step * (y * (1.0 - ret) - lost * mid)
        gas -= step * lost
        z.append(metals / gas)
    return np.array(z)


@pytest.mark.parametrize("history", _HISTORIES)
@pytest.mark.parametrize(
    ("y", "eta", "f0", "ret"),
    [(0.03, 0.0, 0.9, 0.4), (0.03, 0.5, 0.9, 0.4), (0.02, 5.0, 0.9, 0.4), (0.03, 2.0, 0.6, 0.2)],
)
def test_metallicity_matches_the_integrated_balance(history, y, eta, f0, ret):
    psi = _HISTORIES[history]
    # The function takes lookback time, youngest first.
    logz = closed_box_metallicity(jnp.asarray(_T), jnp.asarray(psi[::-1]), y, eta, f0, ret)
    got = Z_SUN * 10.0 ** np.asarray(logz)[::-1]
    want = _integrated_metallicity(psi, y, eta, f0, ret)
    above_floor = want > 1e-3 * want[-1]
    above_floor &= want > 2e-4 * Z_SUN  # the function clips at log10(Z/Zsun) = -4
    np.testing.assert_allclose(got[above_floor], want[above_floor], rtol=1e-3)
    assert present_day_logzsol(y, eta, f0, ret) == pytest.approx(
        np.log10(want[-1] / Z_SUN), abs=1e-3
    )


def test_a_gas_fraction_that_runs_out_is_refused():
    with pytest.raises(ValueError, match="runs out"):
        Parameters(
            redshift=Fixed(0.1),
            met_mode="chem_evol",
            chem_f_gas_init=Fixed(0.4),
            mean_sfh_type=["dpl", "field"],
        )


@pytest.mark.parametrize(
    ("chem", "warns"),
    [
        (dict(chem_eta_outflow=Uniform(0.0, 10.0), chem_f_gas_init=Uniform(0.55, 0.99)), True),
        (dict(chem_eta_outflow=Fixed(0.0)), False),
    ],
    ids=["free", "defaults"],
)
def test_a_present_day_metallicity_off_the_grid_warns(synthetic_ssp_wide, chem, warns):
    spec = Parameters(mean_sfh_type="const", redshift=Fixed(0.1), met_mode="chem_evol", **chem)
    obs = Observation(photometry=Photometry.from_names(["sdss_g", "sdss_r"]))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        SEDModel(spec, synthetic_ssp_wide, observation=obs)
    assert any("chem_evol" in str(w.message) for w in caught) == warns

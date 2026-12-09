# SPDX-License-Identifier: BSD-3-Clause
"""Session fixtures shared by the HMC+IS evidence tests (needs the SSP data file)."""

from __future__ import annotations

from pathlib import Path

import jax
import pytest

_SSP_PATH = Path("data/ssp_prsc_miles_chabrier_wNE_logGasU-3.0_logGasZ0.0.h5")


@pytest.fixture(scope="session")
def smooth_fitter():
    """Create a smooth fitter with mock photometric data.

    Fixes: pin auto-freed parameters (sfh_dpl_age_gyr, sfh_dpl_beta, dust_tau_diff)
    to achieve exactly D=5 free parameters and avoid exact degeneracies.
    Uses deterministic interior truth for mock generation.
    """
    from tengri import Fitter, Fixed, Parameters, SEDModel, Uniform, load_filter_set, load_ssp_data

    spec = Parameters(
        sfh_dpl_alpha=Uniform(0.5, 3.0),
        sfh_dpl_beta=Fixed(1.0),  # Pin: not a free param
        sfh_dpl_tau_gyr=Uniform(0.5, 10.0),
        sfh_dpl_age_gyr=Fixed(13.0),  # Pin: not a free param (cosmic time for SF)
        sfh_dpl_log_total_mass=Uniform(7.0, 12.5),
        met_logzsol=Uniform(-2.0, 0.2),
        dust_tau_bc=Uniform(0.0, 3.0),
        dust_tau_diff=Fixed(0.3),  # Pin: diffuse ISM dust (not a free param)
        redshift=0.1,
        stochastic=False,
    )
    ssp = load_ssp_data(str(_SSP_PATH))
    filters = load_filter_set(["sdss_u", "sdss_g", "sdss_r", "sdss_i", "sdss_z"])
    model = SEDModel(spec, ssp, filters=filters)

    # Deterministic interior truth: all values interior to Uniform bounds.
    # Avoid extremes to minimize posterior curvature, improving Laplace accuracy.
    truth = {
        "sfh_dpl_alpha": 1.2,  # interior of (0.5, 3.0)
        "sfh_dpl_tau_gyr": 4.0,  # interior of (0.5, 10.0)
        "sfh_dpl_log_total_mass": 10.0,  # interior of (7.0, 12.5)
        "met_logzsol": -0.8,  # interior of (-2.0, 0.2)
        "dust_tau_bc": 1.2,  # interior of (0.0, 3.0)
    }
    mock = model.mock(truth, snr=20.0, key=jax.random.PRNGKey(1))
    return Fitter(model, mock.flux_obs, mock.noise)


@pytest.fixture(scope="session")
def hmc_is_baseline(smooth_fitter):
    """HMC+IS with default proposal inflation, shared by the evidence and HMC+IS tests."""
    return smooth_fitter.run(
        "hmc_is",
        n_warmup=300,
        n_burnin=100,
        n_samples=800,
        n_is_draws=50_000,
        proposal_inflation=1.5,
        key=jax.random.PRNGKey(0),
        verbose=False,
    )

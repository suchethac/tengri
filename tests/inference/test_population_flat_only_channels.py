# SPDX-License-Identifier: BSD-3-Clause
"""Non-flat PopulationFitter methods refuse galaxies carrying channels they would drop (#3640).

The VI, native-VI, ray-trace and evi_nifty paths read only flux and noise. A galaxy with a
presence mask, a data_mask flag, a redshift or an emission-line channel must be refused by
name, pointing at the flat sampler seam, never fitted as if the channel were absent.
"""

from __future__ import annotations

import warnings

import jax.numpy as jnp
import pytest

from tengri.inference.hierarchical import PopulationFitter

pytestmark = pytest.mark.contract


class _StubSpec:
    free_params = ("log_total_mass", "sfh_field_psd_sigma", "sfh_field_psd_tau_myr")


class _StubModel:
    """Just enough surface for the constructor's spec read."""

    def __init__(self) -> None:
        self.spec = _StubSpec()
        self.observation = None


def _fitter(galaxy: dict) -> PopulationFitter:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        return PopulationFitter(lambda **kw: _StubModel(), [galaxy])


@pytest.mark.parametrize(
    "channel",
    [
        {"presence": jnp.array([1.0])},
        {"data_mask": jnp.array([0])},
        {"redshift": 0.1},
        {"line_flux_obs": jnp.array([1.0]), "line_flux_err": jnp.array([0.1])},
        {"line_censor": jnp.array([0])},
    ],
    ids=["presence", "data_mask", "redshift", "line_flux", "line_censor"],
)
@pytest.mark.parametrize("method", ["vi", "vi_linear", "mcmc_raytrace"])
def test_non_flat_method_refuses_channel_it_would_drop(channel, method) -> None:
    galaxy = {"flux_obs": jnp.array([1.0]), "noise": jnp.array([0.1]), **channel}
    fitter = _fitter(galaxy)

    with pytest.raises(NotImplementedError, match="mcmc_nuts"):
        fitter.run(method)

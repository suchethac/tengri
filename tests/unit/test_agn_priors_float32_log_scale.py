# SPDX-License-Identifier: BSD-3-Clause
"""AGN UV priors stay finite in pure float32 at astrophysical distances.

The absolute magnitude of the data is ``51.6 - 2.5 log10(4 pi d_L^2 F_1500)``.
Forming ``4 pi d_L^2`` (~1e56 cm^2 at z ~ 0.5) as a linear float32 value
overflows the float32 ceiling (3.4e38), so the absolute magnitude is wrong
before any comparison is made. The magnitude is therefore computed in log10
space: ``log10(4 pi d_L^2) + log10(F_1500)``. The float64 result is the
reference.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from tengri.parameters.agn_priors import prior_agn_fraction, prior_low_agn_fraction

pytestmark = pytest.mark.unit

DLUM_Z05_CM = 2.9e27  # d_L at z ~ 0.5 [cm]
BBB_OVER_GAL = (1.0, 0.5)  # AGNfrac_1500 = log10(2) = 0.30
FLUX_FAINT = 1e-30  # [erg/s/cm^2/Hz]; galaxy-dominated regime
FLUX_BRIGHT = 1e-27  # [erg/s/cm^2/Hz]; quasar-like regime


@pytest.mark.parametrize("prior", [prior_agn_fraction, prior_low_agn_fraction])
@pytest.mark.parametrize("data_flux", [FLUX_FAINT, FLUX_BRIGHT])
def test_float32_prior_matches_float64(prior, data_flux):
    bbb, gal = BBB_OVER_GAL
    args = (bbb, gal, data_flux, DLUM_Z05_CM, 0.5)
    with jax.enable_x64(True):
        reference = float(prior(*args))
    with jax.enable_x64(False):
        out = prior(*args)
        assert jnp.isfinite(out), f"float32 prior is not finite: {out}"
        assert abs(float(out) - reference) <= 1e-4 * abs(reference), (float(out), reference)

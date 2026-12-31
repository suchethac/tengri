# SPDX-License-Identifier: BSD-3-Clause
"""A dust depth prior without finite bounds must not turn the photometry into NaN (#4523).

``WavePrecomp`` lays its table of absorbed starlight out between the bounds of each depth
prior. A ``LogNormal``, or a ``Gaussian`` with only a lower bound, ends at infinity, so the
depth grid was ``[nan, inf, ...]`` and every band came out NaN. Such a model now keeps the
exact absorbed-energy integral, and the engagement report says why.
"""

from __future__ import annotations

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri import (
    DEFAULT,
    Fixed,
    Gaussian,
    LogNormal,
    Observation,
    Photometry,
    SEDModel,
    Uniform,
    WavePrecomp,
)
from tengri.forward.precompute_report import precompute_engagement_report

pytestmark = pytest.mark.regression_bug

BANDS = ("sdss_r", "WISE_WISE_W3", "Herschel_SPIRE_PSW")
TWO_SCREENS = {"type": "two_component", "law": "calzetti", "other_params": Fixed(DEFAULT)}
TAUV_MU = {
    "type": "two_component",
    "parameterization": "tauv_mu",
    "law": "calzetti",
    "other_params": Fixed(DEFAULT),
}
ONE_SCREEN = {"type": "single_component", "law": "calzetti", "other_params": Fixed(DEFAULT)}
HALF_BOUNDED = Gaussian(0.5, 0.2, lo=0.0)
UNBOUNDED = LogNormal(-1.0, 0.5)

CASES = [
    pytest.param(
        {**TWO_SCREENS, "tau_bc": 0.3, "tau_diff": UNBOUNDED}, "dust_tau_diff", id="diff-lognormal"
    ),
    pytest.param(
        {**TWO_SCREENS, "tau_bc": 0.3, "tau_diff": HALF_BOUNDED},
        "dust_tau_diff",
        id="diff-gaussian",
    ),
    pytest.param(
        {**TWO_SCREENS, "tau_bc": UNBOUNDED, "tau_diff": 0.3}, "dust_tau_bc", id="bc-lognormal"
    ),
    pytest.param({**TAUV_MU, "tau_v": UNBOUNDED, "mu": 0.4}, "dust_tau_v", id="tauv-lognormal"),
    pytest.param({**ONE_SCREEN, "tau_v": UNBOUNDED}, "dust_tau_v", id="one-screen-lognormal"),
]


def _build(ssp, dust, approx):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return SEDModel.build(
            ssp_data=ssp,
            observation=Observation(photometry=Photometry.from_names(list(BANDS))),
            redshift=Fixed(0.1),
            sfh={"type": "const", "all_params": Fixed(DEFAULT)},
            neb={"type": "none"},
            dust_attenuation=dust,
            dust_emission={"type": "dale2014", "all_params": Fixed(DEFAULT)},
            approx=approx,
        )


def _flux_and_slope(model, name):
    # Forward mode: a float32 reverse-mode slope of a cgs flux underflows to zero.
    def flux(depth):
        return model.predict_photometry({name: depth})

    depth = jnp.asarray(0.4)
    return np.asarray(flux(depth), dtype=float), np.asarray(jax.jacfwd(flux)(depth), dtype=float)


@pytest.mark.parametrize("x64", [True, False], ids=["float64", "float32"])
@pytest.mark.parametrize(("dust", "name"), CASES)
def test_unbounded_depth_prior_matches_the_exact_path(synthetic_ssp_wide, dust, name, x64):
    """Flux and depth slope are finite and equal the exact path's in every band."""
    want_flux, want_slope = _flux_and_slope(_build(synthetic_ssp_wide, dust, None), name)
    with jax.enable_x64(x64):
        dtype = jnp.float64 if x64 else jnp.float32
        ssp = jax.tree.map(lambda leaf: jnp.asarray(leaf, dtype=dtype), synthetic_ssp_wide)
        flux, slope = _flux_and_slope(_build(ssp, dust, WavePrecomp()), name)
    assert np.all(np.isfinite(slope)) and np.all(slope != 0.0)
    np.testing.assert_allclose(flux, want_flux, rtol=1e-3)
    np.testing.assert_allclose(slope, want_slope, rtol=5e-3)


@pytest.mark.parametrize(("dust", "name"), CASES)
def test_the_report_names_the_unbounded_depth(synthetic_ssp_wide, dust, name):
    """The declined table is visible, with the parameter to blame."""
    table = precompute_engagement_report(
        _build(synthetic_ssp_wide, dust, WavePrecomp())
    ).energy_balance_lut
    assert table.state == "declined"
    assert name in table.reason and "finite prior bounds" in table.reason


def test_a_bounded_depth_prior_keeps_the_table(synthetic_ssp_wide):
    """Giving the same prior a finite upper bound brings the table back."""
    for prior in (Gaussian(0.5, 0.2, lo=0.0, hi=4.0), Uniform(0.0, 4.0)):
        model = _build(
            synthetic_ssp_wide, {**TWO_SCREENS, "tau_bc": 0.3, "tau_diff": prior}, WavePrecomp()
        )
        assert model._energy_balance_lut_cache is not None

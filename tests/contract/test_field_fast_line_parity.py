# SPDX-License-Identifier: BSD-3-Clause
"""Contract: the fast (window-LUT) line measurement matches the exact forward for a FIELD SFH.

The stochastic GP-field SFH modulates the SFR on the lookback grid; its only effect on a
line flux is a modulation of the (metallicity, age) SSP weights — exactly what the window-LUT
contraction consumes. So ``measure_line_fluxes(approx=True)`` must equal ``approx=False`` for a
field SFH, letting ``FeaturePrecomp`` serve the field instead of raising. This guards the
unified field-aware ``compute_joint_weights``, for a constant metallicity and for every
metallicity history (#1205).
"""

from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

pytestmark = pytest.mark.contract

from tengri import (
    FREE,
    FeaturePrecomp,
    Fixed,
    NoiseModel,
    Observation,
    Photometry,
    SEDModel,
    builders,
    load_ssp_data,
)
from tengri.cosmology import age_at_z
from tengri.observation import LineFluxData
from tengri.observation.line_measurement import default_line_defs
from tengri.profiling import compiled_flops

_SSP = (
    Path(__file__).resolve().parents[2]
    / "data"
    / "ssp_prsc_miles_chabrier_wNE_logGasU-3.0_logGasZ0.0.h5"
)
#: Age of the universe at the model redshift (``Fixed(0.1)``) [Gyr].
_AGE_AT_Z = float(age_at_z(0.1))
_MET_HISTORIES = (
    "ramp",
    "chem_evol",
    "two_step",
    "psb_two_step",
    "bins",
    "bins_continuity",
    "massmap_lin",
)


#: A star-forming field truth (moderate burstiness, modest dust).
_TRUTH = {
    "sfh_dpl_alpha": 2.0,
    "sfh_dpl_beta": 1.5,
    "sfh_dpl_age_frac": 11.0 / _AGE_AT_Z,
    "sfh_dpl_tau_gyr": 13.0,
    "sfh_field_psd_sigma": 0.4,
    "sfh_field_psd_tau_myr": 150.0,
    "dust_tau_bc": 0.3,
    "dust_tau_diff": 0.15,
}


def _build(sfh_type, met):
    """Three-line, three-band model with the line LUT attached, and its line definitions."""
    lfd = LineFluxData.from_dict({nm: (1e-16, 1e-17) for nm in ("Halpha", "Hbeta", "OIII_5007")})
    model = SEDModel.build(
        ssp_data=load_ssp_data(str(_SSP)),
        observation=Observation(
            photometry=Photometry.from_names(["sdss_g", "sdss_r", "sdss_i"]),
            line_fluxes=lfd,
            noise=NoiseModel(),
        ),
        sfh={"type": sfh_type, "all_params": FREE},
        met=met,
        dust_attenuation=builders.dust.two_component(all_params=FREE, law="calzetti"),
        neb=builders.neb.ssp(),
        redshift=Fixed(0.1),
        igm={"type": "none"},
        n_grid=8,
        approx=FeaturePrecomp(),
    )
    return model, default_line_defs(np.asarray(lfd.wavelengths), tuple(lfd.names))


def _draw(model, seed):
    """A prior draw with the shared truth written over the parameters the model has."""
    p = model.spec.sample(jax.random.PRNGKey(seed))
    return {**p, **{k: jnp.array(v) for k, v in _TRUTH.items() if k in p}}


@pytest.mark.skipif(not _SSP.exists(), reason="wNE SSP grid not available")
def test_field_fast_line_matches_exact():
    # met_logzsol is Fixed: measure_line_fluxes fills it in and refuses an explicit key (#2296).
    model, ld = _build(["dpl", "field"], {"logzsol": Fixed(-0.3)})
    p = _draw(model, 3)

    fast = np.asarray(model.measure_line_fluxes(p, ld, approx=True))
    exact = np.asarray(model.measure_line_fluxes(p, ld, approx=False))
    assert np.all(np.isfinite(fast))
    # Same window-LUT-vs-exact agreement the non-field path already meets (#1152).
    np.testing.assert_allclose(fast, exact, rtol=3e-3, atol=0.0)


@pytest.mark.skipif(not _SSP.exists(), reason="wNE SSP grid not available")
@pytest.mark.parametrize("met_type", _MET_HISTORIES)
@pytest.mark.parametrize("sfh_type", ["dpl", ["dpl", "field"]], ids=["dpl", "dpl+field"])
def test_fast_line_matches_exact_for_every_metallicity_history(sfh_type, met_type):
    """Per-age metallicity reaches the fast path through the same joint weights (#1205)."""
    met = {"type": met_type}
    if met_type != "chem_evol":  # its one parameter has no prior to free
        met["all_params"] = FREE
    model, ld = _build(sfh_type, met)
    p = _draw(model, 1)

    def lines(q, approx):
        return model.measure_line_fluxes(q, ld, approx=approx)

    exact = np.asarray(lines(p, False))
    assert np.all(exact > 0)
    np.testing.assert_allclose(np.asarray(lines(p, True)), exact, rtol=1e-9, atol=0.0)
    # Two different computations agree, not one path under two names.
    assert compiled_flops(lambda q: lines(q, True), p) < 0.5 * compiled_flops(
        lambda q: lines(q, False), p
    )

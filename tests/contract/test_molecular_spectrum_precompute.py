# SPDX-License-Identifier: BSD-3-Clause
"""The ``molecular`` group on the SpectrumPrecomp spectrum path (#4000, PR B2b).

The H2 component publishes ``line_contrib_spec_lnu_precomp``: its rendered line SED
(reused ``_line_sed``, Lsun scaling, silicate screen inside) as lattice cell means on
the ``spec_eff_waves`` grid, the same rest-frame Lν [erg/s/Hz] per cell that
``nebular_spec_lnu_precomp`` publishes. ``predict_spectrum_via_precomp`` adds that
bucket to the nebular family and applies the instrument kernel only, so under
``approx=SpectrumPrecomp()`` the predicted spectrum must reproduce the exact path
(``approx=None``) at the line pixels, the H2 peaks must be present, and
``FeaturePrecomp`` must still refuse a model that carries H2.

The bands/wavelengths: at z = 0.1 the H2 0-0 S(2) (12.28 um rest) and S(1) (17.03 um
rest) land at 13.51 um and 18.73 um observed, both inside the 12-20 um spectroscopy
window.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri import (
    DEFAULT,
    FREE,
    FeaturePrecomp,
    Fixed,
    Observation,
    SEDModel,
    SpectrumPrecomp,
    load_ssp,
)
from tengri.config.exceptions import PrecomputeRefusal
from tengri.observation.spectroscopy import Spectroscopy

pytestmark = pytest.mark.contract

Z = 0.1
S1_UM, S2_UM = 17.03, 12.28  # rest-frame wavelengths of H2 S(1) and S(2) [um]
# Observed wavelengths at z = 0.1 [Angstrom].
S1_OBS_AA = S1_UM * (1.0 + Z) * 1.0e4
S2_OBS_AA = S2_UM * (1.0 + Z) * 1.0e4
WAVE_OBS = np.linspace(12.0, 20.0, 300) * 1.0e4  # observed [Angstrom], covers both lines

#: Per-pixel tolerance of the SpectrumPrecomp spectrum against the exact path. The line
#: SED is rendered by identical code on both paths and enters the table as lattice cell
#: means (the same discretization the nebular lines use), so the residual is the
#: cell-mean discretization of the smooth continuum: measured worst |ratio - 1| = 3.7e-4
#: at the pinned parameters below. Existing SpectrumPrecomp parity tests use rtol=1e-6
#: for nebular line fluxes
#: (tests/contract/test_spectrum_lut.py,
#: TestSpectrumLUTLines.test_line_fluxes_match_exact_under_precomp -- line luminosities
#: are grid-independent) and <=1e-2 on the per-pixel spectrum
#: (tests/contract/test_spectrum_precomp_includes_agn.py,
#: test_spectrum_precomp_matches_exact_with_agn). 1e-3 sits above the measured
#: residual and below those published bounds.
LUT_TOL = 1e-3

_H2_BLOCK = {"type": "powerlaw", "all_params": FREE}
_PARAMS = {
    "mol_h2_log_mass": 8.0,
    "mol_h2_slope": 4.0,
    "mol_h2_log_density": 5.0,
    "mol_h2_log_h_ratio": -1.0,
    "mol_h2_opr_frac": 0.5,
    "mol_h2_tau_si": 1.0,
}
_MOL = tuple(_PARAMS)


def _build(h2_block, approx):
    ssp = load_ssp("fsps_prsc_miles_chabrier")
    observation = Observation(spectroscopy=Spectroscopy(resample="conserving", wave_obs=WAVE_OBS))
    kw = dict(
        ssp_data=ssp,
        observation=observation,
        sfh={
            "type": "delayed",
            "all_params": Fixed(DEFAULT),
            "tau_gyr": 1.0,
            "log_total_mass": 10.0,
        },
        dust_attenuation={
            "type": "two_component",
            "law": "power_law",
            "all_params": Fixed(DEFAULT),
            "tau_bc": 1.2,
            "tau_diff": 0.6,
        },
        neb={
            "type": "cue",
            "ionizing_combine": "per_age",
            "all_params": Fixed(DEFAULT),
            "logU": -2.5,
        },
        redshift=Fixed(Z),
        molecular={"h2": h2_block},
        approx=approx,
        sigma_v_kms=Fixed(150.0),  # keeps the spectrum table serving (#3500)
    )
    return SEDModel.build(**kw)


@pytest.fixture(scope="module")
def models():
    return _build(_H2_BLOCK, None), _build(_H2_BLOCK, SpectrumPrecomp())


def test_spectrum_precomp_engages(models):
    """Vacuity guard: the LUT path must actually be used, not silently fall through."""
    _, lut = models
    assert lut._approx.get("spectrum_precomp") is True


def test_spectrum_precomp_matches_exact(models):
    """The precomp spectrum reproduces the exact path at the H2 lines (and everywhere)."""
    exact, lut = models
    spec_exact = np.asarray(exact.predict_observables(_PARAMS).spec_fnu, dtype=np.float64)
    spec_lut = np.asarray(lut.predict_observables(_PARAMS).spec_fnu, dtype=np.float64)
    assert spec_lut.shape == spec_exact.shape
    assert np.all(np.isfinite(spec_lut))
    worst_rel = float(
        np.max(np.abs(spec_lut - spec_exact) / np.maximum(np.abs(spec_exact), 1e-30))
    )
    np.testing.assert_allclose(
        spec_lut,
        spec_exact,
        rtol=LUT_TOL,
        err_msg=(f"SpectrumPrecomp spectrum deviates from exact: max |ratio-1| = {worst_rel:.3e}"),
    )


def test_h2_line_peaks_are_present(models):
    """The H2 lines must reach the spectrum: with H2 minus without H2 > 0 at each line
    pixel (a zero line_contrib passes the parity comparison vacuously if the lines are
    below the continuum or never rendered)."""
    _, lut = models
    ssp = load_ssp("fsps_prsc_miles_chabrier")
    observation = Observation(spectroscopy=Spectroscopy(resample="conserving", wave_obs=WAVE_OBS))
    kw = dict(
        ssp_data=ssp,
        observation=observation,
        sfh={
            "type": "delayed",
            "all_params": Fixed(DEFAULT),
            "tau_gyr": 1.0,
            "log_total_mass": 10.0,
        },
        dust_attenuation={
            "type": "two_component",
            "law": "power_law",
            "all_params": Fixed(DEFAULT),
            "tau_bc": 1.2,
            "tau_diff": 0.6,
        },
        neb={
            "type": "cue",
            "ionizing_combine": "per_age",
            "all_params": Fixed(DEFAULT),
            "logU": -2.5,
        },
        redshift=Fixed(Z),
        molecular={"h2": {"type": "none"}},
        approx=SpectrumPrecomp(),
        sigma_v_kms=Fixed(150.0),
    )
    without = SEDModel.build(**kw)
    spec_with = np.asarray(lut.predict_observables(_PARAMS).spec_fnu, dtype=np.float64)
    spec_without = np.asarray(without.predict_observables(_PARAMS).spec_fnu, dtype=np.float64)
    for name, line_obs_aa in (("S(2)", S2_OBS_AA), ("S(1)", S1_OBS_AA)):
        i = int(np.argmin(np.abs(WAVE_OBS - line_obs_aa)))
        diff = spec_with[i] - spec_without[i]
        um = WAVE_OBS[i] / 1e4
        assert diff > 0.0, f"{name}: no H2 line peak at observed pixel {i} ({um:.4f} um)"


def test_feature_precomp_still_refused():
    """FeaturePrecomp must keep refusing a model that carries molecular H2."""
    with pytest.raises(PrecomputeRefusal):
        _build(_H2_BLOCK, FeaturePrecomp())


def test_mol_h2_log_mass_gradient_is_finite(models):
    """The spectrum gradient w.r.t. mol_h2_log_mass must be finite (and nonzero)."""
    _, lut = models

    def objective(p):
        return jnp.sum(lut.predict_observables(p).spec_fnu ** 2)

    grad = jax.grad(objective)(_PARAMS)
    g = float(np.asarray(grad["mol_h2_log_mass"]))
    assert np.isfinite(g), "mol_h2_log_mass gradient is not finite"
    assert g != 0.0, "mol_h2_log_mass gradient collapsed to zero"

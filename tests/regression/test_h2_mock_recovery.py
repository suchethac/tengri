# SPDX-License-Identifier: BSD-3-Clause
"""Mock recovery of known H2 parameters from S(0)-S(7) line fluxes (#4000).

For each of log n_H2 = 3, 4, 5, 6 [log10 cm^-3], the eight pure-rotational
H2 line fluxes are simulated from known parameters, Gaussian noise at
S/N = 10 per line is added, and the model is fit with the package's NUTS
path -- the same sampler path used by the other mock-recovery tests in
tests/inference (Fitter over ``mcmc_nuts`` on the exact forward path; the
molecular group is exact-path only).

Two things are checked:

* recovery: each *identified* parameter's posterior median is within four
  posterior half-widths of its truth;
* coverage: over ``N_REAL`` mock realizations, the fraction of identified
  truths inside the posterior 68% interval is consistent with 0.68 within
  two binomial standard errors.

At log n_H2 = 5 and 6 the gas approaches LTE: ``log_density`` keeps only a
lower bound and ``log_h_ratio`` is close to its prior, so those two are only
required to hold the truth in their 95% interval (see _NEAR_LTE). The
calibration numbers are in the PR body.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri import DEFAULT, FREE, Fitter, Fixed, ForwardModel, Observation
from tengri.observation import LineFluxData, Photometry
from tengri.observation.line_list import _NAME_TO_WAVELENGTH

pytestmark = [pytest.mark.contract, pytest.mark.slow]

# ── Injected truth, shared by every density (declared units, h2_model.py) ──

_TRUE = {
    "mol_h2_log_mass": 8.5,  # log10 Msun, warm gas between t_low and t_high
    "mol_h2_slope": 4.5,  # dimensionless, dN/dT proportional to T^-n
    "mol_h2_log_h_ratio": -1.0,  # log10 n(H) / n(H2)
    "mol_h2_opr_frac": 0.5,  # OPR over equilibrium, below t_eq
    "mol_h2_tau_si": 0.5,  # silicate optical depth at 9.7 um
}
_H2_NAMES = tuple(f"H2_S{i}" for i in range(8))
_H2_WAVES = jnp.array([_NAME_TO_WAVELENGTH[name] for name in _H2_NAMES])
_Z = 0.1
_SNR = 10.0  # per line: sigma = flux / SNR, Gaussian
_N_REAL = 8  # mock realizations per density
_N_CHAINS = 4
_N_HALF = 4.0  # per-mock tolerance on |median - truth|, in posterior half-widths
_WARMUP = 500
_SAMPLES = 500

#: The six fitted H2 parameters, in the order _intervals reports them.
_H2_PARAMS = (
    "mol_h2_log_mass",
    "mol_h2_slope",
    "mol_h2_log_density",
    "mol_h2_log_h_ratio",
    "mol_h2_opr_frac",
    "mol_h2_tau_si",
)

#: Calibrated 2026-12-20 (8 mocks per density, 4 chains x 1000+1000, after #4138):
#: at log n_H2 = 3 and 4 all six parameters are recovered. At 5 and 6 the
#: level populations approach LTE: log_density keeps only a lower bound
#: (posterior width 0.31-0.35 of the prior, median +0.3 to +0.65 dex high)
#: and log_h_ratio is close to its prior at 6 (width 0.66 of the prior).
#: Those two are only required to hold the truth in their 95% interval.
_IDENTIFIED = {
    3.0: _H2_PARAMS,
    4.0: _H2_PARAMS,
    5.0: (
        "mol_h2_log_mass",
        "mol_h2_slope",
        "mol_h2_opr_frac",
        "mol_h2_tau_si",
    ),
    6.0: (
        "mol_h2_log_mass",
        "mol_h2_slope",
        "mol_h2_opr_frac",
        "mol_h2_tau_si",
    ),
}

#: Names that are not identified at a density (near LTE) but whose truth
#: must still lie in the posterior 95% interval.
_NEAR_LTE = {
    3.0: (),
    4.0: (),
    5.0: ("mol_h2_log_density", "mol_h2_log_h_ratio"),
    6.0: ("mol_h2_log_density", "mol_h2_log_h_ratio"),
}

_DENSITIES = (3.0, 4.0, 5.0, 6.0)


def _truth(log_density: float) -> dict:
    return {**_TRUE, "mol_h2_log_density": float(log_density)}


def _build_model() -> ForwardModel:
    from tengri import SEDModel, load_ssp

    ssp = load_ssp("fsps_prsc_miles_chabrier")
    observation = Observation(
        photometry=Photometry.from_names(["sdss_g", "sdss_r"]),
        line_fluxes=LineFluxData(
            names=_H2_NAMES,
            fluxes=jnp.zeros(len(_H2_NAMES)),
            errors=jnp.full(len(_H2_NAMES), 1.0e-17),
            wavelengths=_H2_WAVES,
        ),
    )
    sed = SEDModel.build(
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
            "tau_bc": Fixed(0.0),
            "tau_diff": Fixed(0.0),
        },
        neb={
            "type": "cue",
            "ionizing_combine": "per_age",
            "all_params": Fixed(DEFAULT),
            "logU": Fixed(-2.5),
        },
        redshift=Fixed(_Z),
        molecular={"h2": {"type": "powerlaw", "all_params": FREE}},
    )
    return ForwardModel.build(sed=sed)


def _simulate(model, log_density, seed):
    """Noiseless line fluxes at the truth and one noisy realization at S/N = 10."""
    truth = _truth(log_density)
    flux = np.asarray(model.predict_line_fluxes(truth, _H2_WAVES))
    noise = flux / _SNR
    key = jax.random.PRNGKey(seed)
    flux_obs = flux + noise * jax.random.normal(key, flux.shape)
    phot = np.asarray(model.predict_photometry(truth))
    return flux_obs, noise, phot


def _fit(model, flux_obs, noise, phot, seed):
    line_flux = LineFluxData(names=_H2_NAMES, fluxes=flux_obs, errors=noise, wavelengths=_H2_WAVES)
    fitter = Fitter(
        model,
        jnp.asarray(phot),
        jnp.asarray(0.1 * phot),
        line_flux_data=line_flux,
        approx=None,
    )
    return fitter.run(
        "mcmc_nuts",
        n_warmup=_WARMUP,
        n_samples=_SAMPLES,
        n_chains=_N_CHAINS,
        key=jax.random.PRNGKey(seed + 1),
        verbose=False,
    )


def _intervals(result):
    """Posterior median, 16/84 and 2.5/97.5 quantiles of every fitted H2 parameter."""
    out = {}
    for name in _H2_PARAMS:
        draws = np.asarray(result.samples[name]).ravel()
        out[name] = (
            float(np.median(draws)),
            float(np.quantile(draws, 0.16)),
            float(np.quantile(draws, 0.84)),
            float(np.quantile(draws, 0.025)),
            float(np.quantile(draws, 0.975)),
        )
    return out


@pytest.fixture(scope="module")
def model():
    return _build_model()


class TestMockRecovery:
    """Recovery of injected parameters and 68%-interval coverage, per density."""

    @pytest.mark.parametrize("log_density", _DENSITIES, ids=["d3", "d4", "d5", "d6"])
    def test_medians_and_coverage(self, model, log_density):
        truth = _truth(log_density)
        identified = _IDENTIFIED[log_density]
        n_checks = 0
        n_inside = 0
        worst = 0.0
        worst_name = ""
        for seed in range(_N_REAL):
            flux_obs, noise, phot = _simulate(model, log_density, seed)
            result = _fit(model, flux_obs, noise, phot, seed + _N_REAL)
            intervals = _intervals(result)
            for name in identified:
                med, lo, hi, _q025, _q975 = intervals[name]
                half = (hi - lo) / 2.0
                deviation = abs(med - truth[name]) / half
                if deviation > worst:
                    worst, worst_name = deviation, name
                n_checks += 1
                # ~128 per-mock checks per run: 4 half-widths keeps the family-wise false-alarm
                # rate near 1 % (Bonferroni z = 3.9); bias is caught by the pooled coverage.
                assert abs(med - truth[name]) <= _N_HALF * half, (
                    f"log_density={log_density}, seed={seed}: {name} posterior "
                    f"median {med:+.3f} is {abs(med - truth[name]):+.3f} from truth "
                    f"{truth[name]:+.3f} (> {_N_HALF:g}x half-width {_N_HALF * half:+.3f} of "
                    f"68% interval [{lo:+.3f}, {hi:+.3f}])"
                )
                if lo <= truth[name] <= hi:
                    n_inside += 1
            for name in _NEAR_LTE[log_density]:
                _med, _lo, _hi, q025, q975 = intervals[name]
                assert q025 <= truth[name] <= q975, (
                    f"log_density={log_density}, seed={seed}: {name} truth "
                    f"{truth[name]:+.3f} is not in the 95% interval "
                    f"[{q025:+.3f}, {q975:+.3f}]"
                )
        fraction = n_inside / n_checks
        tol = 2.0 * np.sqrt(0.68 * 0.32 / n_checks)  # two binomial standard errors
        assert abs(fraction - 0.68) <= tol, (
            f"log_density={log_density}: coverage {fraction:.3f} ({n_inside}/{n_checks} "
            f"truths in the 68% interval) is not within {tol:.3f} of 0.68; "
            f"worst median deviation {worst:.3f} half-widths on {worst_name}"
        )

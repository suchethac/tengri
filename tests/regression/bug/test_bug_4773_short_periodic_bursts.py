# SPDX-License-Identifier: BSD-3-Clause
"""#4773: a ``periodic`` burst shorter than the grid cell keeps its light.

The SFR of a decaying burst was read at the nodes of the age grid. A burst that decays
within one cell was then up to 4 % wrong in the FUV at a draw of the default prior
(``tau_bursts_gyr`` 0.0068). The light integral now uses the mean of each cell.
"""

from __future__ import annotations

import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import tengri
from tengri import DEFAULT, Fixed, SEDModel, Uniform
from tengri.components.stellar import component as stellar_component
from tengri.components.stellar.component import (
    StellarSEDComponentConfig,
    _cic_integrand,
    evaluate_sfh,
)
from tengri.components.stellar.sfh.mean_sfh import _decaying_burst_cell_mean, periodic

pytestmark = pytest.mark.regression_bug

BANDS = ["galex_fuv", "sdss_u", "sdss_r", "wise_w1"]
AGE, DELTA, TAU = 10.9e9, 0.87e9, 6.8e6


def _shape(since_onset, tau, burst_type):
    """One burst [1/yr for delayed], as CIGALE defines it."""
    u = np.maximum(since_onset, 0.0)
    value = np.exp(-u / tau) if burst_type == 0 else u / tau**2 * np.exp(-u / tau)
    return np.where(since_onset >= 0.0, value, 0.0)


@pytest.mark.parametrize("burst_type", [0, 1], ids=["exponential", "delayed"])
@pytest.mark.parametrize(
    ("age", "delta", "tau", "lo", "hi"),
    [
        (1.0e9, 1e8, 2e7, 3.10e8, 3.30e8),  # inside one decay
        (1.0e9, 1e8, 2e7, 3.95e8, 4.20e8),  # an onset inside the cell
        (1.0e9, 1e7, 2e7, 3.03e8, 3.38e8),  # three onsets inside, bursts overlap
        (1.0e9, 1e8, 2e7, 9.90e8, 1.02e9),  # the cell holds the first onset
        (1.0e9, 1e8, 1e6, 3.95e8, 4.20e8),  # the burst is shorter than the cell
    ],
)
def test_cell_mean_is_the_integral_of_the_burst_train(age, delta, tau, lo, hi, burst_type):
    edges = np.unique(np.r_[lo, hi, [e for k in range(101) if lo < (e := age - k * delta) < hi]])
    mass = 0.0
    for a, b in itertools.pairwise(edges):
        x, w = np.polynomial.legendre.leggauss(200)
        t = 0.5 * (b - a) * x + 0.5 * (a + b)
        onsets = np.arange(int(np.ceil(age / delta))) * delta
        sfr = _shape(age - t[:, None] - onsets, tau, burst_type).sum(1)
        mass += 0.5 * (b - a) * np.sum(w * sfr)
    got = _decaying_burst_cell_mean(
        jnp.array([lo]), jnp.array([hi]), delta, tau, age, delayed=burst_type == 1
    )
    np.testing.assert_allclose(got[0], mass / (hi - lo), rtol=1e-9)


def _model(burst_type):
    return SEDModel.build(
        ssp_data=tengri.load_ssp("mist_c3k_hr_chabrier_wNE"),
        observation=tengri.Observation(photometry=tengri.Photometry.from_names(BANDS)),
        sfh={
            "type": "periodic",
            "burst_type": burst_type,
            "age_gyr": Fixed(AGE / 1e9),
            "delta_bursts_gyr": Fixed(DELTA / 1e9),
            "tau_bursts_gyr": Uniform(0.001, 0.5),
            "log_total_mass": Fixed(10.0),
        },
        met={"type": "delta", "all_params": Fixed(DEFAULT)},
        neb={"type": "none"},
        redshift=Fixed(0.05),
    )


@pytest.mark.parametrize("burst_type", [0, 1, 2], ids=["exponential", "delayed", "rectangular"])
def test_short_bursts_match_a_converged_grid(monkeypatch, burst_type):
    """Flux and its gradient in ``tau`` hold against an 8 times finer age grid."""
    tau = jnp.array(TAU / 1e9)

    def flux_and_slope():
        # Compiled kernels are cached per function, not per module constant.
        jax.clear_caches()
        model = _model(burst_type)

        def log_flux(x):
            return jnp.log(model.predict_photometry({"sfh_periodic_tau_bursts_gyr": x}))

        return np.asarray(log_flux(tau)), np.asarray(jax.jacfwd(log_flux)(tau)) * float(tau)

    flux, slope = flux_and_slope()
    with monkeypatch.context() as m:
        m.setattr(
            stellar_component,
            "INTEGRAND_FACTOR_SAWTOOTH",
            8 * stellar_component.INTEGRAND_FACTOR_SAWTOOTH,
        )
        true_flux, true_slope = flux_and_slope()
    jax.clear_caches()
    np.testing.assert_allclose(flux, true_flux, atol=5e-4)
    np.testing.assert_allclose(slope, true_slope, atol=2e-3)


def _mean_age_gyr(sfh_model):
    """Mass-weighted mean lookback age [Gyr] of the integrand the age weights use."""
    ages = 10.0 ** jnp.linspace(5.5, 10.15, 94)
    params = {
        "redshift": 0.05,
        "sfh_periodic_delta_bursts_gyr": DELTA / 1e9,
        "sfh_periodic_tau_bursts_gyr": TAU / 1e9,
        "sfh_delayed_age_frac": 0.35,
    }
    b = evaluate_sfh(StellarSEDComponentConfig(sfh_model=sfh_model), params, ages, 256)
    t, sfr = _cic_integrand(ages, b.sfh_fn, b.sfh_kwargs, b.sfh_spec_fn, None, float(b.t_obs_gyr))
    return jnp.trapezoid(sfr * t, t) / jnp.trapezoid(sfr, t) / 1e9


def test_short_bursts_of_a_composite_member():
    """The composite hands the cell means to its ``periodic`` member (equal masses)."""
    want = 0.5 * (_mean_age_gyr("periodic") + _mean_age_gyr("delayed"))
    np.testing.assert_allclose(_mean_age_gyr(["delayed", "periodic"]), want, atol=3e-4)


def test_float32_follows_float64():
    t = np.geomspace(1e5, 1.3e10, 4000)
    for burst_type in (0, 1):
        args = (10.0, 1e8, 2e7, burst_type, 5e9)
        wide = np.asarray(periodic(jnp.asarray(t), *args, cell_mean=True))
        with jax.enable_x64(False):
            narrow = np.asarray(periodic(jnp.asarray(t, jnp.float32), *args, cell_mean=True))
        assert np.max(np.abs(narrow - wide)) < 2e-3 * wide.max()

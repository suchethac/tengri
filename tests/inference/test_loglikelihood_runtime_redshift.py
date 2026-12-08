# SPDX-License-Identifier: BSD-3-Clause
"""Every log-likelihood builder honours the per-fit runtime redshift (#3607).

Two Fitters on one runtime-redshift model, each with its own ``params_override``
redshift, must evaluate their own data. The log-likelihood must agree with the
loss up to sign (no prior term: every parameter is fixed).
"""

from __future__ import annotations

import warnings
from functools import lru_cache

import numpy as np
import pytest

pytestmark = pytest.mark.contract

from tengri import (
    DEFAULT,
    Fixed,
    Observation,
    Photometry,
    SEDModel,
    load_ssp_data,
)
from tengri.inference.fitter import Fitter

SSP_PATH = "data/ssp_prsc_miles_chabrier_wNE_logGasU-3.0_logGasZ0.0.h5"
Z_BASE = 0.1
Z_TRUE = 0.8
Z_FITS = (0.3, 0.8)


@lru_cache(maxsize=1)
def _ssp():
    return load_ssp_data(SSP_PATH)


@lru_cache(maxsize=1)
def _obs():
    return Observation(photometry=Photometry.from_names(["sdss_g", "sdss_r", "sdss_i"]))


def _build(redshift):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return SEDModel.build(
            ssp_data=_ssp(),
            observation=_obs(),
            sfh={"type": "dpl", "all_params": Fixed(DEFAULT)},
            dust_attenuation={"type": "single_component", "law": "calzetti", "tau_v": Fixed(0.3)},
            redshift=redshift,
        )


@lru_cache(maxsize=1)
def _base_and_data():
    base = _build(Fixed(Z_BASE))
    ref = np.asarray(_build(Fixed(Z_TRUE)).predict_photometry({}))
    return base, ref, ref * 0.05


def _fitter(z):
    base, ref, noise = _base_and_data()
    return Fitter(base, ref, noise, params_override={"redshift": z}, approx=None)


@pytest.mark.parametrize("z", Z_FITS)
@pytest.mark.parametrize(
    "builder",
    ["_get_or_build_loglikelihood_fn", "_get_or_build_loglikelihood_unbounded_fn"],
)
def test_loglikelihood_matches_loss_at_fit_redshift(builder, z):
    fitter = _fitter(z)
    loss = float(fitter._get_or_build_loss_fn()({}, fitter._data_args))
    loglik = float(getattr(fitter, builder)()({}, fitter._data_args))
    np.testing.assert_allclose(loglik, -loss, rtol=1e-8, atol=1e-6)
    if z == Z_TRUE:
        # Noise-free data at the true redshift: chi2 is zero, so the loglik is too.
        # Absolute, so a defect shared by the loss and the loglik cannot pass.
        np.testing.assert_allclose(loglik, 0.0, atol=1e-6)

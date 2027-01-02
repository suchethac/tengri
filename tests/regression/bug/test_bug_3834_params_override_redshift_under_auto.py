# SPDX-License-Identifier: BSD-3-Clause
"""A redshift override under ``approx="auto"`` reaches the fast photometry tables (#3834).

``Fitter(model_built_at_z1, params_override={"redshift": z2})`` on a Cue model (per-age
nebular, so its LUT is deferred to the first model read) promoted the model to a runtime
redshift, then resolved ``approx="auto"`` on that promoted model. ``with_approx`` returned
a fixed-z clone, so the LUT program read the z1 tables at z2. The log-likelihood was off by
~1e-4 relative; the same model built at z2 agrees with its exact path to round-off.

The bound on the override is the built model's own auto-vs-exact control, so the test is
measured against what the fast path already delivers at a built redshift.
"""

from __future__ import annotations

import warnings

import jax
import numpy as np
import pytest

from tengri import DEFAULT, FREE, Fitter, Fixed, SEDModel
from tengri.inference.context import InferenceContext

pytestmark = pytest.mark.regression_bug

Z_BUILT = 0.05
Z_OVERRIDE = 0.2
#: Band error of the Cue LUT pair against exact, 1e-4 to 9e-4 (CLAUDE.md, WavePrecomp bullet).
FAST_PATH_RTOL = 1e-3
PARAMS = {"sfh_dpl_alpha": 1.5, "sfh_dpl_beta": 1.2}


def _build(ssp, obs, z):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return SEDModel.build(
            ssp_data=ssp,
            observation=obs,
            sfh={"type": "dpl", "alpha": FREE, "beta": FREE},
            neb={"type": "cue", "ionizing_combine": "per_age", "all_params": Fixed(DEFAULT)},
            redshift=Fixed(z),
        )


def _fitter(model, data, noise, approx, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return Fitter(
            model,
            data=data,
            noise=noise,
            data_type="photometry",
            approx=approx,
            profile_mass=False,
            **kw,
        )


def _loss(fitter):
    ctx = InferenceContext.from_target(fitter)
    p_u = ctx.initial_params(jax.random.PRNGKey(11))
    return float(ctx.neg_log_posterior_fn(p_u, ctx.data_args))


def test_override_under_auto_matches_a_build_at_the_override_redshift(
    synthetic_ssp_wide, synthetic_tophat_obs
):
    ssp, obs = synthetic_ssp_wide, synthetic_tophat_obs
    truth = _build(ssp, obs, Z_OVERRIDE)
    free = set(truth.spec.free_params)
    phot = np.asarray(truth.predict_photometry({k: v for k, v in PARAMS.items() if k in free}))
    data, noise = phot, 0.05 * np.abs(phot) + 1e-31

    built_auto = _loss(_fitter(_build(ssp, obs, Z_OVERRIDE), data, noise, "auto"))
    built_exact = _loss(_fitter(_build(ssp, obs, Z_OVERRIDE), data, noise, None))
    over = {"params_override": {"redshift": Z_OVERRIDE}}
    over_auto = _loss(_fitter(_build(ssp, obs, Z_BUILT), data, noise, "auto", **over))
    over_exact = _loss(_fitter(_build(ssp, obs, Z_BUILT), data, noise, None, **over))

    control = abs(built_auto - built_exact)
    assert abs(over_auto - built_auto) <= max(1.5 * control, 1e-12)
    assert abs(over_auto - over_exact) <= FAST_PATH_RTOL * abs(over_exact)

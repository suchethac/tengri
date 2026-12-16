# SPDX-License-Identifier: BSD-3-Clause
"""#3912: a filter on ``spec.free_params`` must not drop runtime keys.

``model.predict(p).obs_sed()`` raised "sfh_model='table' requires the runtime arrays"
because ``SEDModel._predict_obs_sed`` kept only the free keys of the merged parameter
dict, which also removed ``sfh_t_gyr``, ``sfh_sfr`` and ``met_history``. The rest-frame
forward refuses a Fixed key (#2296) and nothing else, so only the Fixed keys go.

The same filter sat in front of the fit machinery's calls into the forward model, where
it removed the runtime redshift that a ``params_override`` (or the extra log-prior hook's
own ``params`` dict) carries: the forward then ran at the model's declared redshift
while ``params`` said another one.
"""

from __future__ import annotations

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri import FREE, Fixed, Parameters, SEDModel, Uniform
from tengri.components.igm.igm import igm_absorption
from tengri.inference.fitter import Fitter
from tengri.inference.jit_engine import get_or_build_signal_response
from tengri.inference.loss_functions import build_logprior_fn, build_loss_fn

pytestmark = pytest.mark.regression_bug

_N_T = 16
_T_GYR = jnp.linspace(0.5, 8.0, _N_T)
_Z_DECLARED = 0.05
_Z_RUNTIME = 0.1


def _table_model(ssp, obs, *, met_table=False):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return SEDModel.build(
            ssp_data=ssp,
            observation=obs,
            sfh={"type": "table"},
            dust_attenuation=None,
            neb={"type": "none"},
            igm={"type": "none"},
            redshift=Fixed(0.5),
            **({"met": {"type": "table"}} if met_table else {}),
        )


def _history(sfr_scale=3.0, with_met=False):
    params = {"sfh_t_gyr": _T_GYR, "sfh_sfr": sfr_scale * jnp.ones(_N_T)}
    if with_met:
        params["met_history"] = jnp.linspace(-1.5, -0.1, _N_T)
    return params


def test_table_sfh_obs_sed_equals_rest_sed(synthetic_ssp_wide, synthetic_tophat_obs):
    model = _table_model(synthetic_ssp_wide, synthetic_tophat_obs)
    pred = model.predict(_history())
    rest = np.asarray(pred.rest_sed())
    obs_sed = np.asarray(pred.obs_sed())
    assert np.all(np.isfinite(rest)) and rest.max() > 0.0
    np.testing.assert_allclose(obs_sed, rest, rtol=1e-12)


def test_table_sfh_obs_sed_follows_sfh_sfr(synthetic_ssp_wide, synthetic_tophat_obs):
    model = _table_model(synthetic_ssp_wide, synthetic_tophat_obs)
    base = np.asarray(model.predict(_history(3.0)).obs_sed())
    doubled = np.asarray(model.predict(_history(6.0)).obs_sed())
    np.testing.assert_allclose(doubled, 2.0 * base, rtol=1e-8)

    ramp = _history(3.0)
    ramp["sfh_sfr"] = jnp.linspace(1.0, 10.0, _N_T)
    reshaped = np.asarray(model.predict(ramp).obs_sed())
    assert not np.allclose(reshaped, base, rtol=1e-3)


def test_metallicity_history_reaches_obs_sed(synthetic_ssp_wide, synthetic_tophat_obs):
    model = _table_model(synthetic_ssp_wide, synthetic_tophat_obs, met_table=True)
    params = _history(with_met=True)
    pred = model.predict(params)
    np.testing.assert_allclose(np.asarray(pred.obs_sed()), np.asarray(pred.rest_sed()), rtol=1e-12)
    richer = dict(params, met_history=params["met_history"] + 1.0)
    moved = np.asarray(model.predict(richer).obs_sed())
    assert np.max(np.abs(moved / np.asarray(pred.obs_sed()) - 1.0)) > 1e-3


def test_fixed_redshift_and_igm_keys_do_not_trip_the_fixed_refusal(
    synthetic_ssp_wide, synthetic_tophat_obs
):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = SEDModel.build(
            ssp_data=synthetic_ssp_wide,
            observation=synthetic_tophat_obs,
            sfh={"type": "dpl", "all_params": FREE},
            dust_attenuation=None,
            neb={"type": "none"},
            redshift=Fixed(3.0),
            igm={"type": "inoue", "dla": {"log_n_hi": Fixed(21.0)}},
        )
    assert {"redshift", "dla_log_n_hi", "dla_z"} <= set(model.spec.fixed_params)
    pred = model.predict(model.spec.sample(jax.random.PRNGKey(1)))
    rest = np.asarray(pred.rest_sed())
    obs_sed = np.asarray(pred.obs_sed())
    merged = pred._params
    transmission = igm_absorption(
        jnp.asarray(pred.wave_rest) * (1.0 + merged["redshift"]),
        merged["redshift"],
        igm_model=model._igm_model,
        use_dla=True,
        **{k: merged[k] for k in ("dla_z", "dla_log_n_hi", "dla_temp", "dla_b_turb")},
    )
    assert float(jnp.min(transmission)) < 1.0
    np.testing.assert_allclose(obs_sed, rest * np.asarray(transmission), rtol=1e-12)


@pytest.fixture
def runtime_z_fitter(synthetic_ssp, simple_observation):
    spec = Parameters(
        mean_sfh_type="dpl",
        sfh_dpl_alpha=Fixed(1.5),
        sfh_dpl_beta=Fixed(1.0),
        sfh_dpl_tau_gyr=Fixed(2.0),
        sfh_dpl_log_total_mass=Uniform(9.0, 11.0),
        redshift=Fixed(_Z_DECLARED),
        noise_frac_cal=Uniform(0.01, 0.2),
    )
    model = SEDModel(spec, synthetic_ssp, observation=simple_observation)
    seen = []

    def hook(params, state):
        seen.append(state.sed_intrinsic)
        return 0.0 * jnp.sum(state.sed_intrinsic)

    fitter = Fitter(
        model,
        jnp.ones(3) * 1e-18,
        jnp.ones(3) * 1e-19,
        data_type="photometry",
        extra_log_prior=hook,
        params_override={"redshift": _Z_RUNTIME},
    )
    return fitter, seen


def _physical(fitter):
    """Every free parameter at the prior median."""
    return {n: fitter.spec.get_distribution(n).unstandardize(0.0) for n in fitter._free_names}


def _at_runtime_z(fitter):
    return {**_physical(fitter), "redshift": _Z_RUNTIME}


def test_runtime_redshift_reaches_the_extra_log_prior_state(runtime_z_fitter):
    fitter, seen = runtime_z_fitter
    expected = np.asarray(fitter.model.predict_state(_at_runtime_z(fitter)).sed_intrinsic)
    declared = np.asarray(fitter.model.predict_state(_physical(fitter)).sed_intrinsic)
    assert not np.allclose(expected, declared, rtol=1e-6)

    build_logprior_fn(fitter)(_physical(fitter))
    np.testing.assert_allclose(np.asarray(seen[-1]), expected, rtol=1e-12)

    xi = {n: jnp.asarray(0.0) for n in fitter._free_names}
    build_loss_fn(fitter)(xi, fitter._data_args)
    np.testing.assert_allclose(np.asarray(seen[-1]), expected, rtol=1e-12)


def test_runtime_redshift_reaches_the_signal_response(runtime_z_fitter):
    fitter, _ = runtime_z_fitter
    xi = {n: jnp.asarray(0.0) for n in fitter._free_names}
    signal_response, _ = get_or_build_signal_response(fitter)
    expected = fitter.model.predict_photometry(_at_runtime_z(fitter))
    np.testing.assert_allclose(np.asarray(signal_response(xi)), np.asarray(expected), rtol=1e-12)


def test_runtime_redshift_reaches_the_nifty_physics_kernel(runtime_z_fitter):
    pytest.importorskip("nifty8.re")
    from tengri.inference.backends.vi.nifty import _get_or_build_nifty_physics

    fitter, _ = runtime_z_fitter
    xi = {n: jnp.asarray(0.0) for n in fitter._free_names}
    predicted, _ = _get_or_build_nifty_physics(fitter)(xi)
    expected = fitter.model.predict_photometry(_at_runtime_z(fitter))
    np.testing.assert_allclose(np.asarray(predicted), np.asarray(expected), rtol=1e-12)

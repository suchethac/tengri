# SPDX-License-Identifier: BSD-3-Clause
"""A tied parameter takes its source's value on every prediction call (#4392).

``Parameters(dust_tau_diff="dust_tau_bc")`` stores the tie as ``Fixed(0.0)`` plus an entry in
``spec.mirrors``. Any call that merges the Fixed values without resolving the tie reads 0.
Each call is compared with the same model pinned at the source's value; the model pinned at 0
is the control, so a comparison that cannot see the parameter fails.
"""

from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri import Fixed, Observation, Parameters, Photometry, SEDModel, Spectroscopy, Uniform
from tengri.config.exceptions import ParameterError
from tengri.forward.batched_spectrum import make_batched_predict, predict_batched_observables
from tengri.inference.fitter import Fitter
from tengri.inference.mass_profile import (
    build_profiled_loglikelihood_fn,
    reinsert_profiled_mass,
)
from tengri.inference.posterior import Posterior
from tengri.observation.batched import GalaxySpectrum, build_spectro_batches
from tengri.observation.photometry import FilterCurve
from tengri.parameters.groups import parameters_to_groups, parse_groups
from tengri.parameters.resolve import merge_fixed_internal

pytestmark = pytest.mark.contract

_TAU = 1.0
_WAVE = np.linspace(4000.0, 7000.0, 300)


def _filters():
    s = np.linspace(0.0, np.pi, 40)
    return tuple(
        FilterCurve(wave=np.linspace(0.9 * c, 1.1 * c, 40), trans=np.sin(s), name=f"b{int(c)}")
        for c in (3000.0, 6000.0)
    )


def _model(ssp, tau_diff):
    return SEDModel(
        Parameters(
            mean_sfh_type="const",
            dust_tau_bc=Uniform(0.0, 2.0),
            dust_tau_diff=tau_diff,
            redshift=Fixed(0.1),
        ),
        ssp,
        observation=Observation(
            photometry=Photometry(filters=_filters()),
            spectroscopy=Spectroscopy(
                wave_obs=jnp.asarray(_WAVE), resolution=1000.0, resample="conserving"
            ),
        ),
    )


@pytest.fixture(scope="module")
def models(synthetic_ssp_wide):
    """The tied model, the one pinned at the source's value, the one pinned at 0."""
    return tuple(_model(synthetic_ssp_wide, d) for d in ("dust_tau_bc", Fixed(_TAU), Fixed(0.0)))


def _point(model):
    spec = model.spec
    point = {n: float(spec.get_distribution(n).unstandardize(0.0)) for n in spec.free_params}
    return {**point, "dust_tau_bc": _TAU}


def _batch():
    n = _WAVE.size
    record = GalaxySpectrum(wave=_WAVE, flux=np.ones(n), ivar=np.ones(n), resolution=1000.0, z=0.1)
    [(spec, batch, _)] = build_spectro_batches([record])
    return dataclasses.replace(spec, conserving=True), batch


def _batched_one(model, point):
    spec, batch = _batch()
    return predict_batched_observables(model, point, batch.galaxy(0), spec)["spec_fnu"]


def _batched_many(model, point):
    spec, batch = _batch()
    stacked = {k: jnp.asarray([v]) for k, v in point.items()}
    return make_batched_predict(model, spec)(stacked, batch)["spec_fnu"]


_CALLS = {
    "predict_photometry": lambda m, p: m.predict_photometry(p),
    "predict_photometry_jit": lambda m, p: jax.jit(m.predict_photometry)(p),
    "predict_spectrum": lambda m, p: m.predict_spectrum(p),
    "predict.photometry": lambda m, p: m.predict(p).photometry(),
    "predict.spectrum": lambda m, p: m.predict(p).spectrum(),
    "predict_state": lambda m, p: m.predict_state(p).sed_intrinsic,
    "predict_state_fixed_values": lambda m, p: (
        m.predict_state(p, fixed_values=dict(m.spec.get_fixed_values())).sed_intrinsic
    ),
    "batched_one_galaxy": _batched_one,
    "batched_chunks": _batched_many,
    "merge_fixed_internal": lambda m, p: merge_fixed_internal(m.spec, p)["dust_tau_diff"],
}


@pytest.mark.parametrize("call", _CALLS.values(), ids=_CALLS)
def test_a_tie_equals_the_model_pinned_at_the_source_value(models, call):
    tied, pinned, zero = models
    point = _point(tied)
    got, want, control = (np.asarray(call(m, point)) for m in (tied, pinned, zero))
    assert np.all(np.isfinite(want))
    assert np.max(np.abs(control - want)) > 1e-3 * np.max(np.abs(want))
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=0.0)


@pytest.mark.parametrize("draws", [False, True], ids=["point", "draws"])
def test_the_profiled_mass_uses_the_tie(models, draws):
    """The mass put back after a mass-profiled fit is the one of the pinned model."""
    point = _point(models[0])
    data = jnp.asarray(models[1].predict_photometry(point))
    masses = []
    for model in models:
        fitter = Fitter(
            model, data, 0.05 * data, data_type="photometry", profile_mass=True, approx=None
        )
        name = fitter._profile_mass_name
        params = {k: jnp.asarray(v) for k, v in point.items() if k != name}
        samples = {k: jnp.repeat(v[None], 3, axis=0) for k, v in params.items()}
        out = reinsert_profiled_mass(
            fitter,
            Posterior(samples if draws else None, params, "map", 0.0, {}, _model=model),
            data=data,
            noise=0.05 * data,
            presence=None,
            line_obs=None,
            line_err=None,
            key=jax.random.PRNGKey(0),
        )
        masses.append(np.asarray(out.samples[name] if draws else out.params[name]))
    got, want, control = masses
    assert np.max(np.abs(control - want)) > 1e-2
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=0.0)


def test_to_groups_refuses_a_tie_by_name(models):
    tied, pinned, _ = models
    with pytest.raises(ParameterError, match=r"dust_tau_diff.*dust_tau_bc"):
        parameters_to_groups(tied.spec)
    assert parameters_to_groups(pinned.spec)


def test_a_string_redshift_is_refused_with_a_reason():
    with pytest.raises(ParameterError, match="redshift"):
        parse_groups(sfh={"type": "const"}, redshift="dust_tau_bc")


_RUN_Z = 0.8


@pytest.fixture(scope="module")
def runtime_fitters(synthetic_ssp_wide):
    """Mass-profiled fits of one galaxy at z=0.5, with the depth tied to the redshift or pinned.

    The model declares z=0.1 and reads the redshift at run time, so a call for another galaxy
    at ``_RUN_Z`` must give a tied depth of ``_RUN_Z``. The controls pin it at the other two.
    """
    fitters = []
    for depth in ("redshift", Fixed(_RUN_Z), Fixed(0.5), Fixed(0.1)):
        model = _model(synthetic_ssp_wide, depth)
        data = jnp.asarray(model.predict_photometry(_point(model)))
        fitters.append(
            Fitter(
                model,
                data if not fitters else fitters[0].data,
                0.05 * data if not fitters else fitters[0].noise,
                data_type="photometry",
                profile_mass=True,
                approx=None,
                params_override={"redshift": 0.5},
            )
        )
    return fitters


def _without_mass(fitter):
    point = _point(fitter.model)
    return {k: jnp.asarray(v) for k, v in point.items() if k != fitter._profile_mass_name}


@pytest.mark.parametrize("draws", [False, True], ids=["point", "draws"])
def test_the_profiled_mass_follows_a_tie_to_the_run_time_redshift(runtime_fitters, draws):
    masses = []
    for fitter in runtime_fitters:
        name, params = fitter._profile_mass_name, _without_mass(fitter)
        samples = {k: jnp.repeat(v[None], 3, axis=0) for k, v in params.items()}
        out = reinsert_profiled_mass(
            fitter,
            Posterior(samples if draws else None, params, "map", 0.0, {}, _model=fitter.model),
            data=fitter.data,
            noise=fitter.noise,
            presence=None,
            line_obs=None,
            line_err=None,
            key=jax.random.PRNGKey(0),
            runtime_values={"redshift": _RUN_Z},
        )
        masses.append(np.asarray(out.samples[name] if draws else out.params[name]))
    got, want, *controls = masses
    assert all(np.max(np.abs(c - want)) > 1e-2 for c in controls)
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=0.0)


def test_the_profiled_likelihood_follows_a_tie_to_the_run_time_redshift(runtime_fitters):
    values = [
        float(
            build_profiled_loglikelihood_fn(fitter)(
                _without_mass(fitter), {**fitter._data_args, "redshift": _RUN_Z}
            )
        )
        for fitter in runtime_fitters
    ]
    got, want, *controls = values
    assert np.isfinite(want)
    assert all(abs(c - want) > 1e-2 * abs(want) for c in controls)
    assert got == pytest.approx(want, rel=1e-10)

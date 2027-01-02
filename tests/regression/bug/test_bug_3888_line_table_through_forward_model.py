# SPDX-License-Identifier: BSD-3-Clause
r"""The line tables serve a fit through ``ForwardModel`` as they serve one on ``SEDModel`` (#3888).

``_predict_observables_and_features`` asks the model whether its lines come from a table. The
``ForwardModel`` wrapper forwarded none of the three answers it reads, so every
``forward.fit(...)`` ran the full forward beside the table. Gradient FLOPs of the fit
objective with ``(WavePrecomp(), FeaturePrecomp())``, one process per surface:

=========================  ============  ================
fixture                    ``SEDModel``  ``ForwardModel``
=========================  ============  ================
Cue, 3 bands + 3 lines     5,846,568     861,039,040
=========================  ============  ================

The compiled objective is cached by compile signature, which the two surfaces share: whichever
fits first supplies the program of both. The cost test therefore disables that cache.
"""

from __future__ import annotations

import warnings

import jax
import numpy as np
import pytest

from tengri import (
    DEFAULT,
    FeaturePrecomp,
    Fitter,
    Fixed,
    ForwardModel,
    Observation,
    Photometry,
    SEDModel,
    Uniform,
    WavePrecomp,
)
from tengri.inference import jit_engine
from tengri.inference.context import InferenceContext
from tengri.observation.line_flux_data import LineFluxData
from tengri.profiling import compiled_flops

pytestmark = pytest.mark.regression_bug

_WAVES = np.array([6564.61, 4862.71, 5008.24])
_FLAGS = ("_lines_served_state_free", "_observables_chain_is_full_state")


def _cue_model(ssp, observation, approx):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return SEDModel.build(
            ssp_data=ssp,
            observation=observation,
            sfh={
                "type": "delayed",
                "all_params": Fixed(DEFAULT),
                "log_total_mass": Uniform(9.0, 11.0),
                "tau_gyr": 1.0,
                "age_gyr": 5.0,
            },
            dust_attenuation={
                "type": "two_component",
                "law": "calzetti",
                "all_params": Fixed(DEFAULT),
                "tau_diff": Uniform(0.0, 1.5),
                "tau_bc": 0.0,
            },
            neb={"type": "cue", "ionizing_combine": "per_age", "all_params": Fixed(DEFAULT)},
            redshift=Fixed(0.1),
            approx=approx,
        )


@pytest.fixture(scope="module")
def cue_pair(ssp_data_fsps):
    """A dusty Cue model with the per-age line table, and mock photometry."""
    photometry = Photometry.from_names(["sdss_g", "sdss_r", "sdss_i"])
    exact = _cue_model(ssp_data_fsps, Observation(photometry=photometry), WavePrecomp())
    truth = exact.spec.sample(jax.random.PRNGKey(0))
    flux = np.asarray(exact.predict_photometry(truth))
    lines = np.asarray(exact.predict_line_fluxes(truth, target_wavelengths=_WAVES))
    observation = Observation(
        photometry=photometry,
        line_fluxes=LineFluxData(
            names=("Halpha", "Hbeta", "OIII_5007"),
            fluxes=lines,
            errors=0.05 * np.abs(lines),
            wavelengths=_WAVES,
        ),
    )
    model = _cue_model(ssp_data_fsps, observation, (WavePrecomp(), FeaturePrecomp()))
    assert model._nebular_grid_table.per_age_log_line_per_qh is not None
    return model, flux


def _fitter(model, flux):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return Fitter(
            model,
            data=flux,
            noise=0.05 * np.abs(flux),
            data_type="photometry",
            approx=(WavePrecomp(), FeaturePrecomp()),
        )


def _objective(model, flux):
    """Value, gradient and gradient FLOPs of the fit objective."""
    context = InferenceContext.from_target(_fitter(model, flux))
    nlp, args = context.neg_log_posterior_fn, context.data_args
    start = context.initial_params(jax.random.PRNGKey(1))
    value, grad = jax.value_and_grad(lambda p: nlp(p, args))(start)
    return float(value), grad, int(compiled_flops(jax.grad(lambda p: nlp(p, args)), start))


def test_forward_model_answers_as_its_sed(cue_pair):
    """Each routing answer of the wrapper is the one of the SED it wraps."""
    model, _ = cue_pair
    forward = ForwardModel.build(sed=model)
    assert model._lines_served_state_free() is True, "the table must serve lines here"
    for name in _FLAGS:
        assert getattr(forward, name)() is getattr(model, name)(), name
    assert forward._fast_line_measurement is bool(model._fast_line_measurement)


def test_line_fit_costs_the_same_on_both_surfaces(cue_pair, monkeypatch):
    """Same objective, same gradient, same FLOPs, with no program shared between the two."""
    monkeypatch.setattr(jit_engine, "_SHARED_CACHES_DISABLED", True)
    model, flux = cue_pair
    value_f, grad_f, flops_f = _objective(ForwardModel.build(sed=model), flux)
    value_s, grad_s, flops_s = _objective(model, flux)
    assert flops_f == flops_s, f"ForwardModel {flops_f:,} FLOPs, SEDModel {flops_s:,}"
    assert value_f == value_s
    for name, expected in grad_s.items():
        np.testing.assert_array_equal(np.asarray(grad_f[name]), np.asarray(expected))


def test_threaded_line_table_is_device_arrays(cue_pair):
    """JAX copies a NumPy argument on every call: 498 ms per call for a 588 MB table."""
    model, flux = cue_pair
    threaded = _fitter(ForwardModel.build(sed=model), flux)._data_args["_jit_inputs"]
    grid = threaded["template_data"]["nebular_grid"]
    per_age = [name for name in grid if name.startswith("per_age_")]
    assert "per_age_log_line_per_qh" in per_age
    assert [name for name in per_age if isinstance(grid[name], np.ndarray)] == []


def test_other_topologies_keep_the_full_forward(cue_pair):
    """Two populations have no single SED to answer for: the answers are False, not an error."""
    from tengri.forward.forward_model import Population

    model, _ = cue_pair
    forward = ForwardModel(
        populations=(Population(name="a", sed=model), Population(name="b", sed=model)),
        observation=model.observation,
    )
    assert forward._fast_line_measurement is False
    assert [getattr(forward, name)() for name in _FLAGS] == [False, False]

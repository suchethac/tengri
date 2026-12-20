# SPDX-License-Identifier: BSD-3-Clause
"""The profile-mass solve scores the SAME forward route the optimizer minimized (#4226).

``Fitter(SEDModel)`` and ``Fitter(ForwardModel.build(sed=...))`` ran an identical optimization
under ``approx="auto"`` but reported a MAP mass 7e-7 apart: the finalization evaluated the
clone's own ``predict_*`` (LUT on the SEDModel clone, exact on the ForwardModel one) instead of
the threaded observables route the training loss uses. Both wrappers must now agree, and the
reported mass must be the profile-mass-off MAP plus the analytic mass of the same objective.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri import ForwardModel, Observation, Parameters, Photometry, SEDModel, Uniform
from tengri.inference.fitter import Fitter
from tengri.observation.spectroscopy import Spectroscopy
from tests.contract.test_inference_cache_keys import _small_ssp

pytestmark = pytest.mark.contract


@pytest.fixture(scope="module")
def joint():
    wave = np.linspace(4000.0, 8000.0, 50)
    model = SEDModel(
        Parameters(redshift=0.1, sfh_dpl_alpha=Uniform(0.5, 4.0), sfh_dpl_beta=Uniform(0.3, 3.0)),
        _small_ssp(),
        observation=Observation(
            photometry=Photometry.from_names(["sdss_u", "sdss_g", "sdss_r", "sdss_i"]),
            spectroscopy=Spectroscopy(wave_obs=wave),
        ),
    )
    point = dict(model.spec.sample(jax.random.PRNGKey(0)))
    wiggle = lambda a: a * (1.0 + 0.05 * np.sin(np.arange(a.size)))  # noqa: E731
    phot = wiggle(np.asarray(model.predict_photometry(point)))
    spec = wiggle(np.asarray(model.predict_spectrum(point)))
    data = jnp.asarray(np.r_[phot, spec])
    noise = jnp.asarray(0.1 * np.abs(np.r_[phot, spec]))
    return model, data, noise


def _mass(model, data, noise, *, approx, profile_mass):
    fit = Fitter(
        model, data, noise, data_type="joint", approx=approx, profile_mass=profile_mass
    ).run("map")
    return float(fit.params["sfh_dpl_log_total_mass"]), fit


@pytest.mark.parametrize("approx", ["auto", None])
def test_both_wrappers_report_the_same_profiled_mass(joint, approx):
    model, data, noise = joint
    sed, _ = _mass(model, data, noise, approx=approx, profile_mass=True)
    fwd, _ = _mass(ForwardModel.build(sed=model), data, noise, approx=approx, profile_mass=True)
    np.testing.assert_allclose(sed, fwd, rtol=1e-12, atol=0.0)


@pytest.mark.parametrize("approx", ["auto", None])
@pytest.mark.parametrize("wrapper", ["sed", "forward"])
def test_the_profiled_mass_is_the_stationary_point_of_the_training_objective(
    joint, approx, wrapper
):
    """At the profiled fit's other parameters, d(data term)/d(log mass) vanishes at its mass.

    The data term is built by the same code the optimizer minimizes, on the same wrapper and
    ``approx``; a finalization that scored a different forward route (the clone's exact or LUT
    ``predict_*``) would put the mass off that objective's minimum, leaving a gradient that does
    not vanish.
    """
    from tests.contract import _channel_fixtures as fixtures

    model, data, noise = joint
    target = model if wrapper == "sed" else ForwardModel.build(sed=model)
    _, on = _mass(target, data, noise, approx=approx, profile_mass=True)
    off = Fitter(target, data, noise, data_type="joint", approx=approx, profile_mass=False)
    term, phys = fixtures.build_term(off)
    phys = {**phys, **{k: jnp.asarray(v) for k, v in on.params.items()}}
    mass = "sfh_dpl_log_total_mass"

    def grad_at(shift):
        point = {**phys, mass: phys[mass] + shift}
        return float(
            jax.grad(lambda m_: term.log_prob({**point, mass: m_}, off._data_args))(point[mass])
        )

    at_mass, shifted = abs(grad_at(0.0)), abs(grad_at(0.02))
    assert shifted > 0.0
    assert at_mass < 1e-8 * shifted, (at_mass, shifted)

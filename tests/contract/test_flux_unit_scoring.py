# SPDX-License-Identifier: BSD-3-Clause
"""Scoring the fluxes in a scaled unit changes no likelihood value and no gradient (#1388).

In float32 a fit multiplies the model fluxes, the data and the errors by ``2**100`` before the
likelihood compares them: ``residual / sigma**2`` in erg/s/cm²/Hz passes the float32 maximum for
errors below about 1e-33. A power of two scales exactly, so a float64 fit with the unit forced
must reproduce the ordinary fit to round-off, in every noise structure. A structure that is not
known to have this property (an amplitude prior in absolute flux, a full pixel covariance)
keeps erg/s/cm²/Hz.
"""

from __future__ import annotations

from unittest import mock

import jax
import jax.flatten_util
import jax.numpy as jnp
import numpy as np
import pytest

from tengri import Fitter
from tengri.components.stellar.sps.dsps_wrapper import with_flux
from tengri.inference import data_term as data_term_module
from tengri.inference._prediction import scale_flux_data
from tengri.inference.channels import CHANNELS
from tengri.inference.context import InferenceContext
from tengri.utils.scale import FLUX_UNIT_LOG2_F32, SED_UNIT_LOG10_F32, force_sed_unit_log10
from tests.contract import _channel_fixtures as fixtures

pytestmark = pytest.mark.contract

#: Structures scored in the scaled unit.
SCALED = (
    "phot",
    "phot_student_t",
    "phot_floor",
    "presence",
    "presence_student_t",
    "presence_floor",
    "mask",
    "mask_student_t",
    "mask_floor",
    "mask_presence",
    "spec",
    "spec_student_t",
    "spec_presence_student_t",
    "joint",
    "joint_mask",
)
#: Structures that stay in erg/s/cm²/Hz.
UNSCALED = tuple(k for k in fixtures.KINDS + fixtures.EXTRA_KINDS if k not in SCALED)
RTOL = 1e-10


def _assert_same(forced, plain):
    """Equal to ``RTOL``, or to one rounding of the largest entry where a gradient cancels."""
    atol = np.finfo(np.float64).eps * np.max(np.abs(plain))
    np.testing.assert_allclose(forced, plain, rtol=RTOL, atol=atol)


def _fitter_of(kind):
    """The fixture of ``kind``; ``spec_presence_*`` marks three pixels of ``spec_*`` absent."""
    source = fixtures.fitter_of(kind.replace("spec_presence", "spec"))
    if not kind.startswith("spec_presence"):
        return source
    presence = np.ones(source.data.shape[0])
    presence[[1, 4, 5]] = 0.0
    return Fitter(
        source.model, source.data, source.noise, data_type=source.data_type, presence=presence
    )


def _value_and_grad(term, physical, data_args, names):
    def f(free):
        return term.log_prob({**physical, **free}, data_args)

    value, grad = jax.value_and_grad(f)({n: jnp.asarray(float(physical[n])) for n in names})
    return np.asarray([float(value), *(float(grad[n]) for n in names)])


def _plain_and_forced(kind):
    """``[value, *gradient]`` of one structure in both units, and the units it was scaled by."""
    fitter = _fitter_of(kind)
    term, physical = fixtures.build_term(fitter)
    # The mass gradient cancels near the best fit, which leaves mostly rounding to compare.
    physical = {k: v + 0.05 if k == "sfh_dpl_log_total_mass" else v for k, v in physical.items()}
    names = [n for n in ("sfh_dpl_alpha", "sfh_dpl_log_total_mass", "noise_frac_cal")]
    names = [n for n in names if n in physical]
    used = []

    def recording(data_args, unit_log2):
        used.append(unit_log2)
        return scale_flux_data(data_args, unit_log2)

    with mock.patch.object(data_term_module, "scale_flux_data", recording):
        plain = _value_and_grad(term, physical, fitter._data_args, names)
        assert not used, "a float64 fit was scored in the scaled unit"
        with force_sed_unit_log10(SED_UNIT_LOG10_F32):
            forced = _value_and_grad(term, physical, fitter._data_args, names)
    return plain, forced, set(used)


@pytest.mark.parametrize("kind", SCALED)
def test_the_scaled_unit_changes_no_value_and_no_gradient(kind):
    plain, forced, used = _plain_and_forced(kind)
    assert used == {FLUX_UNIT_LOG2_F32}, "the scaled unit was not used, so nothing was compared"
    _assert_same(forced, plain)


@pytest.mark.parametrize("kind", UNSCALED)
def test_an_undeclared_structure_keeps_the_physical_unit(kind):
    plain, forced, used = _plain_and_forced(kind)
    assert not used
    _assert_same(forced, plain)


def test_a_channel_without_a_declaration_is_never_scaled():
    """The marginals declare nothing; every other channel says how it depends on the unit."""
    undeclared = {c.name for c in CHANNELS if c.n_log_sigma is None}
    assert undeclared == {c.name for c in CHANNELS if c.marginal}


def _objective(fitter):
    context = InferenceContext.from_target(fitter)
    flat, unravel = jax.flatten_util.ravel_pytree(context.initial_params(jax.random.PRNGKey(0)))
    objective, data_args = context.neg_log_posterior_fn, context.data_args
    value, grad = jax.value_and_grad(lambda v: objective(unravel(v), data_args))(flat + 0.3)
    return np.asarray([float(value), *np.asarray(grad, dtype=float)])


@pytest.mark.parametrize("kind", ["phot", "spec", "joint"])
def test_the_mass_profiled_objective_is_the_same_in_both_units(kind):
    source = fixtures.fitter_of(kind)

    def fit():
        return Fitter(
            source.model,
            source.data,
            source.noise,
            data_type=source.data_type,
            approx=None,
            profile_mass=True,
        )

    plain = _objective(fit())
    with force_sed_unit_log10(SED_UNIT_LOG10_F32):
        forced = _objective(fit())
    _assert_same(forced, plain)


def test_the_public_photometry_keeps_its_unit():
    fitter = fixtures.fitter_of("phot")
    params = fixtures._reference_free(fitter.model)
    plain = np.asarray(fitter.model.predict_photometry(params))
    with force_sed_unit_log10(SED_UNIT_LOG10_F32):
        forced = np.asarray(fitter.model.predict_photometry(params))
    _assert_same(forced, plain)


#: The faint fixture: the SSP is dimmed to a flux near 1e-30 and the data are fainter still, so
#: the reference point sits about 1e6 sigma from data whose errors are near 1e-35.
SSP_DIMMING = 1e-19
DATA_DIMMING = 1e-5


def _faint_free_mass_fit(data=None, noise=None):
    """``[value, *gradient]`` of a free-mass photometry fit far from faint data, and its data."""
    bright = fixtures._small_ssp()
    faint = with_flux(bright, bright.ssp_flux * SSP_DIMMING)
    with mock.patch.object(fixtures, "_small_ssp", lambda: faint):
        source = fixtures.fitter_of("phot")
    if data is None:
        data = np.asarray(source.data, dtype=float) * DATA_DIMMING
        noise = np.asarray(source.noise, dtype=float) * DATA_DIMMING
    fitter = Fitter(
        source.model, data, noise, data_type="photometry", approx=None, profile_mass=False
    )
    context = InferenceContext.from_target(fitter)
    start, unravel = jax.flatten_util.ravel_pytree(context.initial_params(jax.random.PRNGKey(0)))
    # A stated point: the random start differs between the two precisions.
    point = jnp.asarray(np.linspace(-0.5, 0.5, start.size), start.dtype)
    objective, data_args = context.neg_log_posterior_fn, context.data_args
    value, grad = jax.value_and_grad(lambda v: objective(unravel(v), data_args))(point)
    assert grad.dtype == start.dtype
    return np.asarray([float(value), *np.asarray(grad, dtype=float)]), data, noise


def test_a_float32_free_mass_fit_far_from_faint_data_has_the_float64_gradient():
    """In erg/s/cm²/Hz ``residual / sigma**2`` overflows float32 here and the gradient is NaN."""
    reference, data, noise = _faint_free_mass_fit()
    assert np.max(np.abs(reference[1:])) > 1e6, "the point is not far from the data"
    with jax.enable_x64(False):
        single, _, _ = _faint_free_mass_fit(data, noise)
    np.testing.assert_allclose(single, reference, rtol=5e-4)

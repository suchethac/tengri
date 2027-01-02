# SPDX-License-Identifier: BSD-3-Clause
"""A ``declining_exp`` fit in latent mode starts from its own result (issue #4388).

In latent mode the spec holds the two Rosenblatt latents; the fit publishes the physical
``tau_gyr`` and ``age_frac`` next to them. ``init_from`` refused those published names as
unknown. Every form below goes through the public ``Fitter.run(..., init_from=...)``.
"""

from __future__ import annotations

import numpy as np
import pytest

jax = pytest.importorskip("jax")

from tengri import (
    DEFAULT,
    FREE,
    Fixed,
    ForwardModel,
    Observation,
    Photometry,
    SEDModel,
    Uniform,
    generate_mock,
)
from tengri.config.exceptions import ParameterError
from tengri.inference import Fitter

pytestmark = pytest.mark.regression_bug

KEY = jax.random.PRNGKey(3)
_TAU = "sfh_declining_exp_tau_gyr"
_FRAC = "sfh_declining_exp_age_frac"
_MASS = "sfh_declining_exp_log_total_mass"
_U_W = "sfh_declining_exp_u_w"
_U_AGE = "sfh_declining_exp_u_age"


@pytest.fixture(scope="module")
def fitter(ssp_data_fsps):
    """A photometry fit of a latent-mode ``declining_exp`` model."""
    sed = SEDModel.build(
        ssp_data=ssp_data_fsps,
        observation=Observation(
            photometry=Photometry.from_names(["sdss_g", "sdss_r", "sdss_i", "sdss_z"])
        ),
        approx=None,
        sfh={
            "type": "declining_exp",
            "all_params": FREE,
            "log_total_mass": Uniform(8, 12),
        },
        dust_attenuation={
            "type": "single_component",
            "law": "calzetti",
            "all_params": Fixed(DEFAULT),
        },
        met={"type": "delta", "logzsol": Fixed(-0.3)},
        neb={"type": "none"},
        redshift=Fixed(0.05),
    )
    assert _U_W in sed.spec.free_params, "the model must be in latent mode"
    mock = generate_mock(sed, sed.spec.sample(KEY), key=KEY, snr=30.0)
    return Fitter(
        ForwardModel.build(sed=sed),
        np.asarray(mock["flux_obs"]),
        np.asarray(mock["noise"]),
        approx=None,
    )


@pytest.fixture(scope="module")
def first(fitter):
    """The first MAP fit, the start of every restart below."""
    return fitter.run("map", key=KEY)


def _same_fit(a, b):
    for name in (_MASS, _TAU, _FRAC):
        assert float(a.params[name]) == pytest.approx(float(b.params[name]), rel=9e-3)


def test_init_from_the_result_object(fitter, first):
    _same_fit(first, fitter.run("map", key=KEY, init_from=first))


def test_init_from_dict_of_the_result_params(fitter, first):
    _same_fit(first, fitter.run("map", key=KEY, init_from=dict(first.params)))


def test_init_from_physical_names_only(fitter, first):
    start = {name: float(first.params[name]) for name in (_MASS, _TAU, _FRAC)}
    _same_fit(first, fitter.run("map", key=KEY, init_from=start))


@pytest.mark.parametrize("name", [_TAU, _FRAC])
def test_physical_start_outside_the_prior_is_refused(fitter, first, name):
    start = {n: float(first.params[n]) for n in (_MASS, _TAU, _FRAC)}
    start[name] = 1e3
    with pytest.raises(ParameterError, match="prior allows"):
        fitter.run("map", key=KEY, init_from=start)


def test_physical_start_at_the_prior_corners_is_finite(fitter, first):
    from tengri.components.stellar.sfh._latent_declining_exp import (
        LATENT_DECLINING_EXP_FRAC_BOUNDS as F,
        LATENT_DECLINING_EXP_TAU_BOUNDS as T,
    )

    for frac in F:
        for tau in T:
            start = {_MASS: float(first.params[_MASS]), _TAU: tau, _FRAC: frac}
            unbounded = fitter._unbounded_from_posterior(
                __import__(
                    "tengri.inference._sample_utils", fromlist=["_as_posterior_like"]
                )._as_posterior_like(fitter, start)
            )
            assert all(np.all(np.isfinite(np.asarray(v))) for v in unbounded.values())


@pytest.mark.parametrize("x64", [True, False], ids=["float64", "float32"])
def test_inverse_map_is_finite_on_the_closed_prior_box_and_round_trips(x64):
    """The inverse has no 0/0 at the two corners where age/tau is smallest and largest."""
    import jax.numpy as jnp

    from tengri.components.stellar.sfh._latent_declining_exp import (
        LATENT_DECLINING_EXP_FRAC_BOUNDS as F,
        LATENT_DECLINING_EXP_TAU_BOUNDS as T,
        age_tau_from_latents,
        latents_from_age_tau,
    )

    # float32 rounds w = age / tau, which is ill-conditioned at the corners: 5e-3 there.
    with jax.enable_x64(x64):
        for frac in F:
            for tau in T:
                u_w, u_age = latents_from_age_tau(
                    jnp.asarray(frac), jnp.asarray(tau), F[0], F[1], T[0], T[1]
                )
                assert bool(jnp.isfinite(u_w)) and bool(jnp.isfinite(u_age)), (frac, tau)
                assert 0.0 <= float(u_w) <= 1.0 and 0.0 <= float(u_age) <= 1.0
                age, back_tau, _ = age_tau_from_latents(u_w, u_age, F[0], F[1], T[0], T[1])
                assert float(age) == pytest.approx(frac, rel=5e-3 if not x64 else 1e-9)
                assert float(back_tau) == pytest.approx(tau, rel=5e-3 if not x64 else 1e-9)


@pytest.fixture(scope="module")
def fitter_free_z(ssp_data_fsps):
    """A latent-mode model with a free redshift, so a physical-only start has a free axis."""
    sed = SEDModel.build(
        ssp_data=ssp_data_fsps,
        observation=Observation(
            photometry=Photometry.from_names(["sdss_g", "sdss_r", "sdss_i", "sdss_z"])
        ),
        approx=None,
        sfh={"type": "declining_exp", "all_params": FREE, "log_total_mass": Uniform(8, 12)},
        dust_attenuation={
            "type": "single_component",
            "law": "calzetti",
            "all_params": Fixed(DEFAULT),
        },
        met={"type": "delta", "logzsol": Fixed(-0.3)},
        neb={"type": "none"},
        redshift=Uniform(0.05, 0.3),
    )
    assert _U_W in sed.spec.free_params and "redshift" in sed.spec.free_params
    mock = generate_mock(sed, sed.spec.sample(KEY), key=KEY, snr=30.0)
    return Fitter(
        ForwardModel.build(sed=sed),
        np.asarray(mock["flux_obs"]),
        np.asarray(mock["noise"]),
        approx=None,
    )


@pytest.mark.parametrize("given,missing", [(_TAU, _FRAC), (_FRAC, _TAU)])
def test_one_physical_name_beside_another_free_parameter_is_refused_by_name(
    fitter_free_z, given, missing
):
    """The pair is one draw: one physical name would be dropped silently, so it is refused."""
    start = {"redshift": 0.1, given: 1.0 if given == _TAU else 0.5}
    with pytest.raises(ParameterError, match=missing):
        fitter_free_z.run("map", key=KEY, init_from=start)


@pytest.mark.parametrize("given,missing", [(_TAU, _FRAC), (_FRAC, _TAU)])
def test_one_physical_name_beside_the_latents_is_refused_by_name(fitter_free_z, given, missing):
    """The latents do not make half the physical pair meaningful: refuse it, name the partner."""
    start = {"redshift": 0.1, _U_W: 0.3, _U_AGE: 0.7, given: 1.0 if given == _TAU else 0.5}
    with pytest.raises(ParameterError, match=missing):
        fitter_free_z.run("map", key=KEY, init_from=start)


@pytest.mark.parametrize("given,missing", [(_TAU, _FRAC), (_FRAC, _TAU)])
def test_one_physical_name_alone_is_refused_by_name(fitter, given, missing):
    """Alone, it names the missing partner, not the generic 'names no free parameter'."""
    with pytest.raises(ParameterError, match=missing):
        fitter.run("map", key=KEY, init_from={given: 1.0 if given == _TAU else 0.5})

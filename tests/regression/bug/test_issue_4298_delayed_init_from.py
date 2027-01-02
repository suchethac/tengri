# SPDX-License-Identifier: BSD-3-Clause
"""A ``delayed`` fit in latent mode starts from its own result (#4298, #4299).

In latent mode the spec holds the two Rosenblatt latents; the fit publishes the physical
``tau_gyr`` and ``age_frac`` next to them. ``init_from`` refused those published names as
unknown. The restart and refusal tests go through the public ``Fitter.run(..., init_from=...)``;
the corner test calls the conversion that ``run`` applies to ``init_from``, and the round-trip
test calls the two age/tau maps directly.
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
from tengri.inference._sample_utils import _as_posterior_like

pytestmark = pytest.mark.regression_bug

KEY = jax.random.PRNGKey(3)
_TAU = "sfh_delayed_tau_gyr"
_FRAC = "sfh_delayed_age_frac"
_MASS = "sfh_delayed_log_total_mass"
_U_W = "sfh_delayed_u_w"
_U_AGE = "sfh_delayed_u_age"


@pytest.fixture(scope="module")
def fitter(ssp_data_fsps):
    """A photometry fit of a latent-mode ``delayed`` model."""
    sed = SEDModel.build(
        ssp_data=ssp_data_fsps,
        observation=Observation(
            photometry=Photometry.from_names(["sdss_g", "sdss_r", "sdss_i", "sdss_z"])
        ),
        approx=None,
        sfh={
            "type": "delayed",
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


def _delayed_bounds():
    """``((f0, f1), (t0, t1))``, the Uniform bounds of ``age_frac`` and ``tau_gyr``."""
    from tengri.components.stellar.sfh.registry import _AGE_FRAC_PRIORS, _DELAYED_TAU_PRIOR

    prior = _AGE_FRAC_PRIORS[_FRAC]
    return (
        (float(prior.lo), float(prior.hi)),
        (float(_DELAYED_TAU_PRIOR.lo), float(_DELAYED_TAU_PRIOR.hi)),
    )


def _expected_latents(frac, tau):
    """The latents of ``(frac, tau)``, by quadrature of the prior, not by the code under test.

    ``u_w`` is the prior probability of ``age / tau <= frac / tau``. ``u_age`` is the CDF of the
    age at that ratio, whose density is proportional to the age. Where the age interval at that
    ratio is a single point (two corners of the box) the midpoint 0.5 is the convention.
    """
    (f0, f1), (t0, t1) = _delayed_bounds()
    w = frac / tau
    n = 200_000
    age = f0 + (f1 - f0) * (np.arange(n) + 0.5) / n
    u_w = np.mean(np.clip(t1 - age / w, 0.0, t1 - t0)) / (t1 - t0)
    lo, hi = max(f0, t0 * w), min(f1, t1 * w)
    u_age = 0.5 if hi - lo <= 1e-9 else (frac**2 - lo**2) / (hi**2 - lo**2)
    return float(u_w), float(u_age)


def _assert_fit_starts_at(fitter, init_from, given):
    """A MAP run with a zero learning rate returns its starting latents: check them.

    The total mass is not compared: this fit solves it from the data (profiled mass), so it is
    not one of the sampled axes and its starting value is not used.
    """
    assert _MASS not in fitter._free_names
    at_start = fitter.run(
        "map", key=KEY, init_from=init_from, optimizer="adam", learning_rate=0.0, n_steps=1
    )
    u_w, u_age = _expected_latents(float(given[_FRAC]), float(given[_TAU]))
    assert float(at_start.params[_U_W]) == pytest.approx(u_w, abs=1e-6)
    assert float(at_start.params[_U_AGE]) == pytest.approx(u_age, abs=1e-6)


def test_init_from_the_result_object(fitter, first):
    _assert_fit_starts_at(fitter, first, first.params)
    _same_fit(first, fitter.run("map", key=KEY, init_from=first))


def test_init_from_dict_of_the_result_params(fitter, first):
    _assert_fit_starts_at(fitter, dict(first.params), first.params)
    _same_fit(first, fitter.run("map", key=KEY, init_from=dict(first.params)))


def test_init_from_physical_names_only(fitter, first):
    start = {name: float(first.params[name]) for name in (_MASS, _TAU, _FRAC)}
    _assert_fit_starts_at(fitter, start, start)
    _same_fit(first, fitter.run("map", key=KEY, init_from=start))


def test_fit_starts_at_physical_values_away_from_the_result(fitter):
    """A start that neither the default start nor the first fit would give."""
    (f0, f1), (t0, t1) = _delayed_bounds()
    start = {_MASS: 8.7, _TAU: t0 + 0.8 * (t1 - t0), _FRAC: f0 + 0.2 * (f1 - f0)}
    _assert_fit_starts_at(fitter, start, start)


@pytest.mark.parametrize("name", [_TAU, _FRAC])
def test_physical_start_outside_the_prior_is_refused(fitter, first, name):
    start = {n: float(first.params[n]) for n in (_MASS, _TAU, _FRAC)}
    start[name] = 1e3
    with pytest.raises(ParameterError, match="prior allows"):
        fitter.run("map", key=KEY, init_from=start)


def test_physical_start_at_the_prior_corners_gives_its_latents(fitter, first):
    F, T = _delayed_bounds()

    for frac in F:
        for tau in T:
            start = {_MASS: float(first.params[_MASS]), _TAU: tau, _FRAC: frac}
            unbounded = fitter._unbounded_from_posterior(_as_posterior_like(fitter, start))
            assert all(np.all(np.isfinite(np.asarray(v))) for v in unbounded.values())
            for name, expected in zip((_U_W, _U_AGE), _expected_latents(frac, tau)):
                got = fitter.spec.get_distribution(name).unstandardize(unbounded[name])
                assert float(got) == pytest.approx(expected, abs=1e-6), (name, frac, tau)


@pytest.mark.parametrize("x64", [True, False], ids=["float64", "float32"])
def test_inverse_map_is_finite_on_the_closed_prior_box_and_round_trips(x64):
    """The inverse has no 0/0 at the two corners where age/tau is smallest and largest."""
    import jax.numpy as jnp

    from tengri.components.stellar.sfh._age_tau_rosenblatt import (
        age_tau_from_latents,
        latents_from_age_tau,
    )
    from tengri.components.stellar.sfh.registry import _AGE_FRAC_PRIORS, _DELAYED_TAU_PRIOR

    prior = _AGE_FRAC_PRIORS["sfh_delayed_age_frac"]
    F = (float(prior.lo), float(prior.hi))
    T = (float(_DELAYED_TAU_PRIOR.lo), float(_DELAYED_TAU_PRIOR.hi))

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
    """A latent-mode delayed model with a free redshift (a free axis beside the physical pair)."""
    sed = SEDModel.build(
        ssp_data=ssp_data_fsps,
        observation=Observation(
            photometry=Photometry.from_names(["sdss_g", "sdss_r", "sdss_i", "sdss_z"])
        ),
        approx=None,
        sfh={"type": "delayed", "all_params": FREE, "log_total_mass": Uniform(8, 12)},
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


_PARTIAL = [(_TAU, _FRAC, 1.0), (_FRAC, _TAU, 0.5)]


@pytest.mark.parametrize("given,missing,value", _PARTIAL)
def test_one_physical_name_alone_is_refused_by_name(fitter, given, missing, value):
    with pytest.raises(ParameterError, match=rf"missing \['{missing}'\]"):
        fitter.run("map", key=KEY, init_from={given: value})


@pytest.mark.parametrize("given,missing,value", _PARTIAL)
def test_one_physical_name_beside_a_free_parameter_is_refused_by_name(
    fitter_free_z, given, missing, value
):
    with pytest.raises(ParameterError, match=rf"missing \['{missing}'\]"):
        fitter_free_z.run("map", key=KEY, init_from={"redshift": 0.1, given: value})


@pytest.mark.parametrize("given,missing,value", _PARTIAL)
def test_one_physical_name_beside_the_latents_is_refused_by_name(
    fitter_free_z, given, missing, value
):
    start = {"redshift": 0.1, _U_W: 0.3, _U_AGE: 0.7, given: value}
    with pytest.raises(ParameterError, match=rf"missing \['{missing}'\]"):
        fitter_free_z.run("map", key=KEY, init_from=start)

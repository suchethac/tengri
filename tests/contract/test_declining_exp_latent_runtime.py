# SPDX-License-Identifier: BSD-3-Clause
"""Latent ``declining_exp`` mode at predict time: physical values first (#3871).

In latent mode the spec holds the two Rosenblatt latents instead of ``tau_gyr`` and
``age_frac``. The physical names stay valid runtime keys: a dict that carries them is
used as given, and the latents map forward only when the physical pair is absent.
"""

from __future__ import annotations

import warnings
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import pytest

from tengri import DEFAULT, FREE, Fixed, SEDModel, Uniform
from tengri.components.stellar.sfh._latent_declining_exp import (
    LATENT_DECLINING_EXP_FRAC_BOUNDS,
    LATENT_DECLINING_EXP_TAU_BOUNDS,
    declining_exp_from_latents,
)
from tengri.cosmology import age_at_z
from tengri.parameters import parse_groups

pytestmark = pytest.mark.contract

_Z = 0.05
_LOG_MASS = 10.0
_U_W = "sfh_declining_exp_u_w"
_U_AGE = "sfh_declining_exp_u_age"
_TAU = "sfh_declining_exp_tau_gyr"
_FRAC = "sfh_declining_exp_age_frac"
_MASS = "sfh_declining_exp_log_total_mass"


@pytest.fixture(scope="module")
def latent_model(ssp_data_fsps):
    """A declining_exp model with tau and age free, so latent mode is ON."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return SEDModel.build(
            ssp_data=ssp_data_fsps,
            neb={"type": "none"},
            sfh={"type": "declining_exp", "all_params": FREE, "log_total_mass": Fixed(_LOG_MASS)},
            redshift=Fixed(_Z),
        )


def _physical_from(uw, ua):
    """The physical ``(tau_gyr, age_frac)`` the latents stand for at the model redshift."""
    _, tau, frac = declining_exp_from_latents(
        uw,
        ua,
        age_at_z(_Z),
        LATENT_DECLINING_EXP_FRAC_BOUNDS,
        LATENT_DECLINING_EXP_TAU_BOUNDS,
    )
    return float(tau), float(frac)


def _sed_sum(model, params):
    return float(jnp.sum(model.predict(params).rest_sed()))


def test_latent_mode_is_on(latent_model):
    assert _U_W in latent_model.spec.free_params
    assert _U_AGE in latent_model.spec.free_params
    assert _TAU not in latent_model.spec.free_params
    assert _FRAC not in latent_model.spec.free_params


def test_latent_only_physical_only_and_both_predict_the_same(latent_model):
    uw, ua = 0.3, 0.8
    tau, frac = _physical_from(uw, ua)
    latent = {_U_W: uw, _U_AGE: ua}
    physical = {_TAU: tau, _FRAC: frac}
    both = {**latent, **physical}
    ref = latent_model.predict(physical).rest_sed()
    assert jnp.array_equal(latent_model.predict(latent).rest_sed(), ref)
    assert jnp.array_equal(latent_model.predict(both).rest_sed(), ref)


def test_editing_physical_tau_changes_the_prediction(latent_model):
    uw, ua = 0.3, 0.8
    tau, frac = _physical_from(uw, ua)
    base = {_TAU: tau, _FRAC: frac}
    edited = {**base, _TAU: 4.0 * tau}
    assert _sed_sum(latent_model, base) != _sed_sum(latent_model, edited)


def test_posterior_style_dict_with_physical_edit_is_used(latent_model):
    """Both names present: the physical tau wins over the latent it was derived from."""
    uw, ua = 0.3, 0.8
    tau, frac = _physical_from(uw, ua)
    mixed = {_U_W: uw, _U_AGE: ua, _TAU: 4.0 * tau, _FRAC: frac}
    physical_only = {_TAU: 4.0 * tau, _FRAC: frac}
    assert jnp.array_equal(
        latent_model.predict(mixed).rest_sed(),
        latent_model.predict(physical_only).rest_sed(),
    )


def test_latents_only_use_their_own_tau_not_the_registry_default(latent_model):
    uw, ua = 0.3, 0.8
    tau, frac = _physical_from(uw, ua)
    assert abs(tau - 2.0) > 0.5  # the registry default is 2.0; the test must not hit it
    latent = {_U_W: uw, _U_AGE: ua}
    physical = {_TAU: tau, _FRAC: frac}
    default_tau = {_TAU: 2.0, _FRAC: frac}
    assert _sed_sum(latent_model, latent) == _sed_sum(latent_model, physical)
    assert _sed_sum(latent_model, latent) != _sed_sum(latent_model, default_tau)


def test_missing_latents_and_physical_refuse_instead_of_defaulting(latent_model):
    from tengri.config.exceptions import MissingParameterError

    with pytest.raises(MissingParameterError):
        latent_model.predict({})


def test_half_physical_pair_next_to_latents_is_refused(latent_model):
    from tengri.config.exceptions import ConfigError

    with pytest.raises(ConfigError):
        latent_model.predict({_U_W: 0.3, _U_AGE: 0.8, _TAU: 2.0}).rest_sed()


def test_predict_with_spec_sample_runs_in_latent_mode(latent_model):
    s = latent_model.spec.sample(jax.random.PRNGKey(0))
    assert _U_W in s and _U_AGE in s
    assert jnp.all(jnp.isfinite(latent_model.predict(s).rest_sed()))


# ── Mode decision matrix ───────────────────────────────────────────────

_TAU_CHOICES = {
    "absent": None,
    "free": FREE,
    "uniform_default": Uniform(0.1, 10.0),
    "fixed": Fixed(2.0),
}
_AGE_CHOICES = {
    "absent": None,
    "free": FREE,
    "uniform_default": Uniform(0.1, 0.9),
    "fixed": Fixed(DEFAULT),
}


def _expected_on(all_params, tau, age):
    """ON iff both are free by the wildcard or by name, with the library default prior."""
    tau_free = tau == "free" or (tau == "absent" and all_params == "FREE")
    age_free = age == "free" or (age == "absent" and all_params == "FREE")
    return tau_free and age_free


@pytest.mark.parametrize("all_params", ["none", "FREE"])
@pytest.mark.parametrize("tau", list(_TAU_CHOICES))
@pytest.mark.parametrize("age", list(_AGE_CHOICES))
def test_mode_decision_matrix(all_params, tau, age):
    sfh = {"type": "declining_exp"}
    if all_params == "FREE":
        sfh["all_params"] = FREE
    if _TAU_CHOICES[tau] is not None:
        sfh["tau_gyr"] = _TAU_CHOICES[tau]
    if _AGE_CHOICES[age] is not None:
        sfh["age_frac"] = _AGE_CHOICES[age]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        spec = parse_groups(sfh=sfh, redshift=_Z)
    on = _U_W in spec.free_params
    assert on == _expected_on(all_params, tau, age)
    if on:
        assert _TAU not in spec.free_params and _FRAC not in spec.free_params
    else:
        assert _U_W not in spec._distributions and _U_AGE not in spec._distributions


def test_latent_only_fit_compiles_once(latent_model):
    """A fit passes only the latents, so the jitted program traces once for any draw.

    The three dict shapes (latent-only, physical-only, both-present) have different key
    sets, so JAX traces each as its own pytree: that is expected and not asserted away.
    The fit path only ever feeds latents, which is what this test pins.
    """
    traces = []

    def program(p):
        traces.append(1)
        return latent_model.predict_state(p).sed_intrinsic

    jitted = jax.jit(program)
    for uw, ua in [(0.1, 0.2), (0.6, 0.9), (0.95, 0.05)]:
        jitted({_U_W: jnp.asarray(uw), _U_AGE: jnp.asarray(ua)})
    assert len(traces) == 1


def _publish(model, unbounded):
    """Run the real ``Fitter._to_physical`` on a bare stand-in carrying the spec."""
    from types import SimpleNamespace

    from tengri.inference.fitter import Fitter

    stub = SimpleNamespace(spec=model.spec, _free_names=list(model.spec.free_params))
    return Fitter._to_physical(stub, unbounded)


def test_posterior_params_carry_the_published_physical_pair(latent_model):
    uw, ua = 0.3, 0.8
    unbounded = {
        name: latent_model.spec.get_distribution(name).standardize(jnp.asarray(value))
        for name, value in ((_U_W, uw), (_U_AGE, ua))
    }
    out = _publish(latent_model, unbounded)
    tau, frac = _physical_from(uw, ua)
    assert float(out[_TAU]) == pytest.approx(tau, rel=1e-12)
    assert float(out[_FRAC]) == pytest.approx(frac, rel=1e-12)
    assert jnp.array_equal(
        latent_model.predict(out).rest_sed(),
        latent_model.predict({_U_W: uw, _U_AGE: ua}).rest_sed(),
    )


def test_published_pair_is_redshift_independent_per_draw():
    """The map works in age-fraction units, so the pair does not depend on the draw's z.

    The per-draw redshift still enters through ``age_at_z`` (the Gyr age), but the ratio
    cancels: the published ``age_frac`` and ``tau_gyr`` are the same at z = 0.05 and z = 2.
    """
    from tengri.components.stellar.sfh._latent_declining_exp import (
        publish_physical_from_latents,
    )

    params = {_U_W: jnp.asarray([0.3, 0.3]), _U_AGE: jnp.asarray([0.8, 0.8])}
    out = publish_physical_from_latents(params, jnp.asarray([0.05, 2.0]))
    _, tau_ref, frac_ref = declining_exp_from_latents(
        0.3, 0.8, age_at_z(0.05), LATENT_DECLINING_EXP_FRAC_BOUNDS, LATENT_DECLINING_EXP_TAU_BOUNDS
    )
    assert jnp.allclose(out[_FRAC], float(frac_ref), rtol=1e-12)
    assert jnp.allclose(out[_TAU], float(tau_ref), rtol=1e-12)


def test_batched_spectroscopy_publishes_the_physical_pair(latent_model):
    """The batched spectroscopy draws carry the physical pair, not only the latents (#3871)."""
    from tengri.inference.batched_spectro import _to_physical as batched_to_physical

    uw = jnp.asarray([0.3, 0.9])
    ua = jnp.asarray([0.8, 0.1])
    batch = {}
    for name, value in ((_U_W, uw), (_U_AGE, ua)):
        batch[name] = latent_model.spec.get_distribution(name).standardize(value)
    stub = SimpleNamespace(
        spec=latent_model.spec,
        observation=SimpleNamespace(
            spectroscopy=SimpleNamespace(cal_scale_prior=None),
            line_treatment=SimpleNamespace(mode="off"),
        ),
    )
    out = batched_to_physical(stub, batch)
    for i in range(2):
        tau, frac = _physical_from(float(uw[i]), float(ua[i]))
        assert float(out[_TAU][i]) == pytest.approx(tau, rel=1e-10)
        assert float(out[_FRAC][i]) == pytest.approx(frac, rel=1e-10)


def test_population_style_per_galaxy_draws_carry_the_pair(latent_model):
    """Per-galaxy draws (population and hierarchical) get the pair from the one helper (#3871)."""
    from tengri.components.stellar.sfh._latent_declining_exp import (
        with_physical_declining_exp,
    )

    uw = jnp.asarray([0.2, 0.7, 0.9])
    ua = jnp.asarray([0.4, 0.5, 0.1])
    out = with_physical_declining_exp({_U_W: uw, _U_AGE: ua}, latent_model.spec)
    for i in range(3):
        tau, frac = _physical_from(float(uw[i]), float(ua[i]))
        assert float(out[_TAU][i]) == pytest.approx(tau, rel=1e-10)
        assert float(out[_FRAC][i]) == pytest.approx(frac, rel=1e-10)
    assert with_physical_declining_exp({_MASS: 10.0}, latent_model.spec) == {_MASS: 10.0}


def test_every_physical_publish_site_uses_the_shared_helper():
    """Enumerate the publish sites: each per-draw and per-galaxy builder calls the helper.

    Structural: it reads the source of the publish sites and asserts the helper is called
    where a per-galaxy or per-draw dict of physical values is built. A new site that builds
    ``individual_samples`` or ``_to_physical`` without the helper fails here.
    """
    import pathlib

    root = pathlib.Path(__file__).resolve().parents[2] / "src" / "tengri"
    helper = "with_physical_declining_exp("
    hier = (root / "inference" / "hierarchical.py").read_text()
    assert hier.count("individual_samples.append(gal_samples)") == hier.count(helper), (
        "a per-galaxy publish site in hierarchical.py skips the shared helper"
    )
    fitter = (root / "inference" / "fitter.py").read_text()
    assert helper in fitter, "Fitter._to_physical does not use the shared helper"
    batched = (root / "inference" / "batched_spectro.py").read_text()
    assert helper in batched, "batched _to_physical does not use the shared helper"


def test_off_model_refuses_latent_keys_at_predict_time():
    """An OFF model given a latent-fit dict must refuse, not use the default tau and age."""
    from tengri.config.exceptions import TengriError

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        off = parse_groups(sfh={"type": "declining_exp"}, redshift=_Z)
    assert _U_W not in off.free_params and _U_W not in off._distributions
    from tengri.parameters.translate import get_internal_params

    param_map = {
        "sfh_declining_exp_tau_gyr": ("tau", 1e9, 0.0),
        "sfh_declining_exp_age_frac": ("sfh_declining_exp_age_frac", 1.0, 0.0),
        _U_W: (_U_W, 1.0, 0.0),
        _U_AGE: (_U_AGE, 1.0, 0.0),
    }
    with pytest.raises(TengriError, match="latent"):
        get_internal_params(
            {_U_W: 0.3, _U_AGE: 0.8}, param_map, off, False, strict_unknown_params=True
        )


def _real_to_physical_free_z(sfh, free_z_bounds=(0.01, 0.2)):
    """Run the real ``Fitter._to_physical`` on a spec with a free redshift."""
    from types import SimpleNamespace

    from tengri.inference.fitter import Fitter

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        spec = parse_groups(sfh=sfh, redshift=Uniform(*free_z_bounds))
    assert "redshift" in spec.free_params
    stub = SimpleNamespace(spec=spec, _free_names=list(spec.free_params))
    unbounded = {
        name: spec.get_distribution(name).standardize(jnp.asarray(_test_value(name, spec)))
        for name in spec.free_params
    }
    return Fitter._to_physical(stub, unbounded), spec


def _test_value(name, spec):
    """A value inside each free prior, for building an unbounded point."""
    dist = spec.get_distribution(name)
    lo, hi = dist.bounds
    return 0.5 * (float(lo) + float(hi))


def test_real_fitter_free_redshift_latent_spec_publishes_the_pair():
    out, _ = _real_to_physical_free_z({"type": "declining_exp", "all_params": FREE})
    assert "redshift" in out
    assert _TAU in out and _FRAC in out
    uw = float(out[_U_W])
    ua = float(out[_U_AGE])
    tau, frac = _physical_from(uw, ua)
    assert float(out[_TAU]) == pytest.approx(tau, rel=1e-10)
    assert float(out[_FRAC]) == pytest.approx(frac, rel=1e-10)


def test_real_fitter_free_redshift_non_latent_spec_does_not_fail():
    """A non-declining_exp spec with a free redshift publishes its draws unchanged (#3871)."""
    out, _ = _real_to_physical_free_z({"type": "dpl", "all_params": FREE})
    assert "redshift" in out
    assert _TAU not in out and _U_W not in out


def test_flat_target_to_physical_publishes_the_pair(latent_model):
    """``LatentLayout.to_physical`` (the flat-target seam) carries the physical pair (#3871)."""
    from tengri.components.stellar.sfh._latent_declining_exp import physical_params_from_latents
    from tengri.inference._hierarchical_flat import _physical_map
    from tengri.inference.sampling.target import LatentBlock, LatentLayout

    spec = latent_model.spec
    names = (_U_W, _U_AGE)
    layout = LatentLayout(tuple(LatentBlock("gal", n, (3,)) for n in names))
    standardized = {
        _U_W: jnp.asarray([-0.5, 0.2, 1.0]),
        _U_AGE: jnp.asarray([0.3, -1.0, 0.1]),
    }
    flat = layout.ravel({"gal": standardized})
    out = layout.to_physical(flat, _physical_map(spec, names), spec=spec)
    expected = physical_params_from_latents({n: out[n] for n in names}, age_at_z(_Z))
    for key in (_TAU, _FRAC):
        assert key in out
        assert out[key].shape == (3,)
        assert jnp.allclose(out[key], expected[key], rtol=1e-12)
    # without a spec the call is unchanged: latents only
    assert _TAU not in layout.to_physical(flat, _physical_map(spec, names))

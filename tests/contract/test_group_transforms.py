# SPDX-License-Identifier: BSD-3-Clause
"""Contract for the synthetic group transforms (toy, toy2): apply, invert, log_det refusal.

The toy map (toy_u1, toy_u2) -> (toy_x, toy_y) with x = lo + (hi-lo)*u1, y = x*u2
pushes the Uniform(0,1) latent prior forward to x ~ Uniform[lo, hi], y/x ~ Uniform[0,1]
exactly, so it declares log_det=None. The toy2 map (v1, v2) -> (a=exp(v1), b=v2) declares a
log-determinant, which no prior term reads, so building it must raise.
"""

from __future__ import annotations

from collections.abc import Mapping

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri.config.exceptions import ConfigError
from tengri.parameters.group_transforms import (
    GroupTransform,
    TransformContext,
    apply_group_transforms,
    invert_group_transforms,
)
from tests.contract import _group_transform_checks as checks

pytestmark = pytest.mark.contract

LO, HI = 0.5, 2.0
CTX = TransformContext(age_universe_gyr=13.7)


def _toy_forward(latents: Mapping, ctx: TransformContext) -> dict:
    u1 = latents["toy_u1"]
    u2 = latents["toy_u2"]
    x = LO + (HI - LO) * u1
    return {"toy_x": x, "toy_y": x * u2}


def _toy_inverse(physical: Mapping, ctx: TransformContext) -> dict:
    x = physical["toy_x"]
    y = physical["toy_y"]
    return {"toy_u1": (x - LO) / (HI - LO), "toy_u2": y / x}


TOY = GroupTransform(
    family="toy",
    name="toy",
    latent_names=("toy_u1", "toy_u2"),
    physical_names=("toy_x", "toy_y"),
    forward=_toy_forward,
    inverse=_toy_inverse,
    log_det=None,
)


def _toy2_forward(latents: Mapping, ctx: TransformContext) -> dict:
    return {"a": jnp.exp(latents["v1"]), "b": latents["v2"]}


def _toy2_inverse(physical: Mapping, ctx: TransformContext) -> dict:
    return {"v1": jnp.log(physical["a"]), "v2": physical["b"]}


def _toy2_log_det(latents: Mapping, ctx: TransformContext):
    return latents["v1"]


def _build_toy2():
    return GroupTransform(
        family="toy",
        name="toy2",
        latent_names=("v1", "v2"),
        physical_names=("a", "b"),
        forward=_toy2_forward,
        inverse=_toy2_inverse,
        log_det=_toy2_log_det,
    )


def _cdf_x(t):
    t = np.asarray(t, dtype=float)
    out = np.zeros_like(t)
    mid = (t > LO) & (t < HI)
    out[mid] = (t[mid] - LO) / (HI - LO)
    out[t >= HI] = 1.0
    return out


def _cdf_y(t):
    """CDF of y = x*U with x ~ Uniform[lo, hi], U ~ Uniform[0,1], closed form."""
    t = np.asarray(t, dtype=float)
    out = np.zeros_like(t)
    low = (t > 0.0) & (t <= LO)
    out[low] = t[low] * np.log(HI / LO) / (HI - LO)
    mid = (t > LO) & (t < HI)
    out[mid] = (t[mid] - LO + t[mid] * np.log(HI / t[mid])) / (HI - LO)
    out[t >= HI] = 1.0
    return out


def _toy_sampler(key, n):
    u = jax.random.uniform(key, (n, 2))
    return {"toy_u1": u[:, 0], "toy_u2": u[:, 1]}


def test_toy_round_trip_float64_and_float32():
    """forward/inverse round trip for toy in float64 and float32 via the helper."""
    checks.assert_round_trip(TOY, CTX, _toy_sampler)


def test_toy_exact_pushforward():
    """toy pushforward matches the Uniform[lo,hi] CDF of toy_x and the closed-form CDF of toy_y."""
    checks.assert_exact_pushforward(
        TOY,
        CTX,
        jax.random.PRNGKey(7),
        {"toy_x": _cdf_x, "toy_y": _cdf_y},
        n=20000,
    )


def test_declaring_a_log_det_is_refused_until_the_prior_term_reads_it():
    """A log-determinant that no prior term reads would sample the wrong prior: refuse it."""
    with pytest.raises(NotImplementedError, match="log-determinant"):
        _build_toy2()


def test_apply_latents_only_adds_physical_keeps_originals_does_not_mutate():
    """Latents only: physical names added, latents kept, input dict untouched."""
    params = {"toy_u1": 0.3, "toy_u2": 0.7, "unrelated": 1.5}
    before = dict(params)
    out = apply_group_transforms(params, [TOY], CTX)
    assert out is not params
    assert params == before
    assert set(params) == {"toy_u1", "toy_u2", "unrelated"}
    assert out["toy_u1"] == 0.3 and out["toy_u2"] == 0.7 and out["unrelated"] == 1.5
    np.testing.assert_allclose(out["toy_x"], LO + (HI - LO) * 0.3, rtol=1e-12)
    np.testing.assert_allclose(out["toy_y"], (LO + (HI - LO) * 0.3) * 0.7, rtol=1e-12)


def test_apply_both_physical_returned_unchanged():
    """Both physical names given: values returned unchanged, latents ignored."""
    params = {"toy_u1": 0.3, "toy_u2": 0.7, "toy_x": 9.9, "toy_y": 8.8}
    out = apply_group_transforms(params, [TOY], CTX)
    assert out["toy_x"] == 9.9
    assert out["toy_y"] == 8.8


def test_apply_physical_without_latents_unchanged():
    """Physical names given without latents: the group is skipped, params unchanged."""
    params = {"toy_x": 1.0, "toy_y": 0.5}
    out = apply_group_transforms(params, [TOY], CTX)
    assert out == params and set(out) == {"toy_x", "toy_y"}


def test_apply_exactly_one_physical_raises_config_error():
    """Exactly one physical name next to the latents raises ConfigError."""
    params = {"toy_u1": 0.3, "toy_u2": 0.7, "toy_x": 1.0}
    with pytest.raises(ConfigError):
        apply_group_transforms(params, [TOY], CTX)


def test_apply_latents_absent_params_unchanged():
    """No latent names of the transform: params returned unchanged (copy)."""
    params = {"other": 1.0, "toy_x": 1.0}
    out = apply_group_transforms(params, [TOY], CTX)
    assert out == params


def test_invert_adds_latents_from_physical():
    """Physical names given: the missing latents are added by the inverse map."""
    params = {"toy_x": 1.0, "toy_y": 0.5, "kept": 2.0}
    out = invert_group_transforms(params, [TOY], CTX)
    np.testing.assert_allclose(out["toy_u1"], (1.0 - LO) / (HI - LO), rtol=1e-12)
    np.testing.assert_allclose(out["toy_u2"], 0.5 / 1.0, rtol=1e-12)
    assert out["kept"] == 2.0
    assert "toy_x" in out and "toy_y" in out


def test_invert_keeps_existing_latents():
    """All latents already present: the transform is skipped and they stay unchanged."""
    params = {"toy_x": 1.0, "toy_y": 0.5, "toy_u1": 9.0, "toy_u2": 8.0}
    out = invert_group_transforms(params, [TOY], CTX)
    assert out["toy_u1"] == 9.0
    assert out["toy_u2"] == 8.0


def test_invert_physical_absent_params_unchanged():
    """Physical names absent: nothing added, params unchanged."""
    params = {"other": 1.0}
    out = invert_group_transforms(params, [TOY], CTX)
    assert out == params


def test_latents_from_physical_inverts_the_declining_exp_publish():
    """A dict with only the physical pair gets the latents that publish back to it."""
    import jax.numpy as jnp
    import pytest

    from tengri.parameters.group_transforms import latents_from_physical, publish_physical

    latents = {"sfh_declining_exp_u_w": 0.3, "sfh_declining_exp_u_age": 0.8, "redshift": 0.05}
    published = publish_physical(latents, spec=None)
    physical = {
        "sfh_declining_exp_tau_gyr": published["sfh_declining_exp_tau_gyr"],
        "sfh_declining_exp_age_frac": published["sfh_declining_exp_age_frac"],
        "redshift": 0.05,
    }
    back = latents_from_physical(physical, spec=None)
    assert float(back["sfh_declining_exp_u_w"]) == pytest.approx(0.3, rel=1e-9)
    assert float(back["sfh_declining_exp_u_age"]) == pytest.approx(0.8, rel=1e-9)
    assert jnp.all(jnp.isfinite(jnp.asarray(list(back.values()), dtype=float)))


def _declining_transform():
    from tengri.components.stellar.sfh.registry import _DECLINING_EXP_AGE_TAU_TRANSFORM

    return _DECLINING_EXP_AGE_TAU_TRANSFORM


@pytest.mark.parametrize("x64", [True, False], ids=["float64", "float32"])
def test_inverse_is_finite_on_the_closed_prior_box(x64):
    """The corners of the physical prior box invert to finite latents in [0, 1], both dtypes."""
    transform = _declining_transform()
    tau_bounds, frac_bounds = transform.physical_bounds
    tau_name, frac_name = transform.physical_names
    with jax.enable_x64(x64):
        for tau in tau_bounds:
            for frac in frac_bounds:
                out = transform.inverse(
                    {tau_name: jnp.asarray(tau), frac_name: jnp.asarray(frac)}, CTX
                )
                for value in out.values():
                    assert bool(jnp.isfinite(value)), (tau, frac)
                    assert 0.0 <= float(value) <= 1.0
                back = transform.forward(out, TransformContext(10.0))
                rel = 5e-3 if not x64 else 1e-9
                assert float(back[tau_name]) == pytest.approx(tau, rel=rel)
                assert float(back[frac_name]) == pytest.approx(frac, rel=rel)


@pytest.mark.parametrize("which", [0, 1])
def test_latents_from_physical_refuses_a_value_outside_the_prior(which):
    """An out-of-prior physical start is refused, never clipped silently onto the edge."""
    from tengri.config.exceptions import ParameterError
    from tengri.parameters.group_transforms import latents_from_physical

    transform = _declining_transform()
    tau_bounds, frac_bounds = transform.physical_bounds
    start = {
        transform.physical_names[0]: 0.5 * sum(tau_bounds),
        transform.physical_names[1]: 0.5 * sum(frac_bounds),
    }
    start[transform.physical_names[which]] = 1e3
    with pytest.raises(ParameterError, match="prior allows"):
        latents_from_physical(start, spec=None)


def test_register_refuses_a_name_another_transform_owns(monkeypatch):
    """Two transforms may not share a latent or a physical name, whatever their family."""
    from tengri.parameters import group_transforms as gt

    monkeypatch.setattr(gt, "_REGISTRY", {})
    gt.register_group_transform(TOY)

    def clone(**changes):
        fields = {
            "name": "other",
            "family": "other",
            "latent_names": ("o_u1", "o_u2"),
            "physical_names": ("o_x", "o_y"),
            "forward": TOY.forward,
            "inverse": TOY.inverse,
        }
        return GroupTransform(**{**fields, **changes})

    gt.register_group_transform(clone())  # disjoint names register
    with pytest.raises(ValueError, match="already registered"):
        gt.register_group_transform(clone())
    with pytest.raises(ValueError, match="toy_u1"):
        gt.register_group_transform(clone(name="b", latent_names=("toy_u1", "b_u2")))
    with pytest.raises(ValueError, match="toy_y"):
        gt.register_group_transform(clone(name="c", physical_names=("c_x", "toy_y")))

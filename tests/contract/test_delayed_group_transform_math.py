# SPDX-License-Identifier: BSD-3-Clause
"""Contract tests for the ``delayed`` SFH group transform (#4299).

The map in ``tengri.components.stellar.sfh._age_tau_rosenblatt`` turns two
independent unit-interval latents into a draw from the declared independent
``delayed`` prior — ``age_frac ~ Uniform(f0, f1)`` and
``tau_gyr ~ Uniform(t0, t1)`` — exactly, with no reweighting. Each test here
pins one consequence of that claim:

1. the mapped draws match the declared priors (KS) and are uncorrelated;
2. the map is area-preserving (constant Jacobian determinant);
3. its gradients are finite and non-degenerate, eager, jitted and vmapped;
4. float32 agrees with the float64 reference;
5. the corners of the latent box map to finite values inside the physical prior box;
6. ``apply_group_transforms`` physical-wins / one-physical-name-raises behavior.

The float64 default of ``tests/conftest.py`` is the reference throughout.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import stats

from tengri.components.stellar.sfh._age_tau_rosenblatt import (
    age_frac_tau_from_latents,
    latents_from_age_tau,
)
from tengri.components.stellar.sfh.registry import (
    _AGE_FRAC_PRIORS,
    _DELAYED_AGE_TAU_TRANSFORM,
    _DELAYED_TAU_PRIOR,
)
from tengri.parameters.group_transforms import TransformContext

pytestmark = pytest.mark.contract

# Prior bounds read from the registry, never retyped.
frac_lo = float(_AGE_FRAC_PRIORS["sfh_delayed_age_frac"].lo)
frac_hi = float(_AGE_FRAC_PRIORS["sfh_delayed_age_frac"].hi)
tau_lo = float(_DELAYED_TAU_PRIOR.lo)
tau_hi = float(_DELAYED_TAU_PRIOR.hi)
F0, F1 = frac_lo, frac_hi
T0, T1 = tau_lo, tau_hi

# Constant Jacobian determinant of the (age_frac, tau) map w.r.t. (u_w, u_age).
JACOBIAN_CONST = (F1 - F0) * (T1 - T0)

# Age of the universe for the test context [Gyr].
AGE_UNIVERSE_GYR = 10.0
CTX = TransformContext(age_universe_gyr=AGE_UNIVERSE_GYR)

# Latent grid for gradient/finite checks.
XI_GRID = jnp.asarray([-40.0, -8.0, -1.0, 0.0, 1.0, 8.0, 40.0])
U_CORNERS = jnp.asarray([0.0, 1.0])

N_DRAWS = 200_000
SEED = 4299


def _physical_from_latents(u_w, u_age):
    """Forward map at the test context's age_universe_gyr."""
    return age_frac_tau_from_latents(u_w, u_age, AGE_UNIVERSE_GYR, (F0, F1), (T0, T1))


def _latents_from_physical(age_gyr, tau_gyr):
    """Inverse map at the test context's age_universe_gyr."""
    a0, a1 = F0 * AGE_UNIVERSE_GYR, F1 * AGE_UNIVERSE_GYR
    return latents_from_age_tau(age_gyr, tau_gyr, a0, a1, T0, T1)


def _frac_tau_stack(u_w, u_age):
    """Stack (age_frac, tau_gyr) for jacfwd."""
    _, tau_gyr, age_frac = _physical_from_latents(u_w, u_age)
    return jnp.stack([age_frac, tau_gyr])


def _age_tau_stack(u_w, u_age):
    """Stack (age_gyr, tau_gyr) for jacfwd."""
    age_gyr, tau_gyr, _ = _physical_from_latents(u_w, u_age)
    return jnp.stack([age_gyr, tau_gyr])


def _assert_finite_nonzero_det(j_first, j_second, label, interior=True):
    """Assert one 2x2 Jacobian (columns d/du_w, d/du_age) is finite and, inside, det > 0.

    The determinant is the constant (f1 - f0)(t1 - t0) in exact arithmetic. Within 1e-9 of a
    box edge the latent is a rounded image of xi (Phi(8) differs from 1 by 6e-16), so only
    finiteness is required there.
    """
    jacobian = np.stack([np.asarray(j_first), np.asarray(j_second)])
    assert np.all(np.isfinite(jacobian)), f"{label}: non-finite Jacobian {jacobian}"
    if not interior:
        return
    det = jacobian[0, 0] * jacobian[1, 1] - jacobian[0, 1] * jacobian[1, 0]
    assert det > 0.0, f"{label}: degenerate Jacobian, det = {det:.3e}"


def test_exact_prior_pushforward_ks():
    """200k latent draws must land on the declared independent Uniform priors.

    Fails if any closed-form piece of the map is wrong: a mis-inverted CDF
    regime or a wrong age-given-w branch biases the marginal KS statistics
    (p collapses to ~0 for a misspecified branch, against ~0.9 here) and a
    broken Rosenblatt factorization correlates age_frac with tau.
    """
    rng = np.random.default_rng(SEED)
    u = rng.uniform(size=(N_DRAWS, 2))
    _, tau_gyr, age_frac = _physical_from_latents(u[:, 0], u[:, 1])
    tau = np.asarray(tau_gyr)
    frac = np.asarray(age_frac)

    # Bounds hold to float roundoff; a regime error pushes draws outside.
    assert np.all(frac >= F0 - 1e-12) and np.all(frac <= F1 + 1e-12), (
        f"age_frac outside [{F0}, {F1}]: [{frac.min():.6g}, {frac.max():.6g}]"
    )
    assert np.all(tau >= T0 - 1e-12) and np.all(tau <= T1 + 1e-12), (
        f"tau outside [{T0}, {T1}]: [{tau.min():.6g}, {tau.max():.6g}]"
    )

    p_tau = stats.kstest(tau, "uniform", args=(T0, T1 - T0)).pvalue
    p_frac = stats.kstest(frac, "uniform", args=(F0, F1 - F0)).pvalue
    p_tau_two_sample = stats.ks_2samp(tau, rng.uniform(T0, T1, N_DRAWS)).pvalue
    assert p_tau > 0.01, f"tau not Uniform({T0}, {T1}): one-sample KS p = {p_tau:.4g}"
    assert p_frac > 0.01, f"age_frac not Uniform({F0}, {F1}): one-sample KS p = {p_frac:.4g}"
    assert p_tau_two_sample > 0.01, (
        f"tau not Uniform({T0}, {T1}): two-sample KS p = {p_tau_two_sample:.4g}"
    )

    corr = float(np.corrcoef(frac, tau)[0, 1])
    assert abs(corr) < 0.01, f"age_frac and tau correlated: r = {corr:.4g}"


def test_area_preserving_constant_jacobian():
    """The (age_frac, tau) Jacobian determinant must equal the prior area.

    Fails if any regime of the map distorts area: |det| must equal
    ``(f1 - f0) * (t1 - t0)`` (rtol 1e-6) at 50 random latent points, so a
    sampler in (u_w, u_age) space sees the declared uniform prior with no
    reweighting.
    """
    rng = np.random.default_rng(SEED + 1)
    pts = rng.uniform(0.02, 0.98, size=(50, 2))
    jac = jax.jacfwd(_frac_tau_stack, argnums=(0, 1))
    j_w, j_age = jax.vmap(jac)(jnp.asarray(pts[:, 0]), jnp.asarray(pts[:, 1]))
    dets = j_w[:, 0] * j_age[:, 1] - j_w[:, 1] * j_age[:, 0]
    np.testing.assert_allclose(
        np.abs(np.asarray(dets)),
        JACOBIAN_CONST,
        rtol=1e-6,
        err_msg="area not preserved by the delayed transform",
    )


def test_gradients_finite_and_nondegenerate():
    """jacfwd of (age, tau) w.r.t. the latents must be finite, det > 0.

    Fails if any regime branch of the map has a NaN gradient (a sqrt or
    division its clamps do not cover) or a degenerate Jacobian, at the grid
    xi in [-40, -8, -1, 0, 1, 8, 40]^2 mapped through norm.cdf to u in
    (0, 1)^2 — under eager tracing, jax.jit and jax.vmap alike, in both
    float64 and float32 (via jax.enable_x64(False)).
    """
    u_w_vals = jax.scipy.stats.norm.cdf(XI_GRID)
    u_age_vals = jax.scipy.stats.norm.cdf(XI_GRID)
    combos = [(float(uw), float(ua)) for uw in u_w_vals for ua in u_age_vals]
    inside = {c: all(1e-9 < v < 1 - 1e-9 for v in c) for c in combos}

    # Float64: eager, jit, vmap
    eager = jax.jacfwd(_age_tau_stack, argnums=(0, 1))
    compiled = jax.jit(jax.jacfwd(_age_tau_stack, argnums=(0, 1)))
    for u_w, u_age in combos:
        label = f"u_w = {u_w:.3f}, u_age = {u_age:.3f}"
        _assert_finite_nonzero_det(*eager(u_w, u_age), label=label, interior=inside[(u_w, u_age)])
        _assert_finite_nonzero_det(
            *compiled(u_w, u_age), label=f"jit: {label}", interior=inside[(u_w, u_age)]
        )

    uw_arr = jnp.asarray([uw for uw, _ in combos])
    ua_arr = jnp.asarray([ua for _, ua in combos])
    batched = jax.vmap(compiled)(uw_arr, ua_arr)
    for k, (u_w, u_age) in enumerate(combos):
        _assert_finite_nonzero_det(
            batched[0][k],
            batched[1][k],
            label=f"jit+vmap: u_w = {u_w:.3f}, u_age = {u_age:.3f}",
            interior=inside[(u_w, u_age)],
        )

    # Float32: same checks under jax.enable_x64(False)
    with jax.enable_x64(False):
        eager32 = jax.jacfwd(_age_tau_stack, argnums=(0, 1))
        compiled32 = jax.jit(jax.jacfwd(_age_tau_stack, argnums=(0, 1)))
        for u_w, u_age in combos:
            label = f"float32 u_w = {u_w:.3f}, u_age = {u_age:.3f}"
            _assert_finite_nonzero_det(
                *eager32(u_w, u_age), label=label, interior=inside[(u_w, u_age)]
            )
            _assert_finite_nonzero_det(
                *compiled32(u_w, u_age),
                label=f"float32 jit: {label}",
                interior=inside[(u_w, u_age)],
            )

        batched32 = jax.vmap(compiled32)(uw_arr, ua_arr)
        for k, (u_w, u_age) in enumerate(combos):
            _assert_finite_nonzero_det(
                batched32[0][k],
                batched32[1][k],
                label=f"float32 jit+vmap: u_w = {u_w:.3f}, u_age = {u_age:.3f}",
                interior=inside[(u_w, u_age)],
            )


def test_corner_values_finite_and_inside_prior_box():
    """Values at the box corners u in {0,1}^2 are finite and inside the physical prior box.

    The four corners map to the four corners of the (age_frac, tau) prior
    rectangle. No corner may produce NaN, Inf, or a value outside [f0, f1] x [t0, t1].
    """
    for u_w in U_CORNERS:
        for u_age in U_CORNERS:
            _, tau_gyr, age_frac = _physical_from_latents(u_w, u_age)
            tau = float(tau_gyr)
            frac = float(age_frac)
            msg = (
                f"corner u_w={float(u_w)}, u_age={float(u_age)}: non-finite "
                f"(tau={tau}, frac={frac})"
            )
            assert np.isfinite(tau) and np.isfinite(frac), msg
            msg = (
                f"corner u_w={float(u_w)}, u_age={float(u_age)}: frac={frac} outside [{F0}, {F1}]"
            )
            assert F0 - 1e-12 <= frac <= F1 + 1e-12, msg
            msg = f"corner u_w={float(u_w)}, u_age={float(u_age)}: tau={tau} outside [{T0}, {T1}]"
            assert T0 - 1e-12 <= tau <= T1 + 1e-12, msg


def test_round_trip_both_directions():
    """inverse(forward(u)) == u and forward(inverse(x)) == x in float64 and float32."""
    # Latent -> physical -> latent
    rng = np.random.default_rng(SEED + 2)
    u = rng.uniform(0.01, 0.99, size=(100, 2))
    for uw, ua in u:
        age_gyr, tau_gyr, _age_frac = _physical_from_latents(uw, ua)
        uw_back, ua_back = _latents_from_physical(age_gyr, tau_gyr)
        np.testing.assert_allclose(uw_back, uw, rtol=1e-10, atol=0.0)
        np.testing.assert_allclose(ua_back, ua, rtol=1e-10, atol=0.0)

    # Physical -> latent -> physical
    age_gyr = rng.uniform(F0 * AGE_UNIVERSE_GYR, F1 * AGE_UNIVERSE_GYR, size=100)
    tau_gyr = rng.uniform(T0, T1, size=100)
    for ag, tg in zip(age_gyr, tau_gyr):
        uw, ua = _latents_from_physical(ag, tg)
        age_gyr2, tau_gyr2, _age_frac2 = _physical_from_latents(uw, ua)
        np.testing.assert_allclose(age_gyr2, ag, rtol=1e-10, atol=0.0)
        np.testing.assert_allclose(tau_gyr2, tg, rtol=1e-10, atol=0.0)

    # Float32 round-trip
    with jax.enable_x64(False):
        for uw, ua in u[:10]:
            age_gyr, tau_gyr, _age_frac = _physical_from_latents(uw, ua)
            uw_back, ua_back = _latents_from_physical(age_gyr, tau_gyr)
            np.testing.assert_allclose(uw_back, uw, rtol=2e-4, atol=0.0)
            np.testing.assert_allclose(ua_back, ua, rtol=2e-4, atol=0.0)


def test_apply_physical_wins_over_latents():
    """Physical names present with latents: physical values are returned unchanged."""
    from tengri.parameters.group_transforms import apply_group_transforms

    uw, ua = 0.3, 0.7
    _, tau_gyr, age_frac = _physical_from_latents(uw, ua)
    # Different physical values than the latents would map to
    tau_edit = float(tau_gyr) * 1.5
    frac_edit = float(age_frac) * 0.8

    params = {
        "sfh_delayed_u_w": uw,
        "sfh_delayed_u_age": ua,
        "sfh_delayed_tau_gyr": tau_edit,
        "sfh_delayed_age_frac": frac_edit,
    }
    out = apply_group_transforms(params, [_DELAYED_AGE_TAU_TRANSFORM], CTX)
    assert out["sfh_delayed_tau_gyr"] == tau_edit
    assert out["sfh_delayed_age_frac"] == frac_edit
    # Latents are kept
    assert out["sfh_delayed_u_w"] == uw
    assert out["sfh_delayed_u_age"] == ua


def test_apply_only_latents_adds_physical():
    """Only latents present: physical names are added, latents kept, input not mutated."""
    from tengri.parameters.group_transforms import apply_group_transforms

    uw, ua = 0.3, 0.7
    params = {"sfh_delayed_u_w": uw, "sfh_delayed_u_age": ua, "unrelated": 1.5}
    before = dict(params)
    out = apply_group_transforms(params, [_DELAYED_AGE_TAU_TRANSFORM], CTX)
    assert out is not params
    assert params == before
    assert set(params) == {"sfh_delayed_u_w", "sfh_delayed_u_age", "unrelated"}
    assert (
        out["sfh_delayed_u_w"] == uw and out["sfh_delayed_u_age"] == ua and out["unrelated"] == 1.5
    )
    _, tau_ref, frac_ref = _physical_from_latents(uw, ua)
    np.testing.assert_allclose(out["sfh_delayed_tau_gyr"], float(tau_ref), rtol=1e-12)
    np.testing.assert_allclose(out["sfh_delayed_age_frac"], float(frac_ref), rtol=1e-12)


def test_apply_physical_without_latents_unchanged():
    """Physical names given without latents: the group is skipped, params unchanged."""
    from tengri.parameters.group_transforms import apply_group_transforms

    params = {"sfh_delayed_tau_gyr": 2.0, "sfh_delayed_age_frac": 0.5}
    out = apply_group_transforms(params, [_DELAYED_AGE_TAU_TRANSFORM], CTX)
    assert out == params and set(out) == {"sfh_delayed_tau_gyr", "sfh_delayed_age_frac"}


def test_apply_exactly_one_physical_raises_config_error():
    """Exactly one physical name next to the latents raises ConfigError."""
    from tengri.config.exceptions import ConfigError
    from tengri.parameters.group_transforms import apply_group_transforms

    params = {"sfh_delayed_u_w": 0.3, "sfh_delayed_u_age": 0.7, "sfh_delayed_tau_gyr": 2.0}
    with pytest.raises(ConfigError):
        apply_group_transforms(params, [_DELAYED_AGE_TAU_TRANSFORM], CTX)

    params2 = {"sfh_delayed_u_w": 0.3, "sfh_delayed_u_age": 0.7, "sfh_delayed_age_frac": 0.5}
    with pytest.raises(ConfigError):
        apply_group_transforms(params2, [_DELAYED_AGE_TAU_TRANSFORM], CTX)


def test_apply_latents_absent_params_unchanged():
    """No latent names of the transform: params returned unchanged (copy)."""
    from tengri.parameters.group_transforms import apply_group_transforms

    params = {"other": 1.0, "sfh_delayed_tau_gyr": 2.0}
    out = apply_group_transforms(params, [_DELAYED_AGE_TAU_TRANSFORM], CTX)
    assert out == params


def test_regime_ordering_violation_raises():
    """A prior box with a1*t0 > a0*t1 is refused instead of mapped by the wrong regime formula."""
    from tengri.components.stellar.sfh._age_tau_rosenblatt import check_regime_ordering
    from tengri.config.exceptions import ConfigError

    check_regime_ordering((0.5, 1.0), (1.0, 2.0))
    with pytest.raises(ConfigError):
        check_regime_ordering((0.5, 1.0), (1.0, 1.9))

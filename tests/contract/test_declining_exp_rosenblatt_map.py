# SPDX-License-Identifier: BSD-3-Clause
"""Contract tests for the ``declining_exp`` Rosenblatt latent map (#3871).

The map in ``tengri.components.stellar.sfh._latent_declining_exp`` claims to
turn two independent unit-interval latents into a draw from the declared
independent ``declining_exp`` prior — ``age_frac ~ Uniform(f0, f1)`` and
``tau_gyr ~ Uniform(t0, t1)`` — exactly, with no reweighting. Each test here
pins one consequence of that claim:

1. the mapped draws match the declared priors (KS) and are uncorrelated;
2. the map is area-preserving (constant Jacobian determinant);
3. its gradients are finite and non-degenerate in every CDF regime, eager,
   jitted and vmapped;
4. float32 agrees with the float64 reference;
5. ``age / tau`` is monotone in the ratio latent.

The float64 default of ``tests/conftest.py`` is the reference throughout.
"""

import json
import os
import subprocess
import sys
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import stats

from tengri.components.stellar.sfh._latent_declining_exp import (
    LATENT_DECLINING_EXP_FRAC_BOUNDS,
    LATENT_DECLINING_EXP_TAU_BOUNDS,
    declining_exp_from_latents,
)

pytestmark = pytest.mark.contract

F0, F1 = LATENT_DECLINING_EXP_FRAC_BOUNDS
T0, T1 = LATENT_DECLINING_EXP_TAU_BOUNDS

N_DRAWS = 200_000
SEED = 3871
#: Age of the universe at z = 0.05 and at z ~ 1. [Gyr]
AGE_UNIVERSE_GRID_GYR = (13.09, 6.0)
U_CORNERS = (0.02, 0.5, 0.99)

#: Runs in a fresh interpreter with ``JAX_ENABLE_X64=0`` (set by the test) and
#: writes one ``(age_gyr, tau_gyr, age_frac)`` row per combination of the two
#: universe ages and the nine latent corners to the JSON path in ``argv[1]``.
#: ``x64`` is recorded so the parent can prove the run really was float32.
_FLOAT32_SUBPROCESS_SCRIPT = """\
import json
import sys

import jax

from tengri.components.stellar.sfh._latent_declining_exp import (
    LATENT_DECLINING_EXP_FRAC_BOUNDS,
    LATENT_DECLINING_EXP_TAU_BOUNDS,
    declining_exp_from_latents,
)

rows = []
for age_universe_gyr in (13.09, 6.0):
    for u_w in (0.02, 0.5, 0.99):
        for u_age in (0.02, 0.5, 0.99):
            age, tau, frac = declining_exp_from_latents(
                u_w,
                u_age,
                age_universe_gyr,
                LATENT_DECLINING_EXP_FRAC_BOUNDS,
                LATENT_DECLINING_EXP_TAU_BOUNDS,
            )
            rows.append([float(age), float(tau), float(frac)])

with open(sys.argv[1], "w") as fh:
    json.dump({"x64": bool(jax.config.jax_enable_x64), "rows": rows}, fh)
"""


def _reference_rows():
    """The subprocess comparison grid, computed in this (float64) process."""
    rows = []
    for age_universe_gyr in AGE_UNIVERSE_GRID_GYR:
        for u_w in U_CORNERS:
            for u_age in U_CORNERS:
                age, tau, frac = declining_exp_from_latents(
                    u_w, u_age, age_universe_gyr, (F0, F1), (T0, T1)
                )
                rows.append([float(age), float(tau), float(frac)])
    return np.asarray(rows)


def _age_tau(u_w, u_age, age_universe_gyr):
    """``(age_gyr, tau_gyr)`` stack at one latent point, for ``jacfwd``."""
    age_gyr, tau_gyr, _ = declining_exp_from_latents(
        u_w, u_age, age_universe_gyr, (F0, F1), (T0, T1)
    )
    return jnp.stack([age_gyr, tau_gyr])


def _frac_tau(u_w, u_age, age_universe_gyr):
    """``(age_frac, tau_gyr)`` stack at one latent point, for ``jacfwd``."""
    _, tau_gyr, age_frac = declining_exp_from_latents(
        u_w, u_age, age_universe_gyr, (F0, F1), (T0, T1)
    )
    return jnp.stack([age_frac, tau_gyr])


def _assert_finite_nonzero_det(j_first, j_second, label):
    """Assert one 2x2 Jacobian (columns d/du_w, d/du_age) is finite, det > 0."""
    jacobian = np.stack([np.asarray(j_first), np.asarray(j_second)])
    assert np.all(np.isfinite(jacobian)), f"{label}: non-finite Jacobian {jacobian}"
    det = jacobian[0, 0] * jacobian[1, 1] - jacobian[0, 1] * jacobian[1, 0]
    assert det > 0.0, f"{label}: degenerate Jacobian, det = {det:.3e}"


@pytest.mark.parametrize("age_universe_gyr", AGE_UNIVERSE_GRID_GYR)
def test_latent_map_reproduces_independent_uniform_prior(age_universe_gyr):
    """200k latent draws must land on the declared independent prior.

    Fails if any closed-form piece of the map is wrong: a mis-inverted CDF
    regime or a wrong age-given-w branch biases the marginal KS statistics
    (p collapses to ~0 for a misspecified branch, against ~0.9 here) and a
    broken Rosenblatt factorization correlates age_frac with tau.
    """
    rng = np.random.default_rng(SEED)
    u = rng.uniform(size=(N_DRAWS, 2))
    _, tau_gyr, age_frac = declining_exp_from_latents(
        u[:, 0], u[:, 1], age_universe_gyr, (F0, F1), (T0, T1)
    )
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


def test_latent_map_is_area_preserving():
    """The (age_frac, tau) Jacobian determinant must equal the prior area.

    Fails if any regime of the map distorts area: |det| must equal
    ``(f1 - f0) * (t1 - t0)`` (rtol 1e-6) at 50 random latent points per
    universe age, so a sampler in (u_w, u_age) space sees the declared
    uniform prior with no reweighting.
    """
    rng = np.random.default_rng(SEED + 1)
    pts = rng.uniform(0.02, 0.98, size=(50, 2))
    expected = (F1 - F0) * (T1 - T0)
    for age_universe_gyr in AGE_UNIVERSE_GRID_GYR:
        jac = jax.jacfwd(partial(_frac_tau, age_universe_gyr=age_universe_gyr), argnums=(0, 1))
        j_w, j_age = jax.vmap(jac)(jnp.asarray(pts[:, 0]), jnp.asarray(pts[:, 1]))
        dets = j_w[:, 0] * j_age[:, 1] - j_w[:, 1] * j_age[:, 0]
        np.testing.assert_allclose(
            np.abs(np.asarray(dets)),
            expected,
            rtol=1e-6,
            err_msg=f"area not preserved at age_universe_gyr = {age_universe_gyr}",
        )


def test_latent_map_gradients_finite_and_nondegenerate():
    """jacfwd of (age, tau) w.r.t. the latents must be finite, det > 0.

    Fails if any regime branch of the map has a NaN gradient (a sqrt or
    division its clamps do not cover) or a degenerate Jacobian, at the nine
    latent corners spanning all three CDF regimes — under eager tracing,
    jax.jit and jax.vmap alike.
    """
    age_universe_gyr = 13.09
    combos = [(u_w, u_age) for u_w in U_CORNERS for u_age in U_CORNERS]

    eager = jax.jacfwd(partial(_age_tau, age_universe_gyr=age_universe_gyr), argnums=(0, 1))
    compiled = jax.jit(
        jax.jacfwd(partial(_age_tau, age_universe_gyr=age_universe_gyr), argnums=(0, 1))
    )
    for u_w, u_age in combos:
        label = f"u_w = {u_w}, u_age = {u_age}"
        _assert_finite_nonzero_det(*eager(u_w, u_age), label=label)
        _assert_finite_nonzero_det(*compiled(u_w, u_age), label=f"jit: {label}")

    batched = jax.vmap(compiled)(
        jnp.asarray([u_w for u_w, _ in combos]),
        jnp.asarray([u_age for _, u_age in combos]),
    )
    for k, (u_w, u_age) in enumerate(combos):
        _assert_finite_nonzero_det(
            batched[0][k], batched[1][k], label=f"jit+vmap: u_w = {u_w}, u_age = {u_age}"
        )


def test_float32_output_matches_float64(tmp_path):
    """The map must be dtype-stable: float32 equals the float64 reference.

    Fails if a clamp, constant or comparison silently promotes or loses
    precision in float32: a fresh subprocess with ``JAX_ENABLE_X64=0``
    computes the nine latent-corner rows at both universe ages and the parent
    compares against its own float64 run at rtol 2e-5, after checking the
    subprocess really ran with x64 off.
    """
    out_path = tmp_path / "latent_map_float32.json"
    env = {**os.environ, "JAX_ENABLE_X64": "0", "JAX_PLATFORMS": "cpu"}
    proc = subprocess.run(
        [sys.executable, "-c", _FLOAT32_SUBPROCESS_SCRIPT, str(out_path)],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert proc.returncode == 0, f"float32 subprocess failed:\n{proc.stderr}"

    payload = json.loads(out_path.read_text())
    assert payload["x64"] is False, "subprocess ran in float64; the comparison proves nothing"

    rows32 = np.asarray(payload["rows"], dtype=float)
    assert np.all(np.isfinite(rows32)), f"non-finite float32 rows: {rows32}"

    np.testing.assert_allclose(
        rows32, _reference_rows(), rtol=2e-5, err_msg="float32 vs float64 rows"
    )


def test_age_over_tau_is_monotone_in_u_w():
    """age/tau (= w) must be non-decreasing in u_w at fixed u_age.

    Fails if the inverse CDF misorders the regimes (a wrong regime edge or
    root branch): the ratio would fold back on itself, double-counting part
    of the prior support and starving the rest. Float64 roundoff at the
    regime seams is ~1e-13 on values up to ~126, so a -1e-9 floor sits far
    above noise and far below any real fold-back.
    """
    u_w = np.linspace(1e-6, 1.0 - 1e-6, 20_001)
    age_gyr, tau_gyr, _ = declining_exp_from_latents(
        jnp.asarray(u_w), 0.5, 13.09, (F0, F1), (T0, T1)
    )
    ratio = np.asarray(age_gyr) / np.asarray(tau_gyr)
    diffs = np.diff(ratio)
    assert np.all(diffs >= -1e-9), f"age/tau folds back in u_w: min diff = {diffs.min():.3e}"


@pytest.mark.parametrize("x64", [True, False], ids=["float64", "float32"])
def test_clamps_only_catch_rounding(x64):
    """The two remaining clamps only absorb rounding; the gradient is never zeroed.

    Samples ``u`` on ``[1e-6, 1 - 1e-6]`` for the declared bounds. The pre-clamp
    regime-2 denominator and regime-3 discriminant must be non-negative up to a
    relative 1e-6 of their scale, so the clamps never hide a real negative. The
    gradient of ``w_from_u`` must be finite everywhere.
    """
    from tengri.components.stellar.sfh._age_tau_rosenblatt import (
        _r2_denominator,
        _r3_discriminant,
    )
    from tengri.components.stellar.sfh._latent_declining_exp import (
        LATENT_DECLINING_EXP_FRAC_BOUNDS,
        LATENT_DECLINING_EXP_TAU_BOUNDS,
        ratio_cdf_regimes,
        w_from_u,
    )
    from tengri.cosmology import age_at_z

    age = float(age_at_z(0.05))
    f0, f1 = LATENT_DECLINING_EXP_FRAC_BOUNDS
    t0, t1 = LATENT_DECLINING_EXP_TAU_BOUNDS
    a0, a1 = f0 * age, f1 * age
    with jax.enable_x64(x64):
        dtype = jnp.float64 if x64 else jnp.float32
        u = jnp.linspace(1e-6, 1.0 - 1e-6, 4001, dtype=dtype)
        L, tot, _, _ = ratio_cdf_regimes(a0, a1, t0, t1)
        S = u * tot
        den = _r2_denominator(S, L, t1)
        assert bool(jnp.all(den >= -1e-6 * (L * t1))), "regime-2 denominator went negative"
        K = L * t1 + a0 * t0 - S
        disc = _r3_discriminant(K, t0, a1)
        assert bool(jnp.all(disc >= -1e-6 * K**2)), "regime-3 discriminant went negative"
        grad = jax.vmap(jax.grad(lambda uu: w_from_u(uu, a0, a1, t0, t1)))(u)
        assert bool(jnp.all(jnp.isfinite(grad)))
        assert float(jnp.max(jnp.abs(grad))) > 0.0


def test_latent_tau_bounds_equal_the_registry_prior():
    """The latent map's tau bounds are the declining_exp registry prior, not a copy (#3871)."""
    from tengri.components.stellar.sfh._latent_declining_exp import (
        LATENT_DECLINING_EXP_TAU_BOUNDS,
    )
    from tengri.components.stellar.sfh.registry import SFH_REGISTRY

    prior = SFH_REGISTRY["declining_exp"].params["sfh_declining_exp_tau_gyr"].default
    assert (float(prior.lo), float(prior.hi)) == LATENT_DECLINING_EXP_TAU_BOUNDS


@pytest.mark.parametrize("x64", [True, False], ids=["float64", "float32"])
@pytest.mark.parametrize("age", [1.1, 5.9, 13.4])
def test_gradient_wrt_standardized_latent_is_finite_at_saturation(x64, age):
    """d(age + tau)/d xi is finite for xi in [-40, 40], where u_w saturates to 0 and 1 (#3871).

    ``Uniform(0, 1).unstandardize`` pins ``u_w`` at exactly 0 or 1 in the tails with a zero
    slope; the roots of the ratio inverse CDF have an infinite slope there, and the product
    was NaN.
    """
    from tengri import Uniform
    from tengri.components.stellar.sfh._latent_declining_exp import age_tau_from_latents

    t0, t1 = LATENT_DECLINING_EXP_TAU_BOUNDS
    unit = Uniform(0.0, 1.0)
    with jax.enable_x64(x64):
        dtype = jnp.float64 if x64 else jnp.float32

        def total(xi, universe):
            a, tau, _ = age_tau_from_latents(
                unit.unstandardize(xi),
                jnp.asarray(0.5, dtype),
                F0 * universe,
                F1 * universe,
                t0,
                t1,
            )
            return a + tau

        xi = jnp.linspace(-40.0, 40.0, 3201, dtype=dtype)
        universe = jnp.asarray(age, dtype)
        values = jax.vmap(total, (0, None))(xi, universe)
        grads = jax.vmap(jax.grad(total), (0, None))(xi, universe)
    assert bool(jnp.all(jnp.isfinite(values)))
    bad = np.asarray(xi)[~np.isfinite(np.asarray(grads))]
    assert bad.size == 0, f"non-finite gradient at xi in {bad.min()}..{bad.max()}"


def test_regime_ordering_is_checked_on_the_bounds():
    """A prior with ``age_frac_hi * tau_lo > age_frac_lo * tau_hi`` is refused (#3871)."""
    from tengri.components.stellar.sfh._latent_declining_exp import check_regime_ordering
    from tengri.config.exceptions import ConfigError

    check_regime_ordering(LATENT_DECLINING_EXP_FRAC_BOUNDS, LATENT_DECLINING_EXP_TAU_BOUNDS)
    with pytest.raises(ConfigError, match="three regimes"):
        check_regime_ordering((0.1, 0.9), (1.0, 5.0))

# SPDX-License-Identifier: BSD-3-Clause
"""Reusable checks for group transforms (not a pytest module).

Checks bijection round trips in float64 and float32, exact pushforward of the
latent prior through ``forward``, and Jacobian bookkeeping. Imported only by
test_group_transforms.py.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

import jax
import jax.numpy as jnp
import numpy as np

from tengri.parameters.group_transforms import GroupTransform, TransformContext


def assert_round_trip(
    transform: GroupTransform,
    ctx: TransformContext,
    latent_sampler: Callable,
    n: int = 2000,
    rtol64: float = 1e-10,
    rtol32: float = 2e-4,
) -> None:
    """inverse(forward(u)) == u and forward(inverse(x)) == x, float64 then float32 at rtol32.

    The same transform code runs under ``jax.enable_x64(False)`` for the float32
    pass; there are no dtype branches in the transform.
    """
    key = jax.random.PRNGKey(0)
    latents64 = {k: jnp.asarray(v, dtype=jnp.float64) for k, v in latent_sampler(key, n).items()}
    fwd64 = transform.forward(latents64, ctx)
    inv64 = transform.inverse(fwd64, ctx)
    for name in transform.latent_names:
        np.testing.assert_allclose(
            np.asarray(inv64[name]), np.asarray(latents64[name]), rtol=rtol64, atol=0.0
        )
    fwd64b = transform.forward(inv64, ctx)
    for name in transform.physical_names:
        np.testing.assert_allclose(
            np.asarray(fwd64b[name]), np.asarray(fwd64[name]), rtol=rtol64, atol=0.0
        )

    with jax.enable_x64(False):
        latents32 = {k: jnp.asarray(v, dtype=jnp.float32) for k, v in latents64.items()}
        fwd32 = transform.forward(latents32, ctx)
        inv32 = transform.inverse(fwd32, ctx)
        fwd32b = transform.forward(inv32, ctx)
    for name in transform.latent_names:
        np.testing.assert_allclose(
            np.asarray(inv32[name]), np.asarray(latents64[name]), rtol=rtol32, atol=0.0
        )
    for name in transform.physical_names:
        np.testing.assert_allclose(
            np.asarray(fwd32[name]), np.asarray(fwd64[name]), rtol=rtol32, atol=0.0
        )
        np.testing.assert_allclose(
            np.asarray(fwd32b[name]), np.asarray(fwd64[name]), rtol=rtol32, atol=0.0
        )


def _ks_statistic(samples: np.ndarray, cdf: Callable[[np.ndarray], np.ndarray]) -> float:
    """One-sample Kolmogorov-Smirnov statistic sup|ECDF - cdf|."""
    ordered = np.sort(np.asarray(samples, dtype=float))
    n = ordered.size
    ecdf = np.arange(1, n + 1, dtype=float) / n
    return float(np.max(np.abs(ecdf - np.asarray(cdf(ordered), dtype=float))))


def assert_exact_pushforward(
    transform: GroupTransform,
    ctx: TransformContext,
    key: jax.Array,
    cdfs: dict[str, Callable[[np.ndarray], np.ndarray]],
    n: int = 20000,
    jacobian_const: float | None = None,
) -> None:
    """Uniform(0,1) latents pushed through forward match each CDF (KS < 1.95/sqrt(n)).

    When ``transform.log_det is None`` and ``jacobian_const`` is given, also
    checks |det jacfwd(latents -> physical)| equals it at 50 random points.
    """
    u = jax.random.uniform(key, (n, len(transform.latent_names)))
    latents = {name: u[:, i] for i, name in enumerate(transform.latent_names)}
    physical = transform.forward(latents, ctx)
    limit = 1.95 / np.sqrt(n)
    for name in transform.physical_names:
        stat = _ks_statistic(np.asarray(physical[name]), cdfs[name])
        assert stat < limit, f"{name}: KS statistic {stat:.6f} not < {limit:.6f}"

    if transform.log_det is None and jacobian_const is not None:
        points = jax.random.uniform(jax.random.PRNGKey(1), (50, len(transform.latent_names)))

        def map_(vec):
            values = transform.forward(
                {name: vec[i] for i, name in enumerate(transform.latent_names)}, ctx
            )
            return jnp.stack([values[name] for name in transform.physical_names])

        dets = jnp.linalg.det(jax.vmap(jax.jacfwd(map_))(points))
        np.testing.assert_allclose(
            np.abs(np.asarray(dets)),
            abs(jacobian_const),
            rtol=1e-8,
            atol=0.0,
        )


def assert_log_det_matches_numeric(
    transform: GroupTransform,
    ctx: TransformContext,
    latent_points: list[Mapping[str, float]],
    rtol: float = 1e-6,
) -> None:
    """transform.log_det equals log|det jacfwd(latents -> physical)| at each point."""
    for point in latent_points:
        latents = {k: jnp.asarray(v, dtype=jnp.float64) for k, v in point.items()}

        def map_(vec):
            values = transform.forward(
                {name: vec[i] for i, name in enumerate(transform.latent_names)}, ctx
            )
            return jnp.stack([values[name] for name in transform.physical_names])

        vec = jnp.stack([latents[name] for name in transform.latent_names])
        numeric = jnp.log(jnp.abs(jnp.linalg.det(jax.jacfwd(map_)(vec))))
        declared = transform.log_det(latents, ctx)
        np.testing.assert_allclose(np.asarray(declared), np.asarray(numeric), rtol=rtol, atol=0.0)

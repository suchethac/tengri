# SPDX-License-Identifier: BSD-3-Clause
"""Rosenblatt latent map for an independent ``(age, tau)`` prior (#3871, #4299).

The ``declining_exp`` SFH carries two independent priors, ``age_frac ~
Uniform(f0, f1)`` on a fraction of the age of the universe at the source
redshift and ``tau_gyr ~ Uniform(t0, t1)``, while its posterior concentrates
on a ridge along the ratio ``w = age / tau``. Sampling two independent
latents ``u_w, u_age`` in (0, 1)^2 through the map below reproduces the
independent uniform prior exactly, with ``w`` as a coordinate so a sampler
can move along the ridge.

The construction is a Rosenblatt transform: draw ``w`` through its
closed-form CDF (piecewise in three regimes set by ``w1 = a1/t1`` and
``w2 = a0/t0``), then draw ``age`` given ``w``, uniform in ``age**2`` on
``[max(a0, t0*w), min(a1, t1*w)]`` — the density of age at fixed ``w`` is
proportional to ``age``, from the Jacobian ``tau = age / w``. The map is
area-preserving in ``(age_frac, tau)``: the Jacobian determinant with respect
to ``(u_w, u_age)`` equals ``(f1 - f0) * (t1 - t0)`` everywhere, so no
reweighting is needed.

Every function is a single ``jnp`` path: no dtype branches and no Python
control flow on traced values. The ``jnp.maximum`` clamps guard the sqrt of
discriminants that float roundoff can push marginally negative and the
division at the regime-2 boundary; they are value clamps, not control flow.

References
----------
.. [1] Rosenblatt, M. (1952), "Remarks on a Multivariate Transformation",
   Ann. Math. Statist. 23, 470-472.
"""

from __future__ import annotations

import jax.numpy as jnp

from tengri.config.exceptions import ConfigError
from tengri.parameters.group_transforms import GroupTransform, TransformContext

__all__ = [
    "age_frac_tau_from_latents",
    "age_tau_from_latents",
    "age_tau_group_transform",
    "area_of_w",
    "check_regime_ordering",
    "latents_from_age_tau",
    "ratio_cdf_regimes",
    "w_from_u",
]

#: Floor of the arguments of the two square roots in :func:`w_from_u` and of the regime-2
#: denominator's lower edge. The roots have an infinite slope at their zero (``u_w`` at the
#: edge of (0, 1)), and a latent that saturates there has a zero slope upstream, so the
#: product is ``inf * 0 = NaN``. The floor keeps every slope finite; it is far below the
#: rounding floor of either dtype, so a value above it is unchanged.
_SQRT_FLOOR = 1e-30


def check_regime_ordering(frac_bounds, tau_bounds):
    """Refuse prior bounds for which the three-regime ratio CDF is not valid.

    The CDF of ``w = age / tau`` has regimes ordered ``w1 = a1/t1 <= w2 = a0/t0``, which
    holds when ``a1 * t0 <= a0 * t1``. The age scale of the universe cancels, so the check
    is on the age-fraction and tau bounds.

    Parameters
    ----------
    frac_bounds : tuple of float
        ``(f0, f1)``, Uniform bounds of the age fraction. Dimensionless.
    tau_bounds : tuple of float
        ``(t0, t1)``, Uniform bounds of tau. [Gyr]

    Raises
    ------
    ConfigError
        If ``f1 * t0 > f0 * t1``.
    """
    (f0, f1), (t0, t1) = frac_bounds, tau_bounds
    if not f1 * t0 <= f0 * t1:
        raise ConfigError(
            f"the age/tau latent map needs age_frac_hi * tau_lo <= age_frac_lo * tau_hi "
            f"(the ratio CDF has three regimes only then); got age_frac=({f0}, {f1}), "
            f"tau_gyr=({t0}, {t1}): {f1 * t0:g} > {f0 * t1:g}. Narrow the age_frac prior "
            f"or widen the tau prior."
        )


def ratio_cdf_regimes(a0, a1, t0, t1):
    """Regime edges and total area of the ``w = age / tau`` distribution.

    Parameters
    ----------
    a0, a1 : float or jnp array
        Prior bounds on the age. [Gyr] ``a0 < a1``.
    t0, t1 : float or jnp array
        Prior bounds on tau. [Gyr] ``t0 < t1``.

    Returns
    -------
    tuple
        ``(L, total_area, w1, w2)``: the age range ``L = a1 - a0`` [Gyr], the
        area of the ``(age, tau)`` prior rectangle ``L * (t1 - t0)``
        [Gyr^2], and the regime edges ``w1 = a1 / t1``, ``w2 = a0 / t0``
        (dimensionless). The area CDF of ``w`` is piecewise with breakpoints
        at ``w1`` and ``w2``.

    Notes
    -----
    **JIT-compatible**: yes, arithmetic only.
    """
    L = a1 - a0
    return L, L * (t1 - t0), a1 / t1, a0 / t0


def area_of_w(w, a0, a1, t0, t1):
    """Unnormalized CDF of ``w = age / tau``: area with ``age / tau <= w``.

    The area of ``{(age, tau) in [a0, a1] x [t0, t1] : age / tau <= w}`` in
    Gyr^2, piecewise in the three regimes of :func:`ratio_cdf_regimes`. The
    proper CDF is this divided by ``L * (t1 - t0)``.

    Parameters
    ----------
    w : float or jnp array
        Ratio value(s) at which to evaluate the area. Dimensionless. The support of
        ``age / tau`` is ``[a0 / t1, a1 / t0]``; the area is 0 at its lower edge and
        ``L * (t1 - t0)`` at its upper edge, and outside it the branches are not a CDF.
    a0, a1, t0, t1 : float or jnp array
        Prior bounds as in :func:`ratio_cdf_regimes`.

    Returns
    -------
    float or jnp array
        Cumulative area, same shape as ``w``. [Gyr^2]

    Notes
    -----
    **JIT-compatible**: yes, ``jnp.where`` selects the regime branch; all
    three branches are evaluated, so ``w`` may be traced.
    """
    L, _, w1, w2 = ratio_cdf_regimes(a0, a1, t0, t1)
    r1 = w * t1**2 / 2 - a0 * t1 + a0**2 / (2 * w)
    r2 = L * t1 - (a1**2 - a0**2) / (2 * w)
    r3 = L * t1 - w * t0**2 / 2 + a0 * t0 - a1**2 / (2 * w)
    return jnp.where(w < w1, r1, jnp.where(w < w2, r2, r3))


def _r2_denominator(S, L, t1):
    """Regime-2 denominator ``L * t1 - S`` before its floor [dimensionless area]."""
    return L * t1 - S


def _r3_discriminant(K, t0, a1):
    """Regime-3 square-root argument ``K**2 - (t0 * a1)**2`` before its clamp."""
    return K**2 - (t0 * a1) ** 2


def w_from_u(u, a0, a1, t0, t1):
    """Inverse CDF of ``w = age / tau`` under the independent (age, tau) prior.

    Inverts :func:`area_of_w`: ``w_from_u(u, ...)`` has the distribution of
    ``age / tau`` when ``age ~ U[a0, a1]`` and ``tau ~ U[t0, t1]``
    independently and ``u ~ U(0, 1)``.

    Parameters
    ----------
    u : float or jnp array
        Latent(s) in (0, 1).
    a0, a1, t0, t1 : float or jnp array
        Prior bounds as in :func:`ratio_cdf_regimes`.

    Returns
    -------
    float or jnp array
        The ratio value(s) ``w``, same shape as ``u``. Dimensionless.

    Notes
    -----
    **JIT-compatible**: yes. Each regime inverts its closed-form area
    analytically (quadratic formula; the root inside the regime is the one
    taken) and ``jnp.where`` selects by the cumulative area. The
    ``jnp.maximum`` floors keep every branch's derivative finite where a
    square root or the regime-2 denominator reaches zero, so the gradient is
    finite for a latent that saturates at 0 or 1; they act only on values
    below float roundoff, with no dtype branch.
    """
    L, tot, w1, w2 = ratio_cdf_regimes(a0, a1, t0, t1)
    S = u * tot
    # R1
    b1 = a0 * t1 + S
    # b1**2 - (t1*a0)**2 = S * (b1 + t1*a0) with S >= 0: a product of non-negative terms.
    # The root's slope is infinite at S = 0, so S is floored there; jnp.where selects the
    # branch, and every branch is differentiated (#3871).
    wr1 = (b1 + jnp.sqrt(jnp.maximum(S, _SQRT_FLOOR) * (b1 + t1 * a0))) / t1**2
    # R2: the denominator is L*t1 - S, bounded below by (a1**2 - a0**2) / (2 * w2) on the
    # regime it serves (S <= S2). Flooring at that edge leaves the served values alone and
    # keeps the unserved branch's slope finite where the denominator reaches 0 at u = 1.
    den2_min = (a1**2 - a0**2) / (2 * w2)
    wr2 = (a1**2 - a0**2) / (2 * jnp.maximum(_r2_denominator(S, L, t1), den2_min))
    # R3: the discriminant is non-negative up to rounding and zero at u = 1, where the
    # root's slope is infinite; floored like R1.
    K = L * t1 + a0 * t0 - S
    wr3 = (K - jnp.sqrt(jnp.maximum(_r3_discriminant(K, t0, a1), _SQRT_FLOOR))) / t0**2
    S1 = area_of_w(w1, a0, a1, t0, t1)
    S2 = area_of_w(w2, a0, a1, t0, t1)
    return jnp.where(S < S1, wr1, jnp.where(S < S2, wr2, wr3))


def age_tau_from_latents(u_w, u_a, a0, a1, t0, t1):
    """Map two unit-interval latents to one ``(age, tau)`` prior draw.

    Rosenblatt map reproducing independent ``age ~ U[a0, a1]`` and
    ``tau ~ U[t0, t1]`` exactly: ``w = age / tau`` through its CDF
    (:func:`w_from_u`), then ``age`` given ``w``, uniform in ``age**2`` on
    ``[max(a0, t0*w), min(a1, t1*w)]`` — the age density at fixed ``w`` is
    proportional to ``age`` because the change of variables from
    ``(w, age)`` to ``(age, tau)`` carries the factor ``tau = age / w``.

    Parameters
    ----------
    u_w, u_a : float or jnp array
        Independent latents in (0, 1); broadcast against each other.
    a0, a1, t0, t1 : float or jnp array
        Prior bounds as in :func:`ratio_cdf_regimes`.

    Returns
    -------
    tuple
        ``(age_gyr, tau_gyr, w)``: the formation age [Gyr], the e-folding
        timescale [Gyr], and the ratio ``age / tau`` (dimensionless), each
        broadcast to the common shape of the latents.

    Notes
    -----
    **JIT-compatible**: yes, pure ``jnp`` arithmetic.
    """
    w = w_from_u(u_w, a0, a1, t0, t1)
    lo = jnp.maximum(a0, t0 * w)
    hi = jnp.minimum(a1, t1 * w)
    age = jnp.sqrt(lo**2 + u_a * (hi**2 - lo**2))
    return age, age / w, w


def age_frac_tau_from_latents(u_w, u_age, age_universe_gyr, frac_bounds, tau_bounds):
    """Map two unit-interval latents to a ``declining_exp`` ``(age, tau)`` draw.

    Rosenblatt map reproducing the declared independent ``declining_exp``
    prior — ``age_frac ~ Uniform(f0, f1)`` on a fraction of the age of the
    universe and ``tau_gyr ~ Uniform(t0, t1)`` — from latents
    ``u_w, u_age ~ U(0, 1)^2``, via :func:`age_tau_from_latents` with the age
    bounds scaled to ``a = frac * age_universe_gyr``.

    Parameters
    ----------
    u_w, u_age : float or jnp array
        Independent latents in (0, 1); broadcast against each other.
    age_universe_gyr : float or jnp array
        Age of the universe at the source redshift. [Gyr] May be traced.
    frac_bounds : tuple of float
        ``(f0, f1)``, the Uniform bounds of ``sfh_declining_exp_age_frac``.
    tau_bounds : tuple of float
        ``(t0, t1)``, the Uniform bounds of ``sfh_declining_exp_tau_gyr``.
        [Gyr]

    Returns
    -------
    tuple
        ``(age_gyr, tau_gyr, age_frac)``: the formation age [Gyr], the
        e-folding timescale [Gyr], and ``age_gyr / age_universe_gyr``, each
        broadcast to the common shape of the latents.

    Notes
    -----
    **JIT-compatible**: yes — pure ``jnp`` arithmetic on the latents and on
    ``age_universe_gyr``; pass ``frac_bounds`` and ``tau_bounds`` as static
    Python floats under ``jax.jit``. The map is area-preserving in
    ``(age_frac, tau)``: the Jacobian determinant with respect to
    ``(u_w, u_age)`` equals ``(f1 - f0) * (t1 - t0)``.
    """
    f0, f1 = frac_bounds
    t0, t1 = tau_bounds
    age_gyr, tau_gyr, _ = age_tau_from_latents(
        u_w,
        u_age,
        f0 * age_universe_gyr,
        f1 * age_universe_gyr,
        t0,
        t1,
    )
    return age_gyr, tau_gyr, age_gyr / age_universe_gyr


def latents_from_age_tau(age, tau, a0, a1, t0, t1):
    """Inverse of :func:`age_tau_from_latents`: the latents of one ``(age, tau)`` point.

    Parameters
    ----------
    age, tau : float or jnp array
        Formation age and e-folding timescale, in the units of the bounds. Inside the prior
        box ``[a0, a1] x [t0, t1]``.
    a0, a1, t0, t1 : float or jnp array
        Prior bounds as in :func:`ratio_cdf_regimes`.

    Returns
    -------
    tuple
        ``(u_w, u_age)``, finite and inside [0, 1] on the closed prior box.

    Notes
    -----
    **JIT-compatible**: yes. At the two prior corners where ``age / tau`` is smallest and
    largest the age interval at fixed ``w`` collapses to a point (``hi == lo``), so every
    ``u_age`` maps to the same ``(age, tau)``; the inverse returns the interval midpoint 0.5
    there. The results are clipped to [0, 1], which only absorbs rounding at the box edge.
    """
    w = age / tau
    _, tot, _, _ = ratio_cdf_regimes(a0, a1, t0, t1)
    lo = jnp.maximum(a0, t0 * w)
    hi = jnp.minimum(a1, t1 * w)
    span = hi**2 - lo**2
    degenerate = span <= 1e-12 * (a1**2 - a0**2)
    u_age = jnp.where(degenerate, 0.5, (age**2 - lo**2) / jnp.where(degenerate, 1.0, span))
    u_w = area_of_w(w, a0, a1, t0, t1) / tot
    return jnp.clip(u_w, 0.0, 1.0), jnp.clip(u_age, 0.0, 1.0)


def age_tau_group_transform(name, family, latent_names, physical_names, frac_bounds, tau_bounds):
    """Build the group transform of an SFH family with independent age and tau priors.

    Parameters
    ----------
    name : str
        Transform identifier.
    family : str
        The SFH family the transform belongs to.
    latent_names : tuple of str
        ``(u_w, u_age)`` public names.
    physical_names : tuple of str
        ``(tau_gyr, age_frac)`` public names, in this order.
    frac_bounds : tuple of float
        ``(f0, f1)``, Uniform bounds of the family's ``age_frac``.
    tau_bounds : tuple of float
        ``(t0, t1)``, Uniform bounds of the family's ``tau_gyr``. [Gyr]

    Returns
    -------
    GroupTransform
        An exact-prior transform (``log_det=None``): the Jacobian with respect to
        ``(u_w, u_age)`` is the constant ``(f1 - f0) * (t1 - t0)``.
    """
    f0, f1 = frac_bounds
    t0, t1 = tau_bounds
    check_regime_ordering(frac_bounds, tau_bounds)
    u_w_name, u_age_name = latent_names
    tau_name, frac_name = physical_names

    def forward(latents, ctx: TransformContext):
        _, tau_gyr, age_frac = age_frac_tau_from_latents(
            latents[u_w_name], latents[u_age_name], ctx.age_universe_gyr, frac_bounds, tau_bounds
        )
        return {tau_name: tau_gyr, frac_name: age_frac}

    def inverse(physical, ctx: TransformContext):
        # age_frac * A and the bounds f * A share the factor A, which cancels: no redshift read.
        u_w, u_age = latents_from_age_tau(physical[frac_name], physical[tau_name], f0, f1, t0, t1)
        return {u_w_name: u_w, u_age_name: u_age}

    return GroupTransform(
        name=name,
        family=family,
        latent_names=latent_names,
        physical_names=physical_names,
        forward=forward,
        inverse=inverse,
        physical_bounds=((t0, t1), (f0, f1)),
    )

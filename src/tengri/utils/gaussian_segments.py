# SPDX-License-Identifier: BSD-3-Clause
r"""Gaussian integrals over a segment, the primitives of every closed-form Gaussian readout.

A Gaussian kernel integrated against a piecewise-linear curve reduces, segment by segment,
to differences of the normal CDF and to the moments of :math:`e^{ks}` under the kernel.
These two functions are the only implementation of those integrals in tengri: the
closed-form velocity-dispersion point readout
(:func:`tengri.observation.spectrum.point_readout_gaussian_ln`) and the band projection of
velocity-broadened lines both compose them, rather than each forming its own.
"""

from __future__ import annotations

import jax.numpy as jnp
from jax.scipy.special import ndtr


def ndtr_diff(upper, lower):
    r"""Normal CDF difference :math:`\Phi(u) - \Phi(l)`, formed in the tail that keeps it exact.

    The mirrored form :math:`\Phi(-l) - \Phi(-u)` is used when the midpoint is positive, so the
    difference never cancels two values near one.

    Parameters
    ----------
    upper, lower : array_like
        Standardized limits :math:`u \ge l` [dimensionless], broadcastable.

    Returns
    -------
    ndarray
        :math:`\Phi(u) - \Phi(l)` [dimensionless], in the broadcast shape.

    Notes
    -----
    **JIT-compatible**: yes. **Gradient-safe**: yes.
    """
    upper, lower = jnp.broadcast_arrays(jnp.asarray(upper), jnp.asarray(lower))
    return _cdf_differences(jnp.stack([lower, upper], axis=-1))[..., 0]


def _cdf_differences(x):
    """Normal CDF differences between neighboring entries of ``x`` along its last axis.

    A difference whose midpoint is positive is formed from the upper tails,
    ``ndtr(-x_i) - ndtr(-x_{i+1})``, so it never cancels two values near one. Each tail is
    evaluated once per entry and shared by the two differences that meet there.
    """
    lower_tail = ndtr(x)
    upper_tail = ndtr(-x)
    direct = lower_tail[..., 1:] - lower_tail[..., :-1]
    mirrored = upper_tail[..., :-1] - upper_tail[..., 1:]
    return jnp.where(x[..., 1:] + x[..., :-1] > 0.0, mirrored, direct)


def gaussian_exp_moments(s_lo, s_hi, sigma):
    r"""Moments :math:`M_1, M_2` of :math:`e^{ks}` over ``[s_lo, s_hi]`` under a centered Gaussian.

    .. math::

        M_k = \int_{s_0}^{s_1} e^{ks}\,\mathcal{N}(s; 0, \sigma)\,ds
            = e^{k^2\sigma^2/2}\,\bigl[\Phi\bigl((s_1 - k\sigma^2)/\sigma\bigr)
              - \Phi\bigl((s_0 - k\sigma^2)/\sigma\bigr)\bigr],

    where :math:`s` is the offset from the kernel center (for a kernel in
    :math:`\ln\lambda`, :math:`s = \ln\lambda - \mu`), :math:`\sigma` the kernel width and
    :math:`\Phi` the normal CDF.

    Parameters
    ----------
    s_lo, s_hi : array_like
        Segment limits :math:`s_0 \le s_1` [same units as ``sigma``], broadcastable.
    sigma : array_like
        Kernel width, positive [same units as the limits], broadcastable.

    Returns
    -------
    m1, m2 : ndarray
        :math:`M_1` and :math:`M_2` [dimensionless], in the broadcast shape.

    Notes
    -----
    **JIT-compatible**: yes. **Gradient-safe**: yes for ``sigma > 0``; the caller gates the
    zero-width case.
    """
    s_lo, s_hi, sigma = jnp.broadcast_arrays(
        jnp.asarray(s_lo), jnp.asarray(s_hi), jnp.asarray(sigma)
    )
    m1, m2 = gaussian_exp_moments_between_edges(jnp.stack([s_lo, s_hi], axis=-1), sigma[..., None])
    return m1[..., 0], m2[..., 0]


def gaussian_exp_moments_between_edges(s_edges, sigma):
    r"""Moments :math:`M_1, M_2` of :math:`e^{ks}` over consecutive segments of a Gaussian.

    The segments are the intervals between neighboring entries of ``s_edges`` along its
    last axis, with :math:`M_k` as in :func:`gaussian_exp_moments`. Each normal CDF is
    evaluated once per edge and shared by the two segments that meet there:

    .. math::

        M_k^{(i)} = e^{k^2\sigma^2/2}\,\bigl[\Phi(x_{i+1}) - \Phi(x_i)\bigr],
        \qquad x_i = (s_i - k\sigma^2)/\sigma ,

    where :math:`s_i` are the edges, :math:`\sigma` the kernel width and :math:`\Phi` the
    normal CDF. In the upper tail the difference is taken as
    :math:`\Phi(-x_i) - \Phi(-x_{i+1})`, so it never cancels two values near one.

    Parameters
    ----------
    s_edges : array_like, shape (..., n + 1)
        Segment edges, non-decreasing along the last axis [same units as ``sigma``].
    sigma : array_like, broadcastable to shape (..., 1)
        Kernel width, positive [same units as the edges].

    Returns
    -------
    m1, m2 : ndarray, shape (..., n)
        :math:`M_1` and :math:`M_2` of each segment [dimensionless].

    Notes
    -----
    **JIT-compatible**: yes. **Gradient-safe**: yes for ``sigma > 0``; the caller gates the
    zero-width case.
    """
    s2 = sigma * sigma

    def moment(k):
        return jnp.exp(0.5 * k * k * s2) * _cdf_differences((s_edges - k * s2) / sigma)

    return moment(1.0), moment(2.0)


def positive_width(width):
    """Split a Gaussian width into where it is positive and a stand-in that never divides by 0.

    Returns
    -------
    positive : ndarray of bool
        ``width > 0``.
    safe : ndarray
        ``width`` where positive, 1 elsewhere, so a division by it is finite and its gradient
        too; the caller selects the zero-width result with ``jnp.where(positive, ...)``.
    """
    positive = width > 0.0
    return positive, jnp.where(positive, width, 1.0)


def gaussian_cell_fractions(lam_lo, lam_hi, lam_center, width, *, offset_lo=0.0, offset_hi=0.0):
    r"""Share of a unit Gaussian line, in :math:`\ln\lambda`, that falls in a cell.

    .. math::

        f = \Phi\!\left(\frac{\ln(\lambda_b/\lambda_0)}{w}\right)
          - \Phi\!\left(\frac{\ln(\lambda_a/\lambda_0)}{w}\right),

    with the cell :math:`[\lambda_a, \lambda_b]`, the line center :math:`\lambda_0` and
    :math:`w = \sigma/c` its width in :math:`\ln\lambda`. A width of 0 puts the whole line in the
    cell holding its center (half in each of two cells when it sits on their shared edge, and
    half when it sits on the edge of the grid, as the Gaussian does in the limit).

    Parameters
    ----------
    lam_lo, lam_hi : array_like
        Cell edges :math:`\lambda_a \le \lambda_b` [Angstrom], broadcastable.
    lam_center : array_like
        Line centers [Angstrom], broadcastable.
    width : array_like
        Line width in :math:`\ln\lambda`, :math:`\sigma/c` [dimensionless], broadcastable.
    offset_lo, offset_hi : array_like, optional
        Distances added to ``lam_lo`` and ``lam_hi`` [Angstrom]. An edge given as a grid node
        plus an offset keeps its distance to the line center exact in float32. Default 0.

    Returns
    -------
    ndarray
        The share :math:`f` [dimensionless], in the broadcast shape; the shares of a partition
        of the axis sum to 1.

    Notes
    -----
    **JIT-compatible**: yes. **Gradient-safe**: yes; the width is divided into the limits only
    where it is positive (a stand-in elsewhere), so the value and gradient are finite at 0. The
    limits are ``log1p((edge - center) / center)``, accurate in float32 for a narrow cell.
    """
    positive, safe = positive_width(width)
    s_lo = jnp.log1p(((lam_lo - lam_center) + offset_lo) / lam_center)
    s_hi = jnp.log1p(((lam_hi - lam_center) + offset_hi) / lam_center)
    share = ndtr_diff(s_hi / safe, s_lo / safe)
    # A delta line on a cell edge is shared between the cells that meet there, as the Gaussian
    # is in the limit of zero width; on the edge of the grid the other half is not rendered.
    lam_lo, lam_hi = lam_lo + offset_lo, lam_hi + offset_hi
    inside = (
        ((lam_lo < lam_center) & (lam_center < lam_hi)).astype(share.dtype)
        + 0.5 * (lam_center == lam_lo)
        + 0.5 * (lam_center == lam_hi)
    )
    return jnp.where(positive, share, inside)

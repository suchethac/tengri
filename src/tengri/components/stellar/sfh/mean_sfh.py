# SPDX-License-Identifier: BSD-3-Clause
"""Smooth parametric mean star formation history components.

The GP x(t) has zero mean, so the overall SFH shape comes from these
functions. The full SFH is: SFR(t) = mean(t) * exp(x(t) - K(0)/2),
where -K(0)/2 is the lognormal correction preserving the linear-SFR mean.

Convention: t_lookback in years, SFR returned in Msun/yr.
All functions are pure JAX and JIT-compatible.

Models
------
Canonical names (short name alias in parentheses):

- **truncated_skewnormal** (tsnorm): Bellstedt+2020, Robotham+2020 snorm_trunc.
  Most flexible smooth model, 5 params: peak location, width, skew, truncation.
- **skewnormal** (snorm): ``truncated_skewnormal`` without truncation (4 params).
- **gaussian** (norm): ``skewnormal`` with skew=0 (3 params).
- **lognormal** (lnorm): Lognormal in cosmic time since formation with 1/T Jacobian (3 params).
- **dpl** (canonical): Carnall+2018 BAGPIPES parameterization with log_total_mass (4 params).
- **double_powerlaw**: Low-level implementation used by ``dpl``.
- **dpl_lookback**: the same algebra as ``dpl`` applied to the stellar age rather
  than to cosmic time since formation. A different model, not a
  reparameterization of ``dpl``.
- **constant** (const): flat SFR between start and end times (3 params).
- **exponential** (exp): declining exponential from start (3 params).
- **delayed_exponential** (dexp): peaks at start + tau (3 params).
- **declining_exponential** (declining_exp): FSPS/bagpipes tau model in lookback time (3 params).
- **trunc_exp**: ``declining_exponential`` with a young-end cutoff and a signed
  tau; identical to it when ``end = 0``.
- **triweight_burst**: compact triweight kernel in log-age for burst component.
- **spline**: N-node monotone cubic (PCHIP) spline in log-age space. Nodes are
  static (set at JIT-compile time); SFR values are free parameters. Use directly
  (not via the registry: array node inputs don't fit the scalar-kwarg registry).
- **snorm_burst**: skew-normal SFH + flat recent burst.
- **snorm_trunc_burst** (tsnorm_burst): truncated skew-normal + flat recent burst.

References
----------

- Bellstedt+2020 (arXiv:2005.11917): snorm, snorm_trunc parameterizations.
- Robotham+2020 (arXiv:2002.06980): ProSpect SFH models including spline and burst variants.
- Carnall+2018: double power law (BAGPIPES).
- Zacharegkas+2025 (arXiv:2506.19919): triweight burst model.

"""

import math

import jax
import jax.numpy as jnp

from tengri.utils.grid_interp import pchip_interp_1d
from tengri.utils.host_array import device_table, host_array
from tengri.utils.scale import representable_denominator

# Maximum age of the universe in years: hardcoded, not fittable.
AGEMAX_YR = 14e9

# Precomputed constant for erfc-based CDF: 1/sqrt(2).
_INV_SQRT2 = host_array(1.0 / math.sqrt(2.0))  # 0-d, see #2271


# ── Shared helpers ────────────────────────────────────────────────


def formed_mass(sfr: jnp.ndarray, t_lookback: jnp.ndarray) -> jnp.ndarray:
    r"""Mass formed by an SFR history on its lookback grid, from lookback 0 [Msun].

    The trapezoid over the grid plus the first cell held flat back to lookback 0.
    The grid starts at its first node (1 Myr on the default grid), and the mass
    formed since then is real: without it a 10 Myr constant burst would be
    normalized to an SFR 11 % high (#3228).

    .. math::

        M = \int_{t_0}^{t_{\rm end}} \mathrm{SFR}\,dt + \mathrm{SFR}(t_0)\,t_0

    with :math:`t_0` the first lookback node [yr] and SFR in [Msun/yr].

    Parameters
    ----------
    sfr : array_like, shape (n_age,)
        SFR on the lookback grid [Msun/yr].
    t_lookback : array_like, shape (n_age,)
        Ascending lookback grid [yr].

    Returns
    -------
    jnp.ndarray
        Formed mass [Msun].
    """
    sfr = jnp.asarray(sfr)
    t_lookback = jnp.asarray(t_lookback)
    # Prepending the (0, sfr[0]) node holds the first cell flat; cheaper to differentiate
    # than adding sfr[0] * t[0] (quickstart gradient +1.8k FLOPs against +10.5k).
    t0 = jnp.zeros_like(t_lookback[:1])
    return jnp.trapezoid(jnp.concatenate([sfr[:1], sfr]), jnp.concatenate([t0, t_lookback]))


def _renormalize_to_mass(
    shape: jnp.ndarray, t_lookback: jnp.ndarray, log_total_mass: float
) -> jnp.ndarray:
    """Rescale an unnormalized SFH shape to total stellar mass formed.

    Implements the Bagpipes / Prospector convention: every parametric SFH
    returns a dimensionless shape that is rescaled so that
    ``formed_mass(sfr, t_lookback) = 10**log_total_mass`` exactly.

    Parameters
    ----------
    shape : array_like, shape (n_age,)
        Unnormalized SFR shape [arbitrary units], non-negative.
    t_lookback : array_like, shape (n_age,)
        Lookback time grid [yr].
    log_total_mass : float
        log10 of total stellar mass formed [Msun].

    Returns
    -------
    ndarray, shape (n_age,)
        SFR [Msun/yr] such that ``formed_mass(out, t_lookback) = 10**log_total_mass``.

    Notes
    -----
    **JIT-compatible**: yes, uses ``jnp.trapezoid`` and elementwise ops.

    The mass integral is :func:`formed_mass` (the trapezoid plus the first
    cell back to lookback 0, #3228), so the rescaling is exact at the
    resolution of the input grid. A 1e-30 floor
    on ``mass_norm`` prevents division-by-zero for degenerate (all-zero)
    shapes without changing the answer when the shape is non-trivial.
    """
    mass_norm = formed_mass(shape, t_lookback)
    return (
        shape * (10.0**log_total_mass) / jnp.maximum(mass_norm, representable_denominator(1e-30))
    )


def _trapezoid_cells(t: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Lower and upper bound [yr] of the cell each node of ``t`` has under ``trapezoid``."""
    if t.shape[0] < 2:
        # :func:`formed_mass` holds a lone node's SFR back to lookback 0.
        return jnp.zeros_like(t), t
    # Cells are bounded by neighbor midpoints, and the two END cells stop at
    # their own node rather than being mirrored outward. That is not a detail:
    # ``trapezoid`` weights the end nodes by HALF a spacing, so a mirrored
    # full-width end cell would make the weights inconsistent with the very
    # quadrature this function exists to be exact under.
    mid = 0.5 * (t[1:] + t[:-1])
    edge_lo = jnp.concatenate([t[:1], mid])
    edge_hi = jnp.concatenate([mid, t[-1:]])

    # min/max rather than assuming ascending: a descending grid is a valid
    # representation of the same cells, and silently returning zeros for it is
    # exactly the fail-open pattern this function exists to remove.
    cell_lo = jnp.minimum(edge_lo, edge_hi)
    cell_hi = jnp.maximum(edge_lo, edge_hi)
    return cell_lo, cell_hi


def window_weight(
    t_lookback: jnp.ndarray,
    lo: float | jnp.ndarray = -jnp.inf,
    hi: float | jnp.ndarray = jnp.inf,
) -> jnp.ndarray:
    r"""Fraction of each grid cell lying inside the window ``[lo, hi]``.

    The differentiable replacement for a hard boolean window
    ``(t >= lo) & (t <= hi)``. Point-sampling a step function makes the result a
    **staircase** in ``lo`` and ``hi``: it changes only when a grid node crosses
    a boundary; so its autodiff gradient is zero almost everywhere and any
    gradient-based sampler gets no signal from the boundary parameters (#1374).

    This returns the exact cell average of the window indicator instead:

    .. math::

        w_i = \frac{\left|[c^-_i,\, c^+_i] \cap [\ell,\, h]\right|}{c^+_i - c^-_i},

    where :math:`[c^-_i, c^+_i]` is grid cell :math:`i`, bounded by the midpoints
    to its neighbors (:math:`c^\pm` for the end cells are mirrored outward by half
    a spacing). :math:`w_i` is the fraction of cell :math:`i` covered [dimensionless].

    Parameters
    ----------
    t_lookback : array_like, shape (n_age,)
        Lookback time grid [yr]. Monotone; either direction.
    lo, hi : float or ndarray
        Window bounds [yr], same units as ``t_lookback``. Default to
        :math:`\mp\infty`, i.e. a one-sided window when only one is given.

    Returns
    -------
    ndarray, shape (n_age,)
        Cell-covered fraction in :math:`[0, 1]` [dimensionless].

    Notes
    -----
    **JIT/grad/vmap-safe**: yes, pure elementwise JAX, no boolean indexing.

    Three properties make this the right construction rather than an arbitrary
    smoothing:

    1. **Exact, not approximate.** ``trapezoid`` weights node :math:`i` by
       :math:`(t_{i+1} - t_{i-1})/2`, which is exactly the cell width used here.
       So :math:`\int w \, dt` telescopes to the true window length
       :math:`h - \ell`, and a top-hat renormalized to a target mass carries that
       mass exactly rather than to within a grid cell.
    2. **No free parameter.** A sigmoid window would need a width, and the grid is
       log-spaced so no single width in years is right across the range. The cell
       width *is* the natural scale and it is already implied by the grid.
    3. **Continuous and piecewise-linear** in ``lo``/``hi``, hence a genuine
       nonzero gradient: moving a boundary within a cell changes that cell's weight
       linearly. The hard mask is recovered exactly in the limit of a boundary
       landing on a cell edge, and as the grid refines.

    Only the one or two cells straddling a boundary differ from a hard mask; every
    interior cell is exactly 1 and every exterior cell exactly 0.
    """
    t = jnp.asarray(t_lookback)
    if t.shape[0] < 2:
        # A single node has no neighbor to define a cell; fall back to the point
        # test, which is the only defined answer.
        return jnp.where((t >= lo) & (t <= hi), 1.0, 0.0)

    cell_lo, cell_hi = _trapezoid_cells(t)
    width = cell_hi - cell_lo

    overlap = jnp.clip(jnp.minimum(cell_hi, hi) - jnp.maximum(cell_lo, lo), 0.0, None)
    # Guard a zero-width cell (duplicated grid nodes) without perturbing any
    # normal cell: the numerator is zero there anyway.
    safe_width = jnp.where(width > 0.0, width, 1.0)
    return jnp.clip(overlap / safe_width, 0.0, 1.0)


def _clamp_age(t_lookback: jnp.ndarray) -> jnp.ndarray:
    """Clamp lookback time to [1e5, AGEMAX_YR] to avoid numerical issues.

    Parameters
    ----------
    t_lookback : array
        Lookback time (yr).

    Returns
    -------
    array
        Clamped lookback time.
    """
    return jnp.clip(t_lookback, 1e5, AGEMAX_YR)


def _skewed_gaussian_kernel(
    age: jnp.ndarray, peak_lbt: float, width: float, skew: float
) -> jnp.ndarray:
    """Skewed Gaussian kernel shared by snorm, tsnorm, norm.

    Implements the Robotham+2020 / Bellstedt+2020 formulation:
        X = (age - peak_lbt) / width
        Y = X * exp(skew * arcsinh(X))
        kernel = exp(-Y^2 / 2)

    Parameters
    ----------
    age : array
        Lookback time (yr), should be clamped.
    peak_lbt : float
        Peak lookback time (yr).
    width : float
        Width of the Gaussian (yr).
    skew : float
        Skewness parameter. 0 = symmetric, >0 skews toward older ages.

    Returns
    -------
    array
        Unnormalized kernel values.
    """
    x = (age - peak_lbt) / width
    y = x * jnp.exp(skew * jnp.arcsinh(x))
    return jnp.exp(-(y**2) / 2.0)


# ── Smooth SFH models: all take t_lookback (yr), return SFR (Msun/yr)


def truncated_skewnormal(
    t_lookback: jnp.ndarray,
    log_total_mass: float,
    peak_lbt: float,
    width: float,
    skew: float,
    trunc: float,
) -> jnp.ndarray:
    """Truncated skew-normal star formation history (Bellstedt+2020).

    The most flexible smooth SFH model: a skewed Gaussian kernel multiplied
    by a normal CDF truncation factor that smoothly suppresses star formation
    at recent times (young lookback times).

    Parameters
    ----------
    t_lookback : array_like, shape (n_age,)
        Lookback time [yr].
    log_total_mass : float
        log10 of total stellar mass formed [Msun]. The shape is rescaled so
        that ``formed_mass(sfr, t_lookback) = 10**log_total_mass`` exactly.
    peak_lbt : float
        Peak lookback time [yr].
    width : float
        Gaussian width parameter [yr]. **SSP grid aliasing**: the forward
        model interpolates ``SFR(t)`` at SSP grid points (a point-sample,
        not a bin-integral), so a ``width`` narrower than the local SSP
        grid spacing at the burst peak produces a non-physical staircase
        as the peak crosses adjacent grid boundaries. Rough minimum:
        ``width ≳ 0.3 Gyr`` at peaks < 2 Gyr, ``≳ 0.6 Gyr`` past 5 Gyr.
        See issue #299. ``SEDModel.build`` emits a
        :class:`SFHBurstAliasingWarning` when the chosen ``width`` is
        too narrow for the SSP grid.
    skew : float
        Skewness parameter [dimensionless]. 0 = symmetric, >0 skews toward older ages.
    trunc : float
        Truncation sharpness [dimensionless]. Larger values produce sharper truncation.
        Typical range: 1-10.

    Returns
    -------
    ndarray, shape (n_age,)
        SFR at each lookback time [Msun/yr], non-negative, integrating to
        ``10**log_total_mass`` over the input grid.

    Notes
    -----
    **JIT-compatible**: yes, uses ``jnp`` primitives and ``jax.lax.erfc``.

    **Gradient-safe**: yes, differentiable everywhere except at SFR=0
    (where gradient is ill-defined but finite).

    The SFH shape is:

    .. math::

        S(t) = K(t) \\, T(t)

    rescaled by :math:`10^{\\log M_{\\rm tot}} / \\int S(t)\\,dt` so the total
    stellar mass formed equals :math:`10^{\\log M_{\\rm tot}}`. :math:`K(t)`
    is the skewed Gaussian kernel and :math:`T(t)` is the truncation factor:

    .. math::

        K(t) = \\exp\\left( -\\frac{Y(t)^2}{2} \\right), \\quad
        Y(t) = \\frac{t - t_{\\rm peak}}{w} \\exp(\\gamma \\, \\mathrm{arcsinh}(Y))

    .. math::

        T(t) = \\frac{1}{2} \\mathrm{erfc}\\left( \\frac{t - t_{\\rm peak}}{w \\cdot f_{\\rm trunc} \\sqrt{2}} \\right)  # noqa: E501

    where :math:`w` is width [yr], :math:`\\gamma` is skewness [dimensionless],
    and :math:`f_{\\rm trunc}` is the truncation sharpness [dimensionless].

    **Approximation**: The skewness is implemented via the Robotham+2020
    formulation (arcsinh-based) rather than the classical Owen's lambda
    transformation. This provides better numerical stability and JAX compatibility.

    References
    ----------
    .. [1] S. Bellstedt et al., "Galaxy And Mass Assembly (GAMA): a forensic SED
       reconstruction of the cosmic star formation history and metallicity evolution
       by galaxy type," MNRAS, 498, 5581 (2020). arXiv:2005.11917.
       https://doi.org/10.1093/mnras/staa2620
    .. [2] A. S. G. Robotham et al., "ProSpect: generating spectral energy
       distributions with complex star formation and metallicity histories,"
       MNRAS, 495, 905 (2020). arXiv:2002.06980.
       https://doi.org/10.1093/mnras/staa1116

    Fitted to photometry alone this family's shape is weakly constrained: no budget up to
    4 x (1000 + 2000) at target acceptance 0.85 gave R-hat below 1.01 and divergences at or
    below 1% on both seeds tried (#3871). The build warns
    (``SFHWeaklyConstrainedWarning``). This was not tested with a spectrum.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from tengri.components.stellar.sfh import truncated_skewnormal
    >>> t = jnp.linspace(0.0, 13.7e9, 100)
    >>> sfr = truncated_skewnormal(
    ...     t, log_total_mass=10.0, peak_lbt=5e9, width=2e9, skew=0.0, trunc=5.0
    ... )
    >>> sfr.shape
    (100,)
    """
    age = _clamp_age(t_lookback)
    kernel = _skewed_gaussian_kernel(age, peak_lbt, width, skew)
    # Truncation: 1 - Phi(x) = 0.5 * erfc(x / sqrt(2))
    # Using jax.lax.erfc directly avoids scipy.stats dispatch overhead,
    # producing a simpler XLA graph (~6x faster CDF inside fused kernels).
    x = (age - peak_lbt) / (width * trunc)
    trunc_factor = 0.5 * jax.lax.erfc(x * device_table(_INV_SQRT2))
    shape = jnp.maximum(kernel * trunc_factor, 0.0)
    return _renormalize_to_mass(shape, t_lookback, log_total_mass)


# Short alias registered in SFH_REGISTRY
tsnorm = truncated_skewnormal


def skewnormal(
    t_lookback: jnp.ndarray,
    log_total_mass: float,
    peak_lbt: float,
    width: float,
    skew: float,
) -> jnp.ndarray:
    """Skew-normal SFH (Robotham+2020).

    Like truncated_skewnormal but without truncation.

    Parameters
    ----------
    t_lookback : array_like, shape (n_age,)
        Lookback time [yr].
    log_total_mass : float
        log10 of total stellar mass formed [Msun]. The shape is rescaled so
        that ``formed_mass(sfr, t_lookback) = 10**log_total_mass`` exactly.
    peak_lbt : float
        Peak lookback time [yr].
    width : float
        Gaussian width [yr].
    skew : float
        Skewness parameter [dimensionless]. 0 = symmetric, >0 skews toward older ages.

    Returns
    -------
    ndarray, shape (n_age,)
        SFR at each lookback time [Msun/yr], non-negative.

    Notes
    -----
    **JIT-compatible**: yes, all operations use ``jnp`` primitives.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from tengri.components.stellar.sfh import skewnormal
    >>> t = jnp.logspace(7, 10.14, 64)
    >>> sfr = skewnormal(t, log_total_mass=10.0, peak_lbt=3e9, width=1e9, skew=1.0)
    >>> sfr.shape
    (64,)
    """
    age = _clamp_age(t_lookback)
    kernel = _skewed_gaussian_kernel(age, peak_lbt, width, skew)
    shape = jnp.maximum(kernel, 0.0)
    return _renormalize_to_mass(shape, t_lookback, log_total_mass)


# Short alias registered in SFH_REGISTRY
snorm = skewnormal


def gaussian(
    t_lookback: jnp.ndarray,
    log_total_mass: float,
    peak_lbt: float,
    width: float,
) -> jnp.ndarray:
    """Gaussian (normal) SFH: skewnormal with skew=0.

    Parameters
    ----------
    t_lookback : array_like, shape (n_age,)
        Lookback time [yr].
    log_total_mass : float
        log10 of total stellar mass formed [Msun]. The shape is rescaled so
        that ``formed_mass(sfr, t_lookback) = 10**log_total_mass`` exactly.
    peak_lbt : float
        Peak lookback time [yr].
    width : float
        Gaussian width [yr].

    Returns
    -------
    ndarray, shape (n_age,)
        SFR at each lookback time [Msun/yr], non-negative.

    Notes
    -----
    **JIT-compatible**: yes, all operations use ``jnp`` primitives.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from tengri.components.stellar.sfh import gaussian
    >>> t = jnp.logspace(7, 10.14, 64)
    >>> sfr = gaussian(t, log_total_mass=10.0, peak_lbt=3e9, width=1e9)
    >>> sfr.shape
    (64,)
    """
    return skewnormal(t_lookback, log_total_mass, peak_lbt, width, skew=0.0)


# Short alias registered in SFH_REGISTRY
norm = gaussian


def lognormal(
    t_lookback: jnp.ndarray,
    log_total_mass: float,
    peak: float,
    width: float,
    age: float,
) -> jnp.ndarray:
    r"""Log-normal SFH peaked in cosmic time since formation.

    .. math::

       \mathrm{SFR}(T) \propto \frac{1}{T}
       \exp\!\Bigl[-\tfrac{1}{2}\bigl(\ln T - \mu\bigr)^2 / \sigma^2\Bigr],
       \quad T = \mathrm{age} - t_{\mathrm{lb}} \ge 0

    where :math:`T` is **cosmic time since galaxy formation**,
    :math:`t_{\mathrm{lb}}` is lookback time. The mode (peak) is located at
    :math:`T_{\mathrm{mode}} = \exp(\mu - \sigma^2) = \text{peak}`, and
    :math:`\sigma = \text{width} \times \ln(10)` (converting from log10-space
    width in dex). Rescaled so the integrated mass equals
    ``10**log_total_mass``.

    **Convention.** With ``age`` set to the age of the universe at the
    source redshift, the peak sits at cosmic time ``peak`` after the Big
    Bang: the same direction as Carnall+2018 / BAGPIPES ``lognormal``.
    The time variable handed in is always lookback time; the cosmic-time
    conversion ``T = age - t_lookback`` happens here. Resolves the
    time-reversal of #514.

    The ``1/T`` Jacobian factor arises from the change of variables in the
    lognormal probability distribution and is essential for matching the
    Carnall et al. (2018) formulation exactly.

    Parameters
    ----------
    t_lookback : array_like, shape (n_age,)
        Lookback time [yr].
    log_total_mass : float
        log10 of total stellar mass formed [Msun]. The shape is rescaled so
        that ``formed_mass(sfr, t_lookback) = 10**log_total_mass`` exactly.
    peak : float
        Peak location (mode) in cosmic time since formation [yr].
    width : float
        Width in log10(T) space [dex]. Converted internally to natural-log
        standard deviation σ = width × ln(10).
    age : float
        Cosmic time available for star formation [yr] = lookback time of
        formation. Set to ``age_of_universe(z)`` for BAGPIPES direction.
        SFR is zero before formation (``t_lookback > age``).

    Returns
    -------
    ndarray, shape (n_age,)
        SFR at each lookback time [Msun/yr], non-negative.

    Notes
    -----
    **JIT-compatible**: yes, all operations use ``jnp`` primitives.

    **Gradient-safe**: yes, the 1/T factor is computed using safe division
    to avoid NaN leakage in gradients when T ≤ 0.

    Fitted to photometry alone this family's shape is weakly constrained: no budget up to
    4 x (1000 + 2000) at target acceptance 0.85 gave R-hat below 1.01 and divergences at or
    below 1% on both seeds tried (#3871). The build warns
    (``SFHWeaklyConstrainedWarning``). This was not tested with a spectrum.

    References
    ----------
    .. [1] A. C. Carnall et al., "Inferring the star formation histories of
       massive quiescent galaxies with BAGPIPES: evidence for multiple
       quenching mechanisms," MNRAS, 480, 4379 (2018). arXiv:1712.04452.
       https://doi.org/10.1093/mnras/sty2169

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from tengri.components.stellar.sfh import lognormal
    >>> t = jnp.logspace(7, 10.14, 64)
    >>> sfr = lognormal(t, log_total_mass=10.0, peak=3e9, width=0.3, age=13.6e9)
    >>> sfr.shape
    (64,)
    """
    # Cosmic time since formation; SFR is zero before the galaxy formed.
    T = age - t_lookback

    # Convert width from log10 space (dex) to natural-log space.
    sigma_ln = width * jnp.log(10.0)

    # Compute the mean in natural-log space such that the mode is at peak.
    # Mode of lognormal: exp(mu - sigma^2) = peak
    # => mu = ln(peak) + sigma^2
    ln_peak = jnp.log(jnp.maximum(peak, 1e5))
    mu = ln_peak + sigma_ln**2

    # Safe computation for T > 0 using a dummy value for the masked region.
    # Use T=peak (so ln(T)=mu) to keep both the 1/T and exp terms finite
    # during backward passes when T <= 0 is masked.
    T_safe = jnp.where(T > 0.0, T, peak)
    ln_T = jnp.log(T_safe)
    inv_T = 1.0 / T_safe

    # Lognormal kernel: (1/T) * exp(-(ln(T) - mu)^2 / (2*sigma^2))
    # Masked nodes get -inf, or the shift below overflows them in float32 (NaN gradient).
    exponent = jnp.where(T > 0.0, -0.5 * ((ln_T - mu) / sigma_ln) ** 2, -jnp.inf)
    # Only the shape matters (it is renormalized below). Measured from its largest value, a
    # peak far after the observation epoch does not underflow to a history with no mass.
    top = jnp.max(exponent)
    exponent = exponent - jax.lax.stop_gradient(jnp.where(jnp.isfinite(top), top, 0.0))
    kernel = inv_T * jnp.exp(exponent)

    # Partial-cell weight at the support boundary.
    #
    # The density is integrable at T -> 0 for any width, but at large width it
    # approaches zero so slowly that it is effectively flat across the whole
    # grid: at width 2.14 dex the kernel varies by about a factor of four over
    # four decades in T. A hard mask then makes each age-grid node switch on at
    # a value comparable to every other node's, and since `shape` is
    # point-sampled and integrated by trapezoid, the integral jumps every time
    # the moving boundary T = age - t_lookback crosses a node.
    #
    # That is a quadrature artifact, not physics, so the correction is
    # quadrature: weight the boundary cell by the fraction of it that lies
    # inside the support. The scale is the local grid spacing, which the
    # problem already fixes -- there is no taper length to choose. Measured on
    # FSPS MIST C3K at width 2.14 dex, this takes an age sweep from 89 steps
    # above four times the median step to zero, and it is a no-op wherever the
    # kernel was already small at onset, which is every width the mask handled
    # correctly before.
    # A zero-width cell (duplicated grid node) has no partial-cell extent: it is
    # the point test ``T > 0``. The division is double-where guarded so its
    # reverse pass never forms ``T / 0``. The dense integrand carries
    # repeated top nodes past the oldest template (the extension to the age of
    # the universe at z), where the cotangent of ``T / 0`` would be ``0 / 0`` and the
    # photometry gradient wrt ``sfh_lnorm_age_gyr`` NaN while its forward
    # value stays finite (#2934).
    spacing = jnp.abs(jnp.gradient(t_lookback))
    has_width = spacing > 0.0
    safe_spacing = jnp.where(has_width, spacing, 1.0)
    u = jnp.where(
        has_width,
        jnp.clip(T / safe_spacing, 0.0, 1.0),
        jnp.where(T > 0.0, 1.0, 0.0),
    )
    # Smoothstep rather than the ramp itself. A linear partial-cell weight is
    # continuous but kinked where it saturates, and a kink in the integrand is
    # a kink in the gradient: it took the worst |FD/AD - 1| over a 161-point
    # age scan from 7.7 to 0.22, against 0.0021 for delayed-tau on the same
    # scan. 3u^2 - 2u^3 has zero slope at both ends, so the weight joins the
    # interior smoothly and the derivative has no corner to cross.
    partial_cell = u * u * (3.0 - 2.0 * u)
    shape = jnp.where(T > 0.0, kernel * partial_cell, 0.0)
    return _renormalize_to_mass(jnp.maximum(shape, 0.0), t_lookback, log_total_mass)


# Short alias registered in SFH_REGISTRY
lnorm = lognormal


def double_powerlaw(
    t_lookback: jnp.ndarray,
    alpha: float,
    beta: float,
    tau: float,
    norm: float,
    *,
    age: float,
) -> jnp.ndarray:
    """Double power law star formation history (Carnall+2018, BAGPIPES).

    A flexible two-parameter SFH model that peaks near a characteristic timescale
    and can smoothly transition between rising and declining phases.

    Parameters
    ----------
    t_lookback : array_like, shape (n_age,)
        Lookback time [yr].
    alpha : float
        Falling (late-time) slope exponent [dimensionless].
        Controls the decline from peak to present. Larger alpha = steeper decline.
        Typical range: 0.5-4.
    beta : float
        Rising (early-time) slope exponent [dimensionless].
        Controls the rise from formation to peak. Larger beta = steeper rise.
        Typical range: 0.3-3.
    tau : float
        Turnover timescale [yr]. Approximately when SFR peaks in cosmic time since
        formation.
    norm : float
        Normalization factor [Msun/yr]. Note: this controls overall amplitude,
        not stellar mass. :math:`M_\\star = \\int \\mathrm{SFR}(t) \\, dt` is derived.
    age : float
        Cosmic time available for star formation [yr]. Set to the age of the
        universe at the source redshift. SFR is zero for ``t_lookback > age``
        (before formation).

    Returns
    -------
    ndarray, shape (n_age,)
        SFR at each lookback time [Msun/yr].

    Notes
    -----
    **JIT-compatible**: yes, all operations use ``jnp`` primitives.

    **Gradient-safe**: yes, differentiable everywhere for positive tau and age.

    The double power law SFH is evaluated in cosmic time since formation:

    .. math::

        \\mathrm{SFR}(T) = \\frac{n}{(T/\\tau)^\\alpha + (T/\\tau)^{-\\beta}}

    where :math:`T = \\mathrm{age} - t_{\\rm lookback}` is cosmic time since
    formation, :math:`\\tau` is the turnover timescale, and :math:`\\alpha`,
    :math:`\\beta` are the falling and rising slopes [dimensionless].
    The SFR is exactly zero for :math:`T \\le 0` (before formation, i.e.
    :math:`t_{\\rm lookback} \\ge \\mathrm{age}`).

    In **cosmic time T** (age since formation):
    :math:`\\alpha` controls the declining phase (after peak at :math:`T = \\tau`),
    :math:`\\beta` controls the rising phase (before peak).

    In **lookback time** (as plotted, left-to-right with increasing age):
    The peak is at lookback :math:`t_{\\rm lb} = \\mathrm{age} - \\tau`.
    Left side (small lookback, recent): declining phase (controlled by alpha).
    Right side (large lookback, ancient): rising phase (controlled by beta).

    References
    ----------
    .. [1] A. C. Carnall et al., "Inferring the star formation histories of massive
       quiescent galaxies with BAGPIPES: evidence for multiple quenching mechanisms,"
       MNRAS, 480, 4379 (2018). arXiv:1712.04452.
       https://doi.org/10.1093/mnras/sty2169
    .. [2] P. S. Behroozi, R. H. Wechsler, C. Conroy, "The Average Star Formation Histories of
       Galaxies in Dark Matter Halos from z = 0-8," ApJ, 770, 57 (2013). arXiv:1207.6105.
       https://doi.org/10.1088/0004-637X/770/1/57

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from tengri import double_powerlaw
    >>> t = jnp.linspace(1e6, 13.7e9, 100)
    >>> age = 13.7e9
    >>> sfr = double_powerlaw(t, alpha=1.5, beta=2.0, tau=3e9, norm=10.0, age=age)
    >>> sfr.shape
    (100,)
    """
    # Cosmic time since formation; SFR is zero before formation (T <= 0).
    # Use a finite positive dummy (tau) for the masked T <= 0 region rather than
    # jnp.inf: inf**alpha and its derivative are NaN/inf, and the NaN leaks through
    # the jnp.where VJP, poisoning the gradient w.r.t. alpha whenever any grid point
    # has lookback >= age. The double-where keeps both branches finite so the mask
    # cleanly zeroes the dead region in forward and backward passes.
    T = age - t_lookback
    T_safe = jnp.where(T > 0.0, T, tau)
    x = T_safe / tau
    shape = jnp.where(T > 0.0, 1.0 / (x**alpha + x ** (-beta)), 0.0)
    return norm * shape


def dpl(
    t_lookback: jnp.ndarray,
    alpha: float,
    beta: float,
    tau: float,
    age: float,
    log_total_mass: float,
) -> jnp.ndarray:
    r"""Double power-law SFH (Carnall+2018 / BAGPIPES ``dblplaw``).

    .. math::

       \mathrm{SFR}(T) \propto
       \bigl[(T/\tau)^{\alpha} + (T/\tau)^{-\beta}\bigr]^{-1},
       \quad T = \mathrm{age} - t_{\mathrm{lb}} \ge 0

    where :math:`T` is **cosmic time since galaxy formation** and
    :math:`t_{\mathrm{lb}}` is lookback time. The SFR turns over at
    :math:`T = \tau\,(\beta/\alpha)^{1/(\alpha+\beta)}`. The shape is
    rescaled so the integrated mass equals ``10**log_total_mass``.

    **Convention.** Matches Carnall et al. (2018) and BAGPIPES
    ``dblplaw`` exactly when ``age`` is the age of the universe at the
    source redshift (BAGPIPES measures the double power-law forward
    from the Big Bang, i.e. formation at ``T = 0``). The time variable
    handed in is always lookback time; the cosmic-time conversion
    ``T = age - t_lookback`` happens here, the same way
    :func:`sfhdelayed` does it.

    Parameters
    ----------
    t_lookback : array_like, shape (n_age,)
        Lookback time [yr].
    alpha : float
        Falling (late-time) slope exponent [dimensionless]. Typical 0.5-4.
    beta : float
        Rising (early-time) slope exponent [dimensionless]. Typical 0.3-3.
    tau : float
        Turnover timescale [yr], in cosmic time since formation.
    age : float
        Cosmic time available for star formation [yr] = lookback time of
        formation. Set to ``age_of_universe(z)`` for BAGPIPES parity.
        SFR is zero before formation (``t_lookback > age``).
    log_total_mass : float
        log10 of total stellar mass formed [Msun]. The shape is rescaled
        so that ``formed_mass(sfr, t_lookback) = 10**log_total_mass``.

    Returns
    -------
    ndarray, shape (n_age,)
        SFR at each lookback time [Msun/yr].

    Notes
    -----
    **JIT-compatible**: yes, all operations use ``jnp`` primitives.

    See :func:`double_powerlaw` for the bare shape (no formation anchor).

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from tengri import dpl
    >>> t = jnp.logspace(7, 10.14, 64)
    >>> sfr = dpl(t, alpha=1.5, beta=0.5, tau=3e9, age=13.6e9, log_total_mass=10.0)
    >>> sfr.shape
    (64,)
    """
    # Cosmic time since formation; SFR is zero before the galaxy formed.
    # Use a *finite* positive dummy (tau, so x = 1) for the masked T <= 0
    # region rather than jnp.inf: inf**alpha and its derivative are NaN/inf,
    # and the NaN leaks through the jnp.where VJP, poisoning the gradient
    # w.r.t. alpha whenever any grid point has lookback >= age. The double-
    # where keeps both branches finite so the mask cleanly zeroes the dead
    # region in forward *and* backward passes (same pattern as lognormal).
    T = age - t_lookback
    T_safe = jnp.where(T > 0.0, T, tau)
    x = T_safe / tau
    shape = jnp.where(T > 0.0, 1.0 / (x**alpha + x ** (-beta)), 0.0)
    return _renormalize_to_mass(jnp.maximum(shape, 0.0), t_lookback, log_total_mass)


def dpl_lookback(
    t_lookback: jnp.ndarray,
    peak: float,
    alpha: float,
    beta: float,
    age: float,
    end: float,
    log_total_mass: float,
) -> jnp.ndarray:
    r"""Double power-law SFH written in **lookback time**.

    .. math::

       \mathrm{SFR}(t_{\mathrm{lb}}) \propto
       \bigl[(t_{\mathrm{lb}}/t_{\mathrm{peak}})^{\alpha}
             + (t_{\mathrm{lb}}/t_{\mathrm{peak}})^{-\beta}\bigr]^{-1},
       \qquad t_{\mathrm{end}} \le t_{\mathrm{lb}} \le t_{\mathrm{age}}

    and zero outside that window, where :math:`t_{\mathrm{lb}}` is lookback time
    [yr], :math:`t_{\mathrm{peak}}` the turnover lookback time [yr],
    :math:`\alpha` the slope on the old side (large lookback), :math:`\beta` the
    slope on the young side (small lookback), and
    :math:`t_{\mathrm{end}}`, :math:`t_{\mathrm{age}}` the young and old
    truncation lookback times [yr]. The shape is rescaled so the integrated mass
    equals ``10**log_total_mass``.

    Parameters
    ----------
    t_lookback : array_like, shape (n_age,)
        Lookback time [yr].
    peak : float
        Turnover lookback time [yr]. The SFR peaks at
        :math:`t_{\mathrm{peak}}(\beta/\alpha)^{1/(\alpha+\beta)}`.
    alpha : float
        Old-side slope exponent [dimensionless]. Typical 0.5-4.
    beta : float
        Young-side slope exponent [dimensionless]. Typical 0.3-3.
    age : float
        Older truncation lookback time [yr]; SFR is zero for
        ``t_lookback > age``.
    end : float
        Younger truncation lookback time [yr]; SFR is zero for
        ``t_lookback < end``. 0 means star formation continues to the epoch of
        observation.
    log_total_mass : float
        log10 of total stellar mass formed [Msun]. The shape is rescaled so that
        ``formed_mass(sfr, t_lookback) = 10**log_total_mass``.

    Returns
    -------
    ndarray, shape (n_age,)
        SFR at each lookback time [Msun/yr].

    Notes
    -----
    **JIT/grad/vmap-safe**: yes, pure elementwise JAX; the truncation uses
    :func:`window_weight`, so both boundaries carry a nonzero gradient.

    **Convention: this is NOT :func:`dpl`.** Both apply the same algebra, but to
    different time variables, and the form is not symmetric under
    :math:`T \leftrightarrow \mathrm{age} - T`, so the two are genuinely
    different models rather than a reparameterization of one another. :func:`dpl`
    is BAGPIPES ``dblplaw`` (Carnall et al. 2018 [1]_): the argument is
    :math:`T = \mathrm{age} - t_{\mathrm{lb}}`, cosmic time **since formation**,
    so ``tau`` is a turnover measured forward from the Big Bang. Here the
    argument is the stellar age itself, so ``peak`` is a turnover measured back
    from the epoch of observation. Reach for :func:`dpl` to compare with
    BAGPIPES/Carnall; ``dpl`` remains the default double power law.

    **Sign of** :math:`\beta`. The second term carries a *negative* exponent
    here, as in Carnall et al. 2018 [1]_ and in :func:`dpl`. An interior peak
    therefore requires :math:`\beta > 0`; a negative :math:`\beta` gives a
    monotonically declining history that diverges as
    :math:`t_{\mathrm{lb}} \to 0`. The declared prior on
    ``sfh_dpl_lookback_beta`` is positive, which spans exactly the peaked
    family.

    **The** ``t_lookback = 0`` **node returns exactly zero.** For
    :math:`\beta > 0` that is the limit; for :math:`\beta < 0` the limit is
    :math:`+\infty` and this returns 0 instead, deliberately, because an
    infinity there poisons the mass normalization and the gradient of every
    other node. That branch is outside the declared prior, and any grid whose
    first node is above zero is unaffected either way.

    Uses the double power-law parameterization of Carnall et al. 2018 [1]_
    (BAGPIPES ``dblplaw``), the same shape :func:`dpl` implements, applied to
    lookback time.

    References
    ----------
    .. [1] A. C. Carnall et al., "Inferring the star formation histories of
       massive quiescent galaxies with BAGPIPES: evidence for multiple quenching
       mechanisms," MNRAS, 480, 4379 (2018). arXiv:1712.04452.
       https://doi.org/10.1093/mnras/sty2169

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from tengri.components.stellar.sfh import dpl_lookback
    >>> t = jnp.logspace(7, 10.14, 64)
    >>> sfr = dpl_lookback(
    ...     t, peak=2e9, alpha=2.0, beta=1.0, age=10e9, end=0.0, log_total_mass=10.0
    ... )
    >>> sfr.shape
    (64,)
    """
    # ``t_lookback = 0`` sends x**(-beta) to +inf, so the true SFR there is 0.
    # Evaluating that branch anyway leaks inf (and a NaN VJP) through the
    # ``where``, so substitute a finite positive dummy (``peak``, i.e. x = 1)
    # in the dead region and mask it out afterwards -- the same double-``where``
    # the ``dpl`` sibling above uses for its formation anchor.
    positive = t_lookback > 0.0
    t_safe = jnp.where(positive, t_lookback, peak)
    x = t_safe / peak
    shape = jnp.where(positive, 1.0 / (x**alpha + x ** (-beta)), 0.0)
    shape = shape * window_weight(t_lookback, end, age)
    return _renormalize_to_mass(jnp.maximum(shape, 0.0), t_lookback, log_total_mass)


def constant(
    t_lookback: jnp.ndarray,
    log_total_mass: float,
    start: float = 0.0,
    end: float = AGEMAX_YR,
) -> jnp.ndarray:
    """Constant SFR between start and end lookback times.

    Shape is a top-hat (1 inside [start, end], 0 outside); rescaled so the
    integrated mass equals ``10**log_total_mass``.

    Parameters
    ----------
    t_lookback : array_like, shape (n_age,)
        Lookback time [yr].
    log_total_mass : float
        log10 of total stellar mass formed [Msun].
    start : float
        Younger lookback boundary [yr]. Default 0 (present). Maps from user-facing
        ``sfh_const_end_gyr``.
    end : float
        Older lookback boundary [yr]. Default AGEMAX_YR. Maps from user-facing
        ``sfh_const_start_gyr``.

    Returns
    -------
    ndarray, shape (n_age,)
        SFR at each lookback time [Msun/yr], flat between start and end, zero outside.

    Notes
    -----
    **JIT-compatible**: yes, uses ``jnp.where`` and element-wise operations.

    Internal convention: ``start <= t_lookback <= end`` (both in lookback time).
    The user-facing API names are reversed for chronological intuition.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from tengri.components.stellar.sfh import constant
    >>> t = jnp.logspace(7, 10.14, 64)
    >>> sfr = constant(t, log_total_mass=10.0, start=5e8, end=5e9)
    >>> sfr.shape
    (64,)
    """
    # Cell-averaged window, not a point-sampled step: see ``window_weight``. A
    # hard mask makes this a staircase in ``start``/``end`` -- zero autodiff
    # gradient everywhere, so a gradient sampler cannot fit the bounds at all
    # (#1374) -- and mis-normalizes the mass by up to a grid cell.
    shape = window_weight(t_lookback, start, end)
    return _renormalize_to_mass(shape, t_lookback, log_total_mass)


def exponential(
    t_lookback: jnp.ndarray,
    log_total_mass: float,
    tau: float,
    start: float = 0.0,
) -> jnp.ndarray:
    """Declining exponential SFH: forms stars in ``[0, start]``, from ``start`` outward.

    ``start`` is the lookback time of SF onset (galaxy formation): shape is
    ``exp(-(start - t) / tau)`` for ``0 <= t <= start``, zero outside --
    maximal at formation (``t = start``), declining toward the present, the
    same ``T = age - t_lookback`` convention as :func:`declining_exponential`
    with ``start`` playing the role ``age`` does there. Rescaled so the
    integrated mass equals ``10**log_total_mass``.

    Parameters
    ----------
    t_lookback : array_like, shape (n_age,)
        Lookback time [yr].
    log_total_mass : float
        log10 of total stellar mass formed [Msun].
    tau : float
        e-folding timescale [yr].
    start : float
        Lookback time of SF onset (galaxy formation) [yr]. Default 0
        (formed at the present, degenerate).

    Returns
    -------
    ndarray, shape (n_age,)
        SFR at each lookback time [Msun/yr].

    Notes
    -----
    **JIT-compatible**: yes, uses ``jnp`` primitives for exponential and masking.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from tengri.components.stellar.sfh import exponential
    >>> t = jnp.logspace(7, 10.14, 64)
    >>> sfr = exponential(t, log_total_mass=10.0, tau=2e9, start=5e9)
    >>> sfr.shape
    (64,)
    """
    # Clamped so the exponential is finite where the window is zero, then the
    # cell-averaged window multiplies (#1374; a hard ``dt >= 0`` step left
    # ``start`` with exactly zero autodiff gradient). Mirrors
    # ``declining_exponential``'s ``age - t_lookback`` exactly, with ``start``
    # in the role ``age`` plays there.
    dt = jnp.maximum(start - t_lookback, 0.0)
    shape = jnp.exp(-dt / tau) * window_weight(t_lookback, 0.0, start)
    return _renormalize_to_mass(shape, t_lookback, log_total_mass)


def delayed_exponential(
    t_lookback: jnp.ndarray,
    log_total_mass: float,
    tau: float,
    start: float = 0.0,
) -> jnp.ndarray:
    """Delayed exponential SFH: forms stars in ``[0, start]``, peaking at cosmic time ``tau``.

    ``start`` is the lookback time of SF onset (galaxy formation). In cosmic
    time since formation ``T = start - t_lookback`` (``0 <= T <= start``, the
    same convention :func:`sfhdelayed` uses with ``start`` playing the role
    ``age`` does there), shape is ``(T/tau) * exp(-T/tau + 1)``: rises from 0
    at formation, peaks at cosmic time ``T = tau`` (lookback ``start - tau``),
    declines toward the present. Zero outside ``[0, start]``. Rescaled so the
    integrated mass equals ``10**log_total_mass``.

    Parameters
    ----------
    t_lookback : array_like, shape (n_age,)
        Lookback time [yr].
    log_total_mass : float
        log10 of total stellar mass formed [Msun].
    tau : float
        Timescale [yr]. Peak shape value occurs at cosmic time ``tau`` after
        formation (lookback ``start - tau``).
    start : float
        Lookback time of SF onset (galaxy formation) [yr]. Default 0
        (formed at the present, degenerate).

    Returns
    -------
    ndarray, shape (n_age,)
        SFR at each lookback time [Msun/yr].

    Notes
    -----
    **JIT-compatible**: yes, all operations use ``jnp`` primitives.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from tengri.components.stellar.sfh import delayed_exponential
    >>> t = jnp.logspace(7, 10.14, 64)
    >>> sfr = delayed_exponential(t, log_total_mass=10.0, tau=2e9, start=5e9)
    >>> sfr.shape
    (64,)
    """
    dt = jnp.maximum(start - t_lookback, 0.0)  # finite outside the window too
    ratio = dt / tau
    raw = ratio * jnp.exp(-ratio + 1.0)
    shape = jnp.maximum(raw, 0.0) * window_weight(t_lookback, 0.0, start)
    return _renormalize_to_mass(shape, t_lookback, log_total_mass)


def sfhdelayed(
    t_lookback: jnp.ndarray,
    log_total_mass: float,
    tau: float,
    age: float,
) -> jnp.ndarray:
    """τ-delayed SFH: matches CIGALE ``sfh_delayed`` / Bagpipes ``delayed`` (#406).

    .. math::

       \\mathrm{SFR}(T) \\propto T \\, \\exp(-T / \\tau),
       \\quad T = \\mathrm{age} - t_{\\mathrm{lb}} \\geq 0

    SFR rises from 0 at galaxy formation (``T = 0``), peaks at cosmic-time
    ``T = τ`` (lookback ``age − τ``), and declines toward the present
    (``T = age``). Zero before formation (``t_lb > age``).

    Distinct from :func:`declining_exponential` (registered as ``"tau"``),
    which peaks at galaxy formation (FSPS ``sfh=1`` / Bagpipes
    ``exponential``). The two functions have the same parameter set but
    physically different shapes: see "Notes" below for the comparison.

    Parameters
    ----------
    t_lookback : array_like, shape (n_age,)
        Lookback time [yr].
    log_total_mass : float
        log10 of total stellar mass formed [Msun].
    tau : float
        Timescale [yr]. Cosmic-time location of the SFR peak relative
        to galaxy formation.
    age : float
        Galaxy age [yr] = lookback time of formation. Required ``> τ``
        for the peak to lie inside the observable window.

    Returns
    -------
    ndarray, shape (n_age,)
        SFR at each lookback time [Msun/yr]. Mass-conserving:
        ``formed_mass(out, t_lookback) == 10**log_total_mass`` to
        floating-point precision.

    Notes
    -----
    **JIT-compatible**: yes, pure ``jnp`` primitives.

    **Comparison with the ``"tau"`` shape** (``declining_exponential``):

    +-----------------------+------------------------+--------------------------+
    | Registry name         | Peak in cosmic time T  | Upstream equivalents     |
    +=======================+========================+==========================+
    | ``tengri.tau``        | T = 0 (formation)      | FSPS ``sfh=1``,          |
    |                       |                        | Bagpipes ``exponential`` |
    +-----------------------+------------------------+--------------------------+
    | ``tengri.delayed``    | T = τ                  | CIGALE ``sfh_delayed``,  |
    | (this function)       |                        | Bagpipes ``delayed``     |
    +-----------------------+------------------------+--------------------------+

    Reproduction-notebook audit (#385) traced a wavelength-dependent
    CIGALE-vs-tengri drift to comparing ``tengri.tau`` against
    ``CIGALE.sfhdelayed``: physically different SFHs with the same
    name. This function closes that gap.

    References
    ----------
    .. [1] M. Boquien et al., "CIGALE: a Python Code Investigating
       Galaxy Emission," A&A 622, A103 (2019).
       https://doi.org/10.1051/0004-6361/201834156
    .. [2] A. C. Carnall et al., "Inferring the star formation histories
       of massive quiescent galaxies with BAGPIPES: evidence for multiple quenching
       mechanisms," MNRAS 480, 4379
       (2018). https://doi.org/10.1093/mnras/sty2169
    """
    dt = age - t_lookback  # cosmic time elapsed since galaxy formation
    # Clamp before the exponential so ``raw`` is finite outside the window too:
    # the smooth window below MULTIPLIES rather than selects, and inf * 0 = nan.
    # Inside the window dt >= 0 already, so no in-window value changes.
    dt_safe = jnp.maximum(dt, 0.0)
    raw = dt_safe * jnp.exp(-dt_safe / tau)
    shape = raw * window_weight(t_lookback, 0.0, age)
    return _renormalize_to_mass(shape, t_lookback, log_total_mass)


def declining_exponential(
    t_lookback: jnp.ndarray,
    log_total_mass: float,
    tau: float,
    age: float,
) -> jnp.ndarray:
    """Declining tau SFH in lookback time: matches FSPS sfh=1 / bagpipes 'exponential'.

    In cosmic time T, the standard tau model is SFR(T) ∝ exp(-T/tau) for
    ``0 <= T <= age``. Converting T = age - t_lb gives a shape that *increases*
    going back in lookback time (galaxy formed with highest SFR, declining to
    the present). This is opposite to ``exponential``.

    **NOT the same as CIGALE ``sfh_delayed`` / Bagpipes ``delayed``**: those
    peak at cosmic time T = τ, not T = 0. For that shape use
    :func:`sfhdelayed` (registered as ``"delayed"``).

    Rescaled so the integrated mass equals ``10**log_total_mass``.

    Parameters
    ----------
    t_lookback : array_like, shape (n_age,)
        Lookback time [yr].
    log_total_mass : float
        log10 of total stellar mass formed [Msun].
    tau : float
        e-folding timescale [yr]. Larger tau = slower decline.
    age : float
        Galaxy age [yr] = lookback time of galaxy formation.

    Returns
    -------
    ndarray, shape (n_age,)
        SFR at each lookback time [Msun/yr].

    Notes
    -----
    **JIT-compatible**: yes, uses ``jnp`` primitives for exponential and masking.
    """
    dt = age - t_lookback  # cosmic time elapsed since galaxy formation
    # Clamped so ``raw`` stays finite where the window is zero (inf * 0 = nan).
    # dt >= 0 throughout the window, so in-window values are untouched.
    dt_safe = jnp.maximum(dt, 0.0)
    raw = jnp.exp(-dt_safe / tau)
    shape = raw * window_weight(t_lookback, 0.0, age)
    return _renormalize_to_mass(shape, t_lookback, log_total_mass)


def trunc_exp(
    t_lookback: jnp.ndarray,
    log_total_mass: float,
    tau: float,
    age: float,
    end: float = 0.0,
) -> jnp.ndarray:
    r"""Exponential SFH truncated at **both** ends.

    .. math::

       \mathrm{SFR}(t_{\mathrm{lb}}) \propto
       \exp\!\left(-\frac{t_{\mathrm{age}} - t_{\mathrm{lb}}}{\tau}\right),
       \qquad t_{\mathrm{end}} \le t_{\mathrm{lb}} \le t_{\mathrm{age}}

    and zero outside, where :math:`t_{\mathrm{lb}}` is lookback time [yr],
    :math:`t_{\mathrm{age}}` the lookback time of formation [yr],
    :math:`t_{\mathrm{end}}` the lookback time at which star formation stops
    [yr], and :math:`\tau` the e-folding timescale [yr]. The exponent's argument
    :math:`t_{\mathrm{age}} - t_{\mathrm{lb}}` is cosmic time elapsed since
    formation. The shape is rescaled so the integrated mass equals
    ``10**log_total_mass``.

    Parameters
    ----------
    t_lookback : array_like, shape (n_age,)
        Lookback time [yr].
    log_total_mass : float
        log10 of total stellar mass formed [Msun].
    tau : float
        Signed e-folding timescale [yr]; must be non-zero. **Positive**
        :math:`\tau` declines in cosmic time (the SFR *rises* with lookback
        age: highest at formation, lowest at ``end``), which is the classic
        tau model. **Negative** :math:`\tau` rises in cosmic time.
    age : float
        Lookback time of formation [yr]; SFR is zero for ``t_lookback > age``.
    end : float, optional
        Lookback time at which star formation ceases [yr]; SFR is zero for
        ``t_lookback < end``. Default 0.0 (star formation continues to the
        epoch of observation), which reduces this function to
        :func:`declining_exponential`.

    Returns
    -------
    ndarray, shape (n_age,)
        SFR at each lookback time [Msun/yr], non-negative.

    Notes
    -----
    **JIT/grad/vmap-safe**: yes, pure elementwise JAX; the truncation uses
    :func:`window_weight`, so both boundaries carry a nonzero gradient.

    **Relation to the models tengri already has.** With ``end = 0`` this is
    bit-identical to :func:`declining_exponential` (registry ``declining_exp``),
    so the new content is the young-end cutoff and the signed :math:`\tau`.
    It is *not* :func:`constant_then_exponential` (registry ``const_exp``),
    which is flat for ``t_lb >= quench_age`` and decays only on the young side
    of that epoch, nor :func:`top_hat`, which is constant inside its window with
    sigmoid edges and carries no exponential at all. A galaxy that formed at
    ``age``, declined exponentially, and then shut off at ``end`` is not
    expressible by either, which is why this is a separate entry rather than an
    alias.

    The exponent is stabilized by subtracting its in-window maximum before
    :func:`jax.numpy.exp`. The rescaling to ``log_total_mass`` is invariant
    under a constant shift of the exponent, so this is exact rather than an
    approximation; it is what keeps a negative (rising) :math:`\tau` from
    overflowing and a very small positive :math:`\tau` from underflowing the
    whole window to zero. The shift is clamped at zero and taken under
    :func:`jax.lax.stop_gradient`, so for :math:`\tau > 0` it is exactly zero
    and the arithmetic reduces to :func:`declining_exponential`'s.

    Implements the same declining-:math:`\tau` model as FSPS ``sfh=1``
    (Conroy, Gunn & White 2009 [1]_) and BAGPIPES ``exponential``
    (Carnall et al. 2018 [2]_) — the model :func:`declining_exponential`
    carries — with the young-end cutoff at ``end`` added.

    References
    ----------
    .. [1] C. Conroy, J. E. Gunn, M. White, "The Propagation of Uncertainties
       in Stellar Population Synthesis Modeling. I. The Relevance of Uncertain
       Aspects of Stellar Evolution and the Initial Mass Function to the Derived
       Physical Properties of Galaxies," ApJ, 699, 486 (2009). arXiv:0809.4261.
       https://doi.org/10.1088/0004-637X/699/1/486
    .. [2] A. C. Carnall et al., "Inferring the star formation histories of
       massive quiescent galaxies with BAGPIPES: evidence for multiple quenching
       mechanisms," MNRAS, 480, 4379 (2018). arXiv:1712.04452.
       https://doi.org/10.1093/mnras/sty2169

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from tengri.components.stellar.sfh import trunc_exp
    >>> t = jnp.logspace(7, 10.14, 64)
    >>> sfr = trunc_exp(t, log_total_mass=10.0, tau=1e9, age=8e9, end=5e8)
    >>> sfr.shape
    (64,)
    """
    w = window_weight(t_lookback, end, age)
    # Clamped so ``expo`` stays finite where the window is zero; dt >= 0
    # throughout the window, so in-window values are untouched.
    dt_safe = jnp.maximum(age - t_lookback, 0.0)
    expo = -dt_safe / tau
    in_window = jnp.where(w > 0.0, expo, -jnp.inf)
    shift = jnp.max(in_window)
    # An all-zero window (end >= age) leaves ``shift`` at -inf; fall back to 0
    # so the degenerate case returns zeros rather than NaN.
    shift = jax.lax.stop_gradient(jnp.where(jnp.isfinite(shift), jnp.maximum(shift, 0.0), 0.0))
    # Double-``where``: outside the window the exponent can be arbitrarily
    # large for a negative tau, and ``inf * 0`` is NaN in both the forward pass
    # and the VJP. Substituting ``shift`` there makes the discarded branch
    # exp(0) = 1, which the zero weight then cleanly removes. In-window the
    # shifted exponent is <= 0 by construction, so nothing overflows.
    expo_safe = jnp.where(w > 0.0, expo, shift)
    shape = jnp.exp(expo_safe - shift) * w
    return _renormalize_to_mass(shape, t_lookback, log_total_mass)


def constant_then_exponential(
    t_lookback: jnp.ndarray,
    log_total_mass: float,
    tau: float,
    quench_age: float,
    age: float,
) -> jnp.ndarray:
    """Constant SFR followed by exponential decline: 'quenching at time T'.

    Shape is constant (=1) for ``quench_age <= t_lb <= age`` and declines
    exponentially as ``exp(-(quench_age - t_lb)/tau)`` for ``t_lb < quench_age``.
    Rescaled so the integrated mass equals ``10**log_total_mass``.

    Parameters
    ----------
    t_lookback : array_like, shape (n_age,)
        Lookback time [yr].
    log_total_mass : float
        log10 of total stellar mass formed [Msun], summed over constant and
        decline phases.
    tau : float
        e-folding decline timescale [yr] after quenching.
    quench_age : float
        Lookback time when quenching began [yr].
    age : float
        Galaxy age [yr] = lookback time of formation. Must be > quench_age.

    Returns
    -------
    ndarray, shape (n_age,)
        SFR at each lookback time [Msun/yr].

    Notes
    -----
    **JIT-compatible**: yes, uses conditional masking via ``jnp.where``.
    """
    # ``max(dt_quench, 0)`` makes the constant era fall out of the same
    # expression: before quenching (t_lookback >= quench_age) the clamp gives
    # exp(0) = 1, which is exactly the branch the old ``where`` selected. This
    # also removes an overflow: the discarded branch evaluated exp(+large),
    # which autodiff still differentiates through.
    dt_quench = jnp.maximum(quench_age - t_lookback, 0.0)
    shape_full = jnp.exp(-dt_quench / tau)
    shape = shape_full * window_weight(t_lookback, 0.0, age)
    return _renormalize_to_mass(shape, t_lookback, log_total_mass)


def triweight_burst(
    t_lookback: jnp.ndarray,
    log_tpeak_myr: float,
    log_tmax_myr: float,
) -> jnp.ndarray:
    r"""Triweight burst kernel in log-age space (Zacharegkas+2025).

    A compact-support kernel for modeling starburst episodes. The kernel
    is smooth, has finite support in log-age space, and is designed for
    composition with smooth SFH models via mass-fraction mixing.

    Parameters
    ----------
    t_lookback : array_like, shape (n_age,)
        Lookback time [yr].
    log_tpeak_myr : float
        log10 of burst peak time [Myr]. Center of the kernel in log-age space.
    log_tmax_myr : float
        log10 of burst duration [Myr]. Controls the kernel half-width.
        The kernel has support roughly ±:math:`3 \times 10^{\log_{\mathrm{tmax}}}` Myr.

    Returns
    -------
    ndarray, shape (n_age,)
        Unnormalized burst shape [dimensionless], non-negative. It integrates
        to 1 in the normalized offset :math:`x` defined below, **not** in
        lookback time, so a caller that needs a mass must divide by
        :math:`\int B\,\mathrm{d}t` on its own grid.

    Notes
    -----
    **JIT-compatible**: yes, all operations use ``jnp`` primitives.

    This is a **shape-only** function (unitless, not in Msun/yr). The burst
    amplitude is set in the composition step, which normalizes this kernel
    by its own time integral and gives it a fraction
    :math:`f = 10^{\log f_{\rm burst}}` of the mass the smooth members form:

    .. math::

        \mathrm{SFR}(t) = (1 - f)\,\mathrm{SFR}_{\rm smooth}(t)
                        + f\,M\,\frac{B(t)}{\int B\,\mathrm{d}t},
        \qquad M = \int \mathrm{SFR}_{\rm smooth}\,\mathrm{d}t

    with :math:`t` lookback time [yr], :math:`\mathrm{SFR}` [Msun/yr],
    :math:`M` [Msun] and :math:`B` this dimensionless kernel. The amplitude is
    therefore set by an integral of the kernel, never by its peak.

    The triweight kernel in normalized variable :math:`u = x/3` is:

    .. math::

        K(u) = \frac{35}{96} (1 - u^2)^3, \quad |u| < 1

    where :math:`x` is the normalized time offset from peak, defined as
    :math:`(\log_{10}(t/\mathrm{Myr}) - \log_{10}(t_{\rm peak}/\mathrm{Myr}))
    / \log_{10}(t_{\rm max}/\mathrm{Myr})`.

    The kernel has compact support (finite extent) and is :math:`C^{\infty}` smooth.
    It is superior to Gaussian kernels for burst modeling because it avoids
    the extended low-level wings that affect neighboring age bins.

    References
    ----------
    .. [1] G. Zacharegkas, A. Hearin, and A. Benson, "Bayesian Posteriors with
       Stellar Population Synthesis on GPUs," The Open Journal of Astrophysics,
       8 (2025). arXiv:2506.19919. https://doi.org/10.33232/001c.151255

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from tengri import triweight_burst
    >>> t = jnp.linspace(1e6, 13.7e9, 100)
    >>> kernel = triweight_burst(t, log_tpeak_myr=2.0, log_tmax_myr=1.0)
    >>> kernel.shape
    (100,)
    """
    log_age_myr = jnp.log10(t_lookback / 1e6)  # yr → Myr in log10
    x = (log_age_myr - log_tpeak_myr) / jnp.maximum(log_tmax_myr, 0.01)
    # Triweight kernel: (35/96)(1 - (x/3)^2)^3, compact support |x| < 3
    u = x / 3.0
    kernel = (35.0 / 96.0) * jnp.maximum(1.0 - u**2, 0.0) ** 3
    return kernel


# ── Historical SFH parameterizations ────────────────────────────


def delayed_tau(t_lookback: jnp.ndarray, tau: float, norm: float, *, age: float) -> jnp.ndarray:
    """Delayed-tau SFH: SFR(T) = norm * T * exp(-T/tau). Peaks at T=tau.

    A rising-exponential SFH that reaches maximum SFR at cosmic time T = tau
    since galaxy formation, then declines. Used as the bare shape in
    :func:`sfhdelayed` for the CIGALE/Bagpipes ``delayed`` model.

    Parameters
    ----------
    t_lookback : array_like, shape (n_age,)
        Lookback time [yr].
    tau : float
        Timescale [yr]. Cosmic-time location of the SFR peak relative to
        galaxy formation.
    norm : float
        Normalization factor [Msun/yr]. Controls overall amplitude, not
        integrated mass. Use :func:`sfhdelayed` for mass-conserving version.
    age : float
        Cosmic time available for star formation [yr]. Set to the age of the
        universe at the source redshift. SFR is zero for ``t_lookback > age``
        (before formation).

    Returns
    -------
    ndarray, shape (n_age,)
        SFR at each lookback time [Msun/yr].

    Notes
    -----
    **JIT-compatible**: yes, uses ``jnp`` primitives.

    **Gradient-safe**: yes, differentiable everywhere for positive tau and age.

    The delayed-tau SFH is evaluated in cosmic time since formation:

    .. math::

        \\mathrm{SFR}(T) = n \\cdot T \\cdot \\exp(-T / \\tau)

    where :math:`T = \\mathrm{age} - t_{\\rm lookback}` is cosmic time since
    galaxy formation, :math:`\\tau` is the timescale, and the SFR is exactly
    zero for :math:`T \\le 0` (before formation, i.e.
    :math:`t_{\\rm lookback} \\ge \\mathrm{age}`).

    See :func:`sfhdelayed` for the mass-conserving registry-wired version.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from tengri import delayed_tau
    >>> t = jnp.logspace(7, 10.14, 64)
    >>> age = 13.7e9
    >>> sfr = delayed_tau(t, tau=2e9, norm=10.0, age=age)
    >>> sfr.shape
    (64,)
    """
    # Cosmic time since formation; SFR is zero before formation (T <= 0).
    # Use double-where pattern for gradient safety: compute on a safe argument,
    # then select between the result and zero based on the condition T > 0.
    T = age - t_lookback
    T_safe = jnp.where(T > 0.0, T, tau)  # Safe (positive) value for the exponential
    raw = T_safe * jnp.exp(-T_safe / tau)
    shape = jnp.where(T > 0.0, raw, 0.0)
    return norm * shape


def psb_wild2020(
    t_lookback: jnp.ndarray,
    log_total_mass: float,
    age: float,
    tau: float,
    burstage: float,
    alpha: float,
    beta: float,
    fburst: float,
    age_universe_yr: float,
) -> jnp.ndarray:
    """Post-starburst SFH (Wild+2020).

    Two-component model: declining exponential for the old stellar population
    plus a double power law for the recent burst episode. Components are
    individually normalized to unit mass, mass-fraction mixed via ``fburst``,
    then the composite is rescaled so total mass formed equals
    ``10**log_total_mass``.

    Parameters
    ----------
    t_lookback : array_like, shape (n_age,)
        Lookback time [yr].
    log_total_mass : float
        log10 of total stellar mass formed [Msun], summed over both
        old and burst components.
    age : float
        Galaxy age [yr] = lookback time of old component formation.
        Exponential is active for burstage < t < age.
    tau : float
        e-folding timescale of old exponential component [yr].
    burstage : float
        Lookback time of the burst [yr]: the burst double power law turns
        over at cosmic time ``age_universe_yr - burstage`` (Wild et al. 2020
        Eq. 5). The burst carries no lookback window; it fills the bounded
        support ``[0, age_universe_yr]``.
    alpha : float
        DPL falling slope [dimensionless] (post-peak in cosmic time).
    beta : float
        DPL rising slope [dimensionless] (pre-peak in cosmic time).
    fburst : float
        Fraction of total stellar mass in burst [dimensionless], range [0, 1].
    age_universe_yr : float
        Age of the universe at the model's own redshift [yr]
        (``age_at_z(z)``); the cosmic-time origin the burst double power law
        is measured from (Wild et al. 2020 Eq. 5). Not a free parameter:
        the orchestrator injects it from the evaluation redshift, the same
        way it injects ``dense_basis``'s ``age_universe_yr``.

    Returns
    -------
    ndarray, shape (n_age,)
        SFR at each lookback time [Msun/yr].

    Notes
    -----
    **JIT-compatible**: yes, uses ``jnp`` primitives and logical masking.
    """
    # --- Old component: declining exponential between burstage and age ---
    # Clamped, then windowed by cell-averaged weights: the hard mask left ``age``
    # with exactly zero autodiff gradient (#1374), and the discarded branch
    # evaluated exp(+large) for t_lookback > age. ``age`` (a free, z-capped
    # onset parameter) is the right anchor here: it is the OLD component's own
    # formation lookback, independent of the burst's cosmic-time origin below.
    t_cosmic_old = jnp.maximum(age - t_lookback, 0.0)
    sfr_exp = jnp.exp(-t_cosmic_old / tau) * window_weight(t_lookback, burstage, age)

    # --- Burst component: DPL in cosmic time, peaks at (age_universe - burstage) ---
    # Anchored to the age of the universe AT THE MODEL'S REDSHIFT
    # (``age_universe_yr``, Wild et al. 2020 Eq. 5 and BAGPIPES
    # star_formation_history.py:326-348), not the family's own free ``age``
    # parameter and not the hardcoded ``AGEMAX_YR`` (14 Gyr) module constant:
    # the burst is a RECENT (observation-anchored) episode, so its cosmic-time
    # coordinate tracks "now" (the galaxy's own redshift), not the OLD
    # component's independently free formation epoch. No lookback window on
    # the burst, unlike the old component above: Wild et al. 2020 Eq. 5 and
    # BAGPIPES let the DPL fill its whole bounded support [0, age_universe]
    # rather than cutting it off at ``burstage`` -- measured, BAGPIPES puts
    # 0.884 of the burst mass at lookback > burstage for alpha=10/beta=3 (only
    # negligible at Wild's own fiducial beta=250). The age-of-universe
    # truncation elsewhere in the pipeline (``_age_weights_cic`` /
    # ``_mass_conserving_total``, #2521) already zeroes and renormalizes
    # anything beyond ``age_universe_yr``, so no window is needed here either.
    t_cosmic = age_universe_yr - t_lookback
    tau_burst = age_universe_yr - burstage
    log_ratio = jnp.log(jnp.maximum(t_cosmic, 1.0) / jnp.maximum(tau_burst, 1.0))
    sfr_burst = jnp.exp(-jnp.logaddexp(alpha * log_ratio, -beta * log_ratio))

    # --- Mass-normalize each component (per-component unit mass) ---
    # jnp.gradient gives symmetric finite-difference widths; correct for
    # log-spaced grids (DSPS) where bins span very different linear intervals.
    dt = jnp.gradient(t_lookback)
    m_exp = jnp.sum(sfr_exp * dt) + 1e-30
    m_burst = jnp.sum(sfr_burst * dt) + 1e-30

    # --- Composite shape: mass-fraction-weighted mixture ---
    composite = (1.0 - fburst) * sfr_exp / m_exp + fburst * sfr_burst / m_burst
    # Final rescale by trapezoid (consistent with all other registered SFHs)
    return _renormalize_to_mass(jnp.maximum(composite, 0.0), t_lookback, log_total_mass)


def powerlaw(
    t_lookback: jnp.ndarray, alpha: float, norm: float, t_ref: float = 1e8
) -> jnp.ndarray:
    """Power-law SFH: SFR(t) = norm * (t/t_ref)^alpha.

    Parameters
    ----------
    t_lookback : array_like, shape (n_age,)
        Lookback time [yr].
    alpha : float
        Power-law exponent [dimensionless].
    norm : float
        Normalization factor [Msun/yr].
    t_ref : float
        Reference timescale [yr]. Default 1e8.

    Returns
    -------
    ndarray, shape (n_age,)
        SFR at each lookback time [Msun/yr].

    Notes
    -----
    **JIT-compatible**: yes, uses ``jnp`` primitives.
    """
    return norm * (t_lookback / t_ref) ** alpha


def delayed_bq(
    t_lookback: jnp.ndarray,
    log_total_mass: float,
    tau_main_yr: float,
    age_main_yr: float,
    age_bq_yr: float,
    r_sfr: float,
) -> jnp.ndarray:
    r"""Delayed-tau SFH with burst or quench episode (CIGALE ``sfhdelayedbq``).

    A delayed exponential SFR that peaks at cosmic time T = ``tau_main_yr`` after
    formation, followed by a burst or quench at age ``age_bq_yr`` lookback. The
    burst/quench covers the recent ``age_bq_yr`` lookback window.

    .. math::

       T = \mathrm{age\_main} - t_{\mathrm{lb}} \ge 0

       \mathrm{SFR}(T) = \begin{cases}
       \frac{T}{\tau^2} \exp(-T/\tau) & T < T_{\mathrm{bq}} \\
       r_{\mathrm{sfr}} \times \mathrm{SFR}(T_{\mathrm{bq}}) & T \ge T_{\mathrm{bq}}
       \end{cases}

    where :math:`T` is **cosmic time since galaxy formation**, :math:`t_{\mathrm{lb}}`
    is lookback time, :math:`\tau = \mathrm{tau\_main\_yr}` is the e-folding
    timescale of the delayed component, :math:`T_{\mathrm{bq}} = \mathrm{age\_main} -
    \mathrm{age\_bq}` is the cosmic time of the burst/quench onset, and
    :math:`r_{\mathrm{sfr}}` is the post-episode SFR ratio [dimensionless].

    The SFR is zero before formation (``t_lookback > age_main_yr``).

    Parameters
    ----------
    t_lookback : array_like, shape (n_age,)
        Lookback time [yr].
    log_total_mass : float
        log10 of total stellar mass formed [Msun]. The shape is rescaled so
        that ``formed_mass(sfr, t_lookback) = 10**log_total_mass`` exactly.
    tau_main_yr : float
        e-folding timescale of main component [yr]. Peak occurs at cosmic
        time T = ``tau_main_yr`` after formation.
    age_main_yr : float
        Galaxy age [yr] = lookback time of formation. SFR is zero before
        formation (``t_lookback > age_main_yr``).
    age_bq_yr : float
        Lookback time of burst/quench episode onset [yr]. The burst/quench
        covers ``t_lookback <= age_bq_yr`` (the most recent ``age_bq_yr``).
    r_sfr : float
        Ratio of SFR after/before burst/quench [dimensionless].
        r_sfr < 1 is quenching, r_sfr > 1 is bursting.

    Returns
    -------
    ndarray, shape (n_age,)
        SFR at each lookback time [Msun/yr], non-negative.

    Notes
    -----
    **JIT-compatible**: yes, uses ``jnp`` primitives.

    **Gradient-safe**: yes, differentiable everywhere for positive tau_main_yr
    and age_main_yr.

    **Reference**: Implements CIGALE ``sfhdelayedbq.py`` (Boquien et al. 2019 [2]_).

    References
    ----------
    .. [1] L. Ciesla et al., "The SFR-M* main sequence archetypal star-formation
       history and analytical models," A&A, 608, A41 (2017). arXiv:1706.08531.
       https://doi.org/10.1051/0004-6361/201731036
    .. [2] M. Boquien et al., "CIGALE: a python Code Investigating GALaxy
       Emission," A&A, 622, A103 (2019). arXiv:1811.03094.
       https://doi.org/10.1051/0004-6361/201834156

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from tengri.components.stellar.sfh.mean_sfh import delayed_bq
    >>> t = jnp.logspace(7, 10.14, 100)
    >>> sfr = delayed_bq(t, log_total_mass=10.0, tau_main_yr=2e9, age_main_yr=5e9,
    ...     age_bq_yr=500e6, r_sfr=0.1)
    >>> sfr.shape
    (100,)
    """
    # Cosmic time since formation; SFR is zero before the galaxy formed.
    T = age_main_yr - t_lookback
    T_bq = age_main_yr - age_bq_yr

    # Delayed-tau formula: (T / tau^2) * exp(-T / tau)
    T_safe = jnp.maximum(T, 0.0)
    sfr_delayed = (T_safe / tau_main_yr) * jnp.exp(-T_safe / tau_main_yr) / tau_main_yr

    # SFR at the burst/quench onset
    sfr_at_bq = (T_bq / tau_main_yr) * jnp.exp(-T_bq / tau_main_yr) / tau_main_yr
    sfr_post_bq = r_sfr * sfr_at_bq

    # Select: in the burst/quench window (T_bq <= T, i.e., t_lb <= age_bq_yr) use
    # burst/quench level, otherwise use delayed-tau shape.
    raw = jnp.where(T_bq <= T, sfr_post_bq, sfr_delayed)

    # Cell-averaged window so ``age_main_yr`` has a gradient (#1374).
    shape = raw * window_weight(t_lookback, 0.0, age_main_yr)
    return _renormalize_to_mass(jnp.maximum(shape, 0.0), t_lookback, log_total_mass)


def _decaying_burst_cell_mean(cell_lo, cell_hi, delta, tau, age_yr, *, delayed):
    r"""Mean over each lookback cell of a train of decaying bursts.

    A burst that began a time :math:`x\tau` ago still has the fraction :math:`S(x)` of its
    mass to form, :math:`S = e^{-x}` (exponential) or :math:`(1 + x)\,e^{-x}` (delayed), so a
    cell holds :math:`S(x_a) - S(x_b)` of every burst that is under way when it begins and
    :math:`1 - S(x_b)` of every burst that begins inside it. Both sums over the bursts are
    geometric series. They are written as differences that stay accurate in float32.

    Parameters
    ----------
    cell_lo, cell_hi : ndarray, shape (n_age,)
        Lookback bounds of the cells [yr].
    delta, tau : float
        Time between onsets and decay time [yr].
    age_yr : float
        Lookback time of the first onset [yr].
    delayed : bool
        Delayed shape :math:`(u/\tau^2) e^{-u/\tau}` instead of :math:`e^{-u/\tau}`.

    Returns
    -------
    ndarray, shape (n_age,)
        Cell-averaged SFR shape: peak 1 for one exponential burst, unit mass [1/yr] for one
        delayed burst.

    Notes
    -----
    **JIT/grad/vmap-safe**: yes, closed form.
    """
    hi = jnp.minimum(cell_hi, age_yr)
    lo = jnp.minimum(cell_lo, age_yr)
    start, end = age_yr - hi, age_yr - lo
    # Not (end - start): float32 cannot resolve the width of a young cell in those.
    y = (hi - lo) / tau
    # Onsets at k * delta: n_a + 1 of them by the start of the cell, m more inside it.
    n_a = jnp.floor(start / delta)
    n_b = jnp.floor(end / delta)
    m = n_b - n_a
    x_a = (start - n_a * delta) / tau
    x_b = (end - n_b * delta) / tau

    d = delta / tau
    r = jnp.exp(-d)

    def series(n):
        """Sums of r**j and j * r**j over j = 0 .. n - 1."""
        s0 = jnp.expm1(-n * d) / jnp.expm1(-d)
        return s0, (r * s0 - n * jnp.exp(-n * d)) / -jnp.expm1(-d)

    a0, a1 = series(n_a + 1.0)
    b0, b1 = series(m)
    decayed = -jnp.expm1(-y)
    begun = (m - b0) - jnp.expm1(-x_b) * b0
    if delayed:
        under_way = jnp.exp(-x_a) * (((1.0 + x_a) * a0 + d * a1) * decayed - y * jnp.exp(-y) * a0)
        begun = begun - jnp.exp(-x_b) * (x_b * b0 + d * b1)
        scale = 1.0
    else:
        under_way = jnp.exp(-x_a) * a0 * decayed
        scale = tau
    width = cell_hi - cell_lo
    return scale * (under_way + begun) / jnp.where(width > 0.0, width, 1.0)


def periodic(
    t_lookback: jnp.ndarray,
    log_total_mass: float,
    delta_bursts_yr: float,
    tau_bursts_yr: float,
    burst_type: int,
    age_yr: float,
    *,
    cell_mean: bool = False,
) -> jnp.ndarray:
    r"""Periodic SFH with regularly-spaced star formation events (CIGALE ``sfhperiodic``).

    Regularly-spaced SF bursts at cosmic times ``T = k * delta_bursts_yr``
    (k = 0, 1, 2, ...) for ``0 <= T < age_yr``. Each burst follows one of
    three shapes and decays forward in time from its onset. No burst cap.

    .. math::

       T = \mathrm{age} - t_{\mathrm{lb}} \ge 0

       n = \lfloor T / \Delta \rfloor, \quad u = T - n \Delta

    The SFR is a sum over all bursts:

    .. math::

       \mathrm{SFR}(T) = \begin{cases}
       \exp(-u/\tau) \sum_{j=0}^{n} r^j & \text{exponential (type 0)} \\
       \exp(-u/\tau) / \tau^2 \left( u \sum_{j=0}^{n} r^j + \Delta \sum_{j=0}^{n} j r^j \right)
           & \text{delayed (type 1)} \\
       \#\{j : u + j\Delta \le \tau, 0 \le j \le n\} & \text{rectangular (type 2)}
       \end{cases}

    where :math:`r = \exp(-\Delta/\tau)` is the decay between bursts,
    :math:`\Delta = \mathrm{delta\_bursts\_yr}` [yr], and :math:`\tau = \mathrm{tau\_bursts\_yr}` [yr].

    The SFR is zero before formation (``t_lookback > age_yr``).

    Parameters
    ----------
    t_lookback : array_like, shape (n_age,)
        Lookback time [yr].
    log_total_mass : float
        log10 of total stellar mass formed [Msun]. The shape is rescaled so
        that ``formed_mass(sfr, t_lookback) = 10**log_total_mass`` exactly.
    delta_bursts_yr : float
        Elapsed time between the beginning of each burst [yr].
    tau_bursts_yr : float
        Duration (for rectangular) or e-folding timescale [yr] of each event.
    burst_type : int
        Type of burst event [dimensionless]:
        0 = exponential: exp(-u/tau),
        1 = delayed: (u/tau^2) * exp(-u/tau),
        2 = rectangular: constant 1 for u <= tau, 0 otherwise.
    age_yr : float
        Galaxy age [yr] = lookback time of formation. Bursts occur at
        cosmic times T = k * delta_bursts_yr for k = 0, 1, 2, ... while kΔ < age.
        SFR is zero before formation (``t_lookback > age_yr``).
    cell_mean : bool
        Return the mean SFR of each grid cell (the interval ``trapezoid`` gives the
        node) instead of the SFR at the node, for the decaying types. The light integral
        uses it, so that a burst shorter than a cell keeps its mass. Default False.

    Returns
    -------
    ndarray, shape (n_age,)
        SFR at each lookback time [Msun/yr], non-negative.

    Notes
    -----
    **JIT-compatible**: yes, uses ``jnp`` primitives and closed-form summations.

    **Gradient-safe**: yes, differentiable everywhere except at event boundaries
    (discontinuities for rectangular type).

    Exact per-time-bin closed form: O(n_time), no burst cap.

    **Reference**: Implements CIGALE ``sfhperiodic.py`` (Boquien et al. 2019 [1]_).

    References
    ----------
    .. [1] M. Boquien et al., "CIGALE: a python Code Investigating GALaxy
       Emission," A&A, 622, A103 (2019). arXiv:1811.03094.
       https://doi.org/10.1051/0004-6361/201834156

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from tengri.components.stellar.sfh.mean_sfh import periodic
    >>> t = jnp.logspace(6, 10, 100)
    >>> sfr = periodic(
    ...     t,
    ...     log_total_mass=10.0,
    ...     delta_bursts_yr=50e6,
    ...     tau_bursts_yr=20e6,
    ...     burst_type=0,
    ...     age_yr=1000e6,
    ... )
    >>> sfr.shape
    (100,)
    """
    tau = tau_bursts_yr
    delta = delta_bursts_yr

    # Cosmic time since formation; SFR is zero before the galaxy formed.
    T = age_yr - t_lookback
    T_safe = jnp.maximum(T, 0.0)

    # Burst index: k = floor(T / delta), which is the index of the latest burst
    # with onset at cosmic time k * delta <= T.
    n = jnp.floor(T_safe / delta)

    # Time since the latest burst onset: u = T - n * delta, in [0, delta).
    u = T_safe - n * delta

    # Geometric series terms.
    # r = exp(-delta / tau): decay per burst interval
    # r**(n+1), r**n: decay to the (n+1)-th and n-th burst
    one_minus_r = -jnp.expm1(-delta / tau)  # 1 - r, stable near zero
    r_np1 = jnp.exp(-(n + 1.0) * delta / tau)  # r**(n+1)
    r_n = jnp.exp(-n * delta / tau)  # r**n

    # Geometric sum: sum_{j=0}^{n} r**j = (1 - r**(n+1)) / (1 - r)
    # 1 - r = -expm1(-delta/tau) > 0 for delta, tau > 0: no clamp needed
    S0 = (1.0 - r_np1) / one_minus_r

    # Weighted sum for delayed type: sum_{j=0}^{n} j * r**j
    # = r * (1 - (n+1)*r**n + n*r**(n+1)) / (1 - r)**2
    # 1 - r = -expm1(-delta/tau) > 0 for delta, tau > 0: no clamp needed
    r = 1.0 - one_minus_r
    S1 = r * (1.0 - (n + 1.0) * r_n + n * r_np1) / (one_minus_r**2)

    # Rectangular: count bursts j with u + j*delta <= tau, i.e., j <= (tau - u) / delta.
    # Use floor-then-clamp to get integer count: min(floor((tau - u)/delta) + 1, n + 1).
    # The +1 accounts for the current burst (j=0); clamping at n+1 is the max.
    rect_count = jnp.clip(jnp.floor((tau - u) / delta) + 1.0, 0.0, n + 1.0)

    # Exponential (type 0): exp(-u/tau) * S0
    exp_shape = jnp.exp(-u / tau) * S0

    # Delayed (type 1): exp(-u/tau) / tau**2 * (u * S0 + delta * S1)
    delayed_shape = jnp.exp(-u / tau) / (tau**2) * (u * S0 + delta * S1)

    # Rectangular (type 2): rect_count
    rect_shape = rect_count

    # Select the shape based on burst_type.
    raw = (
        jnp.where(burst_type == 0, exp_shape, 0.0)
        + jnp.where(burst_type == 1, delayed_shape, 0.0)
        + jnp.where(burst_type == 2, rect_shape, 0.0)
    )

    # Cell-averaged window so ``age_yr`` has a gradient (#1374).
    shape = raw * window_weight(t_lookback, 0.0, age_yr)
    if cell_mean:
        cells = _trapezoid_cells(jnp.asarray(t_lookback))
        for kind, delayed in ((0, False), (1, True)):
            mean = _decaying_burst_cell_mean(*cells, delta, tau, age_yr, delayed=delayed)
            shape = jnp.where(burst_type == kind, mean, shape)
    return _renormalize_to_mass(jnp.maximum(shape, 0.0), t_lookback, log_total_mass)


_BUAT08_VELOCITIES = host_array(
    [40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0, 150.0, 220.0, 290.0, 360.0]
)
_BUAT08_A = host_array([4.73, 5.28, 5.77, 6.21, 6.62, 6.99, 7.34, 8.74, 10.01, 10.82, 11.35])


def sfh2exp(
    t_lookback: jnp.ndarray,
    log_total_mass: float,
    tau_main_yr: float,
    tau_burst_yr: float,
    f_burst: float,
    age_yr: float,
    burst_age_yr: float,
) -> jnp.ndarray:
    r"""Double declining-exponential SFH: old main population + recent burst.

    Implements CIGALE's ``sfh2exp`` module exactly. A main stellar population
    forms at lookback ``age_yr`` and declines exponentially toward the present;
    a second exponential burst occupies the most recent ``burst_age_yr`` and
    contributes a fraction ``f_burst`` of the total stellar mass formed.

    Parameters
    ----------
    t_lookback : array_like, shape (n_age,)
        Lookback time [yr]; 0 = present, increasing into the past.
    log_total_mass : float
        log10 of total stellar mass formed [Msun].
    tau_main_yr : float
        e-folding timescale of the main population [yr].
    tau_burst_yr : float
        e-folding timescale of the burst [yr].
    f_burst : float
        Fraction of the total stellar mass formed in the burst
        [dimensionless, in [0, 1)].
    age_yr : float
        Age of the main population / lookback to formation [yr].
    burst_age_yr : float
        Lookback time at which the burst began [yr]. When ``>= age_yr`` the
        burst window is truncated to ``[0, age_yr]`` and renormalized so no
        mass forms before the main population's own formation epoch (#2623,
        CIGALE's ``sfh2exp`` convention).

    Returns
    -------
    ndarray, shape (n_age,)
        SFR at each lookback time [Msun/yr], non-negative, with
        ``formed_mass(out, t_lookback) = 10**log_total_mass``.

    Notes
    -----
    **JIT-compatible**: yes, uses ``jnp`` primitives only.

    **Gradient-safe**: yes, out-of-window regions use a finite (0.0) dummy
    inside :func:`jnp.where` before the exponential, so no inf/NaN leaks through
    the VJP.

    Each component declines from its onset toward the present. In CIGALE's
    forward-time convention the main SFR is :math:`\exp(-t/\tau_{\rm main})`
    over :math:`t\in[0, {\rm age}]` and the burst is
    :math:`\exp(-t'/\tau_{\rm burst})` over the most recent ``burst_age``. Here
    :math:`t = {\rm age} - t_{\rm lookback}`. The burst is scaled so its mass
    fraction is exactly ``f_burst`` (CIGALE scales by
    :math:`\frac{f}{1-f}\frac{\sum {\rm SFR_{main}}}{\sum {\rm SFR_{burst}}}`,
    which yields the same fraction):

    .. math::

        {\rm SFR}(t_{\rm lb}) \propto (1-f)\,\frac{m(t_{\rm lb})}{M_{\rm main}}
            + f\,\frac{b(t_{\rm lb})}{M_{\rm burst}}

    where :math:`m`, :math:`b` are the unit main/burst exponentials,
    :math:`M_{\rm main}`, :math:`M_{\rm burst}` their integrals over
    ``t_lookback`` [yr], and :math:`f` is ``f_burst`` [dimensionless].

    **Reference**: Implements CIGALE ``sfh2exp.py`` (Boquien et al. 2019 [1]_).

    References
    ----------
    .. [1] M. Boquien et al., "CIGALE: a python Code Investigating GALaxy
       Emission," A&A, 622, A103 (2019). arXiv:1811.03094.
       https://doi.org/10.1051/0004-6361/201834156

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from tengri.components.stellar.sfh.mean_sfh import sfh2exp
    >>> t = jnp.linspace(0.0, 1e10, 200)
    >>> sfr = sfh2exp(
    ...     t,
    ...     log_total_mass=10.0,
    ...     tau_main_yr=4e9,
    ...     tau_burst_yr=3e8,
    ...     f_burst=0.1,
    ...     age_yr=1e10,
    ...     burst_age_yr=5e8,
    ... )
    >>> sfr.shape
    (200,)
    """
    # Main population: declines from formation (t_lookback = age) to present.
    # ``max(..., 0)`` keeps the exponent finite outside the window (the old
    # ``where`` dummy did the same job); the cell-averaged window then
    # multiplies, so ``age_yr`` regains a real gradient (#1374).
    t_fwd_main = jnp.maximum(age_yr - t_lookback, 0.0)
    main = jnp.exp(-t_fwd_main / tau_main_yr) * window_weight(t_lookback, 0.0, age_yr)

    # Burst: occupies the most recent burst_age_yr, declines from its onset.
    # The exponential's decay reference stays anchored at the burst's TRUE
    # onset ``burst_age_yr`` (so its shape is unchanged), but the WINDOW is
    # bounded to [0, min(burst_age_yr, age_yr)] (#2623): CIGALE keeps only
    # the LAST ``age`` bins of the (unshifted) burst array and rescales when
    # ``burst_age >= age`` (sfh2exp.py:92-100) -- a truncation of the window,
    # not a shift of the exponential's onset -- so no burst mass sits before
    # the main population's own formation epoch. ``burst_unit`` below
    # renormalizes over this SAME (possibly bounded) window, so ``f_burst``
    # stays the exact declared fraction of the total regardless of the bound.
    t_fwd_burst = jnp.maximum(burst_age_yr - t_lookback, 0.0)
    burst = jnp.exp(-t_fwd_burst / tau_burst_yr) * window_weight(
        t_lookback, 0.0, jnp.minimum(burst_age_yr, age_yr)
    )

    # Normalize each component to unit mass over the grid, then weight so the
    # burst holds exactly f_burst of the total stellar mass (CIGALE convention).
    m_main = formed_mass(main, t_lookback)
    m_burst = formed_mass(burst, t_lookback)
    main_unit = main / jnp.maximum(jnp.abs(m_main), representable_denominator(1e-300))
    burst_unit = burst / jnp.maximum(jnp.abs(m_burst), representable_denominator(1e-300))
    shape = (1.0 - f_burst) * main_unit + f_burst * burst_unit
    return _renormalize_to_mass(jnp.maximum(shape, 0.0), t_lookback, log_total_mass)


_BUAT08_B = host_array([-0.11, 0.029, 0.16, 0.29, 0.41, 0.51, 0.61, 0.98, 1.25, 1.36, 1.37])
_BUAT08_C = host_array([0.79, 0.68, 0.57, 0.46, 0.36, 0.27, 0.18, -0.20, -0.55, -0.74, -0.85])


def buat08(
    t_lookback: jnp.ndarray,
    log_total_mass: float,
    velocity_km_s: float,
    age_yr: float,
) -> jnp.ndarray:
    r"""Chemically-motivated SFH parameterized by galaxy rotational velocity (CIGALE ``sfh_buat08``).

    A physically-motivated SFH derived from chemical evolution models.
    The SFR is parameterized by the galaxy's rotational velocity and follows
    a formula in cosmic time since formation:

    .. math::

       \log_{10}(\mathrm{SFR}(T)) = a(v) + b(v) \log_{10}(t_{\mathrm{gyr}})
           + c(v) \sqrt{t_{\mathrm{gyr}}} - 9,
       \quad t_{\mathrm{gyr}} = \frac{T}{10^9} + 10^{-3}, \quad
       T = \mathrm{age} - t_{\mathrm{lb}} \ge 0

    where :math:`T` is **cosmic time since galaxy formation**, :math:`t_{\mathrm{lb}}`
    is lookback time, :math:`v` is rotational velocity [km/s], and the offset -9
    converts from galaxy-integrated SFR to local SFR normalization.

    The SFR is zero before formation (``t_lookback > age_yr``).

    Parameters
    ----------
    t_lookback : array_like, shape (n_age,)
        Lookback time [yr].
    log_total_mass : float
        log10 of total stellar mass formed [Msun]. The shape is rescaled so
        that ``formed_mass(sfr, t_lookback) = 10**log_total_mass`` exactly.
    velocity_km_s : float
        Rotational velocity of the galaxy [km/s]. Must be between 40 and 360.
        Will be clipped to this range if necessary.
    age_yr : float
        Galaxy age [yr] = lookback time of formation. SFR is zero before
        formation (``t_lookback > age_yr``). REQUIRED, no default.

    Returns
    -------
    ndarray, shape (n_age,)
        SFR at each lookback time [Msun/yr], non-negative.

    Notes
    -----
    **JIT-compatible**: yes, uses ``jnp`` primitives and ``jnp.interp``.

    **Gradient-safe**: yes, differentiable with respect to velocity and age.

    Coefficients from Buat et al. (2008) Table 2, extended with additional
    data provided by S. Boissier for velocities down to 40 km/s.

    **Reference**: Implements CIGALE ``sfh_buat08.py`` (Boquien et al. 2019 [2]_).
    Extended velocity coefficients (40–100 km/s) provided by S. Boissier
    (private communication, referenced in CIGALE source).

    References
    ----------
    .. [1] V. Buat et al., "Star formation history of galaxies from z = 0 to
       z = 0.7. A backward approach to the evolution of star-forming galaxies,"
       A&A, 483, 107 (2008). arXiv:0803.0414.
       https://doi.org/10.1051/0004-6361:20078263
    .. [2] M. Boquien et al., "CIGALE: a python Code Investigating GALaxy
       Emission," A&A, 622, A103 (2019). arXiv:1811.03094.
       https://doi.org/10.1051/0004-6361/201834156

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from tengri.components.stellar.sfh.mean_sfh import buat08
    >>> t = jnp.logspace(6, 10.14, 100)
    >>> sfr = buat08(t, log_total_mass=10.0, velocity_km_s=220.0, age_yr=8e9)
    >>> sfr.shape
    (100,)
    """
    v = jnp.clip(velocity_km_s, 40.0, 360.0)

    a = jnp.interp(v, device_table(_BUAT08_VELOCITIES), device_table(_BUAT08_A))
    b = jnp.interp(v, device_table(_BUAT08_VELOCITIES), device_table(_BUAT08_B))
    c = jnp.interp(v, device_table(_BUAT08_VELOCITIES), device_table(_BUAT08_C))

    # Cosmic time since formation; SFR is zero before the galaxy formed.
    T = age_yr - t_lookback
    T_safe = jnp.maximum(T, 0.0)

    # Time in Gyr with 1 Myr floor: t_gyr = (T in Myr + 1) / 1000 Gyr
    t_gyr = T_safe / 1e9 + 1e-3

    log_sfr = a + b * jnp.log10(t_gyr) + c * jnp.sqrt(t_gyr) - 9.0
    shape = jnp.maximum(10.0**log_sfr, 0.0) * window_weight(t_lookback, 0.0, age_yr)
    return _renormalize_to_mass(shape, t_lookback, log_total_mass)


# ── ProSpect spline SFH (Robotham+2020) ─────────────────────────


def spline(
    t_lookback: jnp.ndarray,
    sfr_nodes: jnp.ndarray,
    node_ages_yr: jnp.ndarray,
) -> jnp.ndarray:
    """Monotone cubic spline SFH with free SFR control nodes (Robotham+2020).

    A smooth, continuously varying SFH defined by N control nodes at fixed
    lookback times. SFR values at the nodes are free parameters; PCHIP cubic
    Hermite interpolation (Fritsch-Carlson monotone) in log10(age) space
    ensures a smooth, non-negative SFH between nodes.

    This is a JAX implementation of ProSpect's ``massfunc_p4`` / ``massfunc_p6``
    (Robotham et al. 2020 [1]_), which use R's ``splinefun(..., method='monoH.FC')``.
    The implementation uses the Fritsch-Carlson (1980) [2]_ algorithm.

    Parameters
    ----------
    t_lookback : array_like, shape (n_age,)
        Lookback time grid [yr].
    sfr_nodes : array_like, shape (n_nodes,)
        SFR at each control node [Msun/yr]. Free parameters. Must be non-negative.
    node_ages_yr : array_like, shape (n_nodes,)
        Lookback times of control nodes [yr]. Must be strictly increasing.
        **Not JIT-traced**: pass as a concrete array constructed before JIT.
        Typical 4-node default: ``[1e5, 2e9, 9e9, 13e9]`` yr.
        Typical 6-node default: ``[1e5, 1e8, 1e9, 5e9, 9e9, 13e9]`` yr.

    Returns
    -------
    ndarray, shape (n_age,)
        SFR at each lookback time [Msun/yr], non-negative.

    Notes
    -----
    **JIT-compatible**: yes, ``sfr_nodes`` is fully traced. ``node_ages_yr``
    must be a concrete (non-traced) array; pass it as a Python/NumPy array or
    mark it as static in :func:`jax.jit`.

    The spline evaluates in log10(age) space:

    .. math::

        \\mathrm{SFR}(t) = \\mathcal{S}_{\\mathrm{PCHIP}}
            \\bigl(\\log_{10} t \\;\\big|\\; \\log_{10} t_i,\\; m_i \\bigr)

    where :math:`t_i` are the fixed node ages [yr] and :math:`m_i = \\text{sfr\\_nodes}_i`
    are the free SFR values [Msun/yr]. The PCHIP (Piecewise Cubic Hermite
    Interpolating Polynomial) enforces monotonicity within each segment so
    that the interpolant cannot overshoot between adjacent nodes.

    Outside the range ``[node_ages_yr[0], node_ages_yr[-1]]``, ``jnp.searchsorted``
    clamps to the nearest segment: equivalent to constant extrapolation beyond
    the outermost nodes. Clamp ``node_ages_yr[0]`` to the youngest SSP age (typically
    1e5 yr) to avoid extrapolation into the stellar library edge.

    **Not in the SFH registry**: ``sfr_nodes`` is an array parameter, which does not
    fit the scalar-kwarg registry architecture. Use this function directly with
    ``jax.jit`` or ``jax.grad``, marking ``node_ages_yr`` as static.

    Implements ProSpect ``massfunc_p4`` / ``massfunc_p6`` (Robotham et al. 2020 [1]_).
    The PCHIP algorithm follows Fritsch & Carlson (1980) [2]_ with endpoint slopes
    from Moler (2004) [3]_.

    References
    ----------
    .. [1] A. S. G. Robotham et al., "ProSpect: generating spectral energy
       distributions with complex star formation and metallicity histories,"
       MNRAS, 495, 905 (2020). arXiv:2002.06980.
       https://doi.org/10.1093/mnras/staa1116
    .. [2] F. N. Fritsch and R. E. Carlson, "Monotone Piecewise Cubic
       Interpolation," SIAM J. Numer. Anal., 17(2), 238-246 (1980).
       https://doi.org/10.1137/0717021
    .. [3] C. B. Moler, "Numerical Computing with MATLAB," SIAM, Ch. 3 (2004).

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> import numpy as np
    >>> from tengri.components.stellar.sfh.mean_sfh import spline
    >>> node_ages = np.array([1e5, 2e9, 9e9, 13e9])
    >>> sfr_nodes = jnp.array([5.0, 10.0, 3.0, 0.5])
    >>> t = jnp.logspace(5.0, 10.14, 100)
    >>> sfr = spline(t, sfr_nodes, node_ages)
    >>> sfr.shape
    (100,)
    """
    x_nodes = jnp.log10(jnp.maximum(node_ages_yr, 1.0))
    x_query = jnp.log10(jnp.maximum(t_lookback, 1.0))
    # extrapolate=True: lookback grids routinely run past the oldest node, and
    # ProSpect lets the edge cubic continue there rather than holding it flat.
    sfr = pchip_interp_1d(x_nodes, sfr_nodes, x_query, extrapolate=True)
    return jnp.maximum(sfr, 0.0)


def snorm_burst(
    t_lookback: jnp.ndarray,
    log_total_mass: float,
    peak_lbt: float,
    width: float,
    skew: float,
    burst_sfr: float,
    burst_age: float,
) -> jnp.ndarray:
    """Skew-normal SFH with a flat recent burst component (Robotham+2020).

    Adds a constant burst plateau to the skew-normal shape at lookback times
    younger than ``burst_age``, then rescales the composite so the total
    integrated mass equals ``10**log_total_mass``.

    Parameters
    ----------
    t_lookback : array_like, shape (n_age,)
        Lookback time grid [yr].
    log_total_mass : float
        log10 of total stellar mass formed [Msun], summed over both
        smooth and burst components.
    peak_lbt : float
        Peak lookback time of the skew-normal component [yr].
    width : float
        Gaussian width of the skew-normal component [yr].
    skew : float
        Skewness parameter [dimensionless]. 0 = symmetric, >0 skews toward older ages.
    burst_sfr : float
        Relative burst amplitude [dimensionless]. Ratio of the burst plateau
        height to the (unnormalized) skew-normal kernel peak; the absolute
        SFR is set by the global ``log_total_mass`` rescale. Set to 0 to disable.
    burst_age : float
        Lookback time below which the burst is active [yr]. Default 1e8 yr (100 Myr).

    Returns
    -------
    ndarray, shape (n_age,)
        Total SFR at each lookback time [Msun/yr], non-negative.

    Notes
    -----
    **JIT-compatible**: yes, all operations use ``jnp`` primitives.

    The total SFH is:

    .. math::

        \\mathrm{SFR}(t) = \\mathrm{snorm}(t) + m_{\\rm burst} \\cdot
        \\mathbb{1}[t < t_{\\rm burst}]

    where :math:`\\mathrm{snorm}(t)` is the skew-normal kernel (Robotham+2020 [1]_),
    :math:`m_{\\rm burst}` is the burst amplitude [Msun/yr], and
    :math:`t_{\\rm burst}` is the burst lookback time [yr].

    Implements ProSpect ``massfunc_snorm_burst`` (Robotham et al. 2020 [1]_).

    References
    ----------
    .. [1] A. S. G. Robotham et al., "ProSpect: generating spectral energy
       distributions with complex star formation and metallicity histories,"
       MNRAS, 495, 905 (2020). arXiv:2002.06980.
       https://doi.org/10.1093/mnras/staa1116

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from tengri.components.stellar.sfh import snorm_burst
    >>> t = jnp.logspace(7, 10.14, 64)
    >>> sfr = snorm_burst(
    ...     t, log_total_mass=10.0, peak_lbt=5e9, width=2e9, skew=0.5, burst_sfr=2.0, burst_age=1e8
    ... )
    >>> sfr.shape
    (64,)
    """
    # Build the composite shape WITHOUT mass: use the bare skew kernel,
    # not the renormalized skewnormal SFR. Otherwise burst_sfr would have
    # to compete against an already-mass-scaled smooth component.
    age = _clamp_age(t_lookback)
    smooth_shape = jnp.maximum(_skewed_gaussian_kernel(age, peak_lbt, width, skew), 0.0)
    # Cell-averaged window so ``burst_age`` has a gradient (#1374); the burst
    # amplitude is a constant, so this is exactly the old step where the
    # boundary falls on a cell edge.
    burst_shape = burst_sfr * window_weight(t_lookback, -jnp.inf, burst_age)
    composite = jnp.maximum(smooth_shape + burst_shape, 0.0)
    return _renormalize_to_mass(composite, t_lookback, log_total_mass)


def snorm_trunc_burst(
    t_lookback: jnp.ndarray,
    log_total_mass: float,
    peak_lbt: float,
    width: float,
    skew: float,
    trunc: float,
    burst_sfr: float,
    burst_age: float,
) -> jnp.ndarray:
    """Truncated skew-normal SFH with a flat recent burst component (Robotham+2020).

    Adds a constant burst SFR to the truncated skew-normal SFH (tsnorm) at
    lookback times younger than ``burst_age``. Combines the smooth quenching
    truncation of ``truncated_skewnormal`` with a superimposed recent burst.

    Parameters
    ----------
    t_lookback : array_like, shape (n_age,)
        Lookback time grid [yr].
    log_total_mass : float
        log10 of total stellar mass formed [Msun], summed over both
        smooth and burst components.
    peak_lbt : float
        Peak lookback time [yr].
    width : float
        Gaussian width [yr].
    skew : float
        Skewness parameter [dimensionless].
    trunc : float
        Truncation sharpness [dimensionless]. Larger values = sharper truncation.
    burst_sfr : float
        Relative burst amplitude [dimensionless]. Ratio of the burst plateau
        height to the (unnormalized) tsnorm kernel peak; the absolute SFR is
        set by the global ``log_total_mass`` rescale. Set to 0 to disable.
    burst_age : float
        Lookback time below which the burst is active [yr].

    Returns
    -------
    ndarray, shape (n_age,)
        Total SFR at each lookback time [Msun/yr], non-negative.

    Notes
    -----
    **JIT-compatible**: yes, all operations use ``jnp`` primitives.

    The total SFH is:

    .. math::

        \\mathrm{SFR}(t) = \\mathrm{tsnorm}(t) + m_{\\rm burst} \\cdot
        \\mathbb{1}[t < t_{\\rm burst}]

    where :math:`\\mathrm{tsnorm}(t)` is the truncated skew-normal SFH
    (Bellstedt+2020 [2]_) and :math:`m_{\\rm burst}` is the burst amplitude.

    Implements ProSpect ``massfunc_snorm_burst_trunc`` (Robotham et al. 2020 [1]_).

    References
    ----------
    .. [1] A. S. G. Robotham et al., "ProSpect: generating spectral energy
       distributions with complex star formation and metallicity histories,"
       MNRAS, 495, 905 (2020). arXiv:2002.06980.
       https://doi.org/10.1093/mnras/staa1116
    .. [2] S. Bellstedt et al., "Galaxy And Mass Assembly (GAMA): a forensic
       SED reconstruction of the cosmic star formation history and metallicity
       evolution by galaxy type," MNRAS, 498, 5581 (2020). arXiv:2005.11917.
       https://doi.org/10.1093/mnras/staa2620

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from tengri.components.stellar.sfh import snorm_trunc_burst
    >>> t = jnp.logspace(7, 10.14, 64)
    >>> sfr = snorm_trunc_burst(
    ...     t,
    ...     log_total_mass=10.0,
    ...     peak_lbt=5e9,
    ...     width=2e9,
    ...     skew=0.5,
    ...     trunc=2.0,
    ...     burst_sfr=2.0,
    ...     burst_age=1e8,
    ... )
    >>> sfr.shape
    (64,)
    """
    # Build the composite shape WITHOUT mass: bare skew kernel × truncation
    # plus burst plateau, then global rescale to total mass formed.
    age = _clamp_age(t_lookback)
    kernel = _skewed_gaussian_kernel(age, peak_lbt, width, skew)
    x = (age - peak_lbt) / (width * trunc)
    trunc_factor = 0.5 * jax.lax.erfc(x * device_table(_INV_SQRT2))
    smooth_shape = jnp.maximum(kernel * trunc_factor, 0.0)
    # Cell-averaged window so ``burst_age`` has a gradient (#1374); the burst
    # amplitude is a constant, so this is exactly the old step where the
    # boundary falls on a cell edge.
    burst_shape = burst_sfr * window_weight(t_lookback, -jnp.inf, burst_age)
    composite = jnp.maximum(smooth_shape + burst_shape, 0.0)
    return _renormalize_to_mass(composite, t_lookback, log_total_mass)


# Short alias registered in SFH_REGISTRY
tsnorm_burst = snorm_trunc_burst


def top_hat(
    t_lookback: jnp.ndarray,
    log_total_mass: float,
    t_start: float,
    t_end: float,
    smooth_width: float = 1e8,
) -> jnp.ndarray:
    """Top-hat (constant-window) SFH with smooth sigmoid edges.

    Constant shape between t_start and t_end, smoothly tapering to zero
    outside via sigmoid functions. Rescaled so the integrated mass equals
    ``10**log_total_mass``.

    Parameters
    ----------
    t_lookback : array_like, shape (n_age,)
        Lookback time [yr].
    log_total_mass : float
        log10 of total stellar mass formed in the window [Msun].
    t_start : float
        Older lookback boundary [yr]. Must have t_start > t_end.
    t_end : float
        Younger lookback boundary [yr]. Must have t_end < t_start.
    smooth_width : float, optional
        Width of sigmoid transition region [yr]. Controls gradient smoothness
        at edges. Default 1e8 (100 Myr). Typical range: 1e7 - 1e9.

    Returns
    -------
    ndarray, shape (n_age,)
        SFR at each lookback time [Msun/yr], non-negative.

    Notes
    -----
    **JIT-compatible**: yes, uses ``jax.nn.sigmoid`` for smooth edges.

    **Gradient-safe**: yes, sigmoid ensures differentiability everywhere.

    The SFH is:

    .. math::

        \\mathrm{SFR}(t) = A \\cdot \\sigma\\left(\\frac{t_{{\\rm start}} - t}{w}\\right)
        \\cdot \\sigma\\left(\\frac{t - t_{{\\rm end}}}{w}\\right)

    where :math:`A` is amplitude [Msun/yr], :math:`t_{{\\rm start}}` and
    :math:`t_{{\\rm end}}` are the window boundaries [yr], :math:`w` is the
    sigmoid smoothing width [yr], and :math:`\\sigma(x) = 1/(1+e^{-x})`
    is the logistic sigmoid function.

    The window is centered around :math:`(t_{{\\rm start}} + t_{{\\rm end}})/2`
    with full-width (at half-maximum) approximately :math:`t_{{\\rm start}} - t_{{\\rm end}}`.

    References
    ----------
    .. [1] Robotham, A. S. G., et al. "ProSpect: generating spectral energy
       distributions with complex star formation and metallicity histories,"
       MNRAS, 495, 905 (2020). arXiv:2002.06980.
       https://doi.org/10.1093/mnras/staa1116

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from tengri.components.stellar.sfh import top_hat
    >>> t = jnp.logspace(7, 10.14, 64)
    >>> sfr = top_hat(t, log_total_mass=10.0, t_start=5e9, t_end=3e9, smooth_width=1e8)
    >>> sfr.shape
    (64,)
    """
    # Sigmoid functions for smooth edges
    s_start = jax.nn.sigmoid((t_start - t_lookback) / smooth_width)
    s_end = jax.nn.sigmoid((t_lookback - t_end) / smooth_width)
    shape = jnp.maximum(s_start * s_end, 0.0)
    return _renormalize_to_mass(shape, t_lookback, log_total_mass)


def gaussian_burst(
    t_lookback: jnp.ndarray,
    log_total_mass: float,
    t_peak: float,
    sigma: float,
) -> jnp.ndarray:
    """Gaussian-in-age burst component (Robotham+2020).

    A parametric burst modeled as a Gaussian envelope in lookback time.
    This form is compatible with composition as an additive component
    on top of any other parametric SFH model.

    Parameters
    ----------
    t_lookback : array_like, shape (n_age,)
        Lookback time [yr].
    log_total_mass : float
        log10 of total stellar mass formed in the burst [Msun].
    t_peak : float
        Peak lookback time (age of burst) [yr].
    sigma : float
        Standard deviation of the Gaussian envelope [yr]. The FWHM is
        approximately 2.355 * sigma.

    Returns
    -------
    ndarray, shape (n_age,)
        SFR at each lookback time [Msun/yr], non-negative.

    Notes
    -----
    **JIT-compatible**: yes, uses ``jnp`` primitives for Gaussian kernel.

    **Gradient-safe**: yes, differentiable everywhere.

    The SFH is:

    .. math::

        \\mathrm{SFR}(t) = A \\exp\\left( -\\frac{(t - t_{{\\rm peak}})^2}{2\\sigma^2} \\right)

    where :math:`A` is amplitude [Msun/yr], :math:`t_{{\\rm peak}}` is the
    burst age [yr], and :math:`\\sigma` is the width parameter [yr].

    **Integration**: The integrated mass in the burst is approximately
    :math:`A \\cdot \\sigma \\cdot \\sqrt{2\\pi}` for a Gaussian with
    sufficient tail coverage.

    References
    ----------
    .. [1] Robotham, A. S. G., et al. "ProSpect: generating spectral energy
       distributions with complex star formation and metallicity histories,"
       MNRAS, 495, 905 (2020). arXiv:2002.06980.
       https://doi.org/10.1093/mnras/staa1116

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from tengri.components.stellar.sfh import gaussian_burst
    >>> t = jnp.logspace(7, 10.14, 64)
    >>> sfr = gaussian_burst(t, log_total_mass=8.0, t_peak=1e9, sigma=1e8)
    >>> sfr.shape
    (64,)
    """
    dt = t_lookback - t_peak
    exponent = -0.5 * (dt / sigma) ** 2
    # Only the shape matters (renormalized below); the shift keeps it from underflowing.
    exponent = exponent - jax.lax.stop_gradient(jnp.max(exponent))
    shape = jnp.maximum(jnp.exp(exponent), 0.0)
    return _renormalize_to_mass(shape, t_lookback, log_total_mass)


# ── Decoupled current star-formation episode (BEAGLE-style) ───────


def current_episode(
    t_lookback: jnp.ndarray,
    log_sfr: float | jnp.ndarray,
    timescale_yr: float | jnp.ndarray,
) -> jnp.ndarray:
    r"""Constant-SFR episode over the most recent ``timescale_yr`` years.

    .. math::

        \psi(t) = \psi \, w(t; 0, \Delta t), \qquad \psi = 10^{\log_{10}\psi}

    where :math:`w` is :func:`window_weight` on :math:`[0, \Delta t]`. This is the
    episode alone, before it is spliced into a smooth history; see
    :func:`splice_current_episode`.

    Parameters
    ----------
    t_lookback : array_like, shape (n_age,)
        Lookback time grid [yr], starting at 0 for the exact telescoping of the
        episode mass.
    log_sfr : float or ndarray
        log10 of the episode star-formation rate :math:`\psi` [M\ :sub:`\odot`/yr].
    timescale_yr : float or ndarray
        Episode duration :math:`\Delta t` [yr]. BEAGLE default: 1e7 yr.

    Returns
    -------
    ndarray, shape (n_age,)
        Episode SFR at each lookback time [M\ :sub:`\odot`/yr].

    Notes
    -----
    **JIT-compatible**: yes, pure ``jnp`` elementwise operations.

    **Gradient-safe**: yes. The window weight is piecewise linear in
    :math:`\Delta t`, so the gradient is finite and nonzero for a boundary inside
    the grid.

    Cross-code note: BEAGLE (Chevallard & Charlot 2016 [1]_) parameterizes the
    episode by ``sfr`` (or ``specific_sfr``) and ``current_sfr_timescale``.
    BAGPIPES ``burst`` is parameterized by mass instead, and CIGALE
    ``sfhdelayedbq`` by a rate ratio. Prospector has no equivalent component.

    References
    ----------
    .. [1] Chevallard, J. & Charlot, S. 2016, MNRAS, 462, 1415,
       "Modelling and interpreting spectral energy distributions of galaxies
       with BEAGLE", doi:10.1093/mnras/stw1756, arXiv:1603.03037.
    """
    return 10.0**log_sfr * window_weight(t_lookback, 0.0, timescale_yr)


def splice_current_episode(
    t_lookback: jnp.ndarray,
    smooth_sfr: jnp.ndarray,
    psi: float | jnp.ndarray,
    timescale_yr: float | jnp.ndarray,
) -> jnp.ndarray:
    r"""Splice a constant-SFR episode into a smooth SFH, conserving smooth mass.

    The episode replaces the smooth history over :math:`[0, \Delta t]`, and the
    smooth part outside the window is renormalized so that it keeps its declared
    formed mass :math:`M_S`:

    .. math::

        \mathrm{SFR}(t) = \psi\, w(t) + S(t)\,(1 - w(t))\,
        \frac{M_S}{\int S(t')\,(1 - w(t'))\,dt'},

    with :math:`w(t) = \mathrm{window\_weight}(t; 0, \Delta t)` and
    :math:`M_S = \int S(t)\,dt`. The total formed mass is
    :math:`M_S + \psi\,\Delta t`, and the SFR averaged over the window is
    :math:`\psi` (Chevallard & Charlot 2016 [1]_, Secs. 2.5 and 4.2).

    Parameters
    ----------
    t_lookback : array_like, shape (n_age,)
        Lookback time grid [yr], starting at 0. Trapezoidal quadrature is used on
        this grid for both :math:`M_S` and the renormalization integral.
    smooth_sfr : array_like, shape (n_age,)
        Smooth-history SFR :math:`S(t)` [M\ :sub:`\odot`/yr] on the same grid.
    psi : float or ndarray
        Episode SFR :math:`\psi` [M\ :sub:`\odot`/yr].
    timescale_yr : float or ndarray
        Episode duration :math:`\Delta t` [yr].

    Returns
    -------
    ndarray, shape (n_age,)
        Spliced SFR [M\ :sub:`\odot`/yr].

    Notes
    -----
    **JIT-compatible**: yes. **Gradient-safe**: yes, the normalization is a
    smooth function of :math:`\psi` and :math:`\Delta t`.

    The normalization integral :math:`\int S(1-w)\,dt` is evaluated with
    :func:`jax.numpy.trapezoid` on the caller's grid, so the smooth mass is
    conserved exactly on that grid, not on a finer one. The division is not
    clamped: a norm of zero means the window covers the whole smooth history,
    which is a broken input, and it propagates as non-finite output.

    Cross-code note: BEAGLE's ``mass`` includes the episode, so a tengri smooth
    ``log_total_mass`` (=:math:`M_S`) corresponds to BEAGLE's :math:`M - \psi\Delta t`.
    BAGPIPES ``burst`` is mass-parameterized and CIGALE ``sfhdelayedbq`` uses a
    rate ratio, so neither matches this rate-based splice directly.

    References
    ----------
    .. [1] Chevallard, J. & Charlot, S. 2016, MNRAS, 462, 1415,
       "Modelling and interpreting spectral energy distributions of galaxies
       with BEAGLE", doi:10.1093/mnras/stw1756, arXiv:1603.03037.
    """
    w = window_weight(t_lookback, 0.0, timescale_yr)
    m_smooth = formed_mass(smooth_sfr, t_lookback)
    outside = smooth_sfr * (1.0 - w)
    norm = formed_mass(outside, t_lookback)
    scale = m_smooth / norm
    return psi * w + outside * scale


def psi_from_specific_sfr(
    log_ssfr: float | jnp.ndarray,
    m_smooth: float | jnp.ndarray,
    timescale_yr: float | jnp.ndarray,
) -> jnp.ndarray:
    r"""Episode SFR from BEAGLE's specific-SFR spelling.

    BEAGLE defines :math:`\psi_S = \psi / (M_S + \psi\,\Delta t)` [yr\ :sup:`-1`],
    relative to the total formed mass including the episode. Inverting gives

    .. math::

        \psi = \frac{\psi_S\, M_S}{1 - \psi_S\,\Delta t}.

    Parameters
    ----------
    log_ssfr : float or ndarray
        log10 of the episode specific SFR :math:`\psi_S` [yr\ :sup:`-1`].
    m_smooth : float or ndarray
        Smooth formed mass :math:`M_S` [M\ :sub:`\odot`].
    timescale_yr : float or ndarray
        Episode duration :math:`\Delta t` [yr].

    Returns
    -------
    ndarray
        Episode SFR :math:`\psi` [M\ :sub:`\odot`/yr].

    Notes
    -----
    **JIT-compatible**: yes. **Gradient-safe**: away from the pole.

    The denominator is not clamped: at the pole :math:`\psi_S\Delta t = 1` the
    output is non-finite. The refusal of a prior that reaches the pole is made at
    build time by :func:`check_specific_sfr_pole`, the only guard.
    """
    s = 10.0**log_ssfr
    return s * m_smooth / (1.0 - s * timescale_yr)


def check_specific_sfr_pole(log_ssfr_hi: float, timescale_yr_hi: float) -> None:
    r"""Refuse a specific-SFR prior whose upper bound reaches the pole.

    The map :func:`psi_from_specific_sfr` has a pole at :math:`\psi_S\Delta t = 1`.
    A prior whose upper bound satisfies :math:`\psi_S\Delta t \ge 1` covers the
    pole or the unphysical branch beyond it, so it is refused.

    Parameters
    ----------
    log_ssfr_hi : float
        Upper bound of log10 :math:`\psi_S` [yr\ :sup:`-1`]. Must be concrete.
    timescale_yr_hi : float
        Episode duration :math:`\Delta t` [yr] at its upper bound. Must be concrete.

    Raises
    ------
    ValueError
        If :math:`10^{\log_{10}\psi_S}\,\Delta t \ge 1`. The message names the pole
        and both values.

    Notes
    -----
    **JIT-compatible**: no. This is a build-time check on concrete floats.
    """
    product = 10.0 ** float(log_ssfr_hi) * float(timescale_yr_hi)
    if product >= 1.0:
        raise ValueError(
            "specific SFR prior reaches the pole of psi = psi_S M_S / (1 - psi_S dt): "
            f"psi_S*dt = {product:g} >= 1 (log10 psi_S = {float(log_ssfr_hi):g}, "
            f"dt = {float(timescale_yr_hi):g} yr). Lower the upper bound."
        )

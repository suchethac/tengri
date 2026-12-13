# SPDX-License-Identifier: BSD-3-Clause
"""Analytic marginalization of the total-stellar-mass amplitude (``profile_mass``).

Every channel tengri fits is linear in the total stellar mass
:math:`M = 10^{\\ell}`, where :math:`\\ell` is a model's ``*_log_total_mass``
free parameter: photometric fluxes, spectral pixels, and (were the channel
wired in, see Guards) a spectrum's line fluxes all satisfy
:math:`f_i(\\theta, M) = M\\,f_i(\\theta)` for a data point :math:`i`, with
:math:`f_i(\\theta)` the model prediction per unit mass at the other
``D - 1`` free parameters :math:`\\theta`. Under a Gaussian likelihood this
makes :math:`\\chi^2(M)`, summed over the FULL data vector
:math:`d = (\\text{photometry}, \\text{spectrum})` (photometry-only,
spectroscopy-only, or their concatenation for ``data_type="joint"``, in
that order -- see ``loss_functions._build_prediction`` and
``tests/regression/bug/test_bug_1366_joint_data_record.py``) with noise
:math:`\\sigma`, an exact quadratic,

.. math::

    \\chi^2(M) = \\chi^2_{\\min} + A\\,(M - M^*)^2, \\qquad
    A = \\sum_i \\frac{f_i(\\theta)^2}{\\sigma_i^2}, \\qquad
    M^* = \\frac{1}{A}\\sum_i \\frac{d_i\\, f_i(\\theta)}{\\sigma_i^2}, \\qquad
    \\chi^2_{\\min} = \\sum_i \\frac{d_i^2}{\\sigma_i^2} - A\\,(M^*)^2,

with :math:`d_i` the observed flux and :math:`\\sigma_i` its 1-sigma
uncertainty. Marginalizing :math:`M` out of the likelihood under its own
prior :math:`p(\\ell)` (the mass parameter's declared prior density, evaluated
directly on :math:`\\ell`, exactly as every other free parameter's prior is)
is the standard closed-form result for a linear amplitude in a Gaussian
likelihood [1]_:

.. math::

    \\log p(d \\mid \\theta) = -\\tfrac12 \\chi^2_{\\min}
        + \\log \\int \\exp\\!\\left(-\\tfrac12 A\\,(M(\\ell) - M^*)^2\\right)
          p(\\ell)\\, d\\ell.

The integral is evaluated by a fixed-size (48-node) trapezoid quadrature in
:math:`\\ell` over a window :math:`\\pm 8\\sigma_\\ell` around
:math:`\\ell^* = \\log_{10} M^*` (clamped to the prior's own support), with
:math:`\\sigma_\\ell = 1 / (\\sqrt{A}\\, M^* \\ln 10)` the local Gaussian width
of :math:`\\chi^2(M)` mapped into :math:`\\log_{10} M` — no forward-model
evaluation happens inside the integral, only evaluations of the already-known
exact quadratic. Sampling then runs on the remaining ``D - 1`` parameters:
the returned log-posterior is ``log p(d | theta) + log p(theta)`` with the
usual standardized :math:`\\mathcal{N}(0, I)` prior on the surviving
:math:`\\xi`'s, and the mass's own :math:`\\mathcal{N}(0, 1)` prior term does
not appear, because :math:`\\int p(\\ell)\\, d\\ell` (the term this module
replaces it with) already accounts for it.

**Approach.** The mass parameter is fixed in the ``Fitter``'s *working* spec
at a placeholder value (the mass prior's own bounds midpoint, so
``predict_photometry`` always runs at a realistic mass scale regardless of
dtype, see the comment above :func:`configure_profile_mass`'s placeholder
line) before ``Fitter._free_names`` is read off it, so every existing
free-parameter
mechanism (``_free_names``, ``_to_physical``, ``_engine_cache_key``,
``InferenceContext.free_names``) sees ``D - 1`` parameters with no special
casing. :func:`build_profiled_loss_fn` then supplies the marginal
log-likelihood above in place of the ordinary chi-squared term, and
:func:`finalize_profile_mass` reinserts the mass into the ``Posterior`` once
inference is done: an exact conditional draw ``p(log10(M) | theta, d)`` per
posterior sample (inverse-CDF on the same quadrature grid) for sample-based
backends, or the conditional mode :math:`\\ell^* = \\log_{10} M^*` for
``method="map"``. The returned mass is in physical coordinates (log10(M)),
merged directly into the posterior samples alongside the other free parameters.

**Guards.** The exact quadratic in :math:`M` (and hence this whole module)
requires: ``data_type`` one of ``"photometry"``, ``"spectroscopy"``, or
``"joint"`` (any concatenation these fitter data types assemble, per
``loss_functions._build_prediction``) with a plain
Gaussian likelihood; no emission-line channel (marginalized, fitted, or
measured line fluxes -- a channel with its own likelihood plumbing, not yet
wired into this module even though line fluxes are linear in :math:`M` too);
no line-ratio or spectral-index channel; no calibration marginalization
(another block of linear parameters marginalized separately, not this
module's math); no variable-noise model; no censored upper/lower limits;
exactly one free ``*log_total_mass`` parameter with a bounded-support prior;
and the full data vector numerically linear in that parameter (a
mass-independent additive component, e.g. an unmasked AGN continuum, breaks
this). See :func:`configure_profile_mass`.

Measured on a D=8, 14-band mock (ctl-dpl): Hessian condition number
3.7e4 -> 1.2e3, worst-of-six-seeds NUTS wall 227 s -> 40 s (see
``docs/dev/inference_methods.md``, "Profiling the Mass").

References
----------
.. [1] D. S. Sivia and J. Skilling, *Data Analysis: A Bayesian Tutorial*,
   2nd ed., Oxford University Press (2006), Sec. 3.2 ("The best-fit
   amplitude of a model" / marginalizing a linear amplitude out of a
   Gaussian likelihood).
"""

from __future__ import annotations

import contextlib
import copy
import logging
import math
import os
import re
import warnings
import zlib
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
from jax.scipy.special import logsumexp

from tengri.inference._prediction import assemble_eval_params
from tengri.parameters.priors import Fixed, Uniform
from tengri.utils.scale import pow10, present_noise, representable_denominator, whiten

if TYPE_CHECKING:
    from tengri.inference.fitter import Fitter
    from tengri.inference.posterior import Posterior
    from tengri.parameters.priors import Distribution

#: PRNG salt for the profiled-mass draw. A fixed crc32, not ``hash(str)``: string
#: hashing is salted per process (``PYTHONHASHSEED``), so the same key drew
#: different masses in different runs.
_PROFILE_MASS_SALT = zlib.crc32(b"tengri.profile_mass") & 0x7FFFFFFF

__all__ = [
    "build_profiled_loglikelihood_fn",
    "build_profiled_loglikelihood_unbounded_fn",
    "build_profiled_loss_fn",
    "configure_profile_mass",
    "finalize_profile_mass",
    "suppress_placeholder_dead_fit_warning",
]

logger = logging.getLogger(__name__)

#: Trapezoid quadrature nodes spanning the marginalization window (measured;
#: see the module docstring's references to ``docs/dev/inference_methods.md``).
_QUAD_NODES = 48
#: Quadrature nodes for reinserting the marginalized mass per-sample
#: (issue #2350). The marginal integral is accurate at 48 nodes, but
#: the pointwise CDF built by cumsum(softmax(...)) and inverted by
#: jnp.interp does not converge as fast as the integral. A trapezoid
#: integral of a smooth peaked function converges faster than the
#: quantile function on the same grid. Measured by conditional PIT
#: (uniformity of F(ell_i|theta_i,d) at each sample): 48 nodes fails
#: all seeds; 192 nodes fails seeds 2,4,5; 384 nodes passes all 12
#: (6 seeds x 2 fixtures). The reinsertion path runs once per posterior
#: draw, off the hot loop, so extra nodes are nearly free compared to
#: the marginal's integral in every log-posterior evaluation.
_REINSERT_QUAD_NODES = 384

#: Ceiling on the draws per reinsertion chunk, whatever XLA's memory analysis
#: says. ``temp_size_in_bytes`` of the per-chunk program under-reports the
#: realized peak by an order of magnitude on the paper-1 CANDELS models:
#: measured on configuration V (D=5 profiled, 1200 draws, 384 quadrature
#: nodes) the analysis derived 756 draws per chunk and the run allocated
#: 1.5 GB buffers past an 18 GB cap, while the same fit at 64 draws per chunk
#: peaked 1.0 GB above baseline (83 s; 128 per chunk: 1.4 GB, 78 s; 64 on 4
#: host devices: 1.0 GB, 63 s). At 756 the reinsertion spike reached 23-29 GB
#: inside a NUTS fit and the shared box's 40 GB watchdog killed four cells at
#: the finish line. The cost of the ceiling is a few seconds on models the
#: analysis prices correctly.
_REINSERT_CHUNK_MAX = 64
_QUAD_HALF_WIDTH_SIGMAS = 8.0
#: A profiled MAP mass this close to a prior bound (in dex) counts as sitting on it.
_PROFILE_MASS_BOUND_TOL = 1e-9
#: Mathematically, any log10(mass) placeholder works for the value the mass
#: parameter is pinned to in the working spec once it is profiled out: the
#: unit-mass flux computed from it (``predict_photometry(...) /
#: 10**placeholder``) divides it back out exactly, by the linearity guard's
#: own construction (see :func:`_profile_stats`). *Numerically* it does not:
#: a fixed placeholder far from the mass prior's own scale (0.0, i.e. M=1
#: solar mass, against a typical galaxy prior of 1e8-1e12) evaluates
#: ``predict_photometry`` at a flux many orders of magnitude below the real
#: one, and under float32 that unit-mass flux can underflow toward the
#: subnormal floor -- ``_profile_stats``'s ``f**2`` then collapses ``A`` to
#: (numerically) zero, and ``mstar = B / A`` and everything downstream of it
#: goes inf/nan (measured: a NaN posterior gradient on
#: ``tests/regression/precision/test_float32_fitting_path_seams.py``'s
#: ``stellar_dust/exact_fixedz`` seam). :func:`configure_profile_mass`
#: instead pins the mass at the prior's own bounds midpoint, so
#: ``predict_photometry`` always runs at a realistic mass scale regardless of
#: dtype.
#: Structural tolerance for the two-mass linearity probe (physical flux ratio
#: one dex apart): not a roundoff-level guarantee but a check for a
#: mass-independent additive component. :func:`_linearity_max_deviation` takes
#: ``max(_LINEARITY_TOL, 1e4 * eps(dtype))`` so the same exactly-linear model
#: is not refused under float32 roundoff alone. Set from measured separation
#: between the worst benign case (6.097e-04 across the prior, from the coarse-grid
#: histogram age kernel that #2683 removed; the age integration is now
#: proportional to round-off, 1e-13) and genuine structural failure
#: (mass-independent additive component, ~8.85): 1e-2 sits 16.4x above that
#: benign case and 885x below genuine failure.
_LINEARITY_TOL = 1e-2

#: ``fitter.data_type`` values the exact chi^2(M) quadratic covers: photometry
#: alone, spectroscopy alone, or their concatenation (photometry-then-spectrum,
#: see ``tests/regression/bug/test_bug_1366_joint_data_record.py``). Excludes
#: any channel with its own likelihood plumbing (emission lines, line ratios,
#: spectral indices) or its own marginalized linear block (calibration) --
#: those are refused by the guards below regardless of ``data_type``.
_SUPPORTED_DATA_TYPES = frozenset({"photometry", "spectroscopy", "joint"})


# ── Guards ──────────────────────────────────────────────────────────────────


def _mass_prior_bounds(dist: Distribution) -> tuple[float, float]:
    """Finite (lo, hi) support of a mass prior, or raise ``ValueError``."""
    lo, hi = dist.bounds
    if lo is None or hi is None or not (math.isfinite(lo) and math.isfinite(hi)):
        raise ValueError(
            "profile_mass requires the mass parameter's prior to have a bounded "
            f"support (finite lower and upper bounds) for the marginalization "
            f"quadrature; got bounds={dist.bounds} for a {type(dist).__name__}. "
            "Use Uniform(lo, hi) or another prior with finite support."
        )
    return float(lo), float(hi)


def _linearity_max_deviation(
    fitter: Fitter,
    mass_name: str,
    mass_prior_bounds: tuple[float, float],
    params_override: dict | None = None,
) -> tuple[float, float]:
    """``(max|ratio(theta, +1 dex mass) - 10|, tolerance)`` worst over 9 thetas.

    Evaluates linearity at nine deterministic parameter sets, drawn with fixed
    PRNG seed for reproducibility:
    - One at the prior median (``unstandardize(0.0)`` for every free parameter);
    - Eight additional draws from the prior's own distribution.

    At each theta, computes the maximum fractional flux-ratio deviation from
    the target ratio of 10.0 (one dex mass increase), and returns the worst
    across all nine evaluations. Stochastic field latents (if present) are
    kept at zero for the prior-median theta and drawn from their declared
    prior N(0, I) for the eight draws, so the returned worst-case is
    representative: the prior median is the smoothest SFH in the prior,
    and a coarse age integrand costs least exactly there, which is a
    structural bias in the probe and the reason one theta is insufficient.

    The prediction probed is the fitter's own data-vector assembly for its
    ``data_type`` (:func:`_predict_full_vector`), photometry, spectroscopy,
    or their concatenation, so a spectroscopy channel with a mass-independent
    additive term is caught exactly as a photometric one is.

    The probe masses are derived from the prior bounds: the midpoint of the
    prior's log10-space support, plus one dex above it. Catches a
    mass-independent additive component (e.g. an AGN continuum) that the exact
    chi^2(M) quadratic cannot marginalize.

    The tolerance scales with the *actual* dtype the prediction returned
    (``jax.enable_x64`` may be off process-wide, silently downcasting every
    ``float64`` request to ``float32``, see the warning in
    https://docs.jax.dev/en/latest/notes/gotchas.html -- ``fitter.model`` and
    its inputs carry whatever precision the ambient JAX config gives them,
    not necessarily what a caller asked for): a fixed ``_LINEARITY_TOL``
    tuned for float64 roundoff (~1e-13 measured) is unreachable under float32
    roundoff on the exact same, exactly-linear model (~4.3e-05 measured on a
    4-band stellar+dust seam, ``tests/regression/precision/
    test_float32_fitting_path_seams.py``), which used to make "auto" engage
    under float64 and silently refuse under float32 for identical
    configurations -- a defect caught by reporting posteriors of different
    *dimensionality* (mass profiled out on one arm, not the other) rather than
    merely different values. The scaled floor ``1e4 * eps`` stays far below a
    genuine non-linearity (a mass-independent component like an unmasked AGN
    continuum), which perturbs the ratio at the O(1) scale, not the O(1e3 *
    eps) one. This is a structural check, not a roundoff-level guarantee.

    No caching: the probe costs ~15 ms per forward call, so 18 calls is ~0.25 s
    per Fitter construction, against fits that take minutes. Caching would be
    keyed on fixed values and params_override (both of which can differ between
    fitters on one model), risking silent correctness bugs for a 0.2% saving.

    Parameters
    ----------
    fitter : Fitter
        The fitter under construction.
    mass_name : str
        The name of the mass parameter.
    mass_prior_bounds : tuple[float, float]
        The (lo, hi) log10-mass bounds from the prior's support.
    params_override : dict or None, optional
        The fitter's raw ``params_override`` constructor argument. Threaded
        through explicitly because this probe runs from
        :func:`configure_profile_mass` -- called from ``Fitter.__init__``
        *before* ``self._fixed_values`` and ``self._params_override`` are
        set (fitter.py assigns them at ~1574/~1630, ``configure_profile_mass``
        runs at ~1570) -- so neither fitter attribute exists yet at
        construction time, and reading ``getattr(fitter, "_params_override",
        None)`` there would silently evaluate the fit at the spec's *own*
        fixed values (e.g. the model's declared ``Fixed`` redshift) instead
        of the value this fit actually runs at. Ignored when
        ``fitter._fixed_values`` already exists (a post-construction direct
        call), since that dict is already the fully resolved one.

    Returns
    -------
    max_dev : float
        The maximum deviation observed across all nine thetas.
    tol : float
        The tolerance for the deviation.
    kind : {"proportional", "affine", "nonlinear"}
        Which of the three the prediction is in the mass. ``"proportional"``
        whenever ``max_dev < tol``; otherwise a third mass is evaluated at the
        worst theta and :func:`_classify_nonproportional` separates an exactly
        affine prediction (``M f(theta) + g(theta)``, still exactly
        marginalizable once ``g`` is known) from a genuinely nonlinear one.
        The three are not interchangeable, and a two-way check cannot tell the
        middle one from whichever end it tested for.

    Raises
    ------
    ValueError
        When no theta yields a valid band (all predictions zero, fully
        absorbed, or underflowed in float32), meaning the model cannot be
        assessed for linearity at that point. If fewer than nine thetas
        succeed, logs a warning with the count and the first exception's repr.
        Raises if all nine fail with the reason from the first one that did.
    """
    spec = fitter.spec
    use_components = bool(getattr(fitter, "use_components", False))
    ell_lo, ell_hi = mass_prior_bounds
    mass_midpoint = 0.5 * (ell_lo + ell_hi)
    ell_a = mass_midpoint
    ell_b = mass_midpoint + 1.0

    # Fixed PRNG seed for reproducible draws across Fitter constructions.
    probe_key = jax.random.PRNGKey(2359)

    # Probe the vector the profiled quadratic will actually score, line block
    # included. Only the prediction side is read here -- the two masses are
    # compared against each other, never against data -- so placeholder values
    # suffice, but the channel set must match or the guard would certify a
    # different vector than the one it is admitting.
    #
    # Measured on a wNE grid with 8 bands and three measured lines: worst of the
    # nine thetas is 1.705e-13 with the block and 1.705e-13 without, the maximum
    # set by a photometry band either way. Line entries are the per-theta worst
    # in four of nine, at 8e-14 to 1.7e-13 -- the same roundoff scale as the
    # bands. So including them changes no decision on that configuration; it is
    # done because the probe must agree with the objective by construction
    # rather than by luck.
    _probe_schema = _line_flux_schema(fitter)
    _probe_n_lines = 0 if _probe_schema is None else int(jnp.asarray(_probe_schema[0]).shape[0])
    probe_block = _block_for(
        _probe_schema,
        jnp.zeros(_probe_n_lines) if _probe_schema is not None else None,
        jnp.ones(_probe_n_lines) if _probe_schema is not None else None,
    )

    max_dev_overall = 0.0
    tol_ref = None
    n_valid = 0
    first_error = None
    #: ``(phys, pred_a, pred_b, valid)`` of the theta that set ``max_dev_overall``.
    #: Kept so the affine retest below can reuse it instead of re-probing all
    #: nine: the classification only matters at the worst theta, which is the
    #: one that decides the refusal.
    worst = None

    # Fixed parameters always included, resolved once (invariant across the
    # nine thetas below). Use the Fitter's own resolved fixed values (already
    # merged with params_override) when available -- a post-construction
    # direct call, where that merge has already happened (fitter.py ~1630).
    # During actual Fitter construction, this probe runs from
    # configure_profile_mass BEFORE fitter._fixed_values exists (see the
    # params_override parameter's docstring above), so the only correct
    # source of the runtime override at that point is the explicit
    # params_override argument, not a fitter attribute.
    fixed_vals = getattr(fitter, "_fixed_values", None)
    if fixed_vals is None:
        fixed_vals = dict(spec.get_fixed_values())
        if params_override:
            fixed_vals = {**fixed_vals, **params_override}
    else:
        fixed_vals = dict(fixed_vals)

    # Evaluate at prior median (xi = 0) plus 8 draws from the prior.
    for i in range(9):
        phys: dict[str, Any] = {}

        if i == 0:
            # Prior median: every free parameter at unstandardize(0.0),
            # field latents at zero (the documented representative point).
            for name in spec.free_params:
                if name != mass_name:
                    phys[name] = spec.get_distribution(name).unstandardize(0.0)
            if getattr(spec, "stochastic", False):
                phys["sfh_field_xi"] = jnp.zeros(spec.n_grid)
        else:
            # Draw from the prior using a folded seed.
            key = jax.random.fold_in(probe_key, i - 1)
            sample = spec.sample(key)
            for name in spec.free_params:
                if name != mass_name:
                    phys[name] = sample[name]
            # spec.sample() already includes sfh_field_xi for stochastic specs.

        for name, val in fixed_vals.items():
            if name != mass_name:
                phys[name] = jnp.asarray(val)

        # Evaluate the two masses and compute the deviation at this theta.
        # Model-evaluation errors (KeyError, ValueError, etc.) indicate
        # configuration or setup issues, not legitimate prior draws, so they
        # propagate rather than being silently logged. The numeric-invalidity
        # path below (NaN, Inf, zeros) is the legitimate case of a valid draw
        # that produces a prediction the linearity test cannot evaluate.
        pred_a = _predict_full_vector(
            fitter.model,
            fitter.data_type,
            {**phys, mass_name: jnp.asarray(ell_a)},
            use_components=use_components,
            line_flux_block=probe_block,
        )
        pred_b = _predict_full_vector(
            fitter.model,
            fitter.data_type,
            {**phys, mass_name: jnp.asarray(ell_b)},
            use_components=use_components,
            line_flux_block=probe_block,
        )

        # Restrict comparison to valid bands (finite and strictly positive).
        valid = jnp.isfinite(pred_a) & (pred_a > 0.0)
        if not bool(jnp.any(valid)):
            if first_error is None:
                first_error = ValueError(
                    f"linearity probe at theta {i}: no valid bands (all predictions zero, "
                    f"fully absorbed, or underflowed at mass {ell_a})"
                )
            continue

        # Compute the deviation at this theta.
        ratio = jnp.where(valid, pred_b / pred_a, 10.0)
        dev = float(jnp.max(jnp.abs(ratio - 10.0)))
        if dev > max_dev_overall or worst is None:
            worst = (phys, pred_a, pred_b, valid)
        max_dev_overall = max(max_dev_overall, dev)
        n_valid += 1

        # Cache the tolerance from the first valid evaluation.
        if tol_ref is None:
            tol_ref = max(_LINEARITY_TOL, 1e4 * float(jnp.finfo(pred_a.dtype).eps))

    # If fewer than nine thetas succeeded, log a warning.
    if n_valid < 9 and first_error is not None:
        logger.warning(
            "linearity probe: %d of 9 thetas produced valid bands; first error: %r",
            n_valid,
            first_error,
        )

    # If no theta produced a valid result, raise with the first error seen.
    if n_valid == 0:
        if first_error is not None:
            raise first_error
        raise ValueError(
            "linearity probe: no valid parameter set found (all nine evaluations failed)"
        )

    tol = tol_ref

    # Proportional is the common case (every SFH that renormalizes to the mass,
    # so dpl/dexp/tsnorm/delayed and hence eight of nine shipped recipes). It
    # needs no further evaluation, which is why the third probe point below is
    # taken only on the refusal branch: the fast path costs exactly what it did
    # before this classification existed.
    if max_dev_overall < tol:
        return max_dev_overall, tol, "proportional"

    kind = _classify_nonproportional(
        fitter,
        mass_name,
        worst,
        ell_a=ell_a,
        ell_b=ell_b,
        use_components=use_components,
        line_flux_block=probe_block,
    )
    return max_dev_overall, tol, kind


def _classify_nonproportional(
    fitter: Fitter,
    mass_name: str,
    worst,
    *,
    ell_a: float,
    ell_b: float,
    use_components: bool,
    line_flux_block,
) -> str:
    """``"affine"`` or ``"nonlinear"`` for a prediction that failed proportionality.

    The distinction is load-bearing, not cosmetic: ``chi2(M)`` stays *exactly*
    quadratic for an affine prediction ``d = M f(theta) + g(theta)`` -- the same
    algebra with ``d -> d - g`` -- so an affine model is marginalizable once the
    offset is known, while a nonlinear one never is. A two-way
    proportional-or-not check cannot tell them apart and labels affine as
    whichever side it happened to test for.

    Two evaluations already exist from the proportionality probe, and two points
    determine an affine model exactly. So the test is a *third* mass: solve
    ``f``, ``g`` from the pair and ask whether they predict the third point. One
    extra forward evaluation, on the refusal branch only.

    Returns ``"nonlinear"`` when the third evaluation produces no valid band
    -- the conservative answer, since every caller treats ``"nonlinear"`` as
    "refuse". A model-evaluation error (KeyError, ValueError, a shape
    mismatch, ...) propagates instead of being folded into that same
    "nonlinear" answer: those indicate a configuration bug in the model or
    the probe's own vector assembly, not a legitimate third theta the guard
    should conservatively refuse, and reporting them as a plain refusal would
    hide the actual defect behind an unrelated-looking linearity message.
    """
    if worst is None:
        return "nonlinear"
    phys, pred_a, pred_b, valid = worst

    ell_c = ell_b + 1.0
    pred_c = _predict_full_vector(
        fitter.model,
        fitter.data_type,
        {**phys, mass_name: jnp.asarray(ell_c)},
        use_components=use_components,
        line_flux_block=line_flux_block,
    )

    m_a, m_b, m_c = 10.0**ell_a, 10.0**ell_b, 10.0**ell_c
    # f and g from the two points already in hand: pred = M f + g.
    f = (pred_b - pred_a) / (m_b - m_a)
    g = pred_a - m_a * f
    predicted_c = m_c * f + g

    both_valid = valid & jnp.isfinite(pred_c) & (jnp.abs(pred_c) > 0.0)
    if not bool(jnp.any(both_valid)):
        return "nonlinear"
    rel = jnp.where(both_valid, jnp.abs(predicted_c / pred_c - 1.0), 0.0)
    worst_rel = float(jnp.max(rel))

    # The same roundoff-scaled floor the proportionality test uses: an exactly
    # affine model reproduces the third point to arithmetic precision, and a
    # merely-locally-linear one misses it by orders of magnitude (measured on
    # dense_basis, whose two-point affine fit extrapolates 1.5e-1 to 1.3e+1
    # relative).
    affine_tol = max(_LINEARITY_TOL, 1e4 * float(jnp.finfo(pred_a.dtype).eps))
    return "affine" if worst_rel < affine_tol else "nonlinear"


def _additive_component_names(model) -> tuple[str, ...]:
    """Names of chain components that ADD to the SED, for the refusal message.

    Only used to phrase a diagnosis, never to decide one. A chain that cannot
    be built raises: a diagnosis that omits that model's additive emitters
    would name the wrong contaminants.
    """
    # ``fitter.model`` is a ForwardModel, and ``_build_component_chain`` is NOT
    # in its ``_DELEGATED_TO_INNER_SED`` list, so it has to be reached through
    # the populations. Checked rather than assumed: a plain
    # ``getattr(model, "_build_component_chain", None)`` returns None here and
    # would silently report "no additive component" for every model.
    seds = []
    if hasattr(model, "_build_component_chain") or hasattr(model, "_cached_component_chain"):
        seds.append(model)
    for population in getattr(model, "populations", ()) or ():
        sed = getattr(population, "sed", None)
        if sed is not None:
            seds.append(sed)

    found: list[str] = []
    for sed in seds:
        chain = getattr(sed, "_cached_component_chain", None)
        if chain is None:
            builder = getattr(sed, "_build_component_chain", None)
            if builder is None:
                continue
            chain = builder()
        for component in chain or ():
            name = str(getattr(component, "name", ""))
            if name in _ADDITIVE_COMPONENT_NAMES:
                found.append(name)
    return tuple(found)


#: Chain components that contribute ADDITIVELY to the SED and are not
#: themselves scaled by the stellar mass, so their presence is what makes a
#: mass-independent offset physically plausible. Used only to phrase the
#: refusal message: naming "an AGN continuum" on a model with no AGN sends the
#: reader hunting for a contaminant they do not have.
_ADDITIVE_COMPONENT_NAMES = frozenset({"agn", "radio", "xray", "shock"})

#: How :func:`_linearity_refusal_reason` spells each of those in prose. "an AGN
#: continuum" is the established wording (#2359) and several tests read it, so
#: it is kept verbatim -- the fix there was never to stop saying it, only to
#: stop saying it about models that have no AGN.
_ADDITIVE_COMPONENT_PHRASES = {
    "agn": "an AGN continuum",
    "radio": "a radio component",
    "xray": "an X-ray component",
    "shock": "a shock component",
}


def _check_guards(fitter: Fitter, params_override: dict | None) -> tuple[str | None, dict]:
    """Every ``profile_mass`` precondition, evaluated without raising.

    Returns
    -------
    reason : str or None
        ``None`` if every guard passes; otherwise a human-readable reason
        naming the first one that failed.
    context : dict
        ``{"mass_name", "mass_prior", "bounds", "max_dev", "tol"}`` when
        ``reason is None``, else ``{}``.
    """
    from tengri.inference.fitter import _has_line_adjacent_channel
    from tengri.observation.noise import has_noise_model, uses_student_t

    spec = fitter.spec
    if not hasattr(spec, "_distributions"):
        return f"parameter spec {type(spec).__name__} is not a plain Parameters (unsupported)", {}

    candidates = [n for n in spec.free_params if n.endswith("log_total_mass")]
    if len(candidates) != 1:
        return (
            "expected exactly one free parameter named '*log_total_mass', found "
            f"{candidates or 'none'}"
        ), {}
    mass_name = candidates[0]

    if len(spec.free_params) < 2:
        return (
            "profiling the mass would leave zero other free parameters to sample "
            f"(free_params={list(spec.free_params)})"
        ), {}

    if params_override is not None and mass_name in params_override:
        return f"'{mass_name}' cannot be both profiled and pinned via params_override", {}

    mass_prior = spec.get_distribution(mass_name)
    try:
        bounds = _mass_prior_bounds(mass_prior)
    except ValueError as exc:
        return str(exc), {}

    if fitter.data_type not in _SUPPORTED_DATA_TYPES:
        return (
            f"data_type={fitter.data_type!r} (profile_mass requires one of "
            f"{sorted(_SUPPORTED_DATA_TYPES)})"
        ), {}
    # User-supplied likelihood check applies to all data types: the profiled
    # quadratic can only absorb a plain Gaussian chi-square, so what must be
    # checked is the likelihood that owns the data, regardless of data type.
    if getattr(fitter, "_likelihood_is_user_supplied", False):
        return (
            "a user-supplied likelihood owns the data, so the profiled Gaussian quadratic "
            "(which scores the Fitter's own data/noise arrays) would silently replace it in the "
            "mass direction"
        ), {}
    # Spectral covariance check: if the fit will use a MultivariateGaussianLikelihood
    # for the spectroscopy channel, the profiled diagonal Gaussian cannot absorb it.
    # This guard only applies to spectroscopy/joint data types, since photometry fits
    # do not use the spectral covariance (MultivariateGaussianLikelihood is only
    # instantiated in build_base_likelihood for spectroscopy/joint data_type).
    if fitter.data_type in ("spectroscopy", "joint"):
        obs = getattr(fitter.model, "observation", None)
        if obs is not None:
            spec_cfg = getattr(obs, "spectroscopy", None)
            if spec_cfg is not None and getattr(spec_cfg, "has_covariance", False):
                return (
                    "a spectral covariance makes the likelihood a full multivariate Gaussian, "
                    "which the diagonal profiled quadratic cannot absorb"
                ), {}
    # Guard #8, as three cases rather than one. ``Fitter._fits_lines`` is the OR
    # of three unrelated situations and only the third is a plain data channel
    # with a mass-proportional prediction, so refusing them together refused a
    # configuration that is admissible (#2360). A refusal now names which case
    # fired, because "an emission-line channel is configured" gave a user no way
    # to tell an unsupportable likelihood from a supportable one.
    if getattr(fitter, "_eline_marginalize", False):
        return (
            "an emission-line channel with marginalized amplitudes is configured "
            "(eline_marginalize=True): those amplitudes are already analytically "
            "marginalized, and two interacting marginals need their own analysis (#2354)"
        ), {}
    if getattr(fitter, "_eline_fitted", False):
        return (
            "an emission-line channel with fitted amplitudes is configured "
            "(LineTreatment(mode='fitted')), so those free amplitudes absorb the mass scale "
            "in the line channel"
        ), {}
    if fitter._fits_line_fluxes(fitter.model):
        # A measured line-flux channel IS linear in the mass amplitude: the grid
        # tabulates luminosity per ionizing photon and multiplies by Q_H
        # afterwards, so L_line = Q_H * l(met, logU, logZ_gas) with Q_H linear in
        # the stellar amplitude and l independent of it. What has to be checked
        # is not the physics but the *likelihood* that owns the block, since the
        # profiled quadratic can only absorb a plain Gaussian chi-square.
        _lf = fitter._resolved_line_fluxes()
        _limit_mask = getattr(_lf, "limit_mask", None) if _lf is not None else None
        if _limit_mask is not None and bool(jnp.any(jnp.asarray(_limit_mask) != 0)):
            return (
                "the measured emission-line fluxes include censored upper/lower limits, "
                "which enter as ln Phi((F_lim - F_model)/sigma) rather than a Gaussian "
                "chi-square and so cannot join the profiled quadratic. Note the "
                "censored-data guard above cannot catch this: it reads fitter.data_mask, "
                "which covers the photometry/spectroscopy vector only, never "
                "LineFluxData's own mask"
            ), {}
        # A nebular model error (#2941) makes the line variance a function of the
        # predicted flux, sigma_eff(F_model), and its ln term cannot be absorbed
        # by the closed-form quadratic in the mass amplitude.
        if fitter._resolved_line_model_sigma() is not None:
            return (
                "the measured emission-line fluxes carry a nebular model error "
                "(line_model_sigma), whose variance depends on the predicted flux: "
                "sigma_eff(F_model) enters the likelihood through its ln term, which "
                "the profiled quadratic cannot absorb. Set line_model_sigma=False or "
                "profile_mass=False"
            ), {}
        # A free ``line_flux_scaling`` (#2527) multiplies the SAME line-flux
        # block the profiled mass amplitude multiplies: the line-flux term
        # constrains only their PRODUCT, not either alone, exactly the
        # "two interacting amplitudes" reason the marginalized/fitted
        # emission-line guards above already refuse. Unlike those, this is
        # not analytically resolved here either.
        if "line_flux_scaling" in spec.free_params:
            return (
                "a free 'line_flux_scaling' nuisance is declared alongside the measured "
                "line-flux channel that profile_mass profiles: that scale and the profiled "
                "mass amplitude both multiply the same line-flux prediction, so the line-flux "
                "block constrains only their product -- two interacting amplitudes need their "
                "own analysis, the same reason profile_mass refuses a marginalized or fitted "
                "emission-line amplitude (#2354). Fix line_flux_scaling (its default) or set "
                "profile_mass=False"
            ), {}
    if _has_line_adjacent_channel(fitter.model):
        return "a line-ratio or spectral-index channel is configured", {}
    if fitter._calibration_marginalize:
        return "calibration_marginalize=True", {}
    if uses_student_t(spec):
        return "the likelihood is Student-t (noise_dof != 0), not Gaussian", {}
    if has_noise_model(spec):
        return "a variable-noise model (noise_frac_cal) is configured", {}
    if fitter.data_mask is not None and bool(jnp.any(jnp.asarray(fitter.data_mask) != 0)):
        return "censored data (upper/lower limits) is present", {}

    try:
        max_dev, tol, kind = _linearity_max_deviation(
            fitter, mass_name, bounds, params_override=params_override
        )
    except ValueError as exc:
        return str(exc), {}

    if kind != "proportional":
        return _linearity_refusal_reason(fitter, mass_name, max_dev, tol, kind), {}

    return None, {
        "mass_name": mass_name,
        "mass_prior": mass_prior,
        "bounds": bounds,
        "max_dev": max_dev,
        "tol": tol,
        "kind": kind,
    }


def _linearity_refusal_reason(
    fitter: Fitter, mass_name: str, max_dev: float, tol: float, kind: str
) -> str:
    """Phrase the linearity refusal around what was actually measured.

    Until 2026-09-17 this said a deviation of order 1 "indicates a
    mass-independent additive component such as an AGN continuum", on every
    model. Measured on a ``dense_basis`` photometry fit with no AGN block at
    all, the deviation is 8.3 and the cause is a mass-dependent SFH *shape*:
    ``_build_quantile_points`` builds the GP knots from ``sfr_inst*age/M``, so
    ``log_total_mass`` acts as a shape parameter rather than an amplitude. The
    message sent the reader hunting for a contaminant they do not have.

    Two things fixed here: the diagnosis names which of the three kinds was
    measured (they are not interchangeable -- an affine prediction is exactly
    marginalizable once its offset is known, a nonlinear one never is), and an
    additive component is named only when the model actually has one.
    """
    additive = _additive_component_names(fitter.model)
    # The phrase "mass-linearity" is load-bearing, not decoration: callers and
    # tests match on "linear"/"linearity" to recognize this refusal, and the
    # word "affine" does not contain either.
    head = (
        f"the {fitter.data_type} prediction fails the mass-linearity guard: it is {kind} "
        f"in '{mass_name}', not proportional (worst-of-9-thetas: "
        f"max|ratio(+1 dex) - 10| = {max_dev:.3e}, need < {tol:.0e}; the thetas are the "
        "prior median plus eight prior draws)"
    )

    named = ", ".join(_ADDITIVE_COMPONENT_PHRASES[n] for n in sorted(set(additive)))

    if kind == "affine":
        why = (
            ". Affine means the prediction is 'M * f(theta) + g(theta)' with a "
            "mass-independent offset g"
        )
        why += (
            f" -- consistent with the additive component(s) this model carries: {named}."
            if additive
            else ", though this model carries no additive non-stellar component, so the "
            "offset most likely comes from the SFH itself."
        )
    elif additive:
        why = (
            ". A nonlinear (not merely additive) dependence, so it is not the plain "
            f"additive contribution of {named} alone: some term changes SHAPE with the "
            "mass."
        )
    else:
        why = (
            ". This model carries no additive non-stellar component (no AGN, radio, X-ray or "
            "shock block), so the mass is most likely entering the SFH SHAPE rather than "
            "acting as an amplitude -- dense_basis does exactly this, building its GP knots "
            "from sfr_inst*age/M, and is refused here for that reason and not for any "
            "contaminant."
        )

    tail = (
        " The stellar age integration is not a candidate cause: both age kernels share "
        "one cloud-in-cell integration whose weights are normalized and scaled by the "
        "formed mass, so it is proportional to the mass to round-off (measured 1e-13 on "
        "parametric and field histories), whatever the integrand resolution."
    )
    return head + why + tail


def configure_profile_mass(fitter: Fitter, profile_mass: bool | str, params_override) -> None:
    """Resolve ``profile_mass`` and, if engaged, fix the mass in the working spec.

    Called once from ``Fitter.__init__``, immediately before
    ``self._free_names = self.spec.free_params`` is read, so every
    downstream free-parameter accounting sees ``D - 1`` parameters with the
    mass excluded, no special-casing required anywhere else.

    Parameters
    ----------
    fitter : Fitter
        The fitter under construction. Mutated in place: ``fitter.spec`` is
        replaced when profiling engages, and ``_profile_mass``,
        ``_profile_mass_resolved``, ``_profile_mass_reason`` are always set
        (plus ``_profile_mass_name``/``_profile_mass_prior``/
        ``_profile_mass_bounds`` when profiling engages).
    profile_mass : bool or "auto"
        ``True`` engages profiling, raising ``ValueError`` naming the first
        failed guard (see :func:`_check_guards`). ``False`` disables it
        unconditionally. ``"auto"`` (the ``Fitter``/``ForwardModel.fit``
        default) engages it only when every guard passes, logging one
        ``INFO`` line naming the reason when it does not.
    params_override : dict or None
        The fitter's per-fit parameter override (raw constructor argument,
        not yet merged into ``fitter._fixed_values``): profiling and pinning
        the same mass parameter are mutually exclusive.

    Raises
    ------
    ValueError
        If ``profile_mass`` is not one of ``True``, ``False``, ``"auto"``, or
        if ``profile_mass=True`` and any guard fails.
    Exception
        Under ``profile_mass="auto"``, any error other than a guard's own
        documented refusal (see :func:`_check_guards`) propagates rather
        than being reinterpreted as "auto-disabled": it means the model
        itself could not be evaluated (or the guard machinery has a bug),
        which is a configuration error the caller needs to see, not a
        legitimate reason to silently skip profiling.
    """
    if profile_mass not in (True, False, "auto"):
        raise ValueError(f"profile_mass must be True, False, or 'auto'; got {profile_mass!r}")

    # Every profiling attribute exists on every Fitter, engaged or not, so the
    # cache-key ledgers (``_engine_policy``) see one attribute set per Fitter.
    fitter._profile_mass_name = None
    fitter._profile_mass_prior = None
    fitter._profile_mass_bounds = None
    fitter._profile_mass_original_spec = None

    if profile_mass is False:
        fitter._profile_mass = False
        fitter._profile_mass_resolved = False
        fitter._profile_mass_reason = "profile_mass=False"
        return

    if profile_mass is True:
        reason, ctx = _check_guards(fitter, params_override)
        if reason is not None:
            raise ValueError(f"profile_mass=True but {reason}.")
        engage, resolved_reason = True, "profile_mass=True"
    else:  # "auto"
        # Every guard _check_guards owns that can legitimately fail on a
        # valid model already returns a string reason instead of raising
        # (the mass-prior-bounds check and the linearity probe's own
        # ValueError are both caught inline, inside _check_guards). An
        # exception escaping past that point -- a KeyError/ValueError/etc.
        # from evaluating the model itself, or a bug in the guard machinery
        # -- is a configuration error, not a legitimate "auto" input, so it
        # propagates rather than being folded into a silent "auto-disabled"
        # decision that would hide the real defect behind an unrelated
        # linearity-sounding reason string.
        reason, ctx = _check_guards(fitter, params_override)
        engage = reason is None
        if engage:
            max_dev = ctx.get("max_dev")
            tol = ctx.get("tol")
            if max_dev is not None and tol is not None:
                resolved_reason = (
                    f"auto-enabled: every guard passed (linearity {max_dev:.3e} < {tol:.0e})"
                )
            else:
                resolved_reason = "auto-enabled: every guard passed"
        else:
            resolved_reason = f"auto-disabled: {reason}"
            logger.info("profile_mass='auto': disabled (%s).", reason)

    fitter._profile_mass = engage
    fitter._profile_mass_resolved = engage
    fitter._profile_mass_reason = resolved_reason
    if not engage:
        return

    mass_name = ctx["mass_name"]
    ell_lo, ell_hi = ctx["bounds"]
    # The bounds midpoint, not a fixed 0.0: see the module-level comment
    # above (where the old ``_MASS_PLACEHOLDER_LOG10`` constant lived) for
    # why the numerics -- not the math -- need this to track the prior's
    # own scale.
    placeholder = 0.5 * (ell_lo + ell_hi)
    new_spec = copy.copy(fitter.spec)
    new_spec._distributions = {
        **fitter.spec._distributions,
        mass_name: Fixed(placeholder),
    }
    # Kept so :func:`resolve_profile_mass_for_method` can undo the rewrite at
    # ``run()`` time for a backend that does not consume the profiled loss.
    fitter._profile_mass_original_spec = fitter.spec
    fitter.spec = new_spec
    fitter._profile_mass_name = mass_name
    fitter._profile_mass_prior = ctx["mass_prior"]
    fitter._profile_mass_bounds = ctx["bounds"]


#: Backends that consume the Fitter's own loss functions
#: (``_get_or_build_loss_fn`` / ``_get_or_build_logdensity_fn`` / the
#: log-likelihood pair) and therefore see the profiled marginal. Every
#: BlackJAX sampler goes through ``mcmc/_shared._get_flat_logdensity``; MAP,
#: Laplace, HMC-IS and SMC read the same seam. NIFTy geoVI/MGVI and the native
#: Gaussian VI build their objective from the model and its spec directly, so
#: under profiling they would fit with the mass frozen at the placeholder --
#: measured on 2026-09-12 (ctl-dpl seed 7, geoVI: mass 10.24 against the NUTS
#: reference 11.96, age 0.5 Gyr against 5.2). Anything not listed here runs
#: unprofiled; add a backend only after checking it reads the Fitter's loss.
#:
#: This set is pinned against the live backend registry by
#: ``tests/inference/test_profile_mass_backend_coverage.py``: every registered
#: backend must be listed here or named in that test's excluded set with a
#: reason. An omission is otherwise indistinguishable from a deliberate
#: exclusion. ``nss`` is the clearest case: ``backends/evidence._get_nss_fns``
#: scores live points with ``Fitter._get_or_build_loglikelihood_fn()``, and
#: :func:`build_profiled_loglikelihood_fn` exists for exactly that caller --
#: but the name was missing here, so ``resolve_profile_mass_for_method``
#: refused ``profile_mass=True`` and silently disabled ``"auto"`` before the
#: profiled likelihood could ever be reached (a rule keyed to a label).
#: Gradient MCMC backends that sample the profiled mass in the standardized
#: coordinate (``z = z*(theta) + s(theta) xi``, #3879) instead of integrating it
#: out and re-drawing it afterwards. Each reads the Fitter's log-density, start
#: point and ``_to_physical`` through ``backends/mcmc/_shared._get_flat_logdensity``.
#: MAP, Laplace and nss keep the marginal (nss needs a pure prior transform).
STANDARDIZED_MASS_BACKENDS = frozenset({"mcmc_nuts", "mcmc_nuts_fast", "mcmc_hmc"})

#: Name of the sampled mass coordinate in the unbounded parameter dict.
XI_MASS_KEY = "_xi_mass"

PROFILE_MASS_BACKENDS = frozenset(
    {
        "nss",
        "map",
        "laplace",
        "mcmc",
        "mcmc_nuts",
        "mcmc_nuts_fast",
        "mcmc_hmc",
        "mcmc_dynamic_hmc",
        "mcmc_ghmc",
        "mcmc_chees",
        "mcmc_mclmc",
        "mcmc_adjusted_mclmc",
        "mcmc_barker",
        "mcmc_mala",
        "mcmc_hmc_lowrank",
        "mcmc_smc",
        "hmc_is",
        # Added 2026-09-17 after auditing every registered backend against the
        # seam above, one at a time. Each was previously absent, so
        # ``resolve_profile_mass_for_method`` disabled profiling before the
        # backend ran -- silently, because the omission reads as a deliberate
        # exclusion rather than a gap.
        #
        #   nss           -- ``backends/evidence.py:93`` calls
        #                    ``fitter._get_or_build_loglikelihood_fn()``, which
        #                    IS the profiled builder under profiling. The
        #                    override :func:`build_profiled_loglikelihood_fn`
        #                    was written for this backend and says so in its
        #                    docstring, but the omission here meant it was
        #                    unreachable: every NSS evidence run scored its live
        #                    points at the mass placeholder.
        #   mcmc_raytrace -- ``backends/mcmc/raytrace.py:906`` calls
        #                    ``_get_flat_logdensity``.
        #   mcmc_ess      -- ``backends/mcmc/elliptical_slice.py:185`` calls
        #                    ``_build_loglikelihood_unbounded_fn``; the profiled
        #                    dispatch lives in that raw builder
        #                    (``fitter.py:2954``), not only in the
        #                    ``_get_or_build_`` wrapper, so ESS sees it. ESS
        #                    supplies its own N(0, I) prior over the sampled
        #                    coordinates, which is correct at D-1: the mass's
        #                    own prior is already inside the profiled marginal.
        #   pathfinder    -- registered to ``map_dispatch.run_pathfinder``
        #                    (NOT ``backends/pathfinder.py``), which calls
        #                    ``_get_flat_logdensity`` at ``map_dispatch.py:1166``.
        #   vi_fullrank /
        #   vi_meanfield  -- both route to ``backends/vi/gaussian.py``
        #                    (``_run_fullrank_vi`` / ``_run_meanfield_vi`` in
        #                    ``_registration.py``), which calls
        #                    ``_get_flat_logdensity`` at ``vi/gaussian.py:285``.
        #                    These are the BlackJAX Gaussian VI backends and are
        #                    NOT what the NIFTy/native exclusion above refers to.
        "mcmc_raytrace",
        "mcmc_ess",
        "pathfinder",
        "vi_fullrank",
        "vi_meanfield",
    }
)

#: Backends that take a Hessian of the objective function and therefore trigger
#: the known float32 NaN failure in the SED model's photometry Hessian
#: (bench/reports/2026-09-11_profile_mass_20s.md, Finding 8). Currently laplace only.
#: Preconditioning's ``negative_hessian_metric`` (optional metric whitening for
#: Hamiltonian samplers) takes a Hessian under float32 but is caught downstream by
#: the metric's non-finiteness check (see ``preconditioning.py``'s
#: ``FLOAT32_METRIC_CLAUSE``), with the dtype named in the error message. The float32
#: NaN is **not** specific to ``profile_mass`` — it reproduces on the plain objective
#: with ``profile_mass=False`` — so float32 refusal names which objective this is, not
#: which fitting path triggered it.
HESSIAN_BACKEND_SET = frozenset({"laplace"})


def disable_profile_mass(fitter: Fitter, reason: str) -> None:
    """Undo the working-spec rewrite so the fitter samples the mass again.

    Restores the original spec and the free-parameter bookkeeping derived
    from it. The cached loss functions are keyed on the free-name tuple, so
    the profiled ones become unreachable and the unprofiled ones rebuild on
    first use; nothing is evicted by hand.
    """
    if not getattr(fitter, "_profile_mass", False):
        return
    original = getattr(fitter, "_profile_mass_original_spec", None)
    if original is not None:
        fitter.spec = original
        fitter._free_names = fitter.spec.free_params
        fitter._fixed_values = fitter.spec.get_fixed_values()
        fitter._bounds = {n: fitter.spec.get_distribution(n).bounds for n in fitter._free_names}
    fitter._profile_mass = False
    fitter._profile_mass_resolved = False
    fitter._profile_mass_reason = reason
    logger.info("profile_mass: disabled for this fit (%s).", reason)


def resolve_profile_mass_for_method(fitter: Fitter, method: str, requested) -> None:
    """Keep profiling only for a backend that consumes the profiled loss.

    Called from ``Fitter.run()`` once the method name is known. ``requested``
    is the constructor's ``profile_mass`` argument: an explicit ``True`` on an
    unsupported backend is an error, ``"auto"`` steps aside with a logged
    reason, ``False`` was never engaged.

    Also sets the mass coordinate for this run: the gradient MCMC backends in
    :data:`STANDARDIZED_MASS_BACKENDS` sample the mass in the standardized
    coordinate (no post-hoc re-draw); every other profiled backend keeps the
    marginal.
    """
    fitter._mass_coordinate = "marginal"
    if not getattr(fitter, "_profile_mass", False):
        return
    if method in PROFILE_MASS_BACKENDS:
        if method in STANDARDIZED_MASS_BACKENDS:
            fitter._mass_coordinate = "standardized"
        return
    reason = (
        f"method={method!r} builds its objective from the model rather than the "
        "Fitter's loss, so it cannot see the profiled marginal"
    )
    if requested is True:
        raise ValueError(f"profile_mass=True but {reason}.")
    disable_profile_mass(fitter, f"auto-disabled: {reason}")


@contextlib.contextmanager
def suppress_placeholder_dead_fit_warning(fitter: Fitter):
    """Silence the one false-positive ``DeadFitWarning`` the placeholder causes.

    ``Fitter._to_physical`` publishes the profiled-out mass at its fixed
    placeholder for every draw (exactly as it does for any genuinely fixed
    parameter) before :func:`finalize_profile_mass` overwrites it with the
    real per-draw value. ``Posterior.__post_init__``'s dead-fit check reads
    ``fitter.model.spec`` -- the ORIGINAL, un-profiled spec, never mutated,
    where the mass is still declared free -- to decide which zero-variance
    columns are suspicious, so at construction time (before the reinsertion
    above runs) it cannot yet tell "profiled out" apart from "genuinely
    frozen" and raises a false alarm naming the mass column alone.

    Filters out only that one message signature (this exact parameter name,
    alone) for the duration of the wrapped call; a ``DeadFitWarning`` naming
    any other parameter, or the mass alongside a genuinely frozen one, is
    unaffected and still surfaces normally.
    """
    if not getattr(fitter, "_profile_mass", False):
        yield
        return

    from tengri.config.exceptions import DeadFitWarning

    mass_name = re.escape(fitter._profile_mass_name)
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=rf"^dead fit: parameter\(s\) '{mass_name}' have \d+ unique draw",
            category=DeadFitWarning,
        )
        yield


# ── The exact chi^2(M) quadratic and its marginal integral ──────────────────


@dataclass(frozen=True)
class _LineFluxBlock:
    """The measured-line-flux channel the profiled quadratic scores.

    Carries both halves of one Gaussian block: the observed values and errors
    that enter the data vector, and what ``_build_prediction`` needs to produce
    the matching model values. Held together in one object so the two cannot be
    resolved from different sources -- the failure mode being a chi-square that
    pairs a model line with the wrong observed line and raises nothing.
    """

    obs: jnp.ndarray
    err: jnp.ndarray
    waves: jnp.ndarray
    measured_line_defs: object | None


def _line_flux_schema(fitter: Fitter):
    """``(waves, measured_line_defs)`` for this fit's measured line channel, or ``None``.

    Model-level only: *which* lines the observation declares, never their
    measured values. That split is load-bearing rather than tidy.
    :func:`_reinsert_mass_fn` caches its compiled program on the **model**,
    keyed by ``_engine_cache_key()`` alone, and reuses it "across fits on the
    same model, whatever the galaxy" -- which is why ``data``/``noise``/
    ``presence`` reach the inner function as arguments instead of through the
    closure. A :class:`_LineFluxBlock` carries both kinds of field at once, so
    closing over a whole block there would bake one galaxy's line fluxes into a
    program reused for every other galaxy: wrong results, and no shape error to
    reveal it. The schema is safe to close over; the values are not.

    Returns ``None`` when no measured line-flux channel is configured, which is
    also what the guards enforce for every other line channel.
    """
    from tengri.inference.loss_functions import _resolve_measured_line_defs

    if not fitter._fits_line_fluxes(fitter.model):
        return None
    lf = fitter._resolved_line_fluxes()
    if lf is None:
        return None
    from tengri.observation.eline_marginalization import refuse_ambiguous_declared_lines

    # Built here, outside the trace: the schema's wavelengths are concrete, the block's are not.
    refuse_ambiguous_declared_lines(getattr(fitter.model, "observation", None), lf.wavelengths)
    return (
        jnp.asarray(lf.wavelengths),
        _resolve_measured_line_defs(fitter.model, has_line_fluxes=True),
    )


def _block_for(schema, line_obs, line_err) -> _LineFluxBlock | None:
    """Pair a model-level line schema with one galaxy's measured values.

    ``None`` whenever either half is absent, so a fit with no line channel and a
    fit whose values were not threaded both take the photometry-only path rather
    than half-forming a block.
    """
    if schema is None or line_obs is None or line_err is None:
        return None
    waves, measured_line_defs = schema
    return _LineFluxBlock(
        obs=line_obs, err=line_err, waves=waves, measured_line_defs=measured_line_defs
    )


def _predict_full_vector(
    model,
    data_type: str,
    phys: dict,
    *,
    use_components: bool = False,
    jit_inputs: dict | None = None,
    threaded_impl=None,
    line_flux_block: _LineFluxBlock | None = None,
) -> jnp.ndarray:
    """The model's prediction for the fitter's FULL data vector, phot/spec/joint.

    Delegates to ``loss_functions._build_prediction``,
    the single assembly the ordinary (unprofiled) Gaussian likelihood scores
    against for this ``data_type``: ``predict_photometry`` alone,
    ``predict_spectrum`` alone, or their concatenation photometry-then-
    spectrum for ``"joint"`` (the order
    ``tests/regression/bug/test_bug_1366_joint_data_record.py`` pins). Reusing
    it rather than re-deriving the dispatch means the profiled statistics see
    exactly the vector (data mask, ``SpectrumPrecomp`` path, JIT-threaded SSP
    grid included) the unprofiled likelihood does. The emission-line-flux
    channel is included when a ``line_flux_block`` is supplied; all other
    emission-line / line-ratio / spectral-index channels are excluded by
    construction since this module's own guards (:func:`_check_guards`) refuse
    any fit carrying one.
    """
    from tengri.inference.loss_functions import _build_prediction

    has_line_fluxes = line_flux_block is not None
    data_args = {} if line_flux_block is None else {"line_flux_waves": line_flux_block.waves}
    measured_line_defs = None if line_flux_block is None else line_flux_block.measured_line_defs

    prediction, predicted, _, _ = _build_prediction(
        model,
        phys,
        data_type,
        has_line_fluxes=has_line_fluxes,
        has_indices=False,
        index_defs=None,
        data_args=data_args,
        use_components=use_components,
        has_line_ratios=False,
        measured_line_defs=measured_line_defs,
        jit_inputs=jit_inputs,
        threaded_impl=threaded_impl,
    )

    if line_flux_block is not None:
        predicted = jnp.concatenate([predicted, jnp.ravel(prediction["line_fluxes"])])

    return predicted


def _profile_stats(
    model,
    mass_name: str,
    phys: dict,
    data: jnp.ndarray,
    noise: jnp.ndarray,
    presence: jnp.ndarray | None = None,
    *,
    data_type: str,
    use_components: bool = False,
    jit_inputs: dict | None = None,
    threaded_impl=None,
    line_flux_block: _LineFluxBlock | None = None,
):
    """``(A_ref, a_star, chi2_min, ell_ref)`` of the dimensionless quadratic.

    Exact whenever the ``data_type`` data vector (:func:`_predict_full_vector`
    -- photometry, spectroscopy, or their photometry-then-spectrum
    concatenation for ``"joint"``) is linear in ``M = 10**phys[mass_name]``,
    i.e. the linearity guard's own condition. No assumption on what
    ``phys[mass_name]`` actually is: the unit-mass prediction ``pred /
    10**phys[mass_name]`` divides out whatever mass the prediction was made
    at, so this is safe to call with the placeholder-fixed value used during
    inference or a real posterior-sample mass used post hoc.

    This function establishes BOTH halves of the photometry-then-lines
    concatenation when a ``line_flux_block`` is supplied, deliberately in one
    place. A mismatched order would produce a wrong chi-square with no shape
    error to reveal it, so the two halves must not be resolved from different
    sources.

    Returns
    -------
    A_ref : float or array
        Dimensionless quadratic coefficient (the second derivative of the
        log-likelihood in the reference frame).
    a_star : float or array
        Dimensionless best-fit mass amplitude ``B_ref / A_ref``, unitless
        and order-1 in magnitude. Related to the physical mass as
        ``M* = a_star * 10**ell_ref`` (not formed to avoid underflow).
    chi2_min : float or array
        Minimum chi-squared in the residual form (no catastrophic
        cancellation). Satisfies
        ``chi2(a) = chi2_min + A_ref * (a - a_star)^2`` for dimensionless
        amplitude ``a = M / 10**ell_ref``.
    ell_ref : float or array
        The reference log10(mass) at which the prediction was evaluated.
        A Python float constant on every live path (prior-derived, never
        data-derived). Bridge to physical coordinates: ``sigma_ell =
        1 / (sqrt(A_ref) * a_star * ln(10))``, and neither ``M*`` nor
        ``sigma_ell`` is formed here.
    """
    pred = _predict_full_vector(
        model,
        data_type,
        phys,
        use_components=use_components,
        jit_inputs=jit_inputs,
        threaded_impl=threaded_impl,
        line_flux_block=line_flux_block,
    )
    ell_ref = jnp.asarray(phys[mass_name])

    if presence is not None and jnp.ndim(presence) == 1 and presence.shape[0] < data.shape[-1]:
        # Presence of joint data has one entry per photometric band; the spectrum is present.
        presence = jnp.concatenate([presence, jnp.ones(data.shape[-1] - presence.shape[0])])

    # Concatenate the line-flux block if supplied, matching the data side
    # to the prediction side. Both must be resolved here and in matching order.
    if line_flux_block is not None:
        if jnp.ndim(data) != 1:
            raise ValueError(
                f"a line-flux block requires a 1-D data vector, got ndim={jnp.ndim(data)}; "
                "the batched per-galaxy path does not profile the mass (catalog_fitter "
                "pins profile_mass=False for vmapped engines)"
            )
        data = jnp.concatenate([jnp.ravel(data), jnp.ravel(line_flux_block.obs)])
        noise = jnp.concatenate([jnp.ravel(noise), jnp.ravel(line_flux_block.err)])
        if presence is not None:
            # LineFluxData has no per-line presence concept: every configured
            # line is scored. Extend the presence mask with ones so all lines
            # are included.
            presence = jnp.concatenate(
                [jnp.ravel(presence), jnp.ones_like(jnp.ravel(line_flux_block.obs))]
            )

    # Divide by noise *before* squaring/multiplying (every chi^2 in tengri
    # does, see ``likelihoods.gaussian.standardized_residual``), AND divide
    # ``pred`` by the mass placeholder only *after* that -- not ``f =
    # pred / placeholder_mass`` up front, then ``f / noise``. Use ``whiten``
    # to prevent reordering: the two orderings are exact in real arithmetic
    # but not in float32.
    #
    # ``pred`` at the placeholder mass and its per-band noise are each
    # individually tiny for a faint band (measured: ~3e-30 and ~1e-31 on a
    # far-IR band ~1e3x fainter than the others, tests/regression/precision's
    # stellar_dust/exact_fixedz seam) but ``snr_pred = pred / noise`` is an
    # ordinary S/N-scale, order-1-to-100 number regardless. Forming ``f =
    # pred / placeholder_mass`` first, before dividing by noise, computes an
    # intermediate "unit-mass flux" that can land in float32's subnormal
    # range (~3e-40 here) -- and CPU XLA flushes subnormals in that
    # computation to exactly 0.0 -- which is fine for the forward value (that
    # band's contribution to A/B is negligible) but starves the reverse-mode
    # cotangent reaching the prediction (``predict_photometry`` /
    # ``predict_spectrum``): dividing by ``placeholder_mass`` *before* the
    # noise normalization multiplies the local Jacobian by an extra
    # ``1/placeholder_mass`` on the way back, weakening the cotangent by that
    # same large factor (measured: enough to zero out d(pred)/d(theta) entirely
    # in float32, though the same derivative is finite -- if tiny -- in float64).
    # The dimensionless form naturally avoids this: mass factors cancel
    # algebraically, so neither is formed.
    snr_pred = whiten(pred, present_noise(noise, presence))
    snr_d = whiten(data, present_noise(noise, presence))

    if presence is not None:
        # The same rule as ``likelihoods.gaussian``: an absent band (presence 0)
        # contributes exactly zero to every sum and to its gradient, so the
        # mass marginal never sees a band the ordinary likelihood does not.
        snr_pred = presence * snr_pred
        snr_d = presence * snr_d

    A_ref = jnp.sum(snr_pred**2)
    B_ref = jnp.sum(snr_d * snr_pred)
    a_star = B_ref / A_ref

    # Residual form: chi2(a) = sum((snr_d - a*snr_pred)^2) expands to
    # chi2(a) = chi2_min + A_ref*(a - a_star)^2. The residual form avoids
    # catastrophic cancellation: chi2_min = d2_sum - B_ref^2/A_ref is
    # the difference of large terms (each about N*SNR^2) whose relative error
    # under that formula is about eps*SNR^2. Instead, evaluating at the
    # stationary point a_star gives a form whose error is second-order:
    # perturbing a_star changes chi2 only quadratically, so relative error
    # is about eps, independent of SNR.
    chi2_min = jnp.sum((snr_d - a_star * snr_pred) ** 2)

    return A_ref, a_star, chi2_min, ell_ref


def _quad_nodes(
    A_ref, a_star, ell_lo: float, ell_hi: float, ell_ref: float, quad_nodes: int = _QUAD_NODES
):
    """Trapezoid grid in log10(M) offset from reference, +/- 8 sigma around log10(a*).

    Builds the grid in the dimensionless ``u = ell - ell_ref`` coordinate
    to avoid relative errors in node spacing (subtracting per-node, which
    injects ulp(ell_ref)/spacing noise). The window is centered on the
    log10 amplitude ``log10(a_star)`` *clamped* to
    ``[ell_lo - ell_ref, ell_hi - ell_ref]`` first, then widened by
    ``+/- 8 sigma`` and clipped to the same bounds. Clamping the center
    (rather than clamping each edge independently) guarantees
    ``lo <= center <= hi`` however far outside the prior's support the
    unconstrained best-fit amplitude falls: clipping the edges independently
    can otherwise invert them (``lo > hi``), turning the trapezoid weights
    negative and ``log(weight)`` into ``nan``.

    Parameters
    ----------
    A_ref : float or array
        Dimensionless quadratic coefficient.
    a_star : float or array
        Dimensionless best-fit amplitude.
    ell_lo : float
        Log10 prior lower bound (on absolute ell).
    ell_hi : float
        Log10 prior upper bound (on absolute ell).
    ell_ref : float
        Reference log10(mass), the evaluation point of the prediction.
    quad_nodes : int, optional
        Number of trapezoid nodes. Default: ``_QUAD_NODES`` (48) for the
        marginal integral; use ``_REINSERT_QUAD_NODES`` for per-sample mass
        reinsertion (issue #2350).

    Returns
    -------
    u_nodes : ndarray
        Node locations in ``ell - ell_ref`` (dimensionless offset).
    weights : ndarray
        Trapezoid weights.
    """
    u_lo = ell_lo - ell_ref
    u_hi = ell_hi - ell_ref
    # A non-positive a_star (a non-detection) has no log10. Its window sits at
    # the lower edge, and its width comes from the exponential fall-off of the
    # Gaussian away from that edge (#3404). The double where keeps log10 off the
    # untaken branch, so no NaN reaches the gradient.
    pos = a_star > 0
    a_safe = jnp.where(pos, a_star, 1.0)
    log_a = jnp.log10(a_safe)
    inside = pos & (log_a >= u_lo) & (log_a <= u_hi)
    center = jnp.where(pos, jnp.clip(log_a, u_lo, u_hi), u_lo)
    sigma_in = 1.0 / (jnp.sqrt(A_ref) * a_safe * jnp.log(10.0))
    a_c = pow10(center)
    curv = jnp.sqrt(A_ref) * a_c * jnp.log(10.0)
    slope = A_ref * jnp.abs(a_c - a_star) * a_c * jnp.log(10.0)
    # Third kind (tools/check_zero_hiding_clamps.py): the denominator vanishes
    # only if A_ref == 0, i.e. the prediction carries no amplitude information.
    # There a_star = B_ref / A_ref is already non-finite upstream, so the
    # degenerate case propagates NaN rather than returning a plausible window.
    # The denominator is selected before it is divided (both where branches are
    # differentiated, see representable_denominator), so no floor is needed.
    den_edge = jnp.maximum(curv, slope)
    den_ok = den_edge > representable_denominator(1e-20)
    sigma_edge = jnp.where(den_ok, 1.0 / jnp.where(den_ok, den_edge, 1.0), jnp.nan)
    sigma_u = jnp.where(inside, sigma_in, sigma_edge)
    # A far-off amplitude (a flux units mistake) makes the edge window narrower than the
    # spacing of floats at ``center``: lo == hi, every trapezoid weight is 0 and the
    # log-integral is -inf, so the MAP objective is inf at its start (#3403, #3546). The
    # window keeps at least a few ulp of ``center`` so the integral stays finite.
    ulp_floor = 4.0 * jnp.finfo(center.dtype).eps
    ulp_floor = ulp_floor * jnp.maximum(1.0, jnp.abs(center))
    sigma_u = jnp.maximum(sigma_u, ulp_floor / _QUAD_HALF_WIDTH_SIGMAS)
    lo = jnp.maximum(u_lo, center - _QUAD_HALF_WIDTH_SIGMAS * sigma_u)
    hi = jnp.minimum(u_hi, center + _QUAD_HALF_WIDTH_SIGMAS * sigma_u)
    u_nodes = jnp.linspace(lo, hi, quad_nodes)
    d_u = (hi - lo) / (quad_nodes - 1)
    weights = jnp.ones(quad_nodes).at[0].set(0.5).at[-1].set(0.5) * d_u
    return u_nodes, weights


def _log_quadrature_terms(
    A_ref,
    a_star,
    ell_lo: float,
    ell_hi: float,
    mass_prior: Distribution,
    ell_ref: float,
    quad_nodes: int = _QUAD_NODES,
):
    """Node grid and its log-weighted terms in the dimensionless form.

    Parameters
    ----------
    A_ref : float or array
        Dimensionless quadratic coefficient.
    a_star : float or array
        Dimensionless best-fit amplitude.
    ell_lo : float
        Log10 prior lower bound (on absolute ell).
    ell_hi : float
        Log10 prior upper bound (on absolute ell).
    mass_prior : Distribution
        Mass prior distribution.
    ell_ref : float
        Reference log10(mass).
    quad_nodes : int, optional
        Number of trapezoid nodes (default: _QUAD_NODES for marginal integral).

    Returns
    -------
    u_nodes : ndarray
        Node locations in ``ell - ell_ref`` (dimensionless offset).
    log_terms : ndarray
        Log-weighted likelihoods at each node.
    """
    u_nodes, weights = _quad_nodes(A_ref, a_star, ell_lo, ell_hi, ell_ref, quad_nodes=quad_nodes)
    # Reconstruct absolute ell for the prior evaluation and the quadratic term.
    # The clip protects boundary nodes: (ell_lo - ell_ref) + ell_ref may not
    # round back exactly to ell_lo due to floating-point error, and a node
    # one ULP outside a Uniform's support scores -inf, silently dropping
    # half a node's weight from the sum.
    ell_nodes = jnp.clip(u_nodes + ell_ref, ell_lo, ell_hi)
    a_values = pow10(u_nodes)
    log_terms = (
        -0.5 * A_ref * (a_values - a_star) ** 2 + mass_prior.log_prob(ell_nodes) + jnp.log(weights)
    )
    return u_nodes, log_terms


def _log_mass_integral(
    A_ref, a_star, ell_lo: float, ell_hi: float, mass_prior: Distribution, ell_ref: float
):
    """``log integral(exp(-0.5*A_ref*(a-a*)**2) * p(ell) dell)``, quadrature.

    Parameters
    ----------
    A_ref : float or array
        Dimensionless quadratic coefficient.
    a_star : float or array
        Dimensionless best-fit amplitude.
    ell_lo : float
        Log10 prior lower bound.
    ell_hi : float
        Log10 prior upper bound.
    mass_prior : Distribution
        Mass prior.
    ell_ref : float
        Reference log10(mass).

    Returns
    -------
    float or array
        Log of the marginal integral.
    """
    _, log_terms = _log_quadrature_terms(A_ref, a_star, ell_lo, ell_hi, mass_prior, ell_ref)
    return logsumexp(log_terms)


# ── Standardized mass coordinate (MCMC) ─────────────────────────────────────
#
# For the MCMC backends the mass is not integrated out and re-drawn afterwards:
# it is sampled, in a coordinate centred and scaled by the same closed-form
# quadratic (#3879, owner 2026-12-13). With z the mass prior's standardized
# latent (``ell = prior.unstandardize(z)``, prior absorbed exactly as for every
# other parameter, so its term is -z**2/2),
#
#     z = z*(theta) + s(theta) * xi,
#
# where z* is the conditional best fit and s <= 1 its width, both read off
# (A_ref, a_star). The map (theta, xi) -> (theta, z) is triangular, so its
# log-Jacobian is log s(theta) alone; z*'s theta-dependence adds no term.
# The model, the likelihood and p(ell) are unchanged: only the sampler's
# coordinates move. Integrating the density over xi gives back exactly the
# marginal ``_log_mass_integral`` computes (up to the constant sqrt(2 pi)),
# which ``tests/contract/test_standardized_mass_coordinate.py`` pins.

#: Soft-clip margin of the centre, as a fraction of the prior range: z* stays
#: strictly inside the support so ``standardize`` is finite.
_STD_MASS_EDGE_FRAC = 1e-3
#: Sharpness of the soft clip, per unit fraction of the prior range. A hard
#: clamp would give z* a zero-gradient plateau exactly where the galaxies whose
#: mass piles at the prior bound live; this keeps the centre smooth there.
_STD_MASS_EDGE_SHARPNESS = 200.0
#: Soft cap on |z*|, keeping the centre off the far tails of the standardized
#: latent, where d ell / d z underflows for bounded priors (1 - Phi(7) ~ 1e-12,
#: still resolved in float64 against the prior span).
_STD_MASS_Z_CAP = 7.0
#: Bisection halvings bracketing the conditional mode in z (2 * cap / 2**40 ~ 1e-11).
_STD_MASS_BISECT_STEPS = 40
#: Newton refinements after the bracket (fixed count: unrolled, differentiable).
_STD_MASS_NEWTON_STEPS = 2


def _soft_clip(f, lo: float, hi: float, beta: float):
    """Smooth, increasing clip of ``f`` into ``[lo, hi]``; identity well inside."""
    return lo + (jax.nn.softplus(beta * (f - lo)) - jax.nn.softplus(beta * (f - hi))) / beta


def _standardized_mass_center_scale(
    A_ref, a_star, ell_ref: float, mass_prior: Distribution, ell_lo: float, ell_hi: float
):
    """``(z_star, s)``: centre and width of the mass coordinate in the standardized latent.

    The centre is the conditional best fit ``log10(a_star) + ell_ref``, softly
    clipped into the prior's support (a non-detection, ``a_star <= 0``, sits at
    the lower edge). The width is the Gauss-Newton curvature of the full
    log-density in z at the centre, ``s = 1 / sqrt(1 + A_ref (da/dz)^2)``: it
    is at most 1 and returns to the prior's own scale as the data lose their
    hold on the mass (``A_ref -> 0``). Both only need to be roughly right for
    efficiency; exactness comes from the Jacobian, not from them.
    """
    span = ell_hi - ell_lo
    pos = a_star > 0
    a_safe = jnp.where(pos, a_star, 1.0)
    # A non-detection's centre is far below the support; the soft clip brings it
    # to the lower edge continuously, matching a_star -> 0+.
    log_a = jnp.where(pos, jnp.log10(a_safe), ell_lo - ell_ref - 10.0 * span)
    frac = (ell_ref + log_a - ell_lo) / span
    frac = _soft_clip(
        frac, _STD_MASS_EDGE_FRAC, 1.0 - _STD_MASS_EDGE_FRAC, _STD_MASS_EDGE_SHARPNESS
    )
    z = _STD_MASS_Z_CAP * jnp.tanh(mass_prior.standardize(ell_lo + span * frac) / _STD_MASS_Z_CAP)

    def grad_and_curv(z):
        ell, dell_dz = jax.jvp(mass_prior.unstandardize, (z,), (jnp.ones_like(z),))
        a = pow10(ell - ell_ref)
        da_dz = a * jnp.log(10.0) * dell_dz
        return -A_ref * (a - a_star) * da_dz - z, 1.0 + A_ref * da_dz**2

    # When the best fit lies outside the prior (or is a non-detection), the
    # conditional mode in z is not the clipped best fit: it sits in the latent's
    # tail, where ell presses on the bound. Newton from the clipped best fit
    # overshoots there, so the mode is bracketed first: the derivative g of the
    # 1-D log-density is positive at -cap and negative at +cap, and bisection on
    # its sign finds the zero. Bisection's result is piecewise constant in theta,
    # so Newton steps from it restore a smooth dependence on (A_ref, a_star).
    # All scalar, no forward evaluation.
    lo = jnp.full_like(z, -_STD_MASS_Z_CAP)
    hi = jnp.full_like(z, _STD_MASS_Z_CAP)
    for _ in range(_STD_MASS_BISECT_STEPS):
        mid = 0.5 * (lo + hi)
        up = grad_and_curv(mid)[0] > 0
        lo = jnp.where(up, mid, lo)
        hi = jnp.where(up, hi, mid)
    z = 0.5 * (lo + hi)
    # Exact Newton on g (its true slope, not Gauss-Newton's), so that d z*/d theta
    # is the implicit-function derivative of the mode; where the 1-D density is
    # not concave, fall back to the Gauss-Newton curvature, which is positive.
    for _ in range(_STD_MASS_NEWTON_STEPS):
        (g, h_gn), (dg, _) = jax.jvp(grad_and_curv, (z,), (jnp.ones_like(z),))
        h = jnp.where(-dg > 0, -dg, h_gn)
        z = jnp.clip(z + g / h, -_STD_MASS_Z_CAP, _STD_MASS_Z_CAP)
    _, h = grad_and_curv(z)
    return z, jax.lax.rsqrt(h)


def _standardized_mass_ell(
    A_ref, a_star, ell_ref: float, xi, mass_prior: Distribution, ell_lo: float, ell_hi: float
):
    """The log10 mass that the sampler position ``xi`` stands for, given ``(A_ref, a_star)``."""
    z_star, s = _standardized_mass_center_scale(A_ref, a_star, ell_ref, mass_prior, ell_lo, ell_hi)
    return mass_prior.unstandardize(z_star + s * xi)


def _standardized_mass_log_density(
    A_ref,
    a_star,
    chi2_min,
    ell_ref: float,
    xi,
    mass_prior: Distribution,
    ell_lo: float,
    ell_hi: float,
):
    """Mass terms of the log posterior in the standardized coordinate.

    ``-chi2/2`` at the mass ``xi`` stands for (exact, from the quadratic: no
    forward evaluation), plus the mass prior in its standardized latent
    (``-z^2/2``), plus the log-Jacobian ``log s`` of ``xi -> z``.
    """
    z_star, s = _standardized_mass_center_scale(A_ref, a_star, ell_ref, mass_prior, ell_lo, ell_hi)
    z = z_star + s * xi
    a = pow10(mass_prior.unstandardize(z) - ell_ref)
    return -0.5 * chi2_min - 0.5 * A_ref * (a - a_star) ** 2 - 0.5 * z**2 + jnp.log(s)


def _profile_mass_state(fitter: Fitter):
    """Bounds and prior that ``configure_profile_mass`` set on ``fitter``.

    They are attached dynamically and are not declared on ``Fitter``, so they
    are read here, once, through ``getattr`` (pyright ratchet, #3403).
    """
    ell_lo, ell_hi = getattr(fitter, "_profile_mass_bounds")  # noqa: B009
    return ell_lo, ell_hi, getattr(fitter, "_profile_mass_prior")  # noqa: B009


def _profile_map_mass(A_ref, a_star, ell_ref, ell_lo: float, ell_hi: float, mass_prior):
    """Conditional mode of ``log10(M)`` on the prior support, for the MAP point.

    The conditional density in ``ell`` is the Gaussian in the amplitude times the
    mass prior. For a Uniform prior its mode is ``log10(a_star) + ell_ref``
    clipped to the support, and a non-positive amplitude puts the mode at the
    lower edge (#3403, #3404). Other priors take the best node of the
    quadrature grid.
    """
    if isinstance(mass_prior, Uniform):
        pos = a_star > 0
        a_safe = jnp.where(pos, a_star, 1.0)
        return jnp.where(pos, jnp.clip(jnp.log10(a_safe) + ell_ref, ell_lo, ell_hi), ell_lo)
    u_nodes, log_terms = _log_quadrature_terms(
        A_ref, a_star, ell_lo, ell_hi, mass_prior, ell_ref, quad_nodes=_REINSERT_QUAD_NODES
    )
    _, weights = _quad_nodes(
        A_ref, a_star, ell_lo, ell_hi, ell_ref, quad_nodes=_REINSERT_QUAD_NODES
    )
    best = u_nodes[jnp.argmax(log_terms - jnp.log(weights))] + ell_ref
    return jnp.clip(best, ell_lo, ell_hi)


def _warn_profile_mass_at_bound(mass_name: str, value: float, lo: float, hi: float) -> None:
    """Warn that the profiled MAP mass sits on a prior bound."""
    bound = lo if abs(value - lo) < _PROFILE_MASS_BOUND_TOL else hi
    warnings.warn(
        f"profile_mass: the MAP value of {mass_name!r} sits on the prior bound "
        f"{bound:g} (support [{lo:g}, {hi:g}]). Likely causes: a non-detection "
        "(fluxes at or below zero), a flux unit mismatch between the data and the "
        "model, or a prior too narrow for the data.",
        RuntimeWarning,
        stacklevel=3,
    )


def _sample_log_mass(
    key, A_ref, a_star, ell_lo: float, ell_hi: float, mass_prior: Distribution, ell_ref: float
):
    """Inverse-CDF draw of log10(M) from the exact conditional.

    Uses a finer quadrature grid (_REINSERT_QUAD_NODES) than the marginal
    integral (_QUAD_NODES) because the pointwise CDF built by
    cumsum(softmax(...)) and inverted by jnp.interp converges more slowly
    than the integral (issue #2350).

    Parameters
    ----------
    key : jax.Array
        PRNG key.
    A_ref : float or array
        Dimensionless quadratic coefficient.
    a_star : float or array
        Dimensionless best-fit amplitude.
    ell_lo : float
        Log10 prior lower bound.
    ell_hi : float
        Log10 prior upper bound.
    mass_prior : Distribution
        Mass prior.
    ell_ref : float
        Reference log10(mass).

    Returns
    -------
    float or array
        Sampled log10(M) (absolute, not offset from reference).
    """
    u_nodes, log_terms = _log_quadrature_terms(
        A_ref, a_star, ell_lo, ell_hi, mass_prior, ell_ref, quad_nodes=_REINSERT_QUAD_NODES
    )
    probs = jax.nn.softmax(log_terms)
    cdf = jnp.cumsum(probs)
    u = jax.random.uniform(key)
    u_sample = jnp.interp(u, cdf / cdf[-1], u_nodes)
    return u_sample + ell_ref


# ── The profiled loss (drop-in for Fitter._build_loss_fn) ───────────────────


def _threaded_predict_impl(model, use_components: bool):
    """The threaded observables builder for ``model``, or ``None`` when unavailable.

    Mirrors the threading ``loss_functions._build_data_neg_log_likelihood_fn``
    sets up for the unprofiled loss, so the profiled one keeps the SSP grid
    and template arrays as outer-level JAX ``Parameter`` ops rather than
    baking them into the HLO as closure-captured constants (see that
    function's Notes on cold-compile cost).
    """
    if use_components or not hasattr(model, "_get_or_build_predict_observables_jit"):
        return None
    return model._get_or_build_predict_observables_jit()


def build_profiled_loss_fn(fitter: Fitter):
    """Build ``loss_fn(params_unbounded, data_args) -> scalar`` with mass profiled out.

    Mirrors ``tengri.inference.loss_functions.build_loss_fn`` exactly, except
    the photometric chi-squared data term is replaced by the marginal
    log-likelihood of the module docstring: the mass has already been fixed
    out of ``fitter.spec``/``fitter._free_names`` by
    :func:`configure_profile_mass`, so ``standardized_neg_log_prior`` below
    naturally excludes its standardized N(0,1) term, exactly as the
    replacement requires.
    """
    from tengri.inference.loss_functions import (
        _unstandardize_parameters,
        standardized_neg_log_prior,
    )

    spec = fitter.spec
    free_names = fitter._free_names
    fixed_values = fitter._fixed_values
    stochastic = spec.stochastic
    field_centering = float(getattr(spec, "field_centering", 1.0))
    from tengri.components.stellar.sfh.young_fraction import young_fraction_prior_for_spec

    young_fraction = young_fraction_prior_for_spec(spec)
    model = fitter.model
    mass_name = fitter._profile_mass_name
    mass_prior = fitter._profile_mass_prior
    ell_lo, ell_hi = fitter._profile_mass_bounds
    data_type = fitter.data_type
    use_components = bool(getattr(fitter, "use_components", False))
    threaded_impl = _threaded_predict_impl(model, use_components)
    line_schema = _line_flux_schema(fitter)

    def loss_fn(params_unbounded, data_args):
        """-log p(d | xi) with the mass profiled out, plus 1/2 xi^T xi on the rest."""
        params = _unstandardize_parameters(
            params_unbounded, spec, free_names, fixed_values, stochastic, data_args
        )

        A_ref, a_star, chi2_min, ell_ref = _profile_stats(
            model,
            mass_name,
            params,
            data_args["data"],
            data_args["noise"],
            presence=data_args.get("presence"),
            data_type=data_type,
            use_components=use_components,
            jit_inputs=data_args.get("_jit_inputs"),
            threaded_impl=threaded_impl,
            line_flux_block=_block_for(
                line_schema,
                data_args.get("line_flux_obs"),
                data_args.get("line_flux_err"),
            ),
        )
        loglik = -0.5 * chi2_min + _log_mass_integral(
            A_ref, a_star, ell_lo, ell_hi, mass_prior, ell_ref
        )

        return -loglik + standardized_neg_log_prior(
            params_unbounded,
            free_names,
            stochastic=stochastic,
            centering=field_centering,
            psd_sigma_dex=(params.get("sfh_field_psd_sigma") if field_centering != 1.0 else None),
            young_fraction=young_fraction,
        )

    return loss_fn


def build_standardized_mass_logdensity_fn(fitter: Fitter):
    """Build ``logdensity(params_unbounded, data_args) -> scalar`` with the mass sampled as xi.

    ``params_unbounded`` carries the other free parameters' standardized latents
    and :data:`XI_MASS_KEY`. The mass terms come from
    :func:`_standardized_mass_log_density` (exact, from the quadratic: the same
    single forward evaluation the profiled loss makes, no quadrature); the
    rest is :func:`build_profiled_loss_fn`'s prior, unchanged. The posterior it
    targets is the profiled one with the mass restored: integrating over xi
    gives back the marginal.
    """
    from tengri.inference.loss_functions import (
        _unstandardize_parameters,
        standardized_neg_log_prior,
    )

    spec = fitter.spec
    free_names = fitter._free_names
    fixed_values = fitter._fixed_values
    stochastic = spec.stochastic
    field_centering = float(getattr(spec, "field_centering", 1.0))
    from tengri.components.stellar.sfh.young_fraction import young_fraction_prior_for_spec

    young_fraction = young_fraction_prior_for_spec(spec)
    model = fitter.model
    mass_name = fitter._profile_mass_name
    mass_prior = fitter._profile_mass_prior
    ell_lo, ell_hi = fitter._profile_mass_bounds
    data_type = fitter.data_type
    use_components = bool(getattr(fitter, "use_components", False))
    threaded_impl = _threaded_predict_impl(model, use_components)
    line_schema = _line_flux_schema(fitter)

    def logdensity(params_unbounded, data_args):
        """log p(d | theta, xi) + log p(theta) + log p(ell(xi)) + log s(theta)."""
        params = _unstandardize_parameters(
            params_unbounded, spec, free_names, fixed_values, stochastic, data_args
        )
        A_ref, a_star, chi2_min, ell_ref = _profile_stats(
            model,
            mass_name,
            params,
            data_args["data"],
            data_args["noise"],
            presence=data_args.get("presence"),
            data_type=data_type,
            use_components=use_components,
            jit_inputs=data_args.get("_jit_inputs"),
            threaded_impl=threaded_impl,
            line_flux_block=_block_for(
                line_schema,
                data_args.get("line_flux_obs"),
                data_args.get("line_flux_err"),
            ),
        )
        mass_terms = _standardized_mass_log_density(
            A_ref,
            a_star,
            chi2_min,
            ell_ref,
            params_unbounded[XI_MASS_KEY],
            mass_prior,
            ell_lo,
            ell_hi,
        )
        return mass_terms - standardized_neg_log_prior(
            params_unbounded,
            free_names,
            stochastic=stochastic,
            centering=field_centering,
            psd_sigma_dex=(params.get("sfh_field_psd_sigma") if field_centering != 1.0 else None),
            young_fraction=young_fraction,
        )

    return logdensity


def build_profiled_loglikelihood_unbounded_fn(fitter: Fitter):
    """Build ``loglik(params_unbounded, data_args) -> scalar`` with mass profiled out.

    Companion to :func:`build_profiled_loss_fn`, mirroring
    ``loss_functions.build_loglikelihood_unbounded_fn``: the same marginal
    log-likelihood, without the standardized prior term. Backends that read
    the prior and likelihood *separately* rather than through
    ``neg_log_posterior_fn`` -- tempered SMC's annealing path and
    importance-weighted HMC both reach ``InferenceContext.log_likelihood_fn``
    directly -- would otherwise still see the ordinary (mass-fixed-at-a-
    placeholder) likelihood while every other backend sees the profiled one,
    silently targeting a different posterior.
    """
    from tengri.inference.loss_functions import _unstandardize_parameters

    spec = fitter.spec
    free_names = fitter._free_names
    fixed_values = fitter._fixed_values
    stochastic = spec.stochastic
    model = fitter.model
    mass_name = fitter._profile_mass_name
    mass_prior = fitter._profile_mass_prior
    ell_lo, ell_hi = fitter._profile_mass_bounds
    data_type = fitter.data_type
    use_components = bool(getattr(fitter, "use_components", False))
    threaded_impl = _threaded_predict_impl(model, use_components)
    line_schema = _line_flux_schema(fitter)

    def loglik_unbounded(params_unbounded, data_args):
        """log p(d | xi) with the mass profiled out; no prior term."""
        params = _unstandardize_parameters(
            params_unbounded, spec, free_names, fixed_values, stochastic, data_args
        )
        A_ref, a_star, chi2_min, ell_ref = _profile_stats(
            model,
            mass_name,
            params,
            data_args["data"],
            data_args["noise"],
            presence=data_args.get("presence"),
            data_type=data_type,
            use_components=use_components,
            jit_inputs=data_args.get("_jit_inputs"),
            threaded_impl=threaded_impl,
            line_flux_block=_block_for(
                line_schema,
                data_args.get("line_flux_obs"),
                data_args.get("line_flux_err"),
            ),
        )
        return -0.5 * chi2_min + _log_mass_integral(
            A_ref, a_star, ell_lo, ell_hi, mass_prior, ell_ref
        )

    return loglik_unbounded


def build_profiled_loglikelihood_fn(fitter: Fitter):
    """Build ``loglikelihood_fn(free_params, data_args) -> scalar``, physical space.

    Companion to :func:`build_profiled_loss_fn` for the physical-parameter
    likelihood (``loss_functions.build_loglikelihood_fn``'s profiled
    counterpart), consumed by nested sampling (``backends/evidence.py``
    calls ``Fitter._get_or_build_loglikelihood_fn()`` directly). Without
    this override, an NSS evidence run under ``profile_mass`` would score
    every live point at the mass's fixed placeholder instead of its
    marginal likelihood.
    """
    spec = fitter.spec
    fixed_values = fitter._fixed_values
    model = fitter.model
    mass_name = fitter._profile_mass_name
    mass_prior = fitter._profile_mass_prior
    ell_lo, ell_hi = fitter._profile_mass_bounds
    data_type = fitter.data_type
    use_components = bool(getattr(fitter, "use_components", False))
    threaded_impl = _threaded_predict_impl(model, use_components)
    line_schema = _line_flux_schema(fitter)

    def loglikelihood_fn(free_params, data_args):
        """log p(d | params), physical params, mass profiled out, no prior."""
        params = dict(free_params)
        for name, val in fixed_values.items():
            params[name] = val
        params = spec.resolve_mirrors(params)
        if "redshift" in data_args:
            params = {**params, "redshift": data_args["redshift"]}
        A_ref, a_star, chi2_min, ell_ref = _profile_stats(
            model,
            mass_name,
            params,
            data_args["data"],
            data_args["noise"],
            presence=data_args.get("presence"),
            data_type=data_type,
            use_components=use_components,
            jit_inputs=data_args.get("_jit_inputs"),
            threaded_impl=threaded_impl,
            line_flux_block=_block_for(
                line_schema,
                data_args.get("line_flux_obs"),
                data_args.get("line_flux_err"),
            ),
        )
        return -0.5 * chi2_min + _log_mass_integral(
            A_ref, a_star, ell_lo, ell_hi, mass_prior, ell_ref
        )

    return loglikelihood_fn


# ── Reinserting the mass once inference is done ──────────────────────────────
#
# Memory safety: _reinsert_mass_fn chunks the vmapped forward model to bound peak
# allocation. The original single-vmap path (issue #2356) built a jitted program
# vmapping the entire forward prediction over n_draws at once. Every intermediate
# in _profile_stats acquires a leading (n_draws,) axis, so memory scales with the
# working set size: that can be tens of gigabytes for large SSP grids and high
# draw counts. Measured in #2356 (29 runs across 5 SSP configurations, 2400 draws):
#
#  SSP grid          | n_age | n_wave | Status
#  pgny_mist_c3k     | 107   | 16902  | 0/5 completed, 5/5 OOM killed
#  bc03_pdva_stelib  | 221   | 6900   | 0/5 completed, 5/5 OOM killed
#  fsps_mist_c3k_a   | 107   | 11149  | 0/5 completed, 5/5 OOM killed
#  prsc_miles_wNE    | 93    | 5994   | 5/5 PASSED (only large config to pass)
#  bpss_stars_c3k_a  | 51    | 1221   | 3/4 passed
#
# (Note: these runs did not vary grid and recipe independently, so they do not
# isolate which drives cost. The recipe table below does.)
#
# Scratch memory is driven by model richness (how many components the forward
# model evaluates), not by SSP grid dimensions. Measured on bc03_pdva_stelib
# (13 photometric bands) by XLA memory_analysis().temp_size_in_bytes on the
# real per-chunk program:
#
#  recipe                    n_free   scratch/draw   @2400 draws   derived chunk
#  mock_recovery_minimal        6        0.34 MB       0.83 GB        2899
#  quiescent_z0                 5        1.7  MB       4.05 GB         590
#  star_forming_photometry      8       25.9  MB      62    GB          38
#  stochastic_sfh_jwst         10       26.4  MB      63    GB          37
#
# That is why chunk size is measured from the compiled program rather than
# derived from dimensions.
#
# Memory scaling verification (star_forming_photometry / bc03_pdva_stelib / 13 bands):
#
#  n_draws   unchunked    chunked    ratio
#      100     2.60 GB    2.24 GB     1.2x
#      400    10.35 GB    2.14 GB     4.8x
#     1200    31.02 GB    2.19 GB    14.2x
#     2400    62.03 GB    1.80 GB    34.5x
#
# Solution: use jax.lax.map to chunk draws into bounded-size groups, scanning
# across chunks with vmap within each chunk. Peak scales with chunk_size rather
# than n_draws. Chunk size is computed at fit construction time by XLA memory
# analysis of a reference program (described in _compute_reinsertion_chunk_size),
# targeting a ~1 GB budget for the per-chunk vmap working set. The compiled
# program overhead (model constants, scan buffers) roughly doubles this: realized
# scratch was measured at 1.80-2.24 GB, flat across draw counts. When
# chunk_size >= n_draws the map degenerates to a single vmap, bit-identical to
# the unchunked reference; when chunking engages, results agree to one ulp (max
# relative difference 1.43e-16 measured at widths 1, 7, 38, 64 vs float64 eps
# 2.22e-16). Each draw uses its corresponding PRNG key, unaffected by chunk
# boundaries.
#
# Wall-clock cost: chunking is free when not needed (bit-identical degeneration)
# and costs ~1.9x wall time when it engages. Measured warm (best of three),
# relative to unchunked:
#   mock_recovery_minimal, 1000 draws, width 2899 (no chunking): 1.03x
#   star_forming_photometry, 200 draws, width 38 (chunking): 1.86x
# The latter configuration otherwise cannot run (unchunked 62 GB at 2400 draws).
# Do not optimize away chunking on benchmarks that only exercise the fast path.


# Derived chunk widths, memoized per process. Identical models share one measurement;
# the fallback width is never stored.
_CHUNK_SIZE_MEMO: dict[tuple, int] = {}


def _compute_reinsertion_chunk_size(fitter: Fitter) -> int:
    """Chunk size for mass reinsertion vmaps, targeting ~1 GB per-chunk vmap scratch.

    Derives chunk size via XLA's own memory analysis of the compiled per-chunk
    program. This measures scratch memory directly (temp_size_in_bytes) rather
    than modeling the forward pass, adapting automatically to WavePrecomp,
    float32/64, and model structure.

    Procedure:
    1. Compile the per-chunk jitted program at a reference chunk size (100).
    2. Query XLA's memory_analysis() for the scratch memory that size requires.
    3. Scale to the target budget (~1 GB vmap working set) and return the derived size.

    This is conservative: if scratch > 1 GB at chunk_size=100, we reduce the
    chunk size further; if scratch is small, we increase it. The realized program
    overhead roughly doubles this estimate: compiled scratch is typically 1.80-2.24 GB.

    Clamps to >= 1 so one draw is always valid (``jax.lax.map`` clamps the
    upper bound at call time). Fallback: 100 draws if XLA memory analysis is
    unavailable (preserves safe behavior). The derived width is memoized per process
    in ``_CHUNK_SIZE_MEMO``; the fallback is not.

    Returns
    -------
    int
        Number of draws to vmap per chunk.
    """
    target_bytes = 1e9
    reference_chunk_size = 100

    # Build a reference per-chunk jitted function to measure scratch memory.
    # The reference program is the real per-chunk vmap compiled at a fixed
    # reference width (100), with placeholder data and noise: only the shapes
    # and the model structure affect scratch memory (verified to match the
    # real program's per-draw bytes to five significant figures).
    try:
        mass_name = fitter._profile_mass_name
        mass_prior = fitter._profile_mass_prior
        ell_lo, ell_hi = fitter._profile_mass_bounds
        fixed_values = fitter._fixed_values
        data_type = fitter.data_type
        use_components = bool(getattr(fitter, "use_components", False))
        model = fitter.model

        line_schema = _line_flux_schema(fitter)
        n_lines = 0 if line_schema is None else int(jnp.asarray(line_schema[0]).shape[0])
        mass_prior_key = (
            mass_prior.jit_cache_key()
            if hasattr(mass_prior, "jit_cache_key")
            else repr(mass_prior)
        )
        memo_key = (
            model.compile_signature(),
            fitter._engine_cache_key(),
            data_type,
            use_components,
            tuple(sorted(fitter._free_names)),
            mass_name,
            (ell_lo, ell_hi),
            jnp.shape(fitter.data),
            jnp.shape(fitter.noise),
            None if fitter.presence is None else jnp.shape(fitter.presence),
            n_lines,
            mass_prior_key,
        )
        if memo_key in _CHUNK_SIZE_MEMO:
            logger.info(
                "reinsertion chunk size derived: %d draws (reused for an identical model "
                "already measured in this process)",
                _CHUNK_SIZE_MEMO[memo_key],
            )
            return _CHUNK_SIZE_MEMO[memo_key]
        # Placeholder line values, sized from the schema. The line channel adds a
        # real measurement call to the traced program, so omitting it here would
        # size the chunk against a cheaper program than the one that runs.
        ref_block = _block_for(
            line_schema,
            jnp.zeros(n_lines) if line_schema is not None else None,
            jnp.ones(n_lines) if line_schema is not None else None,
        )

        # Placeholder data at the REAL length, not length 1. The original
        # length-1 placeholder worked only by broadcasting against the
        # prediction; once a line block concatenates onto both sides, a
        # (1 + n_lines) data vector no longer broadcasts against an
        # (n_bands + n_lines) prediction, and the TypeError is swallowed by this
        # function's own ``except Exception`` -- so the chunk width degrades to
        # the fallback with nothing but a warning to say the measurement stopped
        # happening. Shapes are what this program exists to measure anyway.
        ref_data = jnp.zeros_like(jnp.asarray(fitter.data))
        ref_noise = jnp.ones_like(jnp.asarray(fitter.noise))

        def _stats_one(sample_dict):
            phys = {**fixed_values, **sample_dict}
            return _profile_stats(
                model,
                mass_name,
                phys,
                ref_data,
                ref_noise,
                presence=None,
                data_type=data_type,
                use_components=use_components,
                line_flux_block=ref_block,
            )

        def _reference_chunk(samples_chunk, keys_chunk):
            """Reference per-chunk program for memory analysis."""
            A_ref_chunk, a_star_chunk, _, ell_ref_chunk = jax.vmap(_stats_one)(samples_chunk)
            return jax.vmap(
                lambda k, a, m, r: _sample_log_mass(k, a, m, ell_lo, ell_hi, mass_prior, r)
            )(keys_chunk, A_ref_chunk, a_star_chunk, ell_ref_chunk)

        # Compile at the reference chunk size with dummy arguments
        samples_ref = {name: jnp.zeros((reference_chunk_size,)) for name in fitter._free_names}
        keys_ref = jax.random.split(jax.random.PRNGKey(0), reference_chunk_size)

        jitted_fn = jax.jit(_reference_chunk)
        lowered = jitted_fn.lower(samples_ref, keys_ref)
        compiled = lowered.compile()
        scratch_bytes = compiled.memory_analysis().temp_size_in_bytes

        # Scale: if scratch is X bytes at reference_chunk_size, then at
        # chunk_size it will be ~(chunk_size / reference_chunk_size) * X
        per_chunk_overhead = scratch_bytes / reference_chunk_size
        derived_chunk_size = max(1, int(target_bytes / per_chunk_overhead))

        logger.info(
            "reinsertion chunk size derived: %d draws (%.2f MB/draw, target=%.1f GB), ceiling %d",
            derived_chunk_size,
            scratch_bytes / reference_chunk_size / 1e6,
            target_bytes / 1e9,
            _REINSERT_CHUNK_MAX,
        )
        chunk = min(derived_chunk_size, _REINSERT_CHUNK_MAX)
        _CHUNK_SIZE_MEMO[memo_key] = chunk
        return chunk
    except (ArithmeticError, AttributeError, RuntimeError, TypeError, ValueError) as exc:
        # Fallback: use a conservative fixed size if XLA analysis fails
        # (e.g., on some hardware or JAX versions where memory_analysis is unavailable)
        logger.warning(
            "reinsertion chunk size: XLA memory analysis failed, using fallback %d; exception: %r",
            reference_chunk_size,
            exc,
            exc_info=True,
        )
        return min(reference_chunk_size, _REINSERT_CHUNK_MAX)


def _reinsert_mass_fn(fitter: Fitter):
    """The compiled draws -> conditional-mass-draws map, cached on the model.

    Uses ``jax.lax.map`` to vmap within each chunk and scan across chunks,
    bounding peak allocation proportional to chunk_size rather than n_draws
    (issue #2356). When chunk_size is at least n_draws, the map degenerates
    to a single vmap, bit-identical to the unchunked path, so models that do
    not need chunking pay nothing. When chunking engages, results agree to one
    ulp (max relative difference 1.43e-16 measured at widths 1, 7, 38, 64).
    Each draw uses its corresponding PRNG key, unaffected by chunk boundaries.

    The whole function is jitted and closes over the model, fixed values and
    mass prior -- everything the fitter's engine cache key already covers --
    and is keyed by ``_engine_cache_key`` alone, reused across fits on the
    same model, whatever the galaxy.
    """
    from tengri.inference._model_cache import _default_owner as _model_cache_owner

    cache = _model_cache_owner.get_or_compile_model(fitter.model).setdefault(
        "profile_mass_reinsert", {}
    )
    cache_key = fitter._engine_cache_key()
    fn = cache.get(cache_key)
    if fn is not None:
        return fn

    model = fitter.model
    mass_name = fitter._profile_mass_name
    mass_prior = fitter._profile_mass_prior
    ell_lo, ell_hi = fitter._profile_mass_bounds
    fixed_values = fitter._fixed_values
    data_type = fitter.data_type
    use_components = bool(getattr(fitter, "use_components", False))
    chunk_size = _compute_reinsertion_chunk_size(fitter)
    line_schema = _line_flux_schema(fitter)
    # Under the standardized coordinate the mass was sampled: each draw carries its
    # xi in place of a PRNG key, and the map to ell is deterministic (no quadrature,
    # no draw). The engine cache key carries ``_mass_coordinate``, so the two
    # programs never share a cache slot.
    standardized = getattr(fitter, "_mass_coordinate", "marginal") == "standardized"

    def _reinsert(
        samples_no_mass,
        draw_keys,
        data,
        noise,
        presence,
        line_obs,
        line_err,
        runtime_values=None,
    ):
        """Map the per-draw conditional-mass draw over the posterior.

        ``jax.lax.map(..., batch_size=chunk_size)`` vmaps within each chunk and
        scans across chunks, so peak scratch scales with ``chunk_size`` rather
        than with the number of draws (issue #2356). When ``chunk_size`` is at
        least ``n_draws`` it degenerates to a single vmap, bit-identical to the
        unchunked path, so a model that does not need chunking pays nothing.

        ``line_obs``/``line_err`` are arguments, not closure values, for the same
        reason ``data``/``noise`` are: this program is cached on the model and
        reused for every galaxy, so baking one galaxy's line fluxes in would
        return another galaxy's conditional mass with nothing raising. The
        *schema* (which lines) is model-level and is closed over.

        The channels scored here must match those the objective scored -- the
        three ``build_profiled_*`` closures -- because this draws the mass from
        that objective's conditional. A block here without one there, or the
        reverse, is a mass drawn from a different posterior than the one
        sampled, again silently.
        """

        def one_draw(draw):
            sample_dict, key = draw
            phys = assemble_eval_params(model, {**fixed_values, **sample_dict}, runtime_values)
            A_ref, a_star, _, ell_ref = _profile_stats(
                model,
                mass_name,
                phys,
                data,
                noise,
                presence=presence,
                data_type=data_type,
                use_components=use_components,
                line_flux_block=_block_for(line_schema, line_obs, line_err),
            )
            if standardized:
                return _standardized_mass_ell(
                    A_ref, a_star, ell_ref, key, mass_prior, ell_lo, ell_hi
                )
            return _sample_log_mass(key, A_ref, a_star, ell_lo, ell_hi, mass_prior, ell_ref)

        # Log chunk width and whether chunking engaged at trace time (once per compiled shape,
        # not once per call). This runs at trace time, not call time, so the n_draws read is
        # static under jitting and costs nothing; it forces no trace-time value.
        n_draws = next(iter(samples_no_mass.values())).shape[0]
        if chunk_size >= n_draws:
            logger.info(
                "profile_mass reinsertion: %d draws in a single vmap "
                "(chunk width %d >= n_draws, so no chunking is needed and the "
                "result is bit-identical to the unchunked path)",
                n_draws,
                chunk_size,
            )
        else:
            logger.info(
                "profile_mass reinsertion: %d draws in %d chunks of %d "
                "(peak scratch is set by the chunk width, not the draw count)",
                n_draws,
                -(-n_draws // chunk_size),
                chunk_size,
            )

        return jax.lax.map(one_draw, (samples_no_mass, draw_keys), batch_size=chunk_size)

    fn = jax.jit(_reinsert)
    cache[cache_key] = fn
    return fn


#: Environment variable naming a lock file. When set, the reinsertion's
#: execution is serialized across processes with an advisory ``flock`` on that
#: file. The reinsertion is the one step of a profiled fit whose transient
#: memory is many times the sampler's resident footprint (measured 10 GB
#: on a paper-1 III cell against a 3-4 GB baseline), so N concurrent fits on
#: one box that all finish near each other stack N such transients; a shared
#: 40 GB watchdog killed a cell exactly there. Unset (the default) nothing
#: is locked and nothing changes.
REINSERT_LOCK_ENV = "TENGRI_REINSERT_LOCK"


@contextlib.contextmanager
def _reinsertion_lock():
    """Hold the cross-process reinsertion lock named by ``REINSERT_LOCK_ENV``, if set."""
    path = os.environ.get(REINSERT_LOCK_ENV)
    if not path:
        yield
        return
    import fcntl

    with open(path, "a") as fh:
        logger.info("profile_mass reinsertion: waiting for lock %s", path)
        fcntl.flock(fh, fcntl.LOCK_EX)
        logger.info("profile_mass reinsertion: lock acquired")
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def reinsert_profiled_mass(
    fitter: Fitter,
    posterior: Posterior,
    *,
    data,
    noise,
    presence,
    line_obs,
    line_err,
    key,
    runtime_values=None,
) -> Posterior:
    """Draw (or set) the profiled mass and merge it into ``posterior``.

    Shared body for :func:`finalize_profile_mass` (single-galaxy: passes
    ``fitter.data``/``fitter.noise``, the Fitter's own observation) and the
    ``Fitter._fit_batch_vmap_map`` / ``_fit_batch_vmap_mcmc`` batch paths
    (one call per galaxy, with *that* galaxy's own ``data``/``noise`` --
    ``fitter.data`` is whichever galaxy the batch ``Fitter`` happens to have
    been constructed with, not the one being finalized here, so the caller
    must supply the right observation explicitly rather than let this
    function default to ``fitter.data``/``fitter.noise``).

    Precondition: ``fitter._profile_mass`` is truthy (checked by both
    callers before invoking this; calling it when profiling did not engage
    would read ``fitter._profile_mass_name`` as ``None``).

    Parameters
    ----------
    fitter : Fitter
        The fitter whose working spec pinned the mass (for ``mass_name``,
        ``model``, ``_fixed_values``, ``data_type``, ``use_components``).
    posterior : Posterior
        The backend's result for ONE galaxy, not yet returned to the caller.
    data, noise : array_like
        That galaxy's own observation -- the channel(s) the objective that
        produced ``posterior`` was actually scored against.
    presence : array_like or None
        That galaxy's presence mask, or ``None``.
    line_obs, line_err : array_like or None
        That galaxy's measured line fluxes/errors, or ``None`` if this fit
        has no line-flux channel.
    key : jax.Array
        PRNG key for the mass draw (samples case only; unused for a point
        estimate, since :func:`_profile_stats` is deterministic given the
        other channels).
    runtime_values : dict or None, optional
        That galaxy's own values of the model's runtime keys (its redshift
        [dimensionless]), for a batch whose galaxies differ in them under one model
        (``fitter`` holds one galaxy's ``_fixed_values``, so its runtime values are
        not this galaxy's). Passed as a traced argument of the cached reinsertion
        program, never closed over. ``None`` reads ``fitter._fixed_values``.

    Returns
    -------
    Posterior
        ``posterior``, mutated in place and returned for convenience.
    """
    mass_name = fitter._profile_mass_name
    model = fitter.model
    fixed_values = fitter._fixed_values
    data_type = fitter.data_type
    use_components = bool(getattr(fitter, "use_components", False))
    # The reinsertion program is cached on the model and shared by every galaxy, so the
    # galaxy's runtime values travel as arguments: this fitter's own unless the caller
    # names another galaxy's. A value closed over would be the first galaxy's.
    runtime_values = {
        **assemble_eval_params(model, {}, fixed_values),
        **(runtime_values or {}),
    }

    if posterior.samples is not None:
        standardized = getattr(fitter, "_mass_coordinate", "marginal") == "standardized"
        samples_no_mass = {
            k: v for k, v in posterior.samples.items() if k not in (mass_name, XI_MASS_KEY)
        }
        n_draws = next(iter(samples_no_mass.values())).shape[0]
        if standardized:
            # The mass was sampled: each draw's own xi fixes its ell (#3879).
            draw_keys = jnp.asarray(posterior.samples[XI_MASS_KEY])
        else:
            mass_key = jax.random.fold_in(key, _PROFILE_MASS_SALT)
            draw_keys = jax.random.split(mass_key, n_draws)
        with _reinsertion_lock():
            ell_samples = _reinsert_mass_fn(fitter)(
                samples_no_mass,
                draw_keys,
                data,
                noise,
                presence,
                line_obs,
                line_err,
                runtime_values,
            )
            # Execute inside the lock: dispatch is asynchronous, and without
            # this the work (and its memory) would run whenever the caller
            # first reads the draws, outside the critical section.
            ell_samples = jax.block_until_ready(ell_samples)

        posterior.samples = {
            **{k: v for k, v in posterior.samples.items() if k != XI_MASS_KEY},
            mass_name: ell_samples,
        }
        posterior.params = {**posterior.params, mass_name: jnp.mean(ell_samples)}
    else:
        phys = assemble_eval_params(
            model,
            {**fixed_values, **{k: v for k, v in posterior.params.items() if k != mass_name}},
            runtime_values,
        )
        # Same channel set as the objective and the draw path: a point estimate
        # taken against a different set of channels would disagree with the
        # samples beside it in the same Posterior.
        A_ref, a_star, _, ell_ref = _profile_stats(
            model,
            mass_name,
            phys,
            data,
            noise,
            presence=presence,
            data_type=data_type,
            use_components=use_components,
            line_flux_block=_block_for(_line_flux_schema(fitter), line_obs, line_err),
        )
        ell_lo, ell_hi, mass_prior = _profile_mass_state(fitter)
        ell_map = _profile_map_mass(A_ref, a_star, ell_ref, ell_lo, ell_hi, mass_prior)
        posterior.params = {**posterior.params, mass_name: ell_map}
        at_bound = (
            abs(float(ell_map) - ell_lo) < _PROFILE_MASS_BOUND_TOL
            or abs(float(ell_map) - ell_hi) < _PROFILE_MASS_BOUND_TOL
        )
        if at_bound:
            _warn_profile_mass_at_bound(mass_name, float(ell_map), ell_lo, ell_hi)
        if isinstance(posterior.diagnostics, dict):
            posterior.diagnostics = {
                **posterior.diagnostics,
                "profile_mass_at_bound": at_bound,
            }
    return posterior


def finalize_profile_mass(fitter: Fitter, posterior: Posterior, *, key) -> Posterior:
    """Record the resolved ``profile_mass`` choice, and reinsert the mass if engaged.

    Called once from ``Fitter.run()``, immediately after the backend runner
    returns, for every fit regardless of whether profiling engaged: the
    resolved choice and its reason are always recorded so ``"auto"`` is
    inspectable after the fact.

    When profiling engaged, draws (or, for a point estimate, sets) the
    marginalized mass and merges it into ``posterior.samples``/``params`` so
    they carry the mass parameter exactly as they would without profiling
    (``posterior.properties`` and other derived quantities work unchanged).
    Delegates the actual draw/set + merge to :func:`reinsert_profiled_mass`,
    using this Fitter's own ``data``/``noise``/``presence``/line channel --
    the single-galaxy case, where "this fitter's observation" and "the
    observation the profiled objective was scored against" are the same
    thing. The batch vmap paths (``Fitter._fit_batch_vmap_map`` /
    ``_fit_batch_vmap_mcmc``) call :func:`reinsert_profiled_mass` directly,
    once per galaxy, with that galaxy's own observation instead.

    Parameters
    ----------
    fitter : Fitter
        The fitter that produced ``posterior``.
    posterior : Posterior
        The backend's result, not yet returned to the caller.
    key : jax.Array
        The fit's PRNG key; the mass draw uses a key folded in from it, so it
        is reproducible alongside the rest of the fit.

    Returns
    -------
    Posterior
        ``posterior``, mutated in place and returned for convenience.
    """
    posterior.diagnostics = {
        **posterior.diagnostics,
        "profile_mass": fitter._profile_mass_resolved,
        "profile_mass_resolved": fitter._profile_mass_resolved,
        "profile_mass_reason": fitter._profile_mass_reason,
    }
    if not fitter._profile_mass:
        return posterior

    presence = None if fitter.presence is None else jnp.asarray(fitter.presence)
    # The measured line channel, sourced the same way: straight off the fitter
    # rather than out of ``_data_args``. Both the draw path and the point
    # estimate below score the same channels the objective did -- a mass drawn
    # or set against a different channel set than the one sampled would be a
    # different posterior, with nothing raising to say so.
    _line_cfg = fitter._resolved_line_fluxes()
    line_obs = None if _line_cfg is None else jnp.asarray(_line_cfg.fluxes)
    line_err = None if _line_cfg is None else jnp.asarray(_line_cfg.errors)

    return reinsert_profiled_mass(
        fitter,
        posterior,
        data=fitter.data,
        noise=fitter.noise,
        presence=presence,
        line_obs=line_obs,
        line_err=line_err,
        key=key,
    )

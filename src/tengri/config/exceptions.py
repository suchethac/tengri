# SPDX-License-Identifier: BSD-3-Clause
"""Exception hierarchy for Tengri (Naming Contract §8).

All Tengri exceptions inherit from ``TengriError``.  Domain-specific
exceptions also inherit from the closest stdlib type so that existing
``except ValueError`` / ``except OSError`` handlers still work.

Also hosts :func:`warn_measured` / :func:`measurements_of`, the mechanism that
lets a warning carry the exact quantity it reports instead of only rendering a
rounded copy of it into prose (#1645).
"""

import functools
import warnings
from collections.abc import Mapping


class TengriError(Exception):
    """Base exception for all Tengri errors.

    Parameters
    ----------
    message : str
        Human-readable error description.
    """


class RemovedNameError(TengriError, AttributeError):
    """A public name that was removed; the message names its replacement.

    An ``AttributeError`` so ``hasattr``, ``getattr(obj, name, default)`` and module
    introspection see the name as absent. A ``from module import name`` of it reports
    Python's generic ``ImportError``; attribute access shows the replacement.

    Parameters
    ----------
    message : str
        The removed name and what to use instead.
    """


class ParameterError(TengriError, ValueError):
    """Invalid parameter names, values, or conflicts.

    Parameters
    ----------
    message : str
        Human-readable error description.
    """


class ParameterMapError(ParameterError):
    """Parameter map validation failure during SEDModel construction.

    Raised when:

    - A free parameter in spec has no entry in the parameter map
    - Multiple components claim conflicting (scale, offset) for the same parameter
    - Other parameter map consistency violations

    Parameters
    ----------
    message : str
        Human-readable error description.
    """


class UnknownParameterError(ParameterError):
    """Unknown parameter name passed to a ``predict_*`` method.

    Raised by :meth:`SEDModel.predict_photometry`, ``predict_spectrum``,
    ``predict_rest_sed``, ``predict_emission_lines``, etc., when the user
    passes an override key that doesn't match any free or fixed parameter
    of the assembled model (typo, deleted param, or param from a component
    the spec doesn't use).

    Silent no-ops on overrides are the worst class of bug: they make
    plausibly-correct downstream plots/fits encode stale defaults. We raise
    instead, and include a "did you mean…" suggestion built from the live
    param-map.

    Parameters
    ----------
    message : str
        Human-readable error description, listing unknown keys and
        suggested matches.
    """


class MissingParameterError(ParameterError):
    """A free parameter was given no value in a ``predict_*`` call.

    Every non-``Fixed`` parameter needs a value at predict time. Without
    this check the missing key surfaces deep inside a component as a bare
    ``KeyError`` (e.g. ``'dust_tau_bc'``) with no hint about the cause;
    commonly hit by ``model.mock({})`` / ``model.predict_photometry({})``
    on a model whose default dust group carries free optical depths.

    Parameters
    ----------
    message : str
        Human-readable error description listing the missing names and how
        to supply or fix them.
    """


class ParameterDefaultMissingError(ParameterError):
    """A parameter was pinned at its registry default with no physically-motivated value to pin at.

    Raised by :func:`tengri.parameters.groups.parse_groups` when the
    ``'all_params': Fixed(DEFAULT)`` wildcard (or an explicit per-parameter
    ``Fixed(DEFAULT)``) is applied to a registry entry whose ``Distribution``
    carries no ``default=``. Prior
    behavior silently fell back to the midpoint of the prior support, which
    was an implicit and often physically wrong choice (e.g. ``Uniform(0, 5)``
    for ``log10(n_H/cm^-3)`` collapsed to 2.5 (316 cm^-3) when the
    CIGALE-faithful value is 2.0).

    Fix: register a default at the declaration site, e.g.
    ``Uniform(0, 5, default=2.0)``.

    Parameters
    ----------
    message : str
        Human-readable error description naming the offending parameter and
        suggesting where to add the default.
    """


class ConfigError(TengriError, ValueError):
    """Invalid Config construction or missing fields.

    Parameters
    ----------
    message : str
        Human-readable error description.
    """


class IonizingSegmentCoverageError(ConfigError):
    """The SSP's Lyman continuum is too coarsely sampled for the ionizing-shape fit.

    Cue's four-segment fit needs at least two wavelength points in each of the segments
    1-228, 228-353, 353-504 and 504-912 A. A grid with fewer points in one of them cannot
    give a shape, so the build is refused. Raised at build time, not inside a jitted call.

    Parameters
    ----------
    message : str
        Human-readable reason, naming the segments, the pixel counts and the fix.
    """


class PrecomputeRefusal(ConfigError):
    """A precompute table declines a configuration it cannot serve exactly.

    Raised only at the refusal site of a table (nothing to tabulate, a free parameter the
    table bakes in, an unsupported backend). ``approx='auto'`` catches exactly this class to
    keep the exact path and record the reason, so a bug that raises a plain ``ValueError``
    inside a table build can never be mistaken for a decline (#3505 X1). It is a
    :class:`ConfigError`, so callers that catch ``ValueError`` are unaffected.

    Parameters
    ----------
    message : str
        Human-readable reason, naming the setting and the alternative.
    """


class BackendError(TengriError, RuntimeError):
    """Backend initialization or computation failure.

    Parameters
    ----------
    message : str
        Human-readable error description.
    """


class InferenceError(TengriError, RuntimeError):
    """Sampler/optimizer failures (convergence, NaN, etc.).

    Parameters
    ----------
    message : str
        Human-readable error description.
    """


class DeadFitError(InferenceError):
    """MCMC fit divergence detected; sampling halted.

    Raised at two points in the MCMC pipeline:

    1. **Pre-hoc (warmup-time)**: The final window of warmup ends with
       essentially every transition divergent (``DEAD_WARMUP_DIVERGENCE_FRAC``
       threshold, 0.9). Window-adaptation backends (NUTS, HMC, dynamic HMC) read
       the final window of the warmup divergence record and refuse to sample.
       The adaptation is not cached, so the next call re-tunes.

    2. **Post-hoc (sampling-time)**: Sampling completed but every
       kept draw diverged (``DEAD_SAMPLING_DIVERGENCE_FRAC`` threshold, 0.9).
       A fit that survived warmup but sampled a frozen posterior is logged
       explicitly instead of silently: the result is uninformative.

    Raises rather than warns: there is nothing to return. A sampler that
    rejects every proposal produces a frozen posterior, and the measured cause
    is the data, not the tuning (fluxes 1000x too faint from a wrong AB zero
    point pushed the stellar mass to its prior edge, where the bounded
    transform runs to infinity).

    Attributes
    ----------
    warmup_divergence_frac : float
        Divergent fraction over the final warmup window (pre-hoc trigger).
        NaN if triggered post-hoc.
    sampling_divergence_frac : float
        Divergent fraction over all post-burnin draws (post-hoc trigger).
        NaN if triggered pre-hoc.
    step_size : float
        The adapted step size at the end of warmup (pre-hoc) or sampling
        (post-hoc).
    """

    def __init__(
        self,
        message: str,
        *,
        warmup_divergence_frac: float = float("nan"),
        sampling_divergence_frac: float = float("nan"),
        step_size: float = float("nan"),
    ):
        # All measurements default so the exception survives ``pickle`` and
        # ``copy``: ``BaseException.__reduce__`` re-invokes the constructor
        # with ``self.args`` alone (the message) and restores ``__dict__``
        # afterwards, so a required keyword argument would make every
        # round-trip raise ``TypeError`` -- which is what a multiprocessing
        # driver would surface in place of the refusal message.
        super().__init__(message)
        self.warmup_divergence_frac = float(warmup_divergence_frac)
        self.sampling_divergence_frac = float(sampling_divergence_frac)
        self.step_size = float(step_size)


class NonFiniteGradientError(InferenceError):
    """The objective's gradient or Hessian is non-finite where a fit needs it (#3546).

    Raised by the scipy MAP runner when the gradient at the optimizer's stopping
    point is non-finite, and by the Laplace approximation when the gradient or the
    Hessian at the expansion point is non-finite. A finite objective with a NaN
    derivative stops L-BFGS-B after 0 iterations, and the Hessian built there is
    NaN, so there is no optimum, covariance or evidence to return.

    Attributes
    ----------
    parameters : tuple of str
        Names of the free parameters whose derivative is non-finite.
    """

    def __init__(self, message: str, *, parameters: tuple[str, ...] = ()):
        super().__init__(message)
        self.parameters = tuple(parameters)


class TengriIOError(TengriError, OSError):
    """File I/O, missing data files, format mismatch.

    Parameters
    ----------
    message : str
        Human-readable error description.
    """


class AGNDustDoubleCountWarning(UserWarning):
    """Composable AGN and Dale2014 ``dust_frac_agn`` both inject AGN IR.

    The composable AGN (``agn_ir_frac > 0``) and Dale2014's embedded quasar
    template (``dust_frac_agn > 0``) are two distinct AGN surfaces, both keyed
    off the same stellar ``L_absorbed``. Using both with positive values
    double-counts AGN mid/far-IR (ADR-0018 §5, issue #721). Pick one surface;
    filter this category if the overlap is deliberate.
    """


class WildcardPartialFreeWarning(UserWarning):
    """``all_params: FREE`` freed only some of the parameters it covered.

    ``FREE`` resolves each parameter to its declared ``free_prior``. A parameter
    with no ``free_prior`` falls back to its ``prior`` (a ``Fixed`` scalar) and
    stays pinned. When a group holds both kinds, the wildcard frees one subset
    and silently leaves the rest frozen, and the fit reports a posterior with
    that physics held constant (issue #1474).

    A partial result is not always a defect: ``dust_Rv`` is fixed by definition
    for a Calzetti law, and ``dust_delta`` applies only to the Noll-modified
    variant. Whether a parameter *should* be freeable is a per-parameter physics
    question; so this warns rather than raising. Filter this category when the
    partial free is deliberate.

    See Also
    --------
    tengri.config.exceptions.ParameterError
        Raised instead when the wildcard frees *nothing* but covered one or
        more parameters, which is never intended.
    tengri.config.exceptions.WildcardNoOpWarning
        Warned instead when the wildcard covered *no* parameters at all --
        the prior question to this one.
    """


class WildcardNoOpWarning(UserWarning):
    """``all_params: FREE`` covered zero parameters -- there was nothing to free.

    A group's declared parameters depend on the structural choice that
    selected it: ``igm={'type': 'inoue14'}`` names no top-level knob unless
    ``patchy=True`` also brings in ``igm_bubble_mpc``/``igm_x_HI``; ``radio``
    and ``shock`` build no component at all when every sub-model is set to
    ``'none'``. A ``'all_params': FREE`` written on one of these resolves
    cleanly and the fit runs to completion with nothing in that group varying,
    which is indistinguishable at the call site from a wildcard that did its
    job -- there is no parameter list to be silent *about*, so nothing else
    had reason to complain.

    Distinct from :class:`ParameterError`: that fires when the wildcard did
    cover one or more parameters and every one of them stayed pinned (each
    has a declared prior that just is not a free one). This category is the
    prior question -- there was nothing to attempt in the first place.

    Warns rather than raises: a group that genuinely declares nothing under
    the configuration in force (``igm`` without ``patchy``) is an ordinary,
    working model, and the wildcard is simply inert there rather than wrong.
    Filter this category if writing the wildcard anyway is deliberate (e.g. a
    generic recipe that always sets ``'all_params': FREE`` across every
    group it configures, whether or not a given group has anything to free).

    .. note::
       Since #2187, ``parse_groups`` no longer emits this warning: a wildcard
       that covers zero parameters raises :class:`ParameterError` instead (an
       empty wildcard is never something a fit should run with silently).
       This class stays defined -- and importable -- for any caller still
       holding a filter for it; it is simply never instantiated by
       :mod:`tengri.parameters.groups` any more.

    See Also
    --------
    tengri.config.exceptions.ParameterError
        Raised when the wildcard covered at least one parameter and freed
        none of them.
    tengri.config.exceptions.WildcardPartialFreeWarning
        Warned when the wildcard covered several parameters and freed only
        some.
    """


class DeadGradientParameterWarning(UserWarning):
    """A freed parameter whose gradient is identically zero (#1206).

    The parameter reaches the SED only through a kernel whose derivative rule
    does not differentiate it, so every gradient-based backend (MAP, NUTS, VI)
    sees exactly ``0.0``. The sampler never moves it, and the reported posterior
    is the prior; which is indistinguishable, in the output, from a parameter
    the data genuinely failed to constrain.

    That ambiguity is the reason this warns at build time rather than being left
    to inspection: "the posterior equals the prior" is a result a user can
    reasonably expect to see, so nothing downstream can flag it for them.

    Warns rather than raises: pinning the parameter is a legitimate
    configuration, the forward model is correct either way, and a gradient-free
    sampler can still fit it. Filter this category if you are sampling without
    gradients.
    """


class DeadFitWarning(UserWarning):
    """An MCMC fit returned a dead posterior: frozen or 100% divergent (#1999).

    Two unambiguous signatures trigger this at :class:`Posterior` construction:
    every kept draw across every chain diverged
    (``n_divergent == n_samples * n_chains``, #2087), or a free parameter
    shows a single unique draw across 100+ kept samples. Both mean
    the sampler rejected essentially every proposal, typically an adapted
    step size past the model's stability limit (#1999 isolated the dense
    mass-matrix adaptation as one trigger).

    R-hat cannot detect this state: a chain that never moves has zero variance
    within and between chains, so the ratio reads ~1.0. ``Posterior.rhat()``
    raises on it, but only if called; this warning is the fit-time announcement
    for scripts that never read diagnostics.

    Warns rather than raises: the dead object remains inspectable (diagnostics,
    samples, the MAP init). Filter this category only in tests that construct
    dead posteriors deliberately.
    """


class SSPMassRemainingFallbackWarning(UserWarning):
    """An SSP grid has no ``ssp_mass_remaining`` table; a generic fit is used instead (#2751).

    The surviving-mass fraction then comes from the metallicity-independent
    DSPS sigmoid rather than the library's own stellar mass loss, so
    ``stellar_mass_surviving`` is only as accurate as that fit. The warning
    names the grid file and the fallback used.
    """


class CorruptEnergyBalanceWarning(UserWarning):
    """The dust energy-balance integrand was non-finite (#1527).

    ``L_absorbed`` came back ``+inf`` because the intrinsic or attenuated SED
    reaching the energy balance contained ``Inf`` or ``NaN``; most often the
    ``Inf * 0`` product of an extreme-metallicity SSP flux (the BUG-NSS-02
    artifact class), or an attenuation curve whose far-UV extrapolation
    amplified without bound.

    The ``+inf`` is deliberate and replaces a silent ``0.0``: before #1527 a
    single corrupt pixel made the whole IR budget vanish and the model emitted
    a plausible dust-free galaxy, which is a wrong answer that looks like a
    right one. ``+inf`` instead propagates to ``L_ir`` and shows up as a NaN
    fit; loud, but on its own it says nothing about *where* the corruption
    entered, which is what this warning supplies.

    Fires only on the eager forward path. Under ``jit``/``grad``/``vmap`` there
    is no concrete value to inspect, so nothing is emitted and the ``+inf``
    travels on its own: exploring corrupt draws during inference is expected
    and warning per-sample would be unusable.

    See Also
    --------
    tengri.forward.energy_balance.bolometric_absorbed_log10
        The strict producer that emits the ``+inf``.
    tengri.forward.energy_balance.bolometric_absorbed
        The linear form, which deliberately keeps the old clamp.
    """


class AdvisoryWarning(UserWarning):
    """Base for construction-time advisories about a model the user is building.

    An advisory says "this model will run, but probably not do what you meant".
    That is only meaningful for a model someone intends to *fit*, so the
    introspection paths that build a throwaway ``Parameters`` purely to
    enumerate names (``recipe_parameters`` and the builder factory discovery it
    feeds) silence this category wholesale. Inheriting from it is what keeps a
    new advisory from firing on ``import tengri``.

    Subclass this rather than :class:`UserWarning` for any new
    construction-time advisory. Existing ``UserWarning`` filters keep matching.
    """


class GridSupportWarning(AdvisoryWarning):
    """A parameter's reachable range overhangs the grid that consumes it.

    A template-backed component interpolates over grid axes and clips values
    onto the edge node. Outside the axes ``jnp.clip`` is flat, so the SED is
    bit-identical and the gradient is *exactly* zero: a fit gets no signal and
    cannot move the parameter, with nothing raised, warned or NaN (issue
    #1586). The declared prior records one support; the grid is a second,
    implicit one that no declaration can express, because the same parameter is
    often shared with grid-free analytic models that legitimately want the
    wider range.

    This warns rather than raising: overhanging a grid is wasteful but not
    ill-posed, and a fit whose posterior stays inside the grid is unaffected.
    Narrow the parameter to the quoted extent, or select a component with no
    template grid. Filter this category if the overhang is deliberate.

    See Also
    --------
    tengri.components.grid_support
        The registry of ``(component, parameter)`` grid extents, and why the
        constraint cannot live on the parameter declaration.
    """


class AlphaFeUnconstrainedWarning(AdvisoryWarning):
    """A free [alpha/Fe] has no observation that can constrain it (#3487).

    [alpha/Fe] moves the Mg b and Fe features, roughly 4800-5400 A in the rest
    frame. Only a spectrum that resolves those features (R of 1000 or more) and
    covers that window, or observed spectral indices, constrains it. Broadband
    photometry barely moves at fixed total metallicity (0.4% in g from [alpha/Fe] 0
    to +0.4 on the alpha-MC Kroupa grid, a dusty delayed-SFH model at z = 0.1), so a
    free [alpha/Fe] fitted to photometry, to line fluxes or to a low-resolution
    or out-of-window spectrum follows its prior. The model still builds, so this
    warns rather than refuses. The message names the parameter, what was found,
    and the window.

    Filter this category if the posterior is meant to follow the prior.
    """


class SFHWeaklyConstrainedWarning(AdvisoryWarning):
    """An SFH family fitted to photometry alone is weakly constrained (#3871).

    The shape of the ``tsnorm``, ``lnorm`` and ``continuity`` star-formation
    histories is weakly constrained by broadband photometry alone: no
    budget up to 4 x (1000 + 2000) at target acceptance 0.85 brought the NUTS
    chains to R-hat below 1.01 with divergences at or below 1% on both seeds
    tried, so the posterior shape is poorly determined. It is raised only when a shape
    parameter of the family is free (``log_total_mass`` alone does not count).
    These families were not tested with a spectrum. The model still builds, so
    this warns rather than refuses.

    Filter this category if you accept it.
    """


class ZTableCoverageWarning(AdvisoryWarning):
    """A fitted redshift prior reaches past the redshift table by a support gap.

    The redshift tables (stellar free-z, term and band responses) are built on
    ``WavePrecomp``'s ``z_min``/``z_max``, which default to the redshift prior.
    A narrower explicit table leaves part of the prior outside it. Past the table
    the value is held at the band edge, so the prior is not represented there and
    the gradient is zero. Half a node spacing of overhang is extrapolated
    (a numerical gap); a larger one is a support mismatch and is reported here.

    See Also
    --------
    tengri.components._z_response.warn_if_z_table_narrower_than_prior
    """


class FreeRedshiftOnsetCeilingWarning(AdvisoryWarning):
    """A free redshift's own range can outrun a z-capped onset parameter's ceiling.

    Every SF-onset/age/peak-time lookback parameter (``sfh_dpl_age_gyr``,
    ``sfh_exp_start_gyr``, ``sfh_const_start_gyr``, and 18 others across the
    SFH registry, #2521) has its free-prior ceiling capped at parse time to
    ``age_at_z(z_floor)``: the age of the universe at the LOWEST redshift the
    build's own ``redshift`` prior admits, the most permissive age a single
    static cap can use without excluding the z_floor end of the range. When
    ``redshift`` is itself free over a nontrivial span, that floor-based cap
    does not also bind the range's upper (younger-universe) end: a draw
    nearer the high-redshift end can pair a still-admissible onset value with
    a redshift where ``age_at_z`` has fallen below it, placing star formation
    before the Big Bang even though the parameter's own ceiling passed the
    z_floor-based cap. (This is the free-redshift generalization of #683's
    original bug, which the z_floor cap was built to close for a *fixed*
    high redshift -- it cannot also close the free-redshift case, because a
    cap keyed to one end of a range cannot bind the other end too.)

    ``_mass_conserving_total`` (#2521) still pins the formed mass to the
    requested ``log_total_mass`` for such a draw, so nothing raises, no NaN
    appears, and (because every sampling backend runs under ``jax.jit``,
    where the eager-only ``SFHBeforeBigBangWarning`` cannot fire) nothing
    warns at that draw either: only the recovered SFH *shape* is wrong. This
    category is therefore the one place the gap can be surfaced at all for a
    jitted fit -- it runs once, at ``SEDModel.build``, over the declared
    ranges themselves, so it needs no concrete draw and cannot be skipped by
    jit.

    Warns rather than raises: the model is not ill-posed (a draw in the
    affected region gives a documented, mass-conserving truncation, not a
    crash or a NaN), and a user who has already reasoned about the tradeoff
    between a wide redshift prior and a wide onset prior may deliberately
    accept it. Narrow the ``redshift`` prior, or give the named onset
    parameter(s) an explicit, tighter ceiling, to silence the condition
    itself rather than just the warning.

    """


class NonparametricBinEdgesAtRedshiftCeilingWarning(AdvisoryWarning):
    """The default nonparametric age-bin ladder is built at a free redshift's
    youngest admissible age, not at each draw's own age.

    ``continuity``, ``dirichlet``, ``bursty_continuity`` and
    ``prospector_beta`` default (when no explicit ``bin_edges_gyr`` is given)
    to a ladder whose oldest edge is the age of the universe at the build's
    source redshift, following the Prospector-beta convention
    (:func:`~tengri.components.stellar.sfh.nonparametric.make_agebins_from_zred`).
    That convention is a NumPy, Python-control-flow function -- it cannot be
    traced, so it cannot be re-evaluated once per posterior draw the way a
    JAX-traced quantity can. For a ``Fixed`` redshift this is exact: one
    build, one age, one ladder. For a free ``redshift`` it is not: the ladder
    is built ONCE, at ``age_at_z`` of the prior's UPPER bound (the youngest
    universe the prior admits), so that no bin lies beyond age(z) anywhere in
    the prior. A draw at a LOWER redshift then sees a ladder that stops
    short of that draw's own (older) age of the universe -- cosmic time
    between the ladder's oldest edge and the true age(z) at that draw is
    unavailable to the fit, not merely unpopulated.

    Warns rather than raises: every draw still gets a valid, mass-conserving
    model (``nonparametric._piecewise_constant_sfr``); the cost is missing
    sensitivity at the old
    end for draws away from the prior's upper redshift, not an ill-posed
    forward pass. Pass an explicit ``bin_edges_gyr`` (e.g. built per-galaxy
    from a fixed or point-estimate redshift) to avoid the tradeoff entirely.

    See Also
    --------
    FreeRedshiftOnsetCeilingWarning
        The same free-redshift blind spot for parametric onset/age/peak-time
        parameters, which a per-draw cap could close but this ladder cannot.
    """


class CloudyGridIsochroneMismatchWarning(AdvisoryWarning):
    """The auto-resolved CLOUDY grid's isochrone does not match the SSP's.

    ``neb={'type': 'cloudy'}`` with no explicit ``grid=`` picks a packaged
    ``cloudy_grid_<isochrone>.h5`` to match the SSP's isochrone (read from
    ``SSPData.source``, #2426). This fires when exactly one grid is present
    and it does not match: the ionizing continuum was computed for a
    different isochrone than the one the stellar templates use, which is
    not an error (there is nothing else to fall back to) but is worth a
    fit log entry. Pass ``neb={'type': 'cloudy', 'grid': ...}`` to name a
    grid explicitly and silence this, or generate the matching one with
    ``scripts/convert_fsps_cloudy_grid.py``.
    """


class CueIonizingShapeWarning(AdvisoryWarning):
    """A young-population ionizing shape from the SSP lies outside Cue's training range.

    Cue is queried with seven parameters that describe the shape of the
    ionizing continuum (``ionspec_index1..4``, ``ionspec_logLratio1..3``),
    fitted to the SSP. The emulator was trained inside a fixed box for each (the
    Cue reference code's range; Li et al. 2025, arXiv:2405.04598, Table 1, with
    two floors printed differently). When the shape fitted to the SSP leaves that
    box (typically a very hard or very soft ionizing continuum, or a coarsely
    sampled Lyman continuum) the network would be extrapolating, so tengri clamps
    the parameter to the nearest bound before the
    network (a straight-through clamp, gradients kept) and warns here.

    The remedy is an SSP with a densely sampled Lyman continuum below 912 A
    (for example ``fsps_mist_c3k_a_chabrier`` or ``fsps_prsc_miles_chabrier``),
    or an explicit ``ionspec_*`` override.
    """


class PDRLineWarning(AdvisoryWarning):
    """A requested line is also emitted by photodissociation regions (PDRs), which the model omits.

    Every nebular backend that publishes per-line luminosities models ionized gas
    (H II regions) only. Fine-structure lines such as [C II] 158 um, [O I] 63 um and
    145 um, [C I] 370 um and 609 um, and [Si II] 35 um also come from neutral gas
    behind the ionization front, so the predicted value is a lower limit on the
    observed flux. The line wavelengths are listed in
    ``tengri.observation.line_list.PDR_SENSITIVE_LINES``. No shipped backend models
    PDR emission, so the warning is not switchable per model.
    """


class MetallicityAxisAssumedWarning(AdvisoryWarning):
    """A 4-D SSP grid states no ``metallicity_axis``, so tengri assumes total Z.

    Every alpha-enhanced grid tengri ships says which metallicity axis its nodes
    sit on (fixed total Z, or fixed [Fe/H]) in the HDF5 attribute
    ``metallicity_axis``. A grid that carries an [alpha/Fe] axis but no attribute
    is loaded on the assumption that its nodes are fixed total metallicity, the
    convention every tengri-built grid uses. The assumption is stated here, once,
    because the same ``met_logzsol`` means a different total metallicity on a
    fixed-[Fe/H] axis.

    Raised only for 4-D grids: a 3-D grid has no [alpha/Fe] axis, so the
    attribute is not needed there.
    """


class FilterCoverageWarning(AdvisoryWarning):
    """A photometric band reaches past the model's observed-frame wavelength axis.

    The model SED is zero outside its own axis, but a band's denominator
    integrates over the filter's whole support. A band partly or wholly beyond
    the axis therefore returns its covered fraction, or zero, rather than a
    flux (#2620). Nothing raises at build time because the model is not wrong,
    only unable to say anything about that band, and whether a fit should refuse
    it depends on whether the band is masked in the data.

    Emitted once per redshift at which the band is checked: the fixed redshift,
    the finite ends of a free redshift prior, and the ends of ``catalog_z_range``.
    Widen the model's axis (a longer SSP grid, or a dust or radio component that
    extends it) or drop the band to silence the warning.

    See Also
    --------
    tengri.observation.photometry.filter_coverage_fraction
        The per-band out-of-axis fraction this warning reports.
    tengri.observation.photometry.FILTER_COVERAGE_TOLERANCE
        The fraction above which a band is reported.
    """


class OutOfSSPGridWarning(UserWarning):
    """An ingested metallicity history reaches past the SSP's metallicity grid.

    The metallicity lookup ``jnp.clip``s onto ``ssp_lgmet``, so a node outside
    the grid returns the edge template: ``logzsol = -6`` was measured to give
    byte-identical photometry to the grid edge at ``-2.152`` (issue #1677). The
    SED stays smooth and plausible, which is what makes it hard to notice.

    :func:`~tengri.inference.history_ingest.ingest_histories` raises on this by
    default; this category is what ``on_out_of_grid='warn'`` emits instead. It is
    deliberately **not** an :class:`AdvisoryWarning`: advisories describe a model
    being constructed and are silenced wholesale by the introspection paths,
    whereas this describes *data* arriving at ingest and must survive them.

    The payload carries ``mass_fraction_outside``; the share of stellar mass
    formed on clamped nodes: because node counts alone do not say whether the
    clamp matters. Read it back with
    :func:`~tengri.config.exceptions.measurements_of`.
    """


class NUTSTreeDepthWarning(UserWarning):
    """A NUTS run spent a large share of its iterations at a deep tree-depth cap.

    Each NUTS iteration doubles its trajectory until the U-turn criterion
    fires or ``max_num_doublings`` is reached; an iteration that hits the cap
    costs up to ``2**max_num_doublings - 1`` gradient evaluations. When a
    large fraction of iterations saturate a *deep* cap (>= 7), the sampler is
    paying hundreds of gradients per iteration on trajectories the U-turn
    criterion never terminates. On tengri's SED posteriors the measured case
    is the heavy-tailed StudentT SFR-ratio priors of the nonparametric SFHs
    under a diagonal mass matrix (46% of iterations at depth 10 on a 19-band
    continuity fit, D=9, 2026-08-18).

    The advice ranks by measurement, not wall time, and the first thing to check
    is the model rather than the sampler. A nonparametric SFH whose bin edges run
    past the age of the universe at the fit redshift leaves bins that take no
    likelihood and sample a heavy-tailed prior nothing constrains; matching the
    edges to the redshift cut the wall from 174 s to 69 s on a D=9 continuity fit
    at z=1.5 and made the mass parameter mean what it says (#1975).

    After that, trajectory length is the lever, and the length is judged by the
    worst seed rather than the average. ``mcmc_hmc`` with
    ``n_leapfrog_steps=150`` measured a median min-ESS of 118 per 400 draws
    over six seeds on that fit against 119 for NUTS, and never fell below 64;
    80 steps has the better cost per effective sample (0.32 s against 0.53)
    but its worst seed returned 31, and 60 steps 23. ``dense_mass_matrix=True``
    is *not* a safe default here: it is quicker (49 s against 85 s) but
    measured 8.8 divergences per run against 3.3 for the diagonal, so read
    ``n_divergent`` before believing the speed. Lowering
    ``max_num_doublings`` bounds the worst-case wall but collapses sampling
    quality: cap 6 measured min-ESS 5 on the same posterior, an 11x wall win
    that evaporates the moment cost is counted per effective sample. Bound the
    cap for wall-limited quick looks only, and read the truncation you bought off
    ``posterior.diagnostics`` (``tree_depth_mean`` / ``tree_depth_max`` /
    ``frac_max_depth``).

    Saturating a cap below 7 is silent by design: a low cap is a deliberate
    wall-time bound, and hitting it is the bound working.

    Deliberately **not** an :class:`AdvisoryWarning`: it describes a *fit*
    that already ran, not a model being constructed, and must survive the
    introspection paths that silence advisories wholesale.
    """


class FrozenMovingChainWarning(UserWarning):
    """Chains that move but never mix: each stays in its own narrow region.

    A fit can return normally with zero divergences while every chain jitters
    by a sliver of the posterior width around a center that differs from the
    other chains' centers. R-hat can flag this, but the dead-fit guards cannot:
    they need all-divergent draws or an exactly constant column, and the
    divergence refusal needs a fraction of 0.9. The signature is a within-chain
    spread that is tiny against both the between-chain disagreement and the
    posterior width (#2112).

    Raised as a warning, never an error: the samples are still a valid record of
    where each chain went, and a caller may want to inspect them. The flag
    ``posterior.diagnostics["frozen_moving_chains"]`` is ``True`` whenever this
    fires, so a pipeline can check it without parsing the message. The remedy is
    the same as for a dead fit: a longer warmup, a smaller step size, or a
    mass-matrix choice that lets the chains find the posterior's scale.

    Deliberately **not** an :class:`AdvisoryWarning`: it describes a *fit* that
    already ran, not a model being constructed.
    """


class MetallicityUnitWarning(UserWarning):
    """A metallicity history looks like a metal mass fraction read as log10(Z/Zsun).

    ``met_unit=`` exists so a caller can declare which convention a history
    arrives in, but declaring it is optional and the default is ``'logzsol'``.
    That default cannot be checked against the SSP grid, because a mass fraction
    is a small *positive* number and small positive log10(Z/Zsun) values are
    legal; ``Z = 0.011`` read as log10(Z/Zsun) is 1.03 :math:`Z_\\odot`, well
    inside every grid. The out-of-range guard is structurally unable to see it;
    the result is a plausible all-solar SED (issue #1677).

    What separates the two is dynamic range, not magnitude. Chemical enrichment
    moves Z(t) by orders of magnitude across cosmic time, so a history whose
    every node sits inside a ~0.1 dex band immediately above solar is a mass
    fraction essentially every time.

    The test runs on the **converted** values, so a history correctly declared
    ``met_unit='z_mass_fraction'`` lands near :math:`-2 \\ldots 0` and never
    trips it. Only the ambiguous case is reachable.
    """


class GasStellarMetallicityWarning(UserWarning):
    """Enriched stars sitting in gas that never enriched with them.

    Stellar metallicity (which SSP templates the population is drawn from) and
    gas-phase metallicity (which drives nebular emission) are separate
    parameters, and correctly so; inflow of pristine gas genuinely decouples
    them. But ``neb_logZ_gas`` has a *declared default* of -0.3, and the build
    grammar always supplies it, so the ``if neb_logZ_gas is None: neb_logZ_gas
    = log_z`` inheritance inside the CLOUDY / Cue / MAPPINGS backends never
    runs. Measured: leaving it unset is bit-identical to setting -0.3 (#1677).

    A tabulated stellar history therefore enriches the stars while the gas stays
    pinned at 0.5 :math:`Z_\\odot`, silently. This warns only when the value was
    left at its declaration and the caller passed neither ``met_gas=`` nor a
    ``neb_logZ_gas`` column; a deliberate offset never trips it.
    """


class DefaultFixedParametersWarning(AdvisoryWarning):
    """A parameter group with no disposition silently fixes all its parameters.

    When a group dict (``sfh={...}``, ``dust={...}``, etc.) states no
    ``'all_params'`` directive, the build grammar fixes all parameters in that
    group at their declared defaults. No error is raised and no warning was
    emitted, so a user could believe they had configured an SFH when they had
    actually pinned it entirely.

    Pass ``'all_params': FREE`` to fit the parameters, or ``'all_params': Fixed(DEFAULT)``
    to state the intent explicitly and silence this warning. See
    :func:`~tengri.parameters.groups.parse_groups` for the grammar.

    Warns rather than raising: explicitly stating ``'all_params': Fixed(DEFAULT)`` is a
    legitimate and common pattern (e.g. when fitting only redshift). This warns
    to catch the accidental case where the user forgot to state a disposition.
    Filter this category if the silent pin-at-default is deliberate.
    """


class PrecompBiasWarning(AdvisoryWarning):
    """The precompute LUT's forward bias, amplified by this fit's SNR, is material.

    ``WavePrecomp`` / ``SpectrumPrecomp`` carry a small forward bias that is
    constant in SNR. For ``WavePrecomp`` photometry at the default settings it
    is 1.5e-4 to 5.4e-4 in the worst optical or near-infrared band, and up to
    7.5e-3 under heavy attenuation (the measured statement and its domain are
    in ``docs/known_limitations.md``). No forward-model check sees it, but it
    enters the posterior gradient as ``bias x SNR``: issue #1671 measured the
    gradient ~5 % wrong at SNR 30 and ~50 % at SNR 300 on a model whose bias
    was 0.13-0.26 %, rotated as well as rescaled at the high end. It is a bias,
    not noise: it does not average out over MCMC draws, it moves the mode, and
    better data makes it worse. #1688
    measured the spectroscopy sibling as a ~1-sigma posterior shift on a
    50-pixel, 5 %-noise fixture. Since #1641 the LUT is the resolved default
    for every fit, so this is the default gradient, not an opt-in trade.

    This warning is the measurement made operational: at fit construction one
    exact-vs-LUT forward call prices the bias on the actual model, and the
    estimate ``max_i(bias_i x SNR_i)`` above threshold warns with the number.
    Warns rather than raising: the LUT posterior is still useful, and the
    speedup (measured 7-10x) is the reason it is the default. For final
    inference at high SNR, rerun with ``approx=None`` (the exact path) or
    compare the two posteriors. Filter this category if the trade is
    deliberate.
    """


class ComponentDataNotAvailableWarning(AdvisoryWarning):
    """A component declared outputs but load() returned None and
    requires_template_data=True.

    The component's precompute() method was called and returned a state,
    but load() returned None, meaning no cached template data was prepared.
    The component advertises outputs that should carry the loaded data, so the
    absence suggests either:

    1. A required data file (template grid, precomputed table) is missing
       from the file system.
    2. The component's requires_template_data flag is misconfigured; it
       should be False for closed-form analytic models that intentionally
       load nothing.

    Remedy: check that required data files are present, or update the
    component's requires_template_data = False if the no-op is intentional
    (see issue #1738).

    Warns rather than raises: optional data file absences are often legitimate
    and should not break a fit.
    """


class DeadPrecomputeAxisWarning(AdvisoryWarning):
    """A precompute module's ``AXIS_PARAMS`` names no parameter that can exist.

    Every ``*_precompute.py`` module declares ``AXIS_PARAMS``: the parameter
    name governing each grid axis, in axis order. ``collapse_fixed_axes`` matches
    those names against ``Parameters.get_fixed_values()`` and collapses the axes
    whose parameter is ``Fixed``, which is what the modules' docstrings advertise
    ("auto-collapses Fixed axes", "to avoid memory explosion ... this function
    auto-detects and collapses them").

    The two sides are plain strings that nothing forces to agree. When a
    component's declared parameter names and its precompute module's
    ``AXIS_PARAMS`` drift apart, ``pname in fixed_values`` is simply always
    ``False``: no axis is ever collapsed, no error is raised, and the promised
    grid reduction silently never happens. ``cat3d_precompute`` declared
    ``cat3d_cos_inc`` while ``Cat3DTorus`` declares ``parameter_prefix = "agn_"``
    and ``cos_inc``, so the live name is ``agn_cos_inc``. That one is repaired,
    along with five siblings; four adapters still carry an axis label that was
    never a user parameter at all, which a rename cannot fix (issue #1738).

    This fires only when *no* declared axis name is a valid parameter for the
    model being built; a name set that cannot resolve under any assignment,
    which is a declaration defect rather than a configuration. A model that
    simply leaves every axis parameter free resolves its names fine and is
    silent.

    Warns rather than raising: an uncollapsed grid is larger and slower to
    interpolate but still numerically correct, so this degrades performance
    rather than results. Remedy: align ``AXIS_PARAMS`` with the names the
    component actually declares (``spec.valid_param_names``).
    """


class LaplaceVarianceCeilingWarning(UserWarning):
    """Eigenvalue clipping assigned a variance ceiling to unconstrained directions.

    ``regularize=True`` floors the Hessian spectrum at ``min_eigenvalue`` to
    force positive-definiteness, then takes ``cov = H^-1``. Because the
    covariance is the *inverse*, the floor does not damp the clipped
    directions; it **assigns** each of them variance ``1 / min_eigenvalue``.
    At the ``1e-6`` default that is a variance of ``1e6``, i.e. a standard
    deviation of 1000 in the unconstrained parameterization (issue #1515).

    So the directions the data determine *least* well come back with the
    *widest* draws, and the number is an artifact of the floor rather than a
    measurement. The fit still returns a full sample set with finite marginals
    and nothing fails.

    A clipped direction is usually one of three things, and the remedy differs:

    - **an exact degeneracy**: two parameters that enter the model only in
      one combination, so the likelihood is flat along a ridge (the pair
      ``met_logzsol`` and ``met_alpha_fe`` on a grid without an [alpha/Fe] axis
      was exactly this, and is now refused at build, issue #1095). Fix the
      model, not the floor: hold one of the pair fixed.
    - **a genuinely unconstrained parameter**: the data carry no information
      about it. The prior, not ``1 / min_eigenvalue``, is the honest answer;
      consider fixing it or reporting it as prior-dominated.
    - **numerical noise** in a finite-difference Hessian near a flat direction,
      in which case a tighter ``eps`` or an analytic Hessian is the fix.

    Reported as the count of clipped directions, the implied standard
    deviation, and the smallest unclipped eigenvalue, so the severity is
    visible rather than inferred. Filter this category when the ceiling is
    deliberate.
    """


class LaplaceNotAtModeWarning(UserWarning):
    """The Laplace expansion point is not a stationary point of the loss.

    ``cov = H^-1`` is a covariance only at a mode. Away from one the Hessian
    describes the curvature of a *slope*: still symmetric, still positive
    definite, still invertible, so the fit returns a full sample set with
    plausible marginals and nothing fails (issue #1537).

    ``run_map`` runs a fixed number of Adam steps with no convergence test, so
    an under-converged expansion point is the ordinary way this happens. The
    resulting posterior is typically far too *narrow*, because a point on a
    steep slope has much higher curvature than the mode it is sliding toward.

    No between-chain statistic can catch it: Laplace draws are i.i.d. from the
    fitted Gaussian, so R-hat is ~1 and the divergence count is 0 however wrong
    the Gaussian is. Only the shape is wrong.

    Measured severity is reported as the Newton decrement
    ``d = 0.5 g^T H^-1 g`` [nats], the loss drop a quadratic model predicts
    between the expansion point and the true mode. An offset of ``delta``
    standard deviations along one direction gives ``d = delta^2 / 2``.

    Raise ``n_map_steps``, or pass an already-converged ``init_from``. Filter
    this category when an off-mode expansion is deliberate.

    See Also
    --------
    tengri.inference.backends.laplace.run_laplace
        Emits this warning; reports ``newton_decrement`` in ``diagnostics``.
    """


class ImportanceSamplingUnreliableWarning(UserWarning):
    """The importance-sampled posterior and evidence are unreliable.

    The Student-t proposal centered on the mode with the Laplace covariance
    gives importance ratios whose upper tail is heavy: the Pareto shape
    :math:`\\hat{k}` of the PSIS fit exceeds the reliability threshold for the
    number of draws. A few draws then dominate the reweighted posterior, and
    the evidence estimate inherits that variance. The Gaussian/Student-t
    approximation misses posterior mass, so the reweighted samples and the
    importance log-evidence should not be trusted.

    Use ``mcmc_nuts`` or ``nss`` for this model.

    See Also
    --------
    tengri.inference.backends.laplace.run_laplace
        Emits this warning when ``importance_draws > 0``.
    """


#: Attribute names a measurement may not use: they belong to ``BaseException``
#: or to this mechanism itself, and shadowing them breaks ``str(w)``, pickling,
#: or the uniform accessor.
_RESERVED_MEASUREMENT_NAMES = frozenset({"args", "with_traceback", "add_note", "measurements"})


def reject_removed_kwargs(advice: Mapping[str, str]):
    """Class decorator: a removed keyword at construction raises TypeError naming the replacement.

    Apply ABOVE @dataclass. The removed names are not fields, attributes or
    signature entries.

    Parameters
    ----------
    advice : Mapping[str, str]
        Maps each removed keyword name to the replacement grammar spelling
        quoted in the ``TypeError`` message.

    Returns
    -------
    callable
        Class decorator that wraps ``__init__`` with the removal check.
    """

    def decorate(cls):
        init = cls.__init__

        @functools.wraps(init)
        def __init__(self, *args, **kwargs):
            for name, replacement in advice.items():
                if name in kwargs:
                    raise TypeError(f"{cls.__name__}({name}=...) was removed: {replacement}")
            init(self, *args, **kwargs)

        cls.__init__ = __init__
        return cls

    return decorate


def warn_measured(message, category: type[Warning] = UserWarning, *, stacklevel=2, **measurements):
    """Emit a warning that carries the quantities it reports (#1645).

    A warn site that renders a computed number into prose and discards the value
    forces consumers to regex-parse the message, and to accept whatever the
    format spec rounded it to: ``{frac:.0%}`` turns 0.6916830115613221 into
    "69%", which is anything in 0.685-0.695. The message keeps its rounding for
    humans; the exact values ride on the instance for code.

    Parameters
    ----------
    message : str
        Human-readable text, formatted as usual. Round freely here.
    category : type, optional
        Warning class. Default ``UserWarning``. Unchanged by this helper, so
        existing ``warnings.filterwarnings`` entries keep working.
    stacklevel : int, optional
        Frames to skip, counted from the *caller* exactly as ``warnings.warn``
        counts them. Default 2. This helper's own frame is added internally, so
        a site migrating from ``warnings.warn(..., stacklevel=2)`` keeps the
        same number and the same attribution.
    **measurements
        Named numeric quantities the message reports. Each is attached as an
        attribute and collected into ``measurements``.

    Raises
    ------
    ValueError
        If a measurement name is reserved.
    TypeError
        If a measurement is not numeric. Prose belongs in ``message``.

    Notes
    -----
    Read the values back with :func:`measurements_of`, which returns ``{}`` for
    warnings that predate this mechanism, so a consumer never needs to know
    whether a given site has been migrated.

    ``tools/check_warning_payloads.py`` fails when a warn site renders a rounded
    number without carrying it.

    Examples
    --------
    >>> import warnings
    >>> from tengri.config.exceptions import measurements_of, warn_measured
    >>> with warnings.catch_warnings(record=True) as caught:
    ...     warnings.simplefilter("always")
    ...     warn_measured(f"lost {0.6917:.0%} of the mass", UserWarning, truncated_fraction=0.6917)
    >>> measurements_of(caught[0].message)
    {'truncated_fraction': 0.6917}
    """
    bad_names = sorted(set(measurements) & _RESERVED_MEASUREMENT_NAMES)
    if bad_names:
        raise ValueError(
            f"Measurement name(s) {bad_names} are reserved by BaseException or by "
            f"warn_measured itself; shadowing them breaks str(warning), pickling, or "
            f"measurements_of(). Rename the measurement."
        )
    for name, value in measurements.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(
                f"Measurement {name!r} = {value!r} is not numeric. This payload exists "
                f"so a consumer can compare or threshold the value; descriptive text "
                f"belongs in the message, which already carries it."
            )

    warning = category(message)
    values = {name: float(value) for name, value in measurements.items()}
    warning.measurements = values
    for name, value in values.items():
        setattr(warning, name, value)
    # +1 for this frame, so the report blames whoever called us -- matching what
    # a bare warnings.warn(..., stacklevel=N) would have done at the same site.
    warnings.warn(warning, stacklevel=stacklevel + 1)


def measurements_of(warning):
    """Exact quantities carried by a warning, or ``{}``.

    Safe on any object, so a consumer never needs to know whether a particular
    warn site has been migrated to :func:`warn_measured`.

    Parameters
    ----------
    warning : Warning or object
        Typically ``record.message`` from
        ``warnings.catch_warnings(record=True)``.

    Returns
    -------
    values : dict
        Mapping of name to exact value [units vary by measurement]. Empty for
        warnings that carry none.
    """
    if not isinstance(warning, Warning):
        return {}
    return dict(getattr(warning, "measurements", {}) or {})

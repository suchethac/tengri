# SPDX-License-Identifier: BSD-3-Clause
"""Post-run convergence check shared by every MCMC and SMC backend (#3456).

A chain sampler can return a posterior that is far from the target and still
carry R-hat and ESS values that say so, with nothing in the result that makes a
caller read them. :func:`check_sampler_convergence` runs once per fit, at the
single seam where ``Fitter.run`` hands back every backend's result, so no
sampler carries its own copy of the test.

It reuses the diagnostics the package already has: split R-hat from
:mod:`tengri.analysis.diagnostics.autocorrelation` and Sokal's ESS from the same
module. It does not change any draw.

A run that passes the clear-failure test can still miss the usual quality bar: split
R-hat at or above :data:`RHAT_MAX`, bulk ESS at or below :data:`ESS_TOTAL_MIN`, or a
share of divergent draws above :data:`DIVERGENT_FRACTION_MAX`. That is reported once
with a :class:`UserWarning` and recorded under ``diagnostics["convergence_note"]``.

For SMC the bulk-ESS test is replaced by the particle ancestor ESS the sampler
already reports, because a resampled population is exchangeable and its
autocorrelation ESS reads close to the particle count whatever the population
is worth (see ``_smc_ancestor_ess``).
"""

from __future__ import annotations

import warnings

import numpy as np

from tengri.analysis.diagnostics.autocorrelation import (
    RHAT_MAX,
    chain_matrix,
    halve_chains,
    split_rhat,
)
from tengri.config.exceptions import warn_measured

#: Split R-hat above this marks a run that has not mixed at all: a clear failure,
#: reported with a RuntimeWarning. The usual quality bar is the tighter RHAT_MAX
#: from tengri.analysis.diagnostics.autocorrelation, reported with a UserWarning.
RHAT_WARN = 1.1

#: Bulk ESS, or SMC ancestor ESS, below this fraction of the draw (particle)
#: count marks a run whose draws carry little independent information.
ESS_FRACTION_WARN = 0.1

#: Share of NUTS draws whose trajectory hit the tree-depth cap above which the run is flagged.
#: Shared by the early check on the first block of a run and the post-run check.
TREE_DEPTH_SATURATION_WARN = 0.5

#: Bulk ESS, summed over the chains, at or below which a chain sampler misses the quality bar.
ESS_TOTAL_MIN = 400.0

#: Share of kept draws that ended in a divergence above which a run misses the usual quality
#: bar. A divergence marks a place the sampler could not follow, so draws are missing around it.
DIVERGENT_FRACTION_MAX = 0.01

#: Share of divergent draws above which the run is a clear failure. The same value as the
#: ``divergence_fail_pct`` tier of :mod:`tengri.analysis.plotting.convergence`.
DIVERGENT_FRACTION_WARN = 0.05

#: E-BFMI of the worst chain below which the run is flagged (Betancourt 2016, arXiv:1604.00695).
EBFMI_WARN = 0.3

#: The bar and the usual remedy, as the messages state them.
_BAR_TEXT = (
    f"R-hat below {RHAT_MAX}, ESS above {ESS_TOTAL_MIN:g}, "
    f"at most {DIVERGENT_FRACTION_MAX:.0%} divergent draws"
)
_REMEDY_TEXT = "A longer run (higher n_warmup and n_samples) may improve R-hat and ESS."

#: Backend key of the tempered SMC sampler, which uses the particle ESS.
_SMC_BACKEND = "mcmc_smc"


def _scalar_columns(posterior) -> dict[str, np.ndarray]:
    """Flat draw columns of the free parameters that move, one per element of a vector.

    Uses the column names of ``Posterior.rhat()``: ``name[i]`` for a vector parameter, and no
    column for the latent field ``psd_xi``.
    """
    from tengri.inference.posterior import _scalar_columns as element_columns

    free = posterior.free_names
    names = (
        list(posterior.samples) if free is None else [n for n in free if n in posterior.samples]
    )
    drawn = {n: a for n in names if (a := np.asarray(posterior.samples[n])).ndim}
    return {
        name: arr
        for name, arr in element_columns(drawn).items()
        if arr.size >= 4 and np.ptp(arr) != 0
    }


def _worst_rhat(
    columns: dict[str, np.ndarray], n_chains: int, *, exchangeable: bool = False
) -> tuple[float, str] | None:
    """Largest split R-hat over the columns, with its parameter name.

    Each chain is halved, so chains that drift together do not pass. ``exchangeable`` compares
    several particle populations whole: resampled particles have no time order.
    """
    worst = None
    for name, arr in columns.items():
        chains = np.atleast_2d(chain_matrix(arr, n_chains))
        whole = exchangeable and len(chains) > 1
        value = split_rhat(chains if whole else halve_chains(chains))
        if np.isfinite(value) and (worst is None or value > worst[0]):
            worst = (float(value), name)
    return worst


def _worst_ess(columns: dict[str, np.ndarray], n_chains: int) -> tuple[float, str, int] | None:
    """Smallest bulk ESS over the columns, with its name and draw count.

    The ESS of a column is the sum of its per-chain ESS (:func:`summed_chain_ess`), the same
    estimator the sampling driver judges a run by.
    """
    from tengri.inference.sampling.health import summed_chain_ess

    worst = None
    for name, arr in columns.items():
        value = summed_chain_ess(np.atleast_2d(chain_matrix(arr, n_chains)), name)
        if np.isfinite(value) and (worst is None or value < worst[0]):
            worst = (value, name, int(arr.size))
    return worst


def rhat_problem(value: float, name: str) -> str | None:
    """Describe a split R-hat above :data:`RHAT_WARN`, or None when it is within it."""
    if value > RHAT_WARN:
        return f"R-hat {value:.3f} for '{name}' (above {RHAT_WARN})"
    return None


def ess_problem(value: float, name: str, n_draws: int) -> str | None:
    """Describe a bulk ESS below :data:`ESS_FRACTION_WARN` of ``n_draws``, or None."""
    if value < ESS_FRACTION_WARN * n_draws:
        return f"ESS {value:.1f} for '{name}' of {n_draws} draws (below {ESS_FRACTION_WARN:.0%})"
    return None


def tree_depth_problem(frac_max_depth: float) -> str | None:
    """Describe NUTS trees saturated at the depth cap, or None when within the threshold."""
    if frac_max_depth > TREE_DEPTH_SATURATION_WARN:
        return (
            f"tree depth at the cap on {frac_max_depth:.0%} of draws (above "
            f"{TREE_DEPTH_SATURATION_WARN:.0%}; the step size is too small for the posterior)"
        )
    return None


_DIVERGENCE_REMEDY = "reparametrize the model or tighten its priors, or raise target_accept_rate"


def divergence_problem(fraction: float) -> str | None:
    """Describe a divergent share of the kept draws above :data:`DIVERGENT_FRACTION_WARN`."""
    if fraction <= DIVERGENT_FRACTION_WARN:
        return None
    # A NaN share fails the comparison above and is reported, never read as a clean run.
    return (
        f"{fraction:.1%} of draws ended in a divergence (above {DIVERGENT_FRACTION_WARN:.0%}): "
        "the sampler could not follow the posterior, so do not trust its tails; "
        f"{_DIVERGENCE_REMEDY}"
    )


def divergence_note(fraction: float) -> str | None:
    """Describe a divergent share between the quality bar and the clear-failure threshold."""
    if not DIVERGENT_FRACTION_MAX < fraction <= DIVERGENT_FRACTION_WARN:
        return None
    return (
        f"{fraction:.1%} of draws ended in a divergence (above {DIVERGENT_FRACTION_MAX:.0%}): "
        f"the tails of the posterior may be cut short; {_DIVERGENCE_REMEDY}"
    )


def ebfmi_problem(ebfmi_per_chain) -> str | None:
    """Describe a chain whose E-BFMI is below :data:`EBFMI_WARN` or is not finite."""
    values = np.asarray(ebfmi_per_chain, dtype=float).ravel()
    if values.size == 0 or np.all(values >= EBFMI_WARN):
        return None
    # np.min keeps a NaN, so a chain whose E-BFMI could not be computed is the worst one.
    return (
        f"E-BFMI {float(np.min(values)):.2f} in the worst chain (below {EBFMI_WARN}): the chains "
        "cross the posterior too slowly to reach its tails, so do not trust tail summaries; "
        "reparametrize the model or tighten its priors"
    )


def smc_ess_problem(diagnostics: dict) -> str | None:
    """Describe the SMC particle-ESS failure, or None when the population is healthy."""
    ancestor = diagnostics.get("min_ancestor_ess")
    n_particles = diagnostics.get("n_particles")
    if ancestor is None or not n_particles:
        return None
    if float(ancestor) < ESS_FRACTION_WARN * float(n_particles):
        return (
            f"particle ESS {float(ancestor):.1f} of {int(n_particles)} particles "
            f"(below {ESS_FRACTION_WARN:.0%})"
        )
    return None


def _problems(posterior, backend: str) -> tuple[list[str], list[str], float | None]:
    """Strong failures and quality-bar phrases for this run, as short phrases.

    Each estimator is computed once. The first list holds the clear failures behind the
    RuntimeWarning; the second holds the mild quality-bar phrases behind the UserWarning,
    used only when the first list is empty. The strong half keeps its results identical.
    """
    diagnostics = posterior.diagnostics or {}
    n_chains = max(int(diagnostics.get("n_chains", 1)), 1)
    from tengri.inference.sampling.health import nonfinite_problems

    columns = _scalar_columns(posterior)
    strong = []
    # A column with a non-finite draw is named and judged by no estimator that would drop it.
    for name in [n for n, arr in columns.items() if not np.all(np.isfinite(arr))]:
        strong += nonfinite_problems(columns.pop(name)[None, :, None], [name])[1]

    smc = backend == _SMC_BACKEND
    worst_rhat = _worst_rhat(columns, n_chains, exchangeable=smc) if columns else None
    worst_ess = None
    if worst_rhat is not None and (problem := rhat_problem(*worst_rhat)):
        strong.append(problem)

    if smc:
        smc_problem = smc_ess_problem(diagnostics)
        if smc_problem is not None:
            strong.append(smc_problem)
    elif columns:
        worst_ess = _worst_ess(columns, n_chains)
        if worst_ess is not None and (problem := ess_problem(*worst_ess)):
            strong.append(problem)
    if diagnostics.get("frac_max_depth") is not None and (
        problem := tree_depth_problem(float(diagnostics["frac_max_depth"]))
    ):
        strong.append(problem)

    mild = []
    if not smc and columns:
        mild = quality_bar_problems(worst_rhat, None if worst_ess is None else worst_ess[:2])
    return strong, mild, None if worst_rhat is None else worst_rhat[0]


def quality_bar_problems(rhat=None, ess=None) -> list[str]:
    """Short phrases for the R-hat and ESS bars a chain-sampler run misses.

    Parameters
    ----------
    rhat : tuple of (float, str), optional
        Largest split R-hat [dimensionless] and its parameter.
    ess : tuple of (float, str), optional
        Smallest bulk ESS [draws] and its parameter.

    Returns
    -------
    list of str
        Empty when every given quantity meets the bar.
    """
    found = []
    if rhat is not None and rhat[0] >= RHAT_MAX:
        found.append(f"R-hat {rhat[0]:.3f} for '{rhat[1]}'")
    if ess is not None and ess[0] <= ESS_TOTAL_MIN:
        found.append(f"ESS {ess[0]:.0f} for '{ess[1]}'")
    return found


def record_quality_note(record: dict, divergence: str | None = None) -> str | None:
    """Quality-bar text of a ``chain_diagnostics`` record, or None when it meets the bar.

    ``divergence`` is the note of :func:`geometry_problems`, added to the R-hat and ESS phrases.
    """

    def worst(key):
        return (record[key], record[f"{key}_param"]) if key in record else None

    found = quality_bar_problems(worst("rhat_max"), worst("ess_bulk_min"))
    return "; ".join([*found, divergence] if divergence else found) or None


def quality_message(label: str, note: str) -> str:
    """Return the warning text of a run that only misses the usual quality bar."""
    return f"{label}: the run misses the usual quality bar ({_BAR_TEXT}): {note}. {_REMEDY_TEXT}"


def geometry_problems(
    divergent_fraction=None, ebfmi_per_chain=None
) -> tuple[list[str], str | None]:
    """Divergence and E-BFMI verdicts of a run, which running longer does not cure.

    Parameters
    ----------
    divergent_fraction : float, optional
        Share of the kept draws that ended in a divergence [dimensionless].
    ebfmi_per_chain : array_like, shape (n_chains,), optional
        E-BFMI of each chain [dimensionless].

    Returns
    -------
    problems : list of str
        Clear failures: a share above :data:`DIVERGENT_FRACTION_WARN`, an E-BFMI below
        :data:`EBFMI_WARN`.
    note : str or None
        The divergent share when it only misses the quality bar
        (:data:`DIVERGENT_FRACTION_MAX`); never set together with the divergence failure.
    """
    problems, note = [], None
    if divergent_fraction is not None:
        note = divergence_note(divergent_fraction)
        if problem := divergence_problem(divergent_fraction):
            problems.append(problem)
    if ebfmi_per_chain is not None and (problem := ebfmi_problem(ebfmi_per_chain)):
        problems.append(problem)
    return problems, note


def warn_catalog_quality(
    posteriors,
    *,
    backend: str,
    refusals=None,
    details: str = "Each galaxy's diagnostics['convergence_note'] has its own values.",
    stacklevel: int = 3,
) -> None:
    """Warn once for a whole catalog fit when galaxies miss the usual quality bar.

    Parameters
    ----------
    posteriors : list of Posterior
        The fitted galaxies; each one's diagnostics hold its ``"convergence_note"``.
    backend : str
        Name of the sampler, for the message.
    refusals : dict, optional
        Catalog index of every galaxy that was not fitted, and so has no posterior.
    details : str
        Last sentence of the message: where the caller finds the values per galaxy.
    stacklevel : int
        As in :func:`warnings.warn`, counted from this function.

    Notes
    -----
    Counts the galaxies with a clear failure too, and names the one with the largest
    R-hat. Silent when every miss is a clear failure, which has its own warning.
    """
    refused = refusals or {}
    n_galaxies = len(posteriors) + len(refused)
    kept = [i for i in range(n_galaxies) if i not in refused]
    notes, misses = 0, []
    for index, posterior in zip(kept, posteriors, strict=True):
        diagnostics = posterior.diagnostics or {}
        note = diagnostics.get("convergence_note")
        problems = diagnostics.get("convergence_problems", ())
        # A saved file gives the list back as its text.
        problems = problems.strip("[]") if isinstance(problems, str) else "; ".join(problems)
        failure = diagnostics.get("convergence_warning") or problems
        notes += note is not None
        if note or failure:
            misses.append((diagnostics.get("rhat_max") or 0.0, index, note or failure))
    if not notes:
        return
    _, index, text = max(misses)
    warnings.warn(
        f"{backend}: {len(misses)} of {n_galaxies} galaxies miss the usual quality bar "
        f"({_BAR_TEXT}). Worst R-hat: galaxy {index}, {text}. {_REMEDY_TEXT} {details}",
        UserWarning,
        stacklevel=stacklevel,
    )


def _divergent_share(diagnostics: dict) -> float | None:
    """Share of the kept draws that diverged, or None when the backend reports none."""
    mask = diagnostics.get("divergent_mask")
    if mask is not None and np.size(mask):
        return float(np.mean(np.asarray(mask, bool)))
    # Low-rank NUTS and ChEES record the count alone.
    if diagnostics.get("n_divergent") is None or not diagnostics.get("n_samples"):
        return None
    from tengri.inference.backends.mcmc._shared import total_draws

    n_total = total_draws(diagnostics, n_samples=diagnostics["n_samples"])
    return float(diagnostics["n_divergent"]) / n_total


def check_sampler_convergence(posterior, *, backend: str, warn_quality: bool = True):
    """Warn once when a finished MCMC or SMC run is not supported by its draws.

    A clear failure (split R-hat above :data:`RHAT_WARN`, bulk ESS below
    :data:`ESS_FRACTION_WARN` of the draws, saturated trees, non-finite draws, more than
    :data:`DIVERGENT_FRACTION_WARN` divergent draws, a chain's E-BFMI below
    :data:`EBFMI_WARN`, or a degenerate SMC population) emits one :class:`RuntimeWarning`
    naming the backend and the worst parameter. The text is recorded in
    ``posterior.diagnostics`` under ``"convergence_warning"``, which is ``None`` otherwise.

    A run without a clear failure that misses the usual quality bar (split R-hat at or
    above :data:`RHAT_MAX`, bulk ESS at or below :data:`ESS_TOTAL_MIN`, or a share of
    divergent draws above :data:`DIVERGENT_FRACTION_MAX`) emits one :class:`UserWarning`
    instead. Its text is recorded under ``"convergence_note"``, which is absent otherwise.
    The sampling itself is not touched.

    Parameters
    ----------
    posterior : Posterior
        The result of a sampler run. A result without samples is returned as is.
    backend : str
        Registry key of the backend that produced it, such as ``"mcmc_ghmc"``.
    warn_quality : bool
        False records the quality-bar text without warning, for a catalog fit that
        reports all its galaxies at once (:func:`warn_catalog_quality`).

    Returns
    -------
    Posterior
        The same object, with ``diagnostics["convergence_warning"]`` and
        ``diagnostics["convergence_note"]``, the latter only when there is a note.
    """
    if posterior.samples is None:
        return posterior

    strong, mild, rhat_max = _problems(posterior, backend)
    diagnostics = posterior.diagnostics or {}
    geometry, divergence = geometry_problems(
        _divergent_share(diagnostics), diagnostics.get("ebfmi_per_chain")
    )
    divergence = [divergence] if divergence else []
    message = None
    note = None
    if strong or geometry:
        # One warning per run: a divergent share that only misses the bar rides along.
        message = (
            f"{backend}: the run does not support its posterior summaries: "
            f"{'; '.join(strong + geometry + divergence)}."
        )
        if strong:
            message += (
                " The draws have not mixed or carry too little "
                "information. Run longer or with more warmup, or use a sampler that mixes "
                "for this model (mcmc_nuts for a low-dimensional target)."
            )
        warnings.warn(message, RuntimeWarning, stacklevel=3)
    elif mild or divergence:
        note = "; ".join(mild + divergence)
        if warn_quality:
            warnings.warn(quality_message(backend, note), UserWarning, stacklevel=3)

    posterior.diagnostics = {
        **({} if rhat_max is None else {"rhat_max": rhat_max}),
        **diagnostics,
        "convergence_warning": message,
        # Left out when there is none: ``save`` reports a None entry as lost.
        **({} if note is None else {"convergence_note": note}),
    }
    return posterior


def check_student_t_mode(fitter, posterior):
    """Warn once when a Student-t marginal of a finished fit may not have reached its best mode.

    Not an entry of :func:`check_sampler_convergence`: that one reads the draws of a chain
    sampler, while this one applies to every backend (MAP and variational fits too) and needs
    the fitter's data term. The marginal is evaluated once more, eagerly, at the posterior's
    point estimate; no draw is touched.

    A warning is emitted when the weights of the iteratively reweighted mode still move by
    more than ``WEIGHT_CHANGE_WARN``, when the two starting points reach marginals more than
    ``START_GAP_WARN`` nats apart, or when the ratio of nuisance columns to data reaches
    ``RELIABLE_COLUMN_RATIO``. The measured values are recorded in ``posterior.diagnostics`` under
    ``student_t_weight_change``, ``student_t_start_gap`` and ``student_t_column_ratio``.

    Parameters
    ----------
    fitter : Fitter
        The fitter that produced ``posterior``.
    posterior : Posterior
        The result; returned unchanged apart from ``diagnostics``.

    Returns
    -------
    Posterior
        The same object. Without a Student-t marginal nothing is recorded.
    """
    from tengri.inference.loss_functions import build_data_term_for_fitter
    from tengri.observation.linear_marginal import (
        RELIABLE_COLUMN_RATIO,
        START_GAP_WARN,
        WEIGHT_CHANGE_WARN,
    )
    from tengri.observation.noise import uses_student_t

    marginalized = getattr(fitter, "_calibration_marginalize", False) or getattr(
        fitter, "_eline_marginalize", False
    )
    if not (marginalized and uses_student_t(fitter.spec)) or not posterior.params:
        return posterior
    params = {
        name: posterior.params[name] for name in fitter._free_names if name in posterior.params
    }
    params.update(fitter._fixed_values)
    params = fitter.spec.resolve_mirrors(params)
    report = build_data_term_for_fitter(fitter).mode_report(params, fitter._data_args)
    if report is None:
        return posterior

    ratio = report["n_columns"] / max(report["n_data"], 1.0)
    found = []
    if report["weight_change"] > WEIGHT_CHANGE_WARN:
        found.append(f"the weights still change by {report['weight_change']:.1e}")
    if report["start_gap"] > START_GAP_WARN:
        found.append(f"two starting points reach marginals {report['start_gap']:.2f} nat apart")
    if ratio >= RELIABLE_COLUMN_RATIO:
        found.append(
            f"{report['n_columns']} nuisance columns for {report['n_data']:.0f} data "
            f"(ratio {ratio:.2f}, at or above {RELIABLE_COLUMN_RATIO})"
        )
    if found:
        warn_measured(
            "Student-t marginal over the nuisance coefficients: "
            + "; ".join(found)
            + ". Its posterior can have several modes and the reported one may not be the "
            "global one; compare with Gaussian noise or fewer nuisance columns.",
            RuntimeWarning,
            stacklevel=3,
            weight_change=report["weight_change"],
            start_gap=report["start_gap"],
            column_ratio=ratio,
        )
    posterior.diagnostics = {
        **(posterior.diagnostics or {}),
        "student_t_weight_change": report["weight_change"],
        "student_t_start_gap": report["start_gap"],
        "student_t_column_ratio": ratio,
    }
    return posterior

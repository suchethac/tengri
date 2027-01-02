# SPDX-License-Identifier: BSD-3-Clause
"""SFH model registry and composition engine.

Provides a registry of parametric SFH models that can be composed
via ``mean_sfh_type`` lists. Three composition types are supported:

- **additive**: smooth models summed together (tsnorm, snorm, norm, ...).
- **mixture**: mass-fraction mixing with smooth component (burst).
- **modulator**: multiplicative GP field modulation (field).

Usage
-----
Single model::

    fn, params, param_map, settings = resolve_sfh("tsnorm")

Composed models::

    fn, params, param_map, settings = resolve_sfh(["tsnorm", "burst", "field"])

The returned ``fn`` is a pure JAX closure that can be JIT-compiled.

References
----------

- Bellstedt+2020 (arXiv:2005.11917): snorm, tsnorm.
- Robotham+2020 (arXiv:2002.06980): snorm_burst, tsnorm_burst (ProSpect).
- Carnall+2018: DPL.
- Zacharegkas+2025 (arXiv:2506.19919): triweight burst.
- Conroy+2009 (FSPS), Carnall+2018 (Bagpipes): declining_exp, trunc_exp.
- Suess+2022 (ApJ 935, 146): psb_suess2022, psb_flex.

"""

from __future__ import annotations

import functools
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, NamedTuple

import jax.numpy as jnp
import numpy as np

from tengri.components.stellar.sfh._age_tau_rosenblatt import age_tau_group_transform
from tengri.components.stellar.sfh.dense_basis import dense_basis_latent, dense_basis_pure_latent
from tengri.components.stellar.sfh.gp_sfh import (
    compute_sqrt_power_drw,
    drw_innovations_gp_from_xi,
    gp_from_xi,
    make_log_age_grid,
)
from tengri.components.stellar.sfh.mean_sfh import (
    AGEMAX_YR,
    buat08,
    constant,
    constant_then_exponential,
    declining_exponential,
    delayed_bq,
    delayed_exponential,
    dpl,
    dpl_lookback,
    exponential,
    formed_mass,
    gaussian_burst,
    lnorm,
    norm,
    periodic,
    psb_wild2020,
    psi_from_specific_sfr,
    sfh2exp,
    sfhdelayed,
    snorm,
    snorm_burst,
    snorm_trunc_burst,
    splice_current_episode,
    top_hat,
    triweight_burst,
    trunc_exp,
    tsnorm,
)
from tengri.components.stellar.sfh.nonparametric import (
    CFLEX_DEFAULT_ANCHOR_GYR,
    DEFAULT_BIN_EDGES_GYR,
    PSB_FLEX_DEFAULT_N_FIXED,
    continuity,
    continuity_flex,
    dirichlet,
    psb_continuity_flex,
    sfh_bin_edges_yr,
)
from tengri.components.stellar.sfh.psd_models import drw_variance
from tengri.components.stellar.sfh.young_fraction import (
    continuity_young_fraction,
    flat_young_fractions,
)
from tengri.config.exceptions import ConfigError
from tengri.parameters.group_transforms import all_latent_names, register_group_transform
from tengri.parameters.priors import Distribution, Fixed, StudentT, Uniform
from tengri.utils.cosmology import age_at_z0_host

# Age of the universe today [Gyr], from the default cosmology: never a
# literal. Used as the prior upper bound and default for the dpl/lnorm
# formation anchors ``sfh_*_age_gyr`` (cosmic time available for star
# formation = lookback of formation at the Big Bang). Per-fit, users
# override this with ``cosmology.age_at_z(z)`` at the source redshift.
_AGE_UNIV_GYR = round(age_at_z0_host(), 3)

#: Unrounded age of the universe at z=0 [Gyr]: the divisor of every ``*_frac``
#: timing parameter (#2748). ``_AGE_UNIV_GYR`` is rounded, so it is not used.
_AGE_UNIV_GYR_EXACT = float(age_at_z0_host())

#: Lower bound of the delayed_bq main age [Gyr]; defined with its family below.
_DELAYED_BQ_AGE_MAIN_FLOOR_GYR = 0.5

#: Default prior bounds on every SFH family's ``log_total_mass`` [log10 Msun]. The upper
#: edge was 12.5 until 2026-12-14 (owner: "Raise mass prior"): a mock drawn at 12.23 put
#: half its posterior within 2 % of that edge, sampled or profiled alike (#3869). 13.0
#: covers the most massive galaxies and keeps the bounded support mass profiling needs.
LOG_TOTAL_MASS_PRIOR_RANGE = (7.0, 13.0)


def _log_total_mass_prior() -> Uniform:
    """A fresh default ``log_total_mass`` prior (one definition for every SFH family)."""
    lo, hi = LOG_TOTAL_MASS_PRIOR_RANGE
    return Uniform(lo, hi, default=10.0)


#: Ceiling of the ``tlast_gyr`` prior [Gyr] (Suess+2022 Table 3), and therefore
#: the floor of the ``tflex_gyr`` prior on both post-starburst entries: the two
#: priors must not overlap or their joint support contains ladders whose
#: flexible zone has negative width. Shared with the fraction priors below.
_PSB_TLAST_CEIL_GYR = 1.0
_PSB_TFLEX_FLOOR_GYR = _PSB_TLAST_CEIL_GYR


def _age_frac(gyr):
    """Fraction of the age of the universe at z=0 for an absolute Gyr timing (#2748).

    The value divides by the unrounded age and is capped at 1. ``_AGE_UNIV_GYR``
    (the rounded age) and anything older map to exactly 1.0.
    """
    return 1.0 if gyr >= _AGE_UNIV_GYR else gyr / _AGE_UNIV_GYR_EXACT


def _age_frac_prior(lo_gyr, hi_gyr, default_gyr=None):
    """Uniform prior on a ``*_frac`` timing from the absolute Gyr bounds it replaces (#2748)."""
    default = None if default_gyr is None else _age_frac(default_gyr)
    return Uniform(_age_frac(lo_gyr), _age_frac(hi_gyr), default=default)


def _latent_param_defs(transform):
    """Registry ``ParamDef`` entries of a group transform's latents (Uniform(0, 1), #4299)."""
    return {
        name: ParamDef(
            f"latent of the {transform.name} group transform",
            _always_true,
            "",
            Uniform(0.0, 1.0, default=0.5),
        )
        for name in transform.latent_names
    }


def _latent_map_entries(transform):
    """``internal_param_map`` entries of a transform's latents; kernels never read them."""
    return {name: (name, 1.0, 0.0) for name in transform.latent_names}


# Prior of ``sfh_declining_exp_tau_gyr`` [Gyr]; the latent map reads its bounds (#3871).
_DECLINING_EXP_TAU_PRIOR = Uniform(0.1, 10.0, default=2.0)

#: Free priors of the ``*_frac`` timing parameters, keyed by public name. Each is
#: the absolute-Gyr prior of its ``*_gyr`` twin divided by the unrounded age of
#: the universe and capped at 1. ``all_params: FREE`` does not free these; a
#: fraction is freed by an explicit Uniform on it.
_AGE_FRAC_PRIORS = {
    "sfh_dpl_age_frac": _age_frac_prior(0.5, _AGE_UNIV_GYR, _AGE_UNIV_GYR),
    "sfh_dpl_lookback_age_frac": _age_frac_prior(0.5, _AGE_UNIV_GYR, _AGE_UNIV_GYR),
    "sfh_lnorm_age_frac": _age_frac_prior(0.5, _AGE_UNIV_GYR, _AGE_UNIV_GYR),
    "sfh_const_start_frac": _age_frac_prior(0.01, _AGE_UNIV_GYR, AGEMAX_YR / 1e9),
    "sfh_exp_start_frac": _age_frac_prior(0.5, _AGE_UNIV_GYR, 5.0),
    "sfh_dexp_start_frac": _age_frac_prior(0.5, _AGE_UNIV_GYR, 5.0),
    "sfh_declining_exp_age_frac": _age_frac_prior(0.5, 13.0, 5.0),
    "sfh_trunc_exp_age_frac": _age_frac_prior(0.5, 13.0, 5.0),
    "sfh_delayed_age_frac": _age_frac_prior(0.5, 13.0, 5.0),
    "sfh_cexp_age_frac": _age_frac_prior(0.5, 13.0, 5.0),
    "sfh_sfh2exp_age_frac": _age_frac_prior(0.5, 13.0, 5.0),
    "sfh_delayed_bq_age_main_frac": _age_frac_prior(_DELAYED_BQ_AGE_MAIN_FLOOR_GYR, 13.0, 5.0),
    "sfh_periodic_age_frac": _age_frac_prior(0.5, 13.0, 5.0),
    "sfh_psb_age_frac": _age_frac_prior(0.5, 13.0, 5.0),
    "sfh_tsnorm_peak_lbt_frac": _age_frac_prior(0.5, 12.0, 5.0),
    "sfh_snorm_peak_lbt_frac": _age_frac_prior(0.5, 12.0, 5.0),
    "sfh_snorm_burst_peak_lbt_frac": _age_frac_prior(0.5, 12.0, 5.0),
    "sfh_tsnorm_burst_peak_lbt_frac": _age_frac_prior(0.5, 12.0, 5.0),
    "sfh_norm_peak_lbt_frac": _age_frac_prior(0.5, 12.0, 5.0),
    "sfh_psb2022_tlast_frac": _age_frac_prior(0.01, _PSB_TLAST_CEIL_GYR, 0.1),
    "sfh_psb2022_tflex_frac": _age_frac_prior(_PSB_TFLEX_FLOOR_GYR, 5.0, 2.0),
    "sfh_psb_flex_tlast_frac": _age_frac_prior(0.01, _PSB_TLAST_CEIL_GYR, 0.2),
    "sfh_psb_flex_tflex_frac": _age_frac_prior(_PSB_TFLEX_FLOOR_GYR, 5.0, 2.0),
}

# ── Data structures ───────────────────────────────────────────────


@dataclass(frozen=True)
class SFHRegistryEntry:
    """Registry entry for an SFH model with optional metadata.

    Attributes
    ----------
    callable : Callable
        The pure JAX SFH function.
    citation : str
        Optional academic citation. Default empty string.
    status : str
        Model status: "production", "experimental", "demo", or "deprecated".
        Default "production".
    short_doc : str
        Optional one-line description. Default empty string.
    doc : str
        Optional longer description (equations, bookkeeping, cross-code notes),
        shown by ``tengri.describe``. Default empty string.

    Notes
    -----
    **JIT-compatible**: no, dataclass for registry initialization.

    """

    callable: Callable
    citation: str = ""
    status: str = "production"
    short_doc: str = ""
    doc: str = ""

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Forward calls to the wrapped callable."""
        return object.__getattribute__(self, "callable")(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        """Forward attribute access to wrapped callable (SFHModelSpec)."""
        callable_obj = object.__getattribute__(self, "callable")
        return getattr(callable_obj, name)


class ParamDef(NamedTuple):
    """Definition of a single fittable SFH parameter.

    Attributes
    ----------
    description : str
        Human-readable description.
    bound_check : callable
        Function(lo, hi) -> bool for physical bound validation.
    bound_error : str
        Error message when bound check fails.
    default : Distribution
        Default prior distribution: what the parameter resolves to when
        nothing asks for it to be free. Usually ``Fixed``.
    free_prior : Distribution or None, optional
        The admissible range ``all_params: FREE`` expands to. ``None`` means
        the parameter is not freeable by the wildcard and ``FREE`` falls back
        to ``default``.

        This mirrors :class:`~tengri.protocols.component.ParamDeclaration`'s
        field of the same name. Without it an SFH parameter could not be
        declared freeable at all: the component ``_params.py`` path carries a
        ``free_prior`` and this registry did not, so every ``sfh_*`` entry
        reached :func:`~tengri.parameters.registry.registry` with ``None`` no
        matter what it declared (#887).

    Notes
    -----
    **JIT-compatible**: no; Python dataclass for registry initialization.

    gyr_twin : str, optional
        For a fractional timing parameter (#2748), the absolute-Gyr parameter it
        replaces: the fraction's value times the age of the universe at the
        galaxy's redshift is then that Gyr value. Read by
        :func:`~tengri.parameters.timing.timing_frac_params`. Default ``None``.
    """

    description: str
    bound_check: object  # Callable[[float, float], bool]
    bound_error: str
    default: Distribution
    free_prior: Distribution | None = None
    gyr_twin: str | None = None


class SFHModelSpec(NamedTuple):
    """Specification of a registered SFH model.

    Attributes
    ----------
    name : str
        Model name (e.g., "tsnorm", "dpl", "burst", "field").
    fn : callable
        Pure JAX function: fn(t_lookback, **internal_params) -> SFR.
    params : dict[str, ParamDef]
        Fittable parameters: public_name -> ParamDef.
    settings : dict[str, Any]
        Non-fittable settings with defaults (e.g., ngrid for field).
    internal_param_map : dict[str, tuple[str, float, float]]
        public_name -> (internal_name, scale, offset).
        Conversion: internal = public * scale + offset.
    composition_type : str
        "additive", "mixture", "modulator", or "current".
    smooth_base : str or None, optional
        The additive member this model needs beside it to stand alone in a
        composition. A current episode is spliced over a smooth history, so it
        declares one here (``"delayed"``). The registry sweep, the menus and
        the build hint all read this declaration. ``None`` (default) means the
        model needs no base.

    Notes
    -----
    **JIT-compatible**: no; Python dataclass for registry initialization.

    """

    name: str
    fn: object  # Callable
    params: dict[str, ParamDef]
    settings: dict[str, Any]
    internal_param_map: dict[str, tuple[str, float, float]]
    composition_type: str
    smooth_base: str | None = None


# ── Registries ────────────────────────────────────────────────────

#: Every registered mean-SFH family, keyed by the ``sfh={'type': ...}`` name
#: (``'dpl'``, ``'tsnorm'``, ``'delayed_tau'``, ``'field'``, …). Values are the
#: :class:`SFHSpec` entries that :func:`resolve_sfh` dispatches on and that
#: ``tengri.builders.sfh.*`` is generated from. Populated at import time by
#: :func:`register_sfh`; treat it as read-only.
SFH_REGISTRY: dict[str, Any] = {}

#: SFH names present in :data:`SFH_REGISTRY` but NOT yet validated against the
#: DSPS forward path (the ``_SUPPORTED_SFH`` allowlist in
#: ``components/stellar/component.py``). The public grammar
#: (``parameters.groups._valid_sfh_types``) and the auto-generated
#: ``tengri.builders.sfh.*`` factories exclude these, so the advertised set
#: matches what actually forward-models: otherwise ``SEDModel.build`` succeeds
#: and ``predict`` then raises ``NotImplementedError``. Promote a name out of
#: this set once it is added to ``_SUPPORTED_SFH`` and crossvalidated.
UNVALIDATED_SFH_TYPES: frozenset[str] = frozenset(
    {
        "gaussian_burst",
        "prospector_beta",
        "psb_wild2020",
        "top_hat",
        # Registered but absent from the stellar component's runtime
        # _SUPPORTED_SFH allowlist (components/stellar/component.py);
        # without an entry here they build fine and then die at the first
        # predict with NotImplementedError. Keep the two gates in sync
        # until they share one source of truth.
        "constant_then_exponential",
        "db",
        "dbp",
    }
)

#: Stochastic-field PSD models, keyed by the ``sfh={'psd': ...}`` name. Values
#: are the ``sqrt_power(omega, ...)`` callables the Gaussian-process field
#: draws its amplitude operator from. ``'drw'`` (damped random walk) is the
#: only entry today.
FIELD_MODEL_REGISTRY: dict[str, object] = {
    "drw": compute_sqrt_power_drw,
}

_always_true = lambda lo, hi: True  # noqa: E731
_lo_positive = lambda lo, hi: lo > 0  # noqa: E731
_lo_nonneg = lambda lo, hi: lo >= 0  # noqa: E731


def _register(
    spec: SFHModelSpec,
    citation: str = "",
    status: str = "production",
    short_doc: str = "",
    doc: str = "",
) -> None:
    """Register an SFH model spec in the global registry.

    Parameters
    ----------
    spec : SFHModelSpec
        Model specification to register.
    citation : str, optional
        Academic citation for the model. Default empty string.
    status : str, optional
        Model status ("production", "experimental", "demo", "deprecated").
        Default "production".
    short_doc : str, optional
        One-line description. Default empty string.
    doc : str, optional
        Longer description shown by ``tengri.describe``. Default empty string.

    Returns
    -------
    None

    Notes
    -----
    **JIT-compatible**: no, mutates global registry dictionary during initialization.

    """
    entry = SFHRegistryEntry(
        callable=spec,
        citation=citation,
        status=status,
        short_doc=short_doc,
        doc=doc,
    )
    SFH_REGISTRY[spec.name] = entry


# ── Register smooth (additive) models ─────────────────────────────

# --- tsnorm (truncated skew-normal), canonical: truncated_skewnormal_sfh ---
_tsnorm_spec = SFHModelSpec(
    name="tsnorm",
    fn=tsnorm,
    params={
        "sfh_tsnorm_log_total_mass": ParamDef(
            "log10 total stellar mass formed [Msun]",
            _always_true,
            "",
            _log_total_mass_prior(),
        ),
        "sfh_tsnorm_peak_lbt_gyr": ParamDef(
            "Peak lookback time (Gyr)",
            _lo_positive,
            "must have lo > 0",
            Fixed(5.0),
        ),
        "sfh_tsnorm_peak_lbt_frac": ParamDef(
            "Peak lookback time as a fraction of age(z)",
            _lo_positive,
            "must have lo > 0",
            _AGE_FRAC_PRIORS["sfh_tsnorm_peak_lbt_frac"],
            gyr_twin="sfh_tsnorm_peak_lbt_gyr",
        ),
        "sfh_tsnorm_width_gyr": ParamDef(
            "Gaussian width (Gyr)",
            _lo_positive,
            "must have lo > 0",
            Uniform(0.2, 5.0, default=1.0),
        ),
        "sfh_tsnorm_skew": ParamDef("Skewness", _always_true, "", Uniform(-1.0, 1.0, default=0.0)),
        "sfh_tsnorm_trunc": ParamDef(
            "Truncation sharpness",
            _lo_positive,
            "must have lo > 0",
            Uniform(1.0, 10.0, default=2.0),
        ),
    },
    settings={},
    internal_param_map={
        "sfh_tsnorm_log_total_mass": ("log_total_mass", 1.0, 0.0),
        "sfh_tsnorm_peak_lbt_gyr": ("peak_lbt", 1e9, 0.0),
        "sfh_tsnorm_peak_lbt_frac": ("sfh_tsnorm_peak_lbt_frac", 1.0, 0.0),
        "sfh_tsnorm_width_gyr": ("width", 1e9, 0.0),
        "sfh_tsnorm_skew": ("skew", 1.0, 0.0),
        "sfh_tsnorm_trunc": ("trunc", 1.0, 0.0),
    },
    composition_type="additive",
)
_register(
    _tsnorm_spec,
    citation="Bellstedt et al. 2020 (arXiv:2005.11917)",
    short_doc="Truncated skew-normal SFH (Bellstedt+2020)",
)

# --- snorm (skew-normal), canonical: skewnormal_sfh ---
_snorm_spec = SFHModelSpec(
    name="snorm",
    fn=snorm,
    params={
        "sfh_snorm_log_total_mass": ParamDef(
            "log10 total stellar mass formed [Msun]",
            _always_true,
            "",
            _log_total_mass_prior(),
        ),
        "sfh_snorm_peak_lbt_gyr": ParamDef(
            "Peak lookback time (Gyr)",
            _lo_positive,
            "must have lo > 0",
            Fixed(5.0),
        ),
        "sfh_snorm_peak_lbt_frac": ParamDef(
            "Peak lookback time as a fraction of age(z)",
            _lo_positive,
            "must have lo > 0",
            _AGE_FRAC_PRIORS["sfh_snorm_peak_lbt_frac"],
            gyr_twin="sfh_snorm_peak_lbt_gyr",
        ),
        "sfh_snorm_width_gyr": ParamDef(
            "Gaussian width (Gyr)",
            _lo_positive,
            "must have lo > 0",
            Uniform(0.2, 5.0, default=1.0),
        ),
        "sfh_snorm_skew": ParamDef("Skewness", _always_true, "", Uniform(-1.0, 1.0, default=0.0)),
    },
    settings={},
    internal_param_map={
        "sfh_snorm_log_total_mass": ("log_total_mass", 1.0, 0.0),
        "sfh_snorm_peak_lbt_gyr": ("peak_lbt", 1e9, 0.0),
        "sfh_snorm_peak_lbt_frac": ("sfh_snorm_peak_lbt_frac", 1.0, 0.0),
        "sfh_snorm_width_gyr": ("width", 1e9, 0.0),
        "sfh_snorm_skew": ("skew", 1.0, 0.0),
    },
    composition_type="additive",
)
_register(
    _snorm_spec,
    citation="Bellstedt et al. 2020 (arXiv:2005.11917)",
    short_doc="Skew-normal SFH (Bellstedt+2020)",
)
# --- snorm_burst (skew-normal + flat burst) ---
_snorm_burst_spec = SFHModelSpec(
    name="snorm_burst",
    fn=snorm_burst,
    params={
        "sfh_snorm_burst_log_total_mass": ParamDef(
            "log10 total stellar mass formed [Msun]",
            _always_true,
            "",
            _log_total_mass_prior(),
        ),
        "sfh_snorm_burst_peak_lbt_gyr": ParamDef(
            "Peak lookback time (Gyr)",
            _lo_positive,
            "must have lo > 0",
            Fixed(5.0),
        ),
        "sfh_snorm_burst_peak_lbt_frac": ParamDef(
            "Peak lookback time as a fraction of age(z)",
            _lo_positive,
            "must have lo > 0",
            _AGE_FRAC_PRIORS["sfh_snorm_burst_peak_lbt_frac"],
            gyr_twin="sfh_snorm_burst_peak_lbt_gyr",
        ),
        "sfh_snorm_burst_width_gyr": ParamDef(
            "Gaussian width (Gyr)",
            _lo_positive,
            "must have lo > 0",
            Uniform(0.2, 5.0, default=1.0),
        ),
        "sfh_snorm_burst_skew": ParamDef(
            "Skewness", _always_true, "", Uniform(-1.0, 1.0, default=0.0)
        ),
        # burst_sfr is dimensionless, not an absolute rate. snorm_burst adds
        # the flat burst plateau to the BARE skew-normal kernel -- whose peak
        # value is exactly 1 at age=peak_lbt regardless of width/skew, since
        # Y=0 there for any skew (see _skewed_gaussian_kernel) -- and only
        # THEN rescales the whole composite so its integral equals
        # 10**log_total_mass (_renormalize_to_mass). That renormalization
        # divides out any absolute scale, so burst_sfr is really the ratio of
        # the burst plateau's height to the smooth kernel's own unit peak, not
        # a Msun/yr rate. The claim this replaces ("it is an absolute rate in
        # Msun/yr") is true of ProSpect's own massfunc_snorm_burst
        # (Robotham et al. 2020) -- there ``mSFR``/``mburst`` are absolute,
        # un-rescaled Msun/yr amplitudes with no downstream mass
        # normalization -- but false of tengri's independent implementation,
        # which composes the identical functional form inside the
        # log_total_mass convention shared by every parametric SFH in this
        # module.
        #
        # free_prior=Uniform(0.0, 10.0) is calibrated on that composite by
        # numerical integration (trapezoid on a 20000-point log-spaced grid,
        # 1e5-1.4e10 yr), not asserted: at this model's own registry defaults
        # (width=1 Gyr, burst_age=0.1 Gyr, skew=0) burst_sfr=10 delivers ~29%
        # of the total formed mass in the burst (0.4% at burst_sfr=0.1); the
        # achievable fraction at burst_sfr=10 ranges from ~9% (width at its
        # declared max, 5 Gyr) to ~67% (width at its declared min, 0.2 Gyr) to
        # ~89% (burst_age at its declared max, 2 Gyr) across the rest of this
        # model's own declared free ranges -- comparable in order of magnitude
        # to the separate mixture-type ``burst`` compositor's own
        # ``log_fburst`` range (up to ~8% at its declared upper edge).
        "sfh_snorm_burst_burst_sfr": ParamDef(
            "Burst plateau amplitude relative to the smooth kernel's unit peak [dimensionless]",
            _lo_nonneg,
            "must have lo >= 0",
            Fixed(0.0),
            Uniform(0.0, 10.0, "Burst amplitude ratio", default=0.0),
        ),
        "sfh_snorm_burst_burst_age_gyr": ParamDef(
            "Burst lookback duration (Gyr)",
            _lo_positive,
            "must have lo > 0",
            Fixed(0.1),
            # A burst is short by definition -- beyond ~2 Gyr it is no longer a
            # burst but the underlying SFH -- and the lower end stays above zero
            # because the validator requires it and a zero-duration burst
            # carries no mass.
            Uniform(0.01, 2.0, "Burst duration", units="Gyr", default=0.1),
        ),
    },
    settings={},
    internal_param_map={
        "sfh_snorm_burst_log_total_mass": ("log_total_mass", 1.0, 0.0),
        "sfh_snorm_burst_peak_lbt_gyr": ("peak_lbt", 1e9, 0.0),
        "sfh_snorm_burst_peak_lbt_frac": ("sfh_snorm_burst_peak_lbt_frac", 1.0, 0.0),
        "sfh_snorm_burst_width_gyr": ("width", 1e9, 0.0),
        "sfh_snorm_burst_skew": ("skew", 1.0, 0.0),
        "sfh_snorm_burst_burst_sfr": ("burst_sfr", 1.0, 0.0),
        "sfh_snorm_burst_burst_age_gyr": ("burst_age", 1e9, 0.0),
    },
    composition_type="additive",
)
_register(
    _snorm_burst_spec,
    citation="Robotham et al. 2020 (arXiv:2002.06980) ProSpect",
    short_doc="Skew-normal + flat recent burst (ProSpect)",
)
# --- tsnorm_burst (truncated skew-normal + flat burst) ---
_tsnorm_burst_spec = SFHModelSpec(
    name="tsnorm_burst",
    fn=snorm_trunc_burst,
    params={
        "sfh_tsnorm_burst_log_total_mass": ParamDef(
            "log10 total stellar mass formed [Msun]",
            _always_true,
            "",
            _log_total_mass_prior(),
        ),
        "sfh_tsnorm_burst_peak_lbt_gyr": ParamDef(
            "Peak lookback time (Gyr)",
            _lo_positive,
            "must have lo > 0",
            Fixed(5.0),
        ),
        "sfh_tsnorm_burst_peak_lbt_frac": ParamDef(
            "Peak lookback time as a fraction of age(z)",
            _lo_positive,
            "must have lo > 0",
            _AGE_FRAC_PRIORS["sfh_tsnorm_burst_peak_lbt_frac"],
            gyr_twin="sfh_tsnorm_burst_peak_lbt_gyr",
        ),
        "sfh_tsnorm_burst_width_gyr": ParamDef(
            "Gaussian width (Gyr)",
            _lo_positive,
            "must have lo > 0",
            Uniform(0.2, 5.0, default=1.0),
        ),
        "sfh_tsnorm_burst_skew": ParamDef(
            "Skewness", _always_true, "", Uniform(-1.0, 1.0, default=0.0)
        ),
        "sfh_tsnorm_burst_trunc": ParamDef(
            "Truncation sharpness",
            _lo_positive,
            "must have lo > 0",
            Uniform(1.0, 10.0, default=2.0),
        ),
        # burst_sfr: same rationale as the snorm variant above -- the kernel
        # and _renormalize_to_mass are shared, and burst_shape itself is
        # identical (the truncation factor multiplies only the smooth kernel,
        # never the burst plateau). The truncation does shrink the smooth
        # kernel's own area (measured: ~2x smaller at this model's registry
        # defaults, peak_lbt=5 Gyr and width=1 Gyr, largely independent of
        # trunc's declared range since burst_age sits well inside the
        # trunc_factor~1 regime ahead of the peak), so the same burst_sfr
        # value delivers a somewhat LARGER burst mass fraction here than in
        # the untruncated snorm_burst. The same free_prior is kept for both
        # regardless -- one flat convention across the burst family rather
        # than a per-shape-dependent range -- and it remains conservative:
        # shrinking A_smooth only pushes the achievable mass fraction higher
        # within the family's already-documented span, never outside it.
        "sfh_tsnorm_burst_burst_sfr": ParamDef(
            "Burst plateau amplitude relative to the smooth kernel's unit peak [dimensionless]",
            _lo_nonneg,
            "must have lo >= 0",
            Fixed(0.0),
            Uniform(0.0, 10.0, "Burst amplitude ratio", default=0.0),
        ),
        "sfh_tsnorm_burst_burst_age_gyr": ParamDef(
            "Burst lookback duration (Gyr)",
            _lo_positive,
            "must have lo > 0",
            Fixed(0.1),
            Uniform(0.01, 2.0, "Burst duration", units="Gyr", default=0.1),
        ),
    },
    settings={},
    internal_param_map={
        "sfh_tsnorm_burst_log_total_mass": ("log_total_mass", 1.0, 0.0),
        "sfh_tsnorm_burst_peak_lbt_gyr": ("peak_lbt", 1e9, 0.0),
        "sfh_tsnorm_burst_peak_lbt_frac": ("sfh_tsnorm_burst_peak_lbt_frac", 1.0, 0.0),
        "sfh_tsnorm_burst_width_gyr": ("width", 1e9, 0.0),
        "sfh_tsnorm_burst_skew": ("skew", 1.0, 0.0),
        "sfh_tsnorm_burst_trunc": ("trunc", 1.0, 0.0),
        "sfh_tsnorm_burst_burst_sfr": ("burst_sfr", 1.0, 0.0),
        "sfh_tsnorm_burst_burst_age_gyr": ("burst_age", 1e9, 0.0),
    },
    composition_type="additive",
)
_register(
    _tsnorm_burst_spec,
    citation="Robotham et al. 2020 (arXiv:2002.06980) ProSpect",
    short_doc="Truncated skew-normal + flat burst (ProSpect)",
)
# --- norm (Gaussian) ---
_norm_spec = SFHModelSpec(
    name="norm",
    fn=norm,
    params={
        "sfh_norm_log_total_mass": ParamDef(
            "log10 total stellar mass formed [Msun]",
            _always_true,
            "",
            _log_total_mass_prior(),
        ),
        "sfh_norm_peak_lbt_gyr": ParamDef(
            "Peak lookback time (Gyr)",
            _lo_positive,
            "must have lo > 0",
            Fixed(5.0),
        ),
        "sfh_norm_peak_lbt_frac": ParamDef(
            "Peak lookback time as a fraction of age(z)",
            _lo_positive,
            "must have lo > 0",
            _AGE_FRAC_PRIORS["sfh_norm_peak_lbt_frac"],
            gyr_twin="sfh_norm_peak_lbt_gyr",
        ),
        "sfh_norm_width_gyr": ParamDef(
            "Gaussian width (Gyr)",
            _lo_positive,
            "must have lo > 0",
            Uniform(0.2, 5.0, default=1.0),
        ),
    },
    settings={},
    internal_param_map={
        "sfh_norm_log_total_mass": ("log_total_mass", 1.0, 0.0),
        "sfh_norm_peak_lbt_gyr": ("peak_lbt", 1e9, 0.0),
        "sfh_norm_peak_lbt_frac": ("sfh_norm_peak_lbt_frac", 1.0, 0.0),
        "sfh_norm_width_gyr": ("width", 1e9, 0.0),
    },
    composition_type="additive",
)
_register(_norm_spec, short_doc="Gaussian SFH")

# --- lnorm (log-normal) ---
_lnorm_spec = SFHModelSpec(
    name="lnorm",
    fn=lnorm,
    params={
        "sfh_lnorm_log_total_mass": ParamDef(
            "log10 total stellar mass formed [Msun]",
            _always_true,
            "",
            _log_total_mass_prior(),
        ),
        "sfh_lnorm_peak_gyr": ParamDef(
            "Peak in cosmic time since formation (Gyr)",
            _lo_positive,
            "must have lo > 0",
            Uniform(0.5, 12.0, default=5.0),
        ),
        "sfh_lnorm_width_gyr": ParamDef(
            "Log-space width (dex)",
            _lo_positive,
            "must have lo > 0",
            Uniform(0.1, 2.0, default=0.5),
        ),
        "sfh_lnorm_age_gyr": ParamDef(
            "Cosmic time for SF (Gyr) = lookback of formation; "
            "set to age_of_universe(z) for BAGPIPES direction",
            _lo_positive,
            "must have lo > 0",
            Fixed(_AGE_UNIV_GYR),
        ),
        "sfh_lnorm_age_frac": ParamDef(
            "Onset as a fraction of age(z) (formation time)",
            _lo_positive,
            "must have lo > 0",
            _AGE_FRAC_PRIORS["sfh_lnorm_age_frac"],
            gyr_twin="sfh_lnorm_age_gyr",
        ),
    },
    settings={},
    internal_param_map={
        "sfh_lnorm_log_total_mass": ("log_total_mass", 1.0, 0.0),
        "sfh_lnorm_peak_gyr": ("peak", 1e9, 0.0),
        "sfh_lnorm_width_gyr": ("width", 1.0, 0.0),  # already in dex
        "sfh_lnorm_age_gyr": ("age", 1e9, 0.0),
        "sfh_lnorm_age_frac": ("sfh_lnorm_age_frac", 1.0, 0.0),
    },
    composition_type="additive",
)
_register(_lnorm_spec, short_doc="Log-normal SFH")

# --- dpl (double power law) ---
_register(
    SFHModelSpec(
        name="dpl",
        fn=dpl,
        params={
            # DPL defaults from Carnall+2018 (MNRAS 480, 4379) fiducial galaxy:
            # α = falling slope ~ 1.5; β = rising ~ 1.0; τ = 3 Gyr turnover.
            "sfh_dpl_alpha": ParamDef(
                "DPL falling slope",
                _lo_positive,
                "must have lo > 0",
                Uniform(0.1, 5.0, default=1.5),
            ),
            "sfh_dpl_beta": ParamDef(
                "DPL rising slope",
                _lo_positive,
                "must have lo > 0",
                Uniform(0.1, 3.0, default=1.0),
            ),
            "sfh_dpl_tau_gyr": ParamDef(
                "DPL turnover time (Gyr), cosmic time since formation. "
                "BEAGLE (Chevallard & Charlot 2016, Table 2) uses a log-uniform prior "
                "over 10^7–10^10.5 yr (31.6 Gyr); Prospector's parametric_sfh uses "
                "LogUniform(0.1, 30) Gyr.",
                _lo_positive,
                "must have lo > 0",
                Uniform(0.1, 12.0, default=3.0),
            ),
            "sfh_dpl_age_gyr": ParamDef(
                "Cosmic time for SF (Gyr) = lookback of formation; "
                "set to age_of_universe(z) for BAGPIPES parity",
                _lo_positive,
                "must have lo > 0",
                Fixed(_AGE_UNIV_GYR),
            ),
            # Fraction of age(z) (#2748). Bounds are the Gyr prior divided by
            # the unrounded age of the universe, capped at 1; a Gyr value of
            # _AGE_UNIV_GYR maps to exactly 1. ``free_prior=None`` keeps
            # ``all_params: FREE`` from freeing this beside the Gyr name; the
            # fraction is freed by an explicit ``Uniform`` on it.
            "sfh_dpl_age_frac": ParamDef(
                "Cosmic time for SF as a fraction of age(z) (formation time)",
                _lo_positive,
                "must have lo > 0",
                _AGE_FRAC_PRIORS["sfh_dpl_age_frac"],
                gyr_twin="sfh_dpl_age_gyr",
            ),
            "sfh_dpl_log_total_mass": ParamDef(
                "log10 total stellar mass formed [Msun]",
                _always_true,
                "",
                # Typical galaxy: M_⋆ ~ 10^10 M_⊙.
                _log_total_mass_prior(),
            ),
        },
        settings={},
        internal_param_map={
            "sfh_dpl_alpha": ("alpha", 1.0, 0.0),
            "sfh_dpl_beta": ("beta", 1.0, 0.0),
            "sfh_dpl_tau_gyr": ("tau", 1e9, 0.0),
            "sfh_dpl_age_gyr": ("age", 1e9, 0.0),
            "sfh_dpl_age_frac": ("sfh_dpl_age_frac", 1.0, 0.0),
            "sfh_dpl_log_total_mass": ("log_total_mass", 1.0, 0.0),
        },
        composition_type="additive",
    ),
    citation="Carnall et al. 2018 (MNRAS 480, 4379)",
    short_doc="Double power-law SFH",
)

# --- dpl_lookback (double power law in LOOKBACK time) ---
# The same algebra as ``dpl`` above, applied to the stellar age instead of to
# cosmic time since formation. The form is not symmetric under
# T <-> age - T, so this is a different model, not a reparameterization:
# measured against ``dpl`` on matched parameter sets, 41-96 % of the stellar
# mass lands in different age bins. ``alpha``/``beta`` reuse ``dpl``'s ranges;
# ``peak_gyr`` is a lookback time, so it spans the age axis rather than the
# 0.1-12 Gyr turnover window of a cosmic-time tau.
_register(
    SFHModelSpec(
        name="dpl_lookback",
        fn=dpl_lookback,
        params={
            "sfh_dpl_lookback_alpha": ParamDef(
                "DPL slope on the old side (large lookback)",
                _lo_positive,
                "must have lo > 0",
                Uniform(0.1, 5.0, default=1.5),
            ),
            "sfh_dpl_lookback_beta": ParamDef(
                "DPL slope on the young side (small lookback)",
                _lo_positive,
                "must have lo > 0",
                Uniform(0.1, 3.0, default=1.0),
            ),
            "sfh_dpl_lookback_peak_gyr": ParamDef(
                "DPL turnover lookback time (Gyr)",
                _lo_positive,
                "must have lo > 0",
                Uniform(0.01, 12.0, default=2.0),
            ),
            "sfh_dpl_lookback_age_gyr": ParamDef(
                "Older truncation lookback time (Gyr); "
                "set to age_of_universe(z) for a galaxy forming at the Big Bang",
                _lo_positive,
                "must have lo > 0",
                Fixed(_AGE_UNIV_GYR),
            ),
            "sfh_dpl_lookback_age_frac": ParamDef(
                "Onset as a fraction of age(z) (formation time)",
                _lo_positive,
                "must have lo > 0",
                _AGE_FRAC_PRIORS["sfh_dpl_lookback_age_frac"],
                gyr_twin="sfh_dpl_lookback_age_gyr",
            ),
            "sfh_dpl_lookback_end_gyr": ParamDef(
                "Younger truncation lookback time (Gyr) "
                "(0 = star formation continues to the epoch of observation)",
                _lo_nonneg,
                "must have lo >= 0",
                Fixed(0.0),
                # Deliberately NO free_prior, for the ordering reason spelled
                # out on ``sfh_const_end_gyr`` below: ``end_gyr`` must stay
                # under ``age_gyr`` and ``Parameters._validate_orderings``
                # rejects overlapping supports, so a wildcard cannot split the
                # age axis between them. Free it explicitly with a prior that
                # stays below your ``age_gyr`` floor.
            ),
            "sfh_dpl_lookback_log_total_mass": ParamDef(
                "log10 total stellar mass formed [Msun]",
                _always_true,
                "",
                _log_total_mass_prior(),
            ),
        },
        settings={},
        internal_param_map={
            "sfh_dpl_lookback_alpha": ("alpha", 1.0, 0.0),
            "sfh_dpl_lookback_beta": ("beta", 1.0, 0.0),
            "sfh_dpl_lookback_peak_gyr": ("peak", 1e9, 0.0),
            "sfh_dpl_lookback_age_gyr": ("age", 1e9, 0.0),
            "sfh_dpl_lookback_age_frac": ("sfh_dpl_lookback_age_frac", 1.0, 0.0),
            "sfh_dpl_lookback_end_gyr": ("end", 1e9, 0.0),
            "sfh_dpl_lookback_log_total_mass": ("log_total_mass", 1.0, 0.0),
        },
        composition_type="additive",
    ),
    citation="Carnall et al. 2018 (MNRAS 480, 4379)",
    short_doc=(
        "Double power-law SFH in lookback time (stellar age, not cosmic time "
        "since formation); beta carries the Carnall sign, so a positive beta "
        "gives an interior peak"
    ),
)

# --- const (constant) ---
_register(
    SFHModelSpec(
        name="const",
        fn=constant,
        params={
            "sfh_const_log_total_mass": ParamDef(
                "log10 total stellar mass formed [Msun]",
                _always_true,
                "",
                _log_total_mass_prior(),
            ),
            "sfh_const_start_gyr": ParamDef(
                "Lookback to SF onset (Gyr): when did SF start?",
                _lo_positive,
                "must have lo > 0",
                Fixed(AGEMAX_YR / 1e9),
                # Lower bound is 0.01, not 0: bound_check is _lo_positive (lo >
                # 0), AND Parameters._validate_orderings requires this
                # parameter's floor to exceed sfh_const_end_gyr's Fixed(0.0)
                # ceiling (g_lo > l_hi) -- so lo must be strictly positive.
                # The free prior is the fraction sfh_const_start_frac (#2748).
                #
                # The registry default above (AGEMAX_YR / 1e9 = 14.0 Gyr, a
                # generic numerical safety ceiling reused from the lookback-time
                # clip in mean_sfh.py) sits ABOVE _AGE_UNIV_GYR (round(age_at_z0_host(),
                # 3), the actual age of the universe today), so it cannot double
                # as this free_prior's default without violating its own bounds.
                # _AGE_UNIV_GYR is used instead, following the same
                # "default = ceiling" convention already used on
                # sfh_dpl_age_gyr / sfh_lnorm_age_gyr / sfh_dpl_lookback_age_gyr
                # above.
                Uniform(0.01, _AGE_UNIV_GYR, default=_AGE_UNIV_GYR),
            ),
            "sfh_const_start_frac": ParamDef(
                "Onset as a fraction of age(z) (formation time)",
                _lo_positive,
                "must have lo > 0",
                _AGE_FRAC_PRIORS["sfh_const_start_frac"],
                gyr_twin="sfh_const_start_gyr",
            ),
            "sfh_const_end_gyr": ParamDef(
                "Lookback to SF cessation (Gyr): when did SF stop? (0 = ongoing)",
                _lo_nonneg,
                "must have lo >= 0",
                Fixed(0.0),
                # Deliberately NO free_prior, because of the ordering constraint
                # with ``sfh_const_start_gyr`` above. These two are lookback
                # times bracketing the SF episode, so start_gyr (onset) must
                # exceed end_gyr (cessation), and ``Parameters._validate_orderings``
                # rejects any pair whose supports overlap -- the overlap region
                # is a zero-mass galaxy with an exactly-zero gradient that a
                # gradient sampler cannot escape. Freeing both from a wildcard
                # would need an arbitrary split of the age axis between them.
                # So the wildcard frees the onset and leaves cessation at 0
                # ("still forming stars"), which is the common case; free it
                # explicitly with a prior that stays below your onset's floor,
                # e.g. sfh={'const_start_gyr': Uniform(8, 14),
                #           'const_end_gyr': Uniform(0, 6)}.
            ),
        },
        settings={},
        internal_param_map={
            "sfh_const_log_total_mass": ("log_total_mass", 1.0, 0.0),
            # User's "start" (when SF began) = older lookback = internal "end"
            # User's "end" (when SF stopped) = younger lookback = internal "start"
            "sfh_const_start_gyr": ("end", 1e9, 0.0),
            "sfh_const_start_frac": ("sfh_const_start_frac", 1.0, 0.0),
            "sfh_const_end_gyr": ("start", 1e9, 0.0),
        },
        composition_type="additive",
    ),
    short_doc="Constant SFR",
)

# --- exp (exponential) ---
_register(
    SFHModelSpec(
        name="exp",
        fn=exponential,
        params={
            "sfh_exp_log_total_mass": ParamDef(
                "log10 total stellar mass formed [Msun]",
                _always_true,
                "",
                _log_total_mass_prior(),
            ),
            "sfh_exp_tau_gyr": ParamDef(
                "e-folding timescale (Gyr). "
                "BEAGLE (Chevallard & Charlot 2016, Table 2) uses a log-uniform prior "
                "over 10^7–10^10.5 yr (31.6 Gyr); Prospector's parametric_sfh uses "
                "LogUniform(0.1, 30) Gyr.",
                _lo_positive,
                "must have lo > 0",
                Uniform(0.1, 10.0, default=2.0),
            ),
            # ``start`` is the lookback time of SF onset (galaxy formation):
            # these SFHs form stars only inside ``[0, start]`` (#2521), zero
            # outside, so the parameter's ceiling is the age of the universe
            # at the SOURCE redshift -- 8.6 Gyr at z=0.5, 3.3 at z=2, 0.9 at
            # z=6. This covers the ``dexp`` onset too (see its own entry
            # below); ``const``'s onset is unrelated (a flat window, not this
            # declining shape) and keeps its own separate declaration.
            #
            # The free prior is the fraction of age(z) (#2748), which cannot
            # reach past the Big Bang at any redshift.
            #
            # Measured, not argued: declaring Uniform(0, 14) with no narrowing
            # made test_bug_1031_dense_basis_composite::
            # test_working_sfh_topologies_still_predict[dexp] draw such a value
            # at z=0.5 and fail `assert jnp.all(flux > 0)` -- exactly the draw
            # the narrowing pass now forecloses.
            #
            # The floor excludes 0 (``_lo_positive``, not ``_lo_nonneg``): a
            # ``[0, 0]`` window is zero-width, forms no mass at any lookback
            # time, and a ``Fixed(DEFAULT)`` build silently predicts all-zero
            # flux (#1031 measured this as a 0/0 NaN downstream, in the
            # calibration ratio of two identically-zero spectra). Default 5.0
            # mirrors ``declining_exp``'s ``age_gyr`` -- the analogous onset
            # under the same T = age/start - t_lookback convention, at the
            # same default ``tau_gyr`` = 2.0.
            "sfh_exp_start_gyr": ParamDef(
                "Start lookback (Gyr)",
                _lo_positive,
                "must have lo > 0",
                Fixed(5.0),
                Fixed(5.0),
            ),
            "sfh_exp_start_frac": ParamDef(
                "Onset as a fraction of age(z) (formation time)",
                _lo_positive,
                "must have lo > 0",
                _AGE_FRAC_PRIORS["sfh_exp_start_frac"],
                gyr_twin="sfh_exp_start_gyr",
            ),
        },
        settings={},
        internal_param_map={
            "sfh_exp_log_total_mass": ("log_total_mass", 1.0, 0.0),
            "sfh_exp_tau_gyr": ("tau", 1e9, 0.0),
            "sfh_exp_start_gyr": ("start", 1e9, 0.0),
            "sfh_exp_start_frac": ("sfh_exp_start_frac", 1.0, 0.0),
        },
        composition_type="additive",
    ),
    short_doc="Exponential rise SFH",
)

# --- dexp (delayed exponential) ---
_register(
    SFHModelSpec(
        name="dexp",
        fn=delayed_exponential,
        params={
            "sfh_dexp_log_total_mass": ParamDef(
                "log10 total stellar mass formed [Msun]",
                _always_true,
                "",
                _log_total_mass_prior(),
            ),
            "sfh_dexp_tau_gyr": ParamDef(
                "Timescale (Gyr). "
                "BEAGLE (Chevallard & Charlot 2016, Table 2) uses a log-uniform prior "
                "over 10^7–10^10.5 yr (31.6 Gyr); Prospector's parametric_sfh uses "
                "LogUniform(0.1, 30) Gyr.",
                _lo_positive,
                "must have lo > 0",
                Uniform(0.1, 10.0, default=2.0),
            ),
            # Same redshift-dependent onset, same static ceiling, same
            # parse-time z-narrowing, same excluded-zero floor and default --
            # see the shared note on ``sfh_exp_start_gyr`` above.
            "sfh_dexp_start_gyr": ParamDef(
                "Start lookback (Gyr)",
                _lo_positive,
                "must have lo > 0",
                Fixed(5.0),
                Fixed(5.0),
            ),
            "sfh_dexp_start_frac": ParamDef(
                "Onset as a fraction of age(z) (formation time)",
                _lo_positive,
                "must have lo > 0",
                _AGE_FRAC_PRIORS["sfh_dexp_start_frac"],
                gyr_twin="sfh_dexp_start_gyr",
            ),
        },
        settings={},
        internal_param_map={
            "sfh_dexp_log_total_mass": ("log_total_mass", 1.0, 0.0),
            "sfh_dexp_tau_gyr": ("tau", 1e9, 0.0),
            "sfh_dexp_start_gyr": ("start", 1e9, 0.0),
            "sfh_dexp_start_frac": ("sfh_dexp_start_frac", 1.0, 0.0),
        },
        composition_type="additive",
    ),
    short_doc="Delayed exponential SFH",
)

# --- declining_exp (FSPS sfh=1 / Bagpipes 'exponential') ---
# SFR(T) ∝ exp(-T/τ) with T = age - t_lb: maximal at formation, declining to
# the present. The classic declining-tau model, and the parametric SFH most
# often quoted in the literature.
#
# Registered as ``declining_exp``, NOT as ``tau`` (#1750). It was previously
# registered as ``tau``, and #406 removed it because users read that name as
# CIGALE's ``sfhdelayed`` (which is τ-*delayed* and rises from zero) giving a
# silent wavelength-dependent residual. Both models have a τ, so ``tau`` cannot
# distinguish them and putting that name back would reinstate the defect. What
# #406 actually established is that the *name* was wrong, not that the model
# should be unreachable: leaving it importable-but-unselectable made
# ``SEDModel.build`` unable to express FSPS ``sfh=1`` at all, and the
# FSPS/Bagpipes tau-model parity comparison: the most directly meaningful
# external check available for a parametric SFH: had no model to run against.
#
# ``declining_exp`` states the shape, matches the ``const_exp`` / ``sfh2exp``
# naming already in this file, and gives ``sfh_declining_exp_tau_gyr`` rather
# than the ``sfh_tau_tau_gyr`` that spelling ``tau`` would have forced.
_DECLINING_EXP_AGE_TAU_TRANSFORM = register_group_transform(
    age_tau_group_transform(
        "declining_exp_age_tau",
        "declining_exp",
        ("sfh_declining_exp_u_w", "sfh_declining_exp_u_age"),
        ("sfh_declining_exp_tau_gyr", "sfh_declining_exp_age_frac"),
        (
            float(_AGE_FRAC_PRIORS["sfh_declining_exp_age_frac"].lo),
            float(_AGE_FRAC_PRIORS["sfh_declining_exp_age_frac"].hi),
        ),
        (float(_DECLINING_EXP_TAU_PRIOR.lo), float(_DECLINING_EXP_TAU_PRIOR.hi)),
    )
)
_register(
    SFHModelSpec(
        name="declining_exp",
        fn=declining_exponential,
        params={
            "sfh_declining_exp_log_total_mass": ParamDef(
                "log10 total stellar mass formed [Msun]",
                _always_true,
                "",
                _log_total_mass_prior(),
            ),
            "sfh_declining_exp_tau_gyr": ParamDef(
                "e-folding decline timescale (Gyr): larger τ declines slower. "
                "BEAGLE (Chevallard & Charlot 2016, Table 2) uses a log-uniform prior "
                "over 10^7–10^10.5 yr (31.6 Gyr); Prospector's parametric_sfh uses "
                "LogUniform(0.1, 30) Gyr.",
                _lo_positive,
                "must have lo > 0",
                _DECLINING_EXP_TAU_PRIOR,
            ),
            "sfh_declining_exp_age_gyr": ParamDef(
                "Galaxy age / lookback time of formation (Gyr)",
                _lo_positive,
                "must have lo > 0",
                Fixed(5.0),
            ),
            "sfh_declining_exp_age_frac": ParamDef(
                "Onset as a fraction of age(z) (formation time)",
                _lo_positive,
                "must have lo > 0",
                _AGE_FRAC_PRIORS["sfh_declining_exp_age_frac"],
                gyr_twin="sfh_declining_exp_age_gyr",
            ),
            **_latent_param_defs(_DECLINING_EXP_AGE_TAU_TRANSFORM),
        },
        settings={},
        internal_param_map={
            "sfh_declining_exp_log_total_mass": ("log_total_mass", 1.0, 0.0),
            "sfh_declining_exp_tau_gyr": ("tau", 1e9, 0.0),
            "sfh_declining_exp_age_gyr": ("age", 1e9, 0.0),
            "sfh_declining_exp_age_frac": ("sfh_declining_exp_age_frac", 1.0, 0.0),
            **_latent_map_entries(_DECLINING_EXP_AGE_TAU_TRANSFORM),
        },
        composition_type="additive",
    ),
    short_doc="Declining-τ SFH (FSPS sfh=1 / Bagpipes 'exponential')",
    citation="Conroy et al. 2009 (FSPS); Carnall et al. 2018 (Bagpipes)",
)

# --- trunc_exp (declining-τ with a young-end cutoff) ---
# ``declining_exp`` above with one addition: SFR is zero below ``end_gyr`` as
# well as above ``age_gyr``, i.e. a galaxy that formed, declined, and then shut
# off. Not expressible by any existing entry: ``const_exp`` is flat before its
# quench epoch and decays only after it, and ``top_hat`` is constant inside its
# window with no exponential at all. With ``end_gyr = 0`` this reduces to
# ``declining_exp`` bit-exactly, which is what the shared-parameter regression
# test pins.
_register(
    SFHModelSpec(
        name="trunc_exp",
        fn=trunc_exp,
        params={
            "sfh_trunc_exp_log_total_mass": ParamDef(
                "log10 total stellar mass formed [Msun]",
                _always_true,
                "",
                _log_total_mass_prior(),
            ),
            "sfh_trunc_exp_tau_gyr": ParamDef(
                "e-folding timescale (Gyr); positive declines in cosmic time "
                "(SFR rises with lookback age), negative rises. "
                "BEAGLE (Chevallard & Charlot 2016, Table 2) uses a log-uniform prior "
                "over 10^7–10^10.5 yr (31.6 Gyr); Prospector's parametric_sfh uses "
                "LogUniform(0.1, 30) Gyr.",
                _lo_positive,
                "must have lo > 0",
                # The declared support stays positive: tau = 0 is a pole, so a
                # prior straddling it is a fit that samples a singularity. The
                # callable accepts a negative tau (the rising branch) for
                # anyone who declares one explicitly.
                Uniform(0.1, 10.0, default=2.0),
            ),
            "sfh_trunc_exp_age_gyr": ParamDef(
                "Galaxy age / lookback time of formation (Gyr)",
                _lo_positive,
                "must have lo > 0",
                Fixed(5.0),
            ),
            "sfh_trunc_exp_age_frac": ParamDef(
                "Onset as a fraction of age(z) (formation time)",
                _lo_positive,
                "must have lo > 0",
                _AGE_FRAC_PRIORS["sfh_trunc_exp_age_frac"],
                gyr_twin="sfh_trunc_exp_age_gyr",
            ),
            "sfh_trunc_exp_end_gyr": ParamDef(
                "Lookback time at which SF ceases (Gyr) (0 = still forming stars)",
                _lo_nonneg,
                "must have lo >= 0",
                Fixed(0.0),
                # No free_prior: same ordering constraint as ``sfh_const_end_gyr``
                # (``end_gyr`` must stay under ``age_gyr``, and overlapping
                # supports are rejected). Free it explicitly against your own
                # ``age_gyr`` floor.
            ),
        },
        settings={},
        internal_param_map={
            "sfh_trunc_exp_log_total_mass": ("log_total_mass", 1.0, 0.0),
            "sfh_trunc_exp_tau_gyr": ("tau", 1e9, 0.0),
            "sfh_trunc_exp_age_gyr": ("age", 1e9, 0.0),
            "sfh_trunc_exp_age_frac": ("sfh_trunc_exp_age_frac", 1.0, 0.0),
            "sfh_trunc_exp_end_gyr": ("end", 1e9, 0.0),
        },
        composition_type="additive",
    ),
    short_doc="Exponential SFH truncated at both ends; declining_exp plus a young-end cutoff",
    citation="Conroy et al. 2009 (FSPS); Carnall et al. 2018 (Bagpipes)",
)

# --- delayed (τ-delayed, matches CIGALE sfh_delayed / Bagpipes 'delayed') ---
# SFR(T) ∝ T · exp(-T/τ) with T = age - t_lb. Rises from 0 at formation,
# peaks at cosmic-time τ-after-formation (lookback age − τ), declines to
# present. Distinct from ``tau`` above: see #406 for the audit that
# surfaced the convention mismatch.
# Prior of ``sfh_delayed_tau_gyr`` [Gyr]; the group transform below reads its bounds (#4299).
_DELAYED_TAU_PRIOR = Uniform(0.1, 10.0, default=2.0)
_DELAYED_AGE_TAU_TRANSFORM = register_group_transform(
    age_tau_group_transform(
        "delayed_age_tau",
        "delayed",
        ("sfh_delayed_u_w", "sfh_delayed_u_age"),
        ("sfh_delayed_tau_gyr", "sfh_delayed_age_frac"),
        (
            float(_AGE_FRAC_PRIORS["sfh_delayed_age_frac"].lo),
            float(_AGE_FRAC_PRIORS["sfh_delayed_age_frac"].hi),
        ),
        (float(_DELAYED_TAU_PRIOR.lo), float(_DELAYED_TAU_PRIOR.hi)),
    )
)
_register(
    SFHModelSpec(
        name="delayed",
        fn=sfhdelayed,
        params={
            "sfh_delayed_log_total_mass": ParamDef(
                "log10 total stellar mass formed [Msun]",
                _always_true,
                "",
                _log_total_mass_prior(),
            ),
            "sfh_delayed_tau_gyr": ParamDef(
                "Timescale (Gyr): cosmic-time location of SFR peak. "
                "BEAGLE (Chevallard & Charlot 2016, Table 2) uses a log-uniform prior "
                "over 10^7–10^10.5 yr (31.6 Gyr); Prospector's parametric_sfh uses "
                "LogUniform(0.1, 30) Gyr.",
                _lo_positive,
                "must have lo > 0",
                _DELAYED_TAU_PRIOR,
            ),
            "sfh_delayed_age_gyr": ParamDef(
                "Galaxy age / lookback time of formation (Gyr); must be > τ",
                _lo_positive,
                "must have lo > 0",
                Fixed(5.0),
            ),
            "sfh_delayed_age_frac": ParamDef(
                "Onset as a fraction of age(z) (formation time)",
                _lo_positive,
                "must have lo > 0",
                _AGE_FRAC_PRIORS["sfh_delayed_age_frac"],
                gyr_twin="sfh_delayed_age_gyr",
            ),
            **_latent_param_defs(_DELAYED_AGE_TAU_TRANSFORM),
        },
        settings={},
        internal_param_map={
            "sfh_delayed_log_total_mass": ("log_total_mass", 1.0, 0.0),
            "sfh_delayed_tau_gyr": ("tau", 1e9, 0.0),
            "sfh_delayed_age_gyr": ("age", 1e9, 0.0),
            "sfh_delayed_age_frac": ("sfh_delayed_age_frac", 1.0, 0.0),
            **_latent_map_entries(_DELAYED_AGE_TAU_TRANSFORM),
        },
        composition_type="additive",
    ),
    short_doc="τ-delayed SFH (CIGALE sfh_delayed / Bagpipes 'delayed')",
    citation="Boquien et al. 2019 (CIGALE); Carnall et al. 2018 (Bagpipes)",
)

# --- const_exp (constant + exponential decline: "quenching at time T") ---
_register(
    SFHModelSpec(
        name="const_exp",
        fn=constant_then_exponential,
        params={
            "sfh_cexp_log_total_mass": ParamDef(
                "log10 total stellar mass formed [Msun] (constant + decline phases)",
                _always_true,
                "",
                _log_total_mass_prior(),
            ),
            "sfh_cexp_tau_gyr": ParamDef(
                "Post-quench e-folding timescale (Gyr). "
                "BEAGLE (Chevallard & Charlot 2016, Table 2) uses a log-uniform prior "
                "over 10^7–10^10.5 yr (31.6 Gyr); Prospector's parametric_sfh uses "
                "LogUniform(0.1, 30) Gyr.",
                _lo_positive,
                "must have lo > 0",
                Uniform(0.1, 10.0, default=2.0),
            ),
            "sfh_cexp_quench_gyr": ParamDef(
                "Lookback time when quenching began (Gyr)",
                _lo_positive,
                "must have lo > 0",
                Uniform(0.01, 10.0, default=1.0),
            ),
            "sfh_cexp_age_gyr": ParamDef(
                "Galaxy age / lookback to formation (Gyr)",
                _lo_positive,
                "must have lo > 0",
                Fixed(5.0),
            ),
            "sfh_cexp_age_frac": ParamDef(
                "Onset as a fraction of age(z) (formation time)",
                _lo_positive,
                "must have lo > 0",
                _AGE_FRAC_PRIORS["sfh_cexp_age_frac"],
                gyr_twin="sfh_cexp_age_gyr",
            ),
        },
        settings={},
        internal_param_map={
            "sfh_cexp_log_total_mass": ("log_total_mass", 1.0, 0.0),
            "sfh_cexp_tau_gyr": ("tau", 1e9, 0.0),
            "sfh_cexp_quench_gyr": ("quench_age", 1e9, 0.0),
            "sfh_cexp_age_gyr": ("age", 1e9, 0.0),
            "sfh_cexp_age_frac": ("sfh_cexp_age_frac", 1.0, 0.0),
        },
        composition_type="additive",
    ),
    short_doc="Constant SFR then exponential quenching",
)
SFH_REGISTRY["constant_then_exponential"] = SFH_REGISTRY["const_exp"]


# --- sfh2exp (double declining exponential: main + recent burst, CIGALE) ---
_register(
    SFHModelSpec(
        name="sfh2exp",
        fn=sfh2exp,
        params={
            "sfh_sfh2exp_log_total_mass": ParamDef(
                "log10 total stellar mass formed [Msun]",
                _always_true,
                "",
                _log_total_mass_prior(),
            ),
            "sfh_sfh2exp_tau_main_gyr": ParamDef(
                "e-folding timescale of main population (Gyr)",
                _lo_positive,
                "must have lo > 0",
                Uniform(0.1, 10.0, default=2.0),
            ),
            "sfh_sfh2exp_tau_burst_gyr": ParamDef(
                "e-folding timescale of the burst (Gyr)",
                _lo_positive,
                "must have lo > 0",
                Uniform(0.01, 1.0, default=0.05),
            ),
            "sfh_sfh2exp_f_burst": ParamDef(
                "Fraction of stellar mass formed in the burst",
                lambda lo, hi: lo >= 0.0 and hi < 1.0,
                "must have 0 <= f_burst < 1",
                Uniform(0.0, 0.5, default=0.0),
            ),
            "sfh_sfh2exp_age_gyr": ParamDef(
                "Age of main population / lookback to formation (Gyr)",
                _lo_positive,
                "must have lo > 0",
                Fixed(5.0),
            ),
            "sfh_sfh2exp_age_frac": ParamDef(
                "Onset as a fraction of age(z) (formation time)",
                _lo_positive,
                "must have lo > 0",
                _AGE_FRAC_PRIORS["sfh_sfh2exp_age_frac"],
                gyr_twin="sfh_sfh2exp_age_gyr",
            ),
            "sfh_sfh2exp_burst_age_gyr": ParamDef(
                "Lookback time of burst onset (Gyr)",
                _lo_positive,
                "must have lo > 0",
                Uniform(0.01, 2.0, default=0.02),
            ),
        },
        settings={},
        internal_param_map={
            "sfh_sfh2exp_log_total_mass": ("log_total_mass", 1.0, 0.0),
            "sfh_sfh2exp_tau_main_gyr": ("tau_main_yr", 1e9, 0.0),
            "sfh_sfh2exp_tau_burst_gyr": ("tau_burst_yr", 1e9, 0.0),
            "sfh_sfh2exp_f_burst": ("f_burst", 1.0, 0.0),
            "sfh_sfh2exp_age_gyr": ("age_yr", 1e9, 0.0),
            "sfh_sfh2exp_age_frac": ("sfh_sfh2exp_age_frac", 1.0, 0.0),
            "sfh_sfh2exp_burst_age_gyr": ("burst_age_yr", 1e9, 0.0),
        },
        composition_type="additive",
    ),
    short_doc="Double declining exponential: main + recent burst (CIGALE sfh2exp)",
)


#: Floor of the ``age_main_gyr`` prior [Gyr] below (Ciesla+2017 convention), and
#: therefore the ceiling of the ``age_bq_gyr`` prior: the burst/quench onset
#: must be reachable from EVERY ``age_main_gyr`` draw a user leaves free, i.e.
#: ``age_bq_gyr <= age_main_gyr`` even for the smallest ``age_main_gyr`` the
#: prior allows (#2644; "quench after formation", mirroring CIGALE's
#: ``sfhdelayedbq`` requirement). The free prior of ``age_main`` is its fraction of age(z)
#: (#2748), so this static peg stays valid at any redshift. Same technique as
#: ``_PSB_TFLEX_FLOOR_GYR`` above.
_DELAYED_BQ_AGE_BQ_CEIL_GYR = _DELAYED_BQ_AGE_MAIN_FLOOR_GYR

# --- delayed_bq (delayed-tau with burst/quench, Ciesla+2017) ---
_register(
    SFHModelSpec(
        name="delayed_bq",
        fn=delayed_bq,
        params={
            "sfh_delayed_bq_log_total_mass": ParamDef(
                "log10 total stellar mass formed [Msun]",
                _always_true,
                "",
                _log_total_mass_prior(),
            ),
            "sfh_delayed_bq_tau_main_gyr": ParamDef(
                "e-folding timescale of main component (Gyr)",
                _lo_positive,
                "must have lo > 0",
                Uniform(0.1, 10.0, default=2.0),
            ),
            "sfh_delayed_bq_age_main_gyr": ParamDef(
                "Galaxy age / lookback to formation (Gyr)",
                _lo_positive,
                "must have lo > 0",
                Fixed(5.0),
            ),
            "sfh_delayed_bq_age_main_frac": ParamDef(
                "Onset as a fraction of age(z) (formation time)",
                _lo_positive,
                "must have lo > 0",
                _AGE_FRAC_PRIORS["sfh_delayed_bq_age_main_frac"],
                gyr_twin="sfh_delayed_bq_age_main_gyr",
            ),
            "sfh_delayed_bq_age_bq_gyr": ParamDef(
                "Lookback time of burst/quench onset (Gyr); prior ceiling equals "
                "the age_main_gyr floor so quench-before-formation (#2644) is "
                "unreachable by default",
                _lo_positive,
                "must have lo > 0",
                Uniform(0.01, _DELAYED_BQ_AGE_BQ_CEIL_GYR, default=0.3),
            ),
            "sfh_delayed_bq_r_sfr": ParamDef(
                "SFR ratio after/before burst/quench (0 = full quench, #2623)",
                _lo_nonneg,
                "must have lo >= 0",
                Uniform(0.0, 10.0, default=1.0),
            ),
        },
        settings={},
        internal_param_map={
            "sfh_delayed_bq_log_total_mass": ("log_total_mass", 1.0, 0.0),
            "sfh_delayed_bq_tau_main_gyr": ("tau_main_yr", 1e9, 0.0),
            "sfh_delayed_bq_age_main_gyr": ("age_main_yr", 1e9, 0.0),
            "sfh_delayed_bq_age_main_frac": ("sfh_delayed_bq_age_main_frac", 1.0, 0.0),
            "sfh_delayed_bq_age_bq_gyr": ("age_bq_yr", 1e9, 0.0),
            "sfh_delayed_bq_r_sfr": ("r_sfr", 1.0, 0.0),
        },
        composition_type="additive",
    ),
    short_doc="Delayed tau with burst/quench (Ciesla et al.)",
)


# --- periodic (periodic SF events, Ciesla+2017) ---
_register(
    SFHModelSpec(
        name="periodic",
        fn=periodic,
        params={
            "sfh_periodic_log_total_mass": ParamDef(
                "log10 total stellar mass formed [Msun]",
                _always_true,
                "",
                _log_total_mass_prior(),
            ),
            "sfh_periodic_delta_bursts_gyr": ParamDef(
                "Spacing between burst onsets (Gyr)",
                _lo_positive,
                "must have lo > 0",
                Uniform(0.01, 1.0, default=0.1),
            ),
            "sfh_periodic_tau_bursts_gyr": ParamDef(
                "Duration/e-folding timescale of each burst (Gyr)",
                _lo_positive,
                "must have lo > 0",
                Uniform(0.001, 0.5, default=0.02),
            ),
            # Deliberately NO free_prior, and this one is not a judgment call:
            # the validator itself demands ``int(lo) == lo``. The parameter
            # selects a burst *shape* from three discrete alternatives, so a
            # continuous prior over [0, 2] would spend almost all its mass on
            # values that name no model at all. Structural choices belong in the
            # grammar (``sfh={'burst_type': ...}``), not in the sampler.
            "sfh_periodic_burst_type": ParamDef(
                "Burst type: 0=exponential, 1=delayed, 2=rectangular",
                lambda lo, hi: lo >= 0 and hi <= 2 and int(lo) == lo,
                "must be 0, 1, or 2",
                Fixed(0),
            ),
            "sfh_periodic_age_gyr": ParamDef(
                "Galaxy age / lookback to formation (Gyr)",
                _lo_positive,
                "must have lo > 0",
                Fixed(5.0),
            ),
            "sfh_periodic_age_frac": ParamDef(
                "Onset as a fraction of age(z) (formation time)",
                _lo_positive,
                "must have lo > 0",
                _AGE_FRAC_PRIORS["sfh_periodic_age_frac"],
                gyr_twin="sfh_periodic_age_gyr",
            ),
        },
        settings={},
        internal_param_map={
            "sfh_periodic_log_total_mass": ("log_total_mass", 1.0, 0.0),
            "sfh_periodic_delta_bursts_gyr": ("delta_bursts_yr", 1e9, 0.0),
            "sfh_periodic_tau_bursts_gyr": ("tau_bursts_yr", 1e9, 0.0),
            "sfh_periodic_burst_type": ("burst_type", 1.0, 0.0),
            "sfh_periodic_age_gyr": ("age_yr", 1e9, 0.0),
            "sfh_periodic_age_frac": ("sfh_periodic_age_frac", 1.0, 0.0),
        },
        composition_type="additive",
    ),
    short_doc="Periodic SF events (Ciesla et al.)",
)


# --- buat08 (velocity-parameterized SFH, Buat+2008) ---
_register(
    SFHModelSpec(
        name="buat08",
        fn=buat08,
        params={
            "sfh_buat08_log_total_mass": ParamDef(
                "log10 total stellar mass formed [Msun]",
                _always_true,
                "",
                _log_total_mass_prior(),
            ),
            "sfh_buat08_velocity_km_s": ParamDef(
                "Rotational velocity (km/s), range [40, 360]",
                lambda lo, hi: lo >= 40 and hi <= 360,
                "must have 40 <= lo and hi <= 360",
                Uniform(80.0, 360.0, default=200.0),
            ),
            "sfh_buat08_age_gyr": ParamDef(
                "Galaxy age / lookback to formation (Gyr)",
                _lo_positive,
                "must have lo > 0",
                Uniform(0.5, _AGE_UNIV_GYR, default=_AGE_UNIV_GYR),
            ),
        },
        settings={},
        internal_param_map={
            "sfh_buat08_log_total_mass": ("log_total_mass", 1.0, 0.0),
            "sfh_buat08_velocity_km_s": ("velocity_km_s", 1.0, 0.0),
            "sfh_buat08_age_gyr": ("age_yr", 1e9, 0.0),
        },
        composition_type="additive",
    ),
    citation="Buat et al. 2008",
    short_doc="Velocity-parameterized SFH (Buat et al.)",
)


# --- psb (post-starburst, Wild+2020) ---
_register(
    SFHModelSpec(
        name="psb",
        fn=psb_wild2020,
        params={
            "sfh_psb_log_total_mass": ParamDef(
                "log10 total stellar mass formed [Msun]",
                _always_true,
                "",
                _log_total_mass_prior(),
            ),
            "sfh_psb_age_gyr": ParamDef(
                "Galaxy age / lookback to formation (Gyr)",
                _lo_positive,
                "must have lo > 0",
                Fixed(5.0),
            ),
            "sfh_psb_age_frac": ParamDef(
                "Onset as a fraction of age(z) (formation time)",
                _lo_positive,
                "must have lo > 0",
                _AGE_FRAC_PRIORS["sfh_psb_age_frac"],
                gyr_twin="sfh_psb_age_gyr",
            ),
            "sfh_psb_tau_gyr": ParamDef(
                "Old-component e-folding timescale (Gyr). "
                "BEAGLE (Chevallard & Charlot 2016, Table 2) uses a log-uniform prior "
                "over 10^7–10^10.5 yr (31.6 Gyr); Prospector's parametric_sfh uses "
                "LogUniform(0.1, 30) Gyr.",
                _lo_positive,
                "must have lo > 0",
                Uniform(0.1, 10.0, default=2.0),
            ),
            "sfh_psb_burstage_gyr": ParamDef(
                "Lookback time of burst onset (Gyr)",
                _lo_positive,
                "must have lo > 0",
                Uniform(0.01, 5.0, default=0.5),
            ),
            "sfh_psb_alpha": ParamDef(
                "DPL burst falling slope",
                _lo_positive,
                "must have lo > 0",
                Uniform(0.5, 5.0, default=2.0),
            ),
            "sfh_psb_beta": ParamDef(
                "DPL burst rising slope",
                _lo_positive,
                "must have lo > 0",
                Uniform(0.5, 5.0, default=2.0),
            ),
            "sfh_psb_fburst": ParamDef(
                "Burst mass fraction",
                lambda lo, hi: lo >= 0 and hi <= 1,
                "must be in [0, 1]",
                Uniform(0.01, 0.99, default=0.3),
            ),
        },
        settings={},
        internal_param_map={
            "sfh_psb_log_total_mass": ("log_total_mass", 1.0, 0.0),
            "sfh_psb_age_gyr": ("age", 1e9, 0.0),
            "sfh_psb_age_frac": ("sfh_psb_age_frac", 1.0, 0.0),
            "sfh_psb_tau_gyr": ("tau", 1e9, 0.0),
            "sfh_psb_burstage_gyr": ("burstage", 1e9, 0.0),
            "sfh_psb_alpha": ("alpha", 1.0, 0.0),
            "sfh_psb_beta": ("beta", 1.0, 0.0),
            "sfh_psb_fburst": ("fburst", 1.0, 0.0),
        },
        composition_type="additive",
    ),
    citation="Wild et al. 2020 (MNRAS 494, 529)",
    short_doc="Post-starburst SFH (Wild et al.)",
)
SFH_REGISTRY["psb_wild2020"] = SFH_REGISTRY["psb"]


# --- top_hat (constant-window with smooth sigmoid edges) ---
_register(
    SFHModelSpec(
        name="top_hat",
        fn=top_hat,
        params={
            "sfh_top_hat_log_total_mass": ParamDef(
                "log10 total stellar mass formed in window [Msun]",
                _always_true,
                "",
                _log_total_mass_prior(),
            ),
            "sfh_top_hat_t_start_gyr": ParamDef(
                "Older lookback boundary / SF onset (Gyr)",
                _lo_positive,
                "must have lo > 0",
                Uniform(0.1, 13.0, default=5.0),
            ),
            "sfh_top_hat_t_end_gyr": ParamDef(
                "Younger lookback boundary / SF cessation (Gyr)",
                _lo_nonneg,
                "must have lo >= 0",
                Uniform(0.0, 12.0, default=4.0),
            ),
            "sfh_top_hat_smooth_width_gyr": ParamDef(
                "Sigmoid transition width (Gyr)",
                _lo_positive,
                "must have lo > 0",
                Fixed(0.1),
                # How sharply the top hat turns on and off. Below ~0.01 Gyr the
                # sigmoid is a step at any realistic SSP age resolution; above
                # ~2 Gyr the "top hat" has smoothed into the underlying SFH and
                # the shape stops being a top hat at all.
                Uniform(0.01, 2.0, "Top-hat transition width", units="Gyr", default=0.1),
            ),
        },
        settings={},
        internal_param_map={
            "sfh_top_hat_log_total_mass": ("log_total_mass", 1.0, 0.0),
            "sfh_top_hat_t_start_gyr": ("t_start", 1e9, 0.0),
            "sfh_top_hat_t_end_gyr": ("t_end", 1e9, 0.0),
            "sfh_top_hat_smooth_width_gyr": ("smooth_width", 1e9, 0.0),
        },
        composition_type="additive",
    ),
    short_doc="Constant-SFR window with smooth edges (top-hat)",
)

# --- gaussian_burst (Gaussian-in-age burst, Robotham+2020) ---
_register(
    SFHModelSpec(
        name="gaussian_burst",
        fn=gaussian_burst,
        params={
            "sfh_gaussian_burst_log_total_mass": ParamDef(
                "log10 total stellar mass formed in burst [Msun]",
                _always_true,
                "",
                Uniform(6.0, 11.0, default=10.0),
            ),
            "sfh_gaussian_burst_t_peak_gyr": ParamDef(
                "Burst peak age / lookback time (Gyr)",
                _lo_positive,
                "must have lo > 0",
                Uniform(0.01, 13.0, default=0.5),
            ),
            "sfh_gaussian_burst_sigma_gyr": ParamDef(
                "Gaussian width / standard deviation (Gyr)",
                _lo_positive,
                "must have lo > 0",
                Uniform(0.01, 5.0, default=0.1),
            ),
        },
        settings={},
        internal_param_map={
            "sfh_gaussian_burst_log_total_mass": ("log_total_mass", 1.0, 0.0),
            "sfh_gaussian_burst_t_peak_gyr": ("t_peak", 1e9, 0.0),
            "sfh_gaussian_burst_sigma_gyr": ("sigma", 1e9, 0.0),
        },
        composition_type="additive",
    ),
    citation="Robotham et al. 2020 (arXiv:2002.06980) ProSpect",
    short_doc="Gaussian-in-age burst (Robotham+2020)",
)


# ── Register tabulated SFH model (for simulations) ────────────────


def _table_sfh_placeholder(t_lookback, **kwargs):
    """Placeholder: tabulated SFH is handled directly in the orchestrator path.

    Parameters
    ----------
    t_lookback : array_like, shape (n_age,)
        Lookback time [yr].
    **kwargs
        Unused; for registry compatibility.

    Returns
    -------
    ndarray, shape (n_age,)
        Zero array (the runtime table is wired in StellarSEDComponent, #996).

    Notes
    -----
    **JIT-compatible**: yes, uses ``jnp.zeros_like``.

    """
    return jnp.zeros_like(t_lookback)


_register(
    SFHModelSpec(
        name="table",
        fn=_table_sfh_placeholder,
        params={},  # no fittable params: the table IS the SFH
        settings={},
        internal_param_map={},
        composition_type="additive",
    ),
    short_doc="User-supplied tabulated SFH(t)",
)


# ── Register non-parametric SFH models (Leja+2017, Leja+2019) ─────

# --- continuity (Leja+2019): piecewise-constant with Student-t smoothness prior ---
_register(
    SFHModelSpec(
        name="continuity",
        fn=continuity,
        params={
            "sfh_cont_log_total_mass": ParamDef(
                "log10 total stellar mass formed (Msun)",
                _always_true,
                "",
                Uniform(8.0, 12.0, default=10.0),
            ),
            **{
                f"sfh_cont_ratio_{i}": ParamDef(
                    f"log10 SFR ratio bin {i}/{i + 1}",
                    _always_true,
                    "",
                    StudentT(mu=0.0, sigma=0.3, df=2.0, default=0.0),
                )
                for i in range(6)  # 7 bins -> 6 ratios
            },
        },
        settings={},
        internal_param_map={
            "sfh_cont_log_total_mass": ("log_total_mass", 1.0, 0.0),
            **{f"sfh_cont_ratio_{i}": (f"ratio_{i}", 1.0, 0.0) for i in range(6)},
        },
        composition_type="additive",
    ),
    citation="Leja et al. 2019 (ApJ 876, 39)",
    short_doc=(
        "Non-parametric piecewise continuity SFH (Leja+19); "
        "StudentT(0, 0.3, df=2) on log-SFR ratios"
    ),
)

# --- continuity in young-fraction coordinates (#3139) ---
# Same SFH family as ``continuity``; the six free latents are the stick-breaking
# fractions from the youngest bin, each Uniform(0, 1) on the standardized seam.
# The Student-t prior on the ratios enters as an exact pullback through
# ``InferenceContext`` (see tengri.components.stellar.sfh.young_fraction).
_CONT_YF_DEFAULTS = tuple(
    float(x) for x in np.asarray(flat_young_fractions(DEFAULT_BIN_EDGES_GYR))
)
_register(
    SFHModelSpec(
        name="continuity_young_fraction",
        fn=continuity_young_fraction,
        params={
            "sfh_cont_log_total_mass": ParamDef(
                "log10 total stellar mass formed (Msun)",
                _always_true,
                "",
                Uniform(8.0, 12.0, default=10.0),
            ),
            **{
                f"sfh_cont_young_frac_{k}": ParamDef(
                    f"youngest-first stick-breaking fraction of bin {k} (M_{k}/R_{k})",
                    _always_true,
                    "",
                    Uniform(0.0, 1.0, default=_CONT_YF_DEFAULTS[k]),
                )
                for k in range(6)
            },
        },
        settings={},
        internal_param_map={
            "sfh_cont_log_total_mass": ("log_total_mass", 1.0, 0.0),
            **{f"sfh_cont_young_frac_{k}": (f"young_frac_{k}", 1.0, 0.0) for k in range(6)},
        },
        composition_type="additive",
    ),
    citation="Leja et al. 2019 (ApJ 876, 3)",
    short_doc=(
        "Continuity SFH (Leja+19) in youngest-first stick-breaking fractions; "
        "exact pullback of the StudentT(0, 0.3, df=2) ratio prior"
    ),
)

# --- continuity_flex (Leja+2019): piecewise-constant with flexible bin edges ---
# Default: 3 flex ratios (flex_0..flex_2) + ratio_young + ratio_old = 5 free params.
# n_flex ratios → n_flex+1 internal flex time bins.
_N_CFLEX = 3
_register(
    SFHModelSpec(
        name="continuity_flex",
        fn=continuity_flex,
        params={
            "sfh_cflex_log_total_mass": ParamDef(
                "log10 total stellar mass formed (Msun)",
                _always_true,
                "",
                Uniform(8.0, 12.0, default=10.0),
            ),
            "sfh_cflex_ratio_young": ParamDef(
                "log10(SFR_young / SFR_flex[0])",
                _always_true,
                "",
                StudentT(mu=0.0, sigma=0.3, df=2.0, default=0.0),
            ),
            **{
                f"sfh_cflex_flex_{i}": ParamDef(
                    f"log10 flex bin SFR ratio {i} (controls bin width)",
                    _always_true,
                    "",
                    StudentT(mu=0.0, sigma=0.3, df=2.0, default=0.0),
                )
                for i in range(_N_CFLEX)
            },
            "sfh_cflex_ratio_old": ParamDef(
                "log10(SFR_old / SFR_flex[N])",
                _always_true,
                "",
                StudentT(mu=0.0, sigma=0.3, df=2.0, default=0.0),
            ),
        },
        settings={
            "sfh_cflex_n_flex": _N_CFLEX,
            "sfh_cflex_anchor_gyr": CFLEX_DEFAULT_ANCHOR_GYR.tolist(),
        },
        internal_param_map={
            "sfh_cflex_log_total_mass": ("log_total_mass", 1.0, 0.0),
            "sfh_cflex_ratio_young": ("ratio_young", 1.0, 0.0),
            **{f"sfh_cflex_flex_{i}": (f"flex_{i}", 1.0, 0.0) for i in range(_N_CFLEX)},
            "sfh_cflex_ratio_old": ("ratio_old", 1.0, 0.0),
        },
        composition_type="additive",
    ),
    citation="Leja et al. 2019 (ApJ 876, 39)",
    short_doc=(
        "Non-parametric continuity + flexible bin edges (Leja+19); "
        "StudentT(0, 0.3, df=2) on log-SFR ratios"
    ),
)

# --- dirichlet (Leja+2017): piecewise-constant with Dirichlet mass fraction prior ---
_register(
    SFHModelSpec(
        name="dirichlet",
        fn=dirichlet,
        params={
            "sfh_dir_log_total_mass": ParamDef(
                "log10 total stellar mass formed (Msun)",
                _always_true,
                "",
                Uniform(8.0, 12.0, default=10.0),
            ),
            **{
                f"sfh_dir_z_{i}": ParamDef(
                    f"Dirichlet stick-breaking variable {i}",
                    lambda lo, hi: lo >= 0 and hi <= 1,
                    "must be in [0, 1]",
                    # Uniform latent; `dirichlet` maps it through the
                    # Beta(1, N-1-i) quantile before stick-breaking, so the
                    # SFR fractions are exactly symmetric Dirichlet(1,...,1)
                    # (Leja+2017).
                    Uniform(0.0, 1.0, default=0.5),
                )
                for i in range(6)  # 7 bins -> 6 auxiliary variables
            },
        },
        settings={},
        internal_param_map={
            "sfh_dir_log_total_mass": ("log_total_mass", 1.0, 0.0),
            **{f"sfh_dir_z_{i}": (f"z_frac_{i}", 1.0, 0.0) for i in range(6)},
        },
        composition_type="additive",
    ),
    citation="Leja et al. 2017 (ApJ 837, 170)",
    short_doc=(
        "Non-parametric Dirichlet SFH (Leja+17); Uniform(0,1) aux variables "
        "mapped to Beta(1, N-1-i) quantiles, stick-broken into SFR fractions "
        "with a symmetric Dirichlet(1,...,1) prior"
    ),
)


# --- bursty_continuity (Tacchella+2022, arXiv:2111.05351): the `continuity` shape
# with Student-t(sigma=1.0 dex, df=2) on every ratio instead of sigma=0.3 dex ---
_register(
    SFHModelSpec(
        name="bursty_continuity",
        fn=continuity,
        params={
            "sfh_burstcont_log_total_mass": ParamDef(
                "log10 total stellar mass formed (Msun)",
                _always_true,
                "",
                Uniform(8.0, 12.0, default=10.0),
            ),
            **{
                f"sfh_burstcont_ratio_{i}": ParamDef(
                    f"log10 SFR ratio bin {i}/{i + 1} (Tacchella+22 continuity prior)",
                    _always_true,
                    "",
                    StudentT(mu=0.0, sigma=1.0, df=2.0, default=0.0),
                )
                for i in range(6)
            },
        },
        settings={},
        internal_param_map={
            "sfh_burstcont_log_total_mass": ("log_total_mass", 1.0, 0.0),
            **{f"sfh_burstcont_ratio_{i}": (f"ratio_{i}", 1.0, 0.0) for i in range(6)},
        },
        composition_type="additive",
    ),
    citation="Tacchella et al. 2022 (ApJ 927, 170); arXiv:2111.05351",
    short_doc=(
        "Bursty continuity SFH (Tacchella+22); StudentT(df=2, sigma=1.0) on "
        "every ratio between adjacent bins"
    ),
)


# --- psb_suess2022 (Suess+2022): post-starburst nonparametric SFH ---
# Distinct from the existing `psb_wild2020` (Wilkinson+2020 parametric).
#
# Suess+2022 Sect. 3.1.4 builds the history in three parts: the oldest portion
# is cut into three bins with fixed edges and variable SFR, the middle is a
# flexible zone the paper divides into five equal-mass bins with movable edges,
# and the youngest is one bin of variable length [0, tlast] with variable SFR.
# This entry keeps the flexible zone as a SINGLE bin; `psb_flex` below resolves
# it into five.
#
# Free params: log_total_mass, tlast_gyr (quenching epoch), tflex_gyr (upper
# bound of the flex zone), ratio_young (youngest-vs-flex SFR ratio), and
# ratio_old_0..N-2 for the fixed old bins. Suess+2022 Table 3 sets tlast
# uniform in [0.01, 1.0] Gyr and a Student-t on every SFR ratio, here
# StudentT(0, 0.3, 2); tflex_gyr carries tengri's Uniform(1.0, 5.0).
#
# That tflex floor is the tlast CEILING, deliberately: the flexible zone is
# [tlast, tflex], so any joint draw with tlast > tflex gives it negative width,
# which annihilates the zone and lets the youngest bin overrun it. Priors that
# overlap cannot express that constraint, so the floor removes the overlap
# instead. The paper loses nothing: Suess+2022 fix tflex at 2 Gyr and draw
# tlast on [0.01, 1.0], and 2.0 remains the default here. Equality
# (tlast = tflex = 1.0) stays legal and is the only contact point: measured, it
# gives a zero-width flexible bin, a non-decreasing ladder, a finite
# non-negative history, mass closed to 1.3e-4 and a finite gradient in tflex.
# Pinned values bypass a prior, so `validate_psb_quench_ordering` below refuses
# a crossing that `Fixed()` would otherwise smuggle past this floor.
#
# Two tengri layout choices, recorded here because neither is the paper's own
# construction:
#
#   * The three fixed old bins are equal-width from `tflex_gyr` to the oldest
#     age reachable at this model's redshift (`age_universe_yr`, injected the
#     same way `psb_wild2020`'s burst already is; #2645), or 13.7 Gyr when that
#     injection is absent (`psb_continuity_flex`'s bare-function default).
#     Deriving them FROM `tflex_gyr` is what keeps the ladder ascending for
#     every value the Uniform(1.0, 5.0) prior can draw. Until #2184 this entry
#     spliced `tflex_gyr` in ahead of a fixed ladder starting at 0.3 Gyr, so the
#     ladder crossed itself over that whole prior, `jnp.searchsorted` ran on an
#     unsorted array, and the mass closed to 1-3 % instead of exactly.
#   * `ratio_old_0` ... `ratio_old_{n_fixed-1}` are ONE PER FIXED BIN (Suess+2022
#     Sect. 3.1.4's own count, not `n_fixed - 1`; #2612): every ratio is
#     YOUNGER over OLDER, `log10(SFR_i / SFR_{i+1})`, matching Prospector's
#     `psb` template (`prospect/models/transforms.py::psb_logsfr_ratios_to_masses_psb`)
#     and Synthesizer's `ContinuityPSB`. `ratio_old_0` LINKS the oldest
#     flexible bin to the youngest fixed bin (`log10(SFR_oldest_flex /
#     SFR_youngest_fixed)`); defaults to 0 (the two share an SFR), which is
#     the pre-#2612 behavior exactly. `ratio_old_{i>=1}` is the adjacent step
#     between fixed bins `i-1` and `i` (oldest fixed bin = reference, 0).
_N_PSB_OLD_RATIOS = PSB_FLEX_DEFAULT_N_FIXED

_register(
    SFHModelSpec(
        name="psb_suess2022",
        fn=psb_continuity_flex,
        params={
            "sfh_psb2022_log_total_mass": ParamDef(
                "log10 total stellar mass formed (Msun)",
                _always_true,
                "",
                Uniform(8.0, 12.0, default=10.0),
            ),
            "sfh_psb2022_tlast_gyr": ParamDef(
                "Quenching-onset lookback time (Gyr); width of the youngest bin",
                _lo_positive,
                "must have lo > 0",
                Fixed(0.1),
            ),
            "sfh_psb2022_tlast_frac": ParamDef(
                "Quenching-onset lookback time (youngest-bin width) as a fraction of age(z)",
                _lo_positive,
                "must have lo > 0",
                _AGE_FRAC_PRIORS["sfh_psb2022_tlast_frac"],
                gyr_twin="sfh_psb2022_tlast_gyr",
            ),
            "sfh_psb2022_tflex_gyr": ParamDef(
                "Upper boundary of the flexible quenching zone (Gyr); prior floor "
                "equals the tlast_gyr ceiling so the zone can never have negative width",
                _lo_positive,
                "must have lo > 0",
                Fixed(2.0),
            ),
            "sfh_psb2022_tflex_frac": ParamDef(
                "Upper boundary of the flexible quenching zone as a fraction of age(z)",
                _lo_positive,
                "must have lo > 0",
                _AGE_FRAC_PRIORS["sfh_psb2022_tflex_frac"],
                gyr_twin="sfh_psb2022_tflex_gyr",
            ),
            "sfh_psb2022_ratio_young": ParamDef(
                "log10(SFR_young / SFR_flex); large positive = recent burst",
                _always_true,
                "",
                StudentT(mu=0.0, sigma=0.3, df=2.0, default=0.0),
            ),
            **{
                f"sfh_psb2022_ratio_old_{i}": ParamDef(
                    (
                        "log10 SFR ratio: oldest flex bin / youngest fixed bin (link)"
                        if i == 0
                        else f"log10 SFR ratio old bin {i - 1}/{i}"
                    ),
                    _always_true,
                    "",
                    StudentT(mu=0.0, sigma=0.3, df=2.0, default=0.0),
                )
                for i in range(_N_PSB_OLD_RATIOS)
            },
        },
        settings={},
        internal_param_map={
            "sfh_psb2022_log_total_mass": ("log_total_mass", 1.0, 0.0),
            "sfh_psb2022_tlast_gyr": ("tlast_gyr", 1.0, 0.0),
            "sfh_psb2022_tflex_gyr": ("tflex_gyr", 1.0, 0.0),
            "sfh_psb2022_tlast_frac": ("sfh_psb2022_tlast_frac", 1.0, 0.0),
            "sfh_psb2022_tflex_frac": ("sfh_psb2022_tflex_frac", 1.0, 0.0),
            "sfh_psb2022_ratio_young": ("ratio_young", 1.0, 0.0),
            **{
                f"sfh_psb2022_ratio_old_{i}": (f"ratio_old_{i}", 1.0, 0.0)
                for i in range(_N_PSB_OLD_RATIOS)
            },
        },
        composition_type="additive",
    ),
    citation="Suess et al. 2022 (ApJ 935, 146); arXiv:2207.02883",
    short_doc=(
        "Post-starburst non-parametric SFH (Suess+22, nflex=1, nfixed=3): youngest "
        "bin [0, tlast] + a single flex bin [tlast, tflex] + three equal-width fixed "
        "old bins out to the age of the universe at this model's redshift, with "
        "StudentT(0, 0.3, df=2) ratios"
    ),
)


# --- psb_flex (Suess+2022 post-starburst with a RESOLVED flexible zone) ---
# The same physics, the same fixed section and the same ladder construction as
# ``psb_suess2022``, with one difference: the flexible zone [tlast, tflex] is
# cut into ``_N_PSB_FLEX_BINS`` equal-width bins whose relative amplitudes are
# the ``ratio_flex_*`` parameters, instead of being a single bin.
#
# Both entries run the same shape function, which returns a bit-identical
# history when no ``flex_*`` ratio is supplied, so ``psb_suess2022`` is exactly
# its ``nflex = 1`` case. That equivalence is pinned by
# ``tests/components/sfh/test_sfh_lookback_dpl_trunc_exp_psb_flex.py``.
#
# A third tengri layout choice on top of the two the ``psb_suess2022`` block
# records, and flagged for the same reason: the five flexible bins here are
# EQUAL-WIDTH with free amplitudes (``ratio_flex_*``), while Suess+2022
# Sect. 3.1.4 gives the flexible zone five bins of EQUAL MASS whose edges move.
# The two agree only for a flat history across the zone. Approximation, not
# equivalence.
#
# ``tflex_gyr``'s prior floor is the ``tlast_gyr`` ceiling here too, for the
# reason the ``psb_suess2022`` block states: overlapping priors would put
# negative-width flexible zones in the joint support.
#
# The flex-bin count is fixed at registration rather than settable per build:
# an SFH model's parameter list is read straight off its static registry
# entry, so a per-build count would need a new structural seam through the
# stellar component. This entry fixes five equal-width flexible bins and
# three equal-width fixed old bins. Pinning a ``ratio_flex_i`` at 0 merges
# its bin with the next one, so the coarser layouts stay reachable from this
# entry.
_N_PSB_FLEX_BINS = 5
_N_PSB_FLEX_RATIOS = _N_PSB_FLEX_BINS - 1
_N_PSB_FLEX_OLD_RATIOS = PSB_FLEX_DEFAULT_N_FIXED
_register(
    SFHModelSpec(
        name="psb_flex",
        fn=psb_continuity_flex,
        params={
            "sfh_psb_flex_log_total_mass": ParamDef(
                "log10 total stellar mass formed (Msun)",
                _always_true,
                "",
                Uniform(8.0, 12.0, default=10.0),
            ),
            "sfh_psb_flex_tlast_gyr": ParamDef(
                "Quenching-onset lookback time (Gyr); width of the youngest bin",
                _lo_positive,
                "must have lo > 0",
                Fixed(0.2),
            ),
            "sfh_psb_flex_tlast_frac": ParamDef(
                "Quenching-onset lookback time (youngest-bin width) as a fraction of age(z)",
                _lo_positive,
                "must have lo > 0",
                _AGE_FRAC_PRIORS["sfh_psb_flex_tlast_frac"],
                gyr_twin="sfh_psb_flex_tlast_gyr",
            ),
            "sfh_psb_flex_tflex_gyr": ParamDef(
                "Upper boundary of the flexible quenching zone (Gyr); prior floor "
                "equals the tlast_gyr ceiling so the zone can never have negative width",
                _lo_positive,
                "must have lo > 0",
                Fixed(2.0),
            ),
            "sfh_psb_flex_tflex_frac": ParamDef(
                "Upper boundary of the flexible quenching zone as a fraction of age(z)",
                _lo_positive,
                "must have lo > 0",
                _AGE_FRAC_PRIORS["sfh_psb_flex_tflex_frac"],
                gyr_twin="sfh_psb_flex_tflex_gyr",
            ),
            "sfh_psb_flex_ratio_young": ParamDef(
                "log10(SFR_young / SFR_flex_0); large positive = recent burst",
                _always_true,
                "",
                StudentT(mu=0.0, sigma=0.3, df=2.0, default=0.0),
            ),
            **{
                f"sfh_psb_flex_ratio_flex_{i}": ParamDef(
                    f"log10 SFR ratio flex bin {i}/{i + 1}",
                    _always_true,
                    "",
                    StudentT(mu=0.0, sigma=0.3, df=2.0, default=0.0),
                )
                for i in range(_N_PSB_FLEX_RATIOS)
            },
            **{
                f"sfh_psb_flex_ratio_old_{i}": ParamDef(
                    (
                        "log10 SFR ratio: oldest flex bin / youngest fixed bin (link)"
                        if i == 0
                        else f"log10 SFR ratio old bin {i - 1}/{i}"
                    ),
                    _always_true,
                    "",
                    StudentT(mu=0.0, sigma=0.3, df=2.0, default=0.0),
                )
                for i in range(_N_PSB_FLEX_OLD_RATIOS)
            },
        },
        settings={},
        internal_param_map={
            "sfh_psb_flex_log_total_mass": ("log_total_mass", 1.0, 0.0),
            "sfh_psb_flex_tlast_gyr": ("tlast_gyr", 1.0, 0.0),
            "sfh_psb_flex_tflex_gyr": ("tflex_gyr", 1.0, 0.0),
            "sfh_psb_flex_tlast_frac": ("sfh_psb_flex_tlast_frac", 1.0, 0.0),
            "sfh_psb_flex_tflex_frac": ("sfh_psb_flex_tflex_frac", 1.0, 0.0),
            "sfh_psb_flex_ratio_young": ("ratio_young", 1.0, 0.0),
            # The shape function counts its flexible bins off the ``flex_*``
            # kwarg names, so the internal name has to be exactly ``flex_i``.
            **{
                f"sfh_psb_flex_ratio_flex_{i}": (f"flex_{i}", 1.0, 0.0)
                for i in range(_N_PSB_FLEX_RATIOS)
            },
            **{
                f"sfh_psb_flex_ratio_old_{i}": (f"ratio_old_{i}", 1.0, 0.0)
                for i in range(_N_PSB_FLEX_OLD_RATIOS)
            },
        },
        composition_type="additive",
    ),
    citation="Suess et al. 2022 (ApJ 935, 146); arXiv:2207.02883",
    short_doc=(
        "Post-starburst non-parametric SFH with a resolved quenching zone "
        "(nflex=5, nfixed=3): youngest bin [0, tlast] + five equal-width flex "
        "bins out to tflex + three equal-width fixed old bins out to the age "
        "of the universe at this model's redshift"
    ),
)


# --- prospector_beta (Wang+2023): redshift-aware continuity SFH ---
# Same shape and ratio prior as `continuity`; differs by using
# redshift-dependent bin edges produced by `make_agebins_from_zred(zred)`.
# Edges are passed via the composer's `bin_edges_gyr` argument at build
# time (call `make_agebins_from_zred` in your recipe). The joint mass-z-SFR
# hierarchical prior from Wang+2023 is out of scope here.
_register(
    SFHModelSpec(
        name="prospector_beta",
        fn=continuity,
        params={
            "sfh_pbeta_log_total_mass": ParamDef(
                "log10 total stellar mass formed (Msun)",
                _always_true,
                "",
                Uniform(8.0, 12.0, default=10.0),
            ),
            **{
                f"sfh_pbeta_ratio_{i}": ParamDef(
                    f"log10 SFR ratio bin {i}/{i + 1}",
                    _always_true,
                    "",
                    StudentT(mu=0.0, sigma=0.3, df=2.0, default=0.0),
                )
                for i in range(6)
            },
        },
        settings={},
        internal_param_map={
            "sfh_pbeta_log_total_mass": ("log_total_mass", 1.0, 0.0),
            **{f"sfh_pbeta_ratio_{i}": (f"ratio_{i}", 1.0, 0.0) for i in range(6)},
        },
        composition_type="additive",
    ),
    citation="Wang et al. 2023 (arXiv:2302.08486); SFH shape from Leja+2019",
    short_doc=(
        "Prospector-beta: continuity SFH with redshift-aware bin edges from "
        "make_agebins_from_zred(zred); StudentT(0, 0.3, df=2) on log-SFR ratios"
    ),
)


# --- dense_basis (Iyer+2017, 2019): GP-SFH via mass-time quantiles ---
_register(
    SFHModelSpec(
        name="dense_basis",
        fn=dense_basis_latent,
        params={
            "sfh_db_log_total_mass": ParamDef(
                "log10 total stellar mass formed (Msun)",
                _always_true,
                "",
                Uniform(8.0, 12.0, default=10.0),
            ),
            "sfh_db_log_sfr_inst": ParamDef(
                "log10 instantaneous SFR at observation (Msun/yr)",
                _always_true,
                "",
                Uniform(-2.0, 3.0, default=0.0),
            ),
            **{
                f"sfh_db_tx_z_{i}": ParamDef(
                    (
                        f"Unit latent of ordered quantile time {i}"
                        " (stick-breaking; tx = ordered_tx_from_latents)"
                    ),
                    lambda lo, hi: lo >= 0 and hi <= 1,
                    "must be in [0, 1]",
                    Uniform(0.0, 1.0, default=0.5),
                )
                for i in range(3)  # default Nparam=3 → 3 ordered-latent parameters
            },
        },
        settings={
            "sfh_db_nparam": 3,
        },
        internal_param_map={
            "sfh_db_log_total_mass": ("log_total_mass", 1.0, 0.0),
            "sfh_db_log_sfr_inst": ("log_sfr_inst", 1.0, 0.0),
            **{f"sfh_db_tx_z_{i}": (f"tx_z_{i}", 1.0, 0.0) for i in range(3)},
        },
        composition_type="additive",
    ),
    short_doc="Dense-basis non-parametric SFH (Iyer+19) with ordered tx_z_* latents",
)
SFH_REGISTRY["db"] = SFH_REGISTRY["dense_basis"]


# --- dense_basis_pure: quantile-only GP-SFH (no SFR constraint, for field) ---
_register(
    SFHModelSpec(
        name="dense_basis_pure",
        fn=dense_basis_pure_latent,
        params={
            "sfh_dbp_log_total_mass": ParamDef(
                "log10 total stellar mass formed (Msun)",
                _always_true,
                "",
                Uniform(8.0, 12.0, default=10.0),
            ),
            **{
                f"sfh_dbp_tx_z_{i}": ParamDef(
                    (
                        f"Unit latent of ordered quantile time {i}"
                        " (stick-breaking; tx = ordered_tx_from_latents)"
                    ),
                    lambda lo, hi: lo >= 0 and hi <= 1,
                    "must be in [0, 1]",
                    Uniform(0.0, 1.0, default=0.5),
                )
                for i in range(3)
            },
        },
        settings={
            "sfh_dbp_nparam": 3,
        },
        internal_param_map={
            "sfh_dbp_log_total_mass": ("log_total_mass", 1.0, 0.0),
            **{f"sfh_dbp_tx_z_{i}": (f"tx_z_{i}", 1.0, 0.0) for i in range(3)},
        },
        composition_type="additive",
    ),
    short_doc="Dense-basis SFH without GP constraints, ordered tx_z_* latents",
)
SFH_REGISTRY["dbp"] = SFH_REGISTRY["dense_basis_pure"]


# ── Register burst (mixture) model ────────────────────────────────

_register(
    SFHModelSpec(
        name="burst",
        fn=triweight_burst,
        params={
            "sfh_burst_log_fburst": ParamDef(
                "log10 burst mass fraction",
                lambda lo, hi: hi < 0,
                "must have hi < 0 (fraction < 1)",
                Uniform(-3.0, -0.1, default=-1.0),
            ),
            "sfh_burst_log_tpeak_myr": ParamDef(
                "log10 burst peak time (Myr)", _always_true, "", Uniform(0.0, 3.0, default=2.0)
            ),
            "sfh_burst_log_tmax_myr": ParamDef(
                "log10 burst duration (Myr)", _always_true, "", Uniform(1.0, 4.0, default=2.5)
            ),
        },
        settings={},
        internal_param_map={
            "sfh_burst_log_fburst": ("log_fburst", 1.0, 0.0),
            "sfh_burst_log_tpeak_myr": ("log_tpeak_myr", 1.0, 0.0),
            "sfh_burst_log_tmax_myr": ("log_tmax_myr", 1.0, 0.0),
        },
        composition_type="mixture",
    ),
    short_doc="Triweight burst kernel (Zacharegkas+2025)",
)


# ── Register current-episode models (BEAGLE-style, decoupled) ─────────────
#
# A constant-SFR episode over the most recent Delta t, spliced over the smooth
# history by resolve_sfh (kernels: mean_sfh.current_episode and
# splice_current_episode). It is not a fraction of the formed mass (that is the
# ``burst`` mixture), and the GP ``field`` does not multiply it. The equations,
# bookkeeping and references live in the ``doc=`` fields below (shown by
# ``tengri.describe``).


def _recent_timescale_ok(lo, hi):
    """Episode duration must lie inside the registered [1, 1000] Myr range."""
    return lo >= 1.0 and hi <= 1000.0


def _recent_ssfr_ok(lo, hi):
    """Per-parameter specific-SFR bound: hi < -7.0 [log10 yr^-1].

    At Delta t = 10 Myr, log10 psi_S = -7.0 already gives psi_S Delta t = 1 (the
    pole), and at 100 Myr it gives 10. So this bound alone does not protect the
    100 Myr end of the free duration prior. The joint check at build
    (``Parameters._validate_sfr_pole``) is what refuses a box that reaches the pole.
    """
    return hi < -7.0


def _current_fn_placeholder(t_lookback, **kwargs):
    """Placeholder: the current episode is spliced in by :func:`resolve_sfh`.

    Raises
    ------
    RuntimeError
        Always: the episode needs the smooth history it replaces.
    """
    raise RuntimeError("current-episode fn should not be called directly; use resolve_sfh()")


_register(
    SFHModelSpec(
        name="recent",
        fn=_current_fn_placeholder,
        params={
            "sfh_recent_log_sfr": ParamDef(
                "log10 of the constant star-formation rate over the current episode [Msun/yr]",
                _always_true,
                "",
                Uniform(-3.0, 3.0, default=0.0),
            ),
            "sfh_recent_timescale_myr": ParamDef(
                "Duration of the current episode, Delta t (Myr)",
                _recent_timescale_ok,
                "must lie within [1, 1000] Myr",
                Fixed(10.0),
                free_prior=Uniform(10.0, 100.0),
            ),
        },
        settings={},
        internal_param_map={
            "sfh_recent_log_sfr": ("log_sfr", 1.0, 0.0),
            "sfh_recent_timescale_myr": ("timescale_yr", 1e6, 0.0),
        },
        composition_type="current",
        smooth_base="delayed",
    ),
    doc=(
        "Constant-SFR episode over the last Delta t, spliced over the smooth history. "
        "With t the lookback time and psi = 10**log_sfr [Msun/yr], the SFR is psi for "
        "0 <= t <= Delta t, and the smooth history S(t) outside it, rescaled so that "
        "its formed mass M_S is kept. The total formed mass is M_S + psi Delta t. "
        "Bookkeeping (BEAGLE convention): BEAGLE's ``mass`` includes the episode, so "
        "tengri's smooth ``log_total_mass`` is BEAGLE's M - psi Delta t, and BEAGLE's "
        "``mass`` is tengri's derived formed ``stellar_mass``. Cross-code: BEAGLE "
        "(Chevallard & Charlot 2016) sets the episode by ``sfr`` or ``specific_sfr`` "
        "and ``current_sfr_timescale``; BAGPIPES ``burst`` is set by a mass; CIGALE "
        "``sfhdelayedbq`` by a rate ratio; Prospector has no equivalent."
    ),
    short_doc="Constant-SFR current episode over the last Delta t, spliced over a smooth SFH",
    citation="Chevallard & Charlot 2016, MNRAS 462, 1415",
)

_register(
    SFHModelSpec(
        name="recent_ssfr",
        fn=_current_fn_placeholder,
        params={
            "sfh_recent_ssfr_log_ssfr": ParamDef(
                "log10 of the current episode's specific SFR [yr^-1]",
                _recent_ssfr_ok,
                "must have hi < -7.0; the joint pole check at build refuses psi_S Delta t >= 1",
                Uniform(-12.0, -7.3, default=-10.0),
            ),
            "sfh_recent_ssfr_timescale_myr": ParamDef(
                "Duration of the current episode, Delta t (Myr)",
                _recent_timescale_ok,
                "must lie within [1, 1000] Myr",
                Fixed(10.0),
                free_prior=Uniform(10.0, 100.0),
            ),
        },
        settings={},
        internal_param_map={
            "sfh_recent_ssfr_log_ssfr": ("log_ssfr", 1.0, 0.0),
            "sfh_recent_ssfr_timescale_myr": ("timescale_yr", 1e6, 0.0),
        },
        composition_type="current",
        smooth_base="delayed",
    ),
    doc=(
        "Current episode set by its specific SFR. psi_S = 10**log_ssfr [yr^-1] is "
        "defined against the total formed mass, psi_S = psi / (M_S + psi Delta t), "
        "which inverts to psi = psi_S M_S / (1 - psi_S Delta t). The map has a pole at "
        "psi_S Delta t = 1, so a prior whose joint upper bound reaches it is refused "
        "at build. The spliced SFH is the one ``recent`` gives at the converted psi. "
        "Bookkeeping and cross-code notes as for ``recent`` (BEAGLE sets the episode "
        "by ``specific_sfr``, Chevallard & Charlot 2016)."
    ),
    short_doc="Current episode set by its specific SFR, spliced over a smooth SFH (BEAGLE)",
    citation="Chevallard & Charlot 2016, MNRAS 462, 1415",
)


# ── Register field (modulator) model ──────────────────────────────


def _field_fn_placeholder(t_lookback, **kwargs):
    """Placeholder: field modulation is applied in the composed closure.

    Parameters
    ----------
    t_lookback : array_like, shape (n_age,)
        Lookback time [yr].
    **kwargs
        Unused.

    Returns
    -------
    NotImplemented
        This function should not be called directly.

    Raises
    ------
    RuntimeError
        Always: field modulation happens in :func:`resolve_sfh`, not here.

    Notes
    -----
    **JIT-compatible**: no, raises at runtime.

    """
    raise RuntimeError("field fn should not be called directly; use resolve_sfh()")


_register(
    SFHModelSpec(
        name="field",
        fn=_field_fn_placeholder,
        params={
            # Stochastic SFH (DRW correlated field).
            #
            # THE PRIORS BELOW ARE DELIBERATELY UNIFORM AND UNINFORMATIVE. The
            # literature supports a narrower, measured prior on tau (see below);
            # uniform is kept so the data, not the prior, drives the posterior,
            # and so a recovered value can be compared against the measurement
            # rather than assuming it. Both options are documented here so the
            # choice stays visible.
            #
            # What a DRW is, in this literature's terms: its PSD is
            # 1/(1 + (2 pi f tau)^2): slope 2 above the break, flat below. That
            # is exactly the alpha = 2 single-break case of Caplar & Tacchella
            # [1]_, so the model family matches their assumed form rather than
            # approximating it. It CANNOT represent the three-break PSD of
            # Tacchella, Forbes & Caplar [2]_ (inflow correlation time, gas
            # equilibrium timescale, molecular cloud lifetime); that needs a
            # flexible per-timescale PSD, not a single (sigma, tau).
            #
            # tau; MEASURED VALUE, not what is set here. Caplar & Tacchella [1]_
            # infer tau_break = 178 (+104, -66) Myr assuming alpha = 2, i.e.
            # galaxies lose memory of prior activity on ~200 Myr. The default of
            # 100 Myr below is LOW against that, and Uniform(10, 500) places most
            # of its mass above it. A measured-centered alternative would be a
            # lognormal about 178 Myr carrying the asymmetric +104/-66 spread.
            #
            # sigma; no PSD amplitude in dex is quoted by either reference; the
            # 0.3 dex default is consistent with the observed star-forming
            # main-sequence scatter (~0.2-0.4 dex) that [1]_ models.
            #
            # Recent context, NOT verified to this level of detail: Kravtsov &
            # Belokurov, "Stochastic star formation and the abundance of z>10
            # UV-bright galaxies", arXiv:2405.04578 (2024), require SFR
            # stochasticity rising with redshift (scatter in M_UV of ~0.75-2.0
            # mag) to reproduce the z>10 UV luminosity function. Their PSD form
            # and timescale were not confirmed against the text and must be read
            # from the paper before being cited for a number.
            #
            # References
            # ----------
            # .. [1] N. Caplar & S. Tacchella, "Stochastic modeling of
            #    star-formation histories I: the scatter of the star-forming main
            #    sequence", MNRAS, 487, 3845 (2019). arXiv:1901.07556.
            # .. [2] S. Tacchella, J. C. Forbes & N. Caplar, "Stochastic
            #    modelling of star-formation histories II: star-formation
            #    variability from molecular clouds and gas inflow", MNRAS (2020).
            #    DOI: 10.1093/mnras/staa1838. arXiv:2006.09382.
            # .. [3] K. G. Iyer et al., "The star formation history and
            #    variability of galaxies", MNRAS, 498, 430 (2020). [EAGLE
            #    decorrelation timescale; the source of the 100 Myr default]
            "sfh_field_psd_sigma": ParamDef(
                "PSD amplitude (dex)",
                _lo_nonneg,
                "must have lo >= 0",
                Uniform(0.01, 1.0, default=0.3),
            ),
            "sfh_field_psd_tau_myr": ParamDef(
                "PSD timescale (Myr)",
                _lo_positive,
                "must have lo > 0",
                Uniform(10.0, 500.0, default=100.0),
            ),
        },
        settings={
            "sfh_field_ngrid": 256,
            "sfh_field_model": "drw",
        },
        internal_param_map={
            "sfh_field_psd_sigma": ("psd_sigma", 1.0, 0.0),
            "sfh_field_psd_tau_myr": ("psd_tau_yr", 1e6, 0.0),
        },
        composition_type="modulator",
    ),
    short_doc=(
        "GP field modulator with DRW power spectrum; sampling coordinates "
        "selectable via sfh={'field_centering': a}"
    ),
)


# ── Composition: resolve_sfh() ────────────────────────────────────

#: ``dense_basis`` carries SFR-constraint points that pin the recent SFH, which
#: fights both the GP field modulator and the triweight burst kernel
#: (Zacharegkas+2025). Composing with either swaps in the quantile-only variant.
#: Its public parameters are prefixed ``sfh_dbp_*``, not ``sfh_db_*``.
_DB_TO_PURE: dict[str, str] = {"dense_basis": "dense_basis_pure", "db": "dbp"}

#: SFH names that compose with (rather than replace) the smooth model.
_COMPOSITORS: frozenset[str] = frozenset({"field", "burst"})


def apply_compositor_swap(names: list[str]) -> list[str]:
    """Apply the ``dense_basis`` → ``dense_basis_pure`` auto-swap (#1074).

    Every consumer that resolves an SFH name to a spec must apply this: the
    swap renames the public parameters (``sfh_db_*`` → ``sfh_dbp_*``), so a
    consumer that skips it looks up the wrong spec, fails to find the user's
    parameters, and silently substitutes registry defaults. That is exactly how
    ``tx_z_*`` became a no-op in the composite forward model (#1074).

    Parameters
    ----------
    names : list of str
        Requested SFH model names, e.g. ``["dense_basis", "field"]``.

    Returns
    -------
    list of str
        The names with ``dense_basis`` swapped for its pure variant when a
        compositor (``field`` or ``burst``) is present. Unchanged otherwise.
    """
    if not any(n in _COMPOSITORS for n in names):
        return list(names)
    return [_DB_TO_PURE.get(n, n) for n in names]


# The SFH models whose bin layout is user-settable via ``bin_edges_gyr``.
# Module scope, not a local inside ``resolve_sfh``: the live stellar component
# needs the same set to decide whether to forward the edges, and a second copy
# would drift (#1975).
_NONPARAM_NAMES = frozenset(
    {
        "continuity",
        "continuity_young_fraction",
        "dirichlet",
        "continuity_flex",
        "bursty_continuity",
        "psb_suess2022",
        "psb_flex",
        "prospector_beta",
    }
)


def _refuse_ladder_edge_count_mismatch(sfh_type: str, arr, n_declared: int, kind: str) -> None:
    """Raise if n_declared parameters do not match the bin-edge count.

    Parameters
    ----------
    sfh_type : str
        Registry name of the SFH.
    arr : ndarray
        Bin edges array.
    n_declared : int
        Number of declared ratio or z_frac parameters.
    kind : str
        Parameter class name: "ratio" or "z_frac".
    """
    n_needed = arr.shape[0] - 2
    if n_declared and n_needed != n_declared:
        raise ValueError(
            f"sfh type={sfh_type!r} declares {n_declared} {kind} parameters, which needs "
            f"{n_declared + 2} bin edges, but bin_edges_gyr has {arr.shape[0]}. Supply "
            f"{n_declared + 2} edges (for example tengri.make_agebins_from_zred(zred=...))."
        )


def validate_bin_edges_gyr(sfh_type, edges) -> None:
    """Reject a ``bin_edges_gyr`` array that the named SFH cannot use.

    Parameters
    ----------
    sfh_type : str
        Registry name of the SFH the edges are for.
    edges : array_like, shape (n_edges,)
        Candidate bin edges [Gyr], expected strictly ascending.

    Raises
    ------
    ValueError
        If the edges are not 1-D ascending, if the SFH does not take custom
        edges at all, or if a ``continuity``-shaped SFH is given a count its
        declared ratio parameters cannot fill.

    Notes
    -----
    Three families take a bin-count rule, each with its own parameter class.
    The models whose shape function *is* :func:`continuity` (``continuity``,
    ``bursty_continuity``, ``prospector_beta``) declare ``n_bins - 1`` ratio
    parameters, so ``n`` edges need exactly ``n - 2`` of them. The post-starburst
    models on :func:`psb_continuity_flex` (``psb_suess2022``, ``psb_flex``) read
    only the *length* and the last entry of the array, and their ``ratio_old_*``
    declare ONE PER FIXED BIN (#2612: the link plus the adjacent steps), which
    comes to ``n - 1``. The :func:`dirichlet` model declares ``n_bins - 1``
    stick-breaking variables ``z_frac_*``, one fewer than bins, so ``n`` edges
    again need ``n - 2`` of them.
    ``continuity_flex`` spends some of its parameters on bin *widths*, so the
    rule is not applied to it.

    A mismatched count is not cosmetic: the surplus parameters are swallowed by
    the SFH's ``**ratio_kwargs`` / ``**z_frac_kwargs``, sample a prior that
    reaches no bin, and change no output. That is the silent-config failure of
    #1975 one step later, so it is refused rather than warned about.
    """
    import numpy as _np

    arr = _np.asarray(edges, dtype=float)
    if arr.ndim != 1 or arr.shape[0] < 2:
        raise ValueError(
            f"bin_edges_gyr must be a 1-D array of at least 2 edges, got shape {arr.shape}."
        )
    if not _np.all(_np.diff(arr) > 0):
        raise ValueError(f"bin_edges_gyr must be strictly ascending, got {arr}.")

    if not isinstance(sfh_type, str):
        return
    if sfh_type not in _NONPARAM_NAMES:
        raise ValueError(
            f"bin_edges_gyr applies only to the non-parametric SFHs {sorted(_NONPARAM_NAMES)}, "
            f"not {sfh_type!r}. Passing it here would have no effect."
        )

    spec = SFH_REGISTRY.get(sfh_type)
    if spec is None:
        return

    if spec.fn is psb_continuity_flex:
        # Both post-starburst entries (``psb_suess2022`` since #2184, and
        # ``psb_flex``) read only the LENGTH and the last entry: the fixed old
        # bins are equal-width from ``tflex_gyr`` to ``edges[-1]``. So the
        # count rule is its own: ``n`` edges means ``n - 1`` fixed bins, which
        # take ``n - 1`` ``ratio_old_*`` parameters -- one per fixed bin (the
        # link plus the adjacent steps, #2612), not one per step. Surplus or
        # missing ones are swallowed by ``**ratio_kwargs`` and change no
        # output, which is the silent-config failure #1975 exists to refuse.
        n_old = sum(1 for name in spec.params if "ratio_old_" in name)
        n_needed = arr.shape[0] - 1
        if n_old and n_needed != n_old:
            raise ValueError(
                f"sfh type={sfh_type!r} declares {n_old} ratio_old parameters, which needs "
                f"{n_old + 1} bin edges, but bin_edges_gyr has {arr.shape[0]}. Supply "
                f"{n_old + 1} edges; only their count and their last entry (the oldest "
                "lookback time) are used, because the fixed bins are equal-width from "
                "tflex_gyr to that edge."
            )
        return

    if spec.fn is continuity:
        n_declared = sum(1 for name in spec.params if "ratio" in name)
        _refuse_ladder_edge_count_mismatch(sfh_type, arr, n_declared, "ratio")
        return

    if spec.fn is dirichlet:
        # Count z_frac_* from internal_param_map; the public names are
        # sfh_dir_z_*, but we count only internal names to match the actual
        # number of stick-breaking variables.
        n_declared = sum(
            1
            for _, (internal, _, _) in spec.internal_param_map.items()
            if internal.startswith("z_frac_")
        )
        _refuse_ladder_edge_count_mismatch(sfh_type, arr, n_declared, "z_frac")
        return


#: SFH families whose bin edges may differ per evaluation, arriving as a traced
#: ``sfh_bin_edges_gyr`` array instead of the build-time ladder (the batched
#: spectroscopic stack gives each galaxy its own). Their shape function reads the
#: whole ladder (:func:`continuity`, :func:`dirichlet`) and no declared prior
#: depends on where the edges sit; neither does bursty_continuity's declared
#: Student-t(sigma=1.0) prior, so its edges may also move per evaluation.
RUNTIME_BIN_EDGE_TYPES = frozenset(
    {"continuity", "prospector_beta", "dirichlet", "bursty_continuity"}
)


def runtime_bin_edges_count(sfh_type, configured_edges) -> int:
    """Edge count a runtime ``sfh_bin_edges_gyr`` array must have for this SFH.

    Parameters
    ----------
    sfh_type : str or list of str
        Registry name of the model's SFH (a list for a composite SFH).
    configured_edges : array_like, shape (n_edges,), or None
        The build-time bin edges [Gyr]; ``None`` means ``DEFAULT_BIN_EDGES_GYR``.

    Returns
    -------
    int
        ``n_edges`` of the build-time ladder. The declared ratio (or ``z_frac``)
        parameters fix the bin count, so a runtime ladder may move the edges but
        not add or remove one.

    Raises
    ------
    ValueError
        If ``sfh_type`` is not in :data:`RUNTIME_BIN_EDGE_TYPES` (composite SFHs
        included): the edges would reach no bin, or would disagree with a prior.
    """
    if not isinstance(sfh_type, str) or sfh_type not in RUNTIME_BIN_EDGE_TYPES:
        raise ValueError(
            f"per-evaluation sfh_bin_edges_gyr applies only to the SFH types "
            f"{sorted(RUNTIME_BIN_EDGE_TYPES)}, not {sfh_type!r}."
        )
    return len(DEFAULT_BIN_EDGES_GYR) if configured_edges is None else len(configured_edges)


#: SFH families whose flexible zone spans ``[tlast_gyr, tflex_gyr]`` and which
#: therefore need those two ordered.
_PSB_QUENCH_TYPES = frozenset({"psb_suess2022", "psb_flex"})


def psb_quench_param_names(sfh_type) -> tuple[str, str] | None:
    """The fully-prefixed quench-epoch parameter names of a post-starburst entry.

    Parameters
    ----------
    sfh_type : str
        Registry name of an SFH.

    Returns
    -------
    tuple of str, or None
        ``(tlast_gyr, tflex_gyr)`` fully prefixed for this entry, or ``None``
        for any SFH that has no flexible quenching zone.

    Notes
    -----
    Exists so a caller can look these two parameters up in a user's group dict
    under every spelling the grammar accepts without hard-coding the prefix,
    which differs between the two post-starburst entries.
    """
    if not isinstance(sfh_type, str) or sfh_type not in _PSB_QUENCH_TYPES:
        return None
    spec = SFH_REGISTRY.get(sfh_type)
    if spec is None:
        return None
    prefix = _spec_public_prefix(spec)
    return f"{prefix}tlast_gyr", f"{prefix}tflex_gyr"


def psb_quench_frac_names(sfh_type) -> tuple[str, str] | None:
    """The fraction twins of :func:`psb_quench_param_names` (#2748).

    Parameters
    ----------
    sfh_type : str
        Registry name of an SFH.

    Returns
    -------
    tuple of str, or None
        ``(tlast_frac, tflex_frac)`` fully prefixed, or ``None`` for any SFH
        that has no flexible quenching zone.
    """
    gyr_names = psb_quench_param_names(sfh_type)
    if gyr_names is None:
        return None
    return tuple(name[: -len("_gyr")] + "_frac" for name in gyr_names)


def _reachable_range(spec, public_name, given):
    """Smallest and largest value a build can give one parameter, or None.

    ``given`` is what the grammar resolved for it: ``None`` or ``Fixed(DEFAULT)``
    for "not named", which pins the registry default; the ``FREE`` sentinel for
    the declared prior; a ``Fixed`` for a pinned scalar; any other
    ``Distribution`` for a caller-supplied prior. Returns ``None`` for a form
    this cannot read, so an unknown input is never turned into a false refusal.
    """
    from tengri.parameters.priors import _is_default_fixed
    from tengri.parameters.sentinels import DEFAULT, FREE

    declared = spec.params[public_name].default
    if given is None or given is DEFAULT or _is_default_fixed(given):
        value = float(declared.default)
        return value, value
    if given is FREE:
        lo, hi = declared.bounds
        return float(lo), float(hi)
    if isinstance(given, Fixed):
        value = given.value
        if not isinstance(value, (int, float)):
            return None
        return float(value), float(value)
    if isinstance(given, Distribution):
        lo, hi = given.bounds
        if not (math.isfinite(lo) and math.isfinite(hi)):
            return None
        return float(lo), float(hi)
    if isinstance(given, (int, float)):
        return float(given), float(given)
    return None


def _is_named_gyr(value) -> bool:
    """True when a Gyr quench time is given for the build, not left to its default."""
    from tengri.parameters.priors import _is_default_fixed
    from tengri.parameters.sentinels import DEFAULT

    return value is not None and value is not DEFAULT and not _is_default_fixed(value)


def _describe_quench_range(name, rng) -> str:
    if rng[0] == rng[1]:
        return f"{name}={rng[0]:g} (pinned)"
    return f"{name} in [{rng[0]:g}, {rng[1]:g}]"


def _refuse_crossed_ranges(sfh_type, last, flex, labels, unit) -> None:
    """Raise ``ValueError`` when ``last`` can exceed ``flex``; ``None`` ranges pass.

    ``last`` and ``flex`` are ``(lo, hi)`` pairs in one unit, or ``None`` for a
    form that cannot be read (never turned into a refusal).
    """
    if last is None or flex is None or last[1] <= flex[0]:
        return
    lo_label, hi_label = labels
    raise ValueError(
        f"sfh type={sfh_type!r} would put the flexible quenching zone "
        f"[{lo_label}, {hi_label}] at negative width: "
        f"{_describe_quench_range(lo_label, last)} reaches "
        f"{last[1]:g}{unit}, above {_describe_quench_range(hi_label, flex)} at "
        f"{flex[0]:g}{unit}. The zone starts at {lo_label} and ends at {hi_label}, so "
        f"{lo_label} must stay at or below {hi_label} everywhere the build can "
        f"reach; a crossing annihilates the flexible bin and lets the youngest "
        f"bin overrun it, with the mass still closing and nothing raised. Raise "
        f"{hi_label} above {last[1]:g}{unit}, or pin {lo_label} at or below "
        f"{flex[0]:g}{unit}."
    )


def _redshift_age_range_gyr(redshift):
    """Smallest and largest age(z) [Gyr] a build's redshift can give, or None.

    ``redshift`` is the resolved redshift ``Distribution`` (a ``Fixed`` gives a
    single age). ``None`` is returned for anything unreadable, so a fraction of
    age(z) is then left unconverted rather than guessed at.
    """
    from tengri.cosmology import age_at_z

    if isinstance(redshift, Fixed):
        z_lo = z_hi = redshift.value
    elif isinstance(redshift, Distribution):
        z_lo, z_hi = redshift.bounds
    else:
        return None
    if not (isinstance(z_lo, (int, float)) and isinstance(z_hi, (int, float))):
        return None
    if not (math.isfinite(z_lo) and math.isfinite(z_hi)):
        return None
    return float(age_at_z(z_hi)), float(age_at_z(z_lo))


def _quench_time_choice(gyr_name, frac_name, resolved, user_named):
    """The name and unit under which one quench time survives in ``resolved``.

    After the grammar settles each ``*_gyr`` / ``*_frac`` pair exactly one of
    the two remains; if both are present the user-named one wins, then the
    fraction. ``None`` when neither is present.
    """
    has_gyr = gyr_name in resolved
    has_frac = frac_name in resolved
    if has_gyr and (not has_frac or gyr_name in user_named):
        return gyr_name, "gyr"
    if has_frac:
        return frac_name, "frac"
    return None


def validate_psb_quench_ordering(sfh_type, resolved, *, user_named=(), redshift=None) -> None:
    """Refuse a post-starburst build whose flexible zone could have negative width.

    Parameters
    ----------
    sfh_type : str
        Registry name of the SFH being built. Any family other than a
        post-starburst one returns immediately.
    resolved : mapping of str to Distribution
        The build's resolved priors, keyed by full public name, as they stand
        after wildcard expansion and after each ``*_gyr`` / ``*_frac`` pair has
        been settled to one member. A name the wildcard freed or pinned is
        read exactly like one the user wrote; a pair with neither member
        present (the SFH is not part of the build) passes.
    user_named : iterable of str, optional
        Full names the user wrote explicitly, as opposed to ones a wildcard or
        a default supplied. Only these can make a mixed-units build an error.
    redshift : Distribution or None, optional
        The resolved redshift. Needed only to compare a fraction of age(z)
        with a time in Gyr; without it such a pair is not ordered.

    Raises
    ------
    ConfigError
        If the user wrote the two quench times in mixed units, a fraction for
        one and Gyr for the other.
    ValueError
        If some ``tlast`` the build can reach is strictly greater than some
        ``tflex`` it can reach.

    Notes
    -----
    The flexible zone is ``[tlast, tflex]``, the middle part of the three-part
    history of Suess et al. (2022, ApJ 935, 146; arXiv:2207.02883, Sect. 3.1.4):
    ``tlast`` is the width of the last time bin, uniform on [0.01, 1.0] Gyr
    (their Table 3), and the fixed old bins end ``tflex`` before the
    observation (2 Gyr in the paper). The declared priors cannot cross,
    because ``tflex``'s floor is ``tlast``'s ceiling, but a pinned value
    bypasses its prior, so a build can still ask for ``tlast > tflex``.
    Nothing downstream raises there: the ladder stops ascending, the flexible
    bin takes a negative width, the youngest bin overruns it, and the total
    mass still closes, because the same signed widths that build the history
    also normalize it. Measured at
    ``tlast_gyr = 1.0, tflex_gyr = 0.5``: ladder ``[0, 1.0, 0.5, 4.9, 9.3,
    13.7]``, integrated mass 1.000128 of the declared total. Silent, so it is
    refused here rather than left to a mass-closure test that cannot see it.

    The check reads ``resolved``, not the user's dict, because ``all_params:
    FREE`` frees the ``*_frac`` timings the user never wrote, and a ``*_gyr``
    pin beside one of those is a crossing the user's keys alone do not show.

    Two times in the same unit are ordered in that unit. Two fractions need no
    redshift: both scale with the same age(z), so ``tlast <= tflex`` as
    fractions is ``tlast <= tflex`` in Gyr at any z. A fraction beside a Gyr
    time that no one wrote as a fraction (a wildcard or default supplied it) is
    converted to Gyr over the ages the build's redshift can give,
    ``[frac_lo * age(z_max), frac_hi * age(z_min)]``. The Gyr end is a constant
    pin, so only the fraction end depends on the redshift and this range is
    exactly the set of values the build can reach: the conversion is exact.

    Equality is legal, and is the single point the two priors share. Measured at
    ``tlast_gyr = tflex_gyr = 1.0``: the flexible bin has zero width, the ladder
    is non-decreasing, the history is finite and non-negative, the mass closes
    to 1.3e-4 (the same as its neighbors), and ``d/d tflex_gyr`` is finite and
    continuous with the interior.

    **JIT-compatible**: not applicable; a build-time check on Python objects.
    """
    from tengri.config.exceptions import ConfigError

    gyr_names = psb_quench_param_names(sfh_type)
    if gyr_names is None:
        return
    frac_names = psb_quench_frac_names(sfh_type)
    user_named = frozenset(user_named)
    spec = SFH_REGISTRY[sfh_type]
    chosen = [
        _quench_time_choice(g, f, resolved, user_named) for g, f in zip(gyr_names, frac_names)
    ]
    if None in chosen:
        return
    (last_name, last_unit), (flex_name, flex_unit) = chosen
    last = _reachable_range(spec, last_name, resolved[last_name])
    flex = _reachable_range(spec, flex_name, resolved[flex_name])
    prefix = _spec_public_prefix(spec)
    labels = (last_name[len(prefix) :], flex_name[len(prefix) :])
    if last_unit == flex_unit:
        unit = " of age(z)" if last_unit == "frac" else " Gyr"
        _refuse_crossed_ranges(sfh_type, last, flex, labels, unit)
        return
    frac_name = last_name if last_unit == "frac" else flex_name
    if frac_name in user_named:
        raise ConfigError(
            f"sfh type={sfh_type!r} gives the two quench times in mixed units: "
            "tlast and tflex must both be fractions of age(z) (tlast_frac, "
            "tflex_frac), or both in Gyr (tlast_gyr, tflex_gyr). A fraction of "
            "age(z) cannot be ordered against a time in Gyr without the "
            "redshift."
        )
    ages = _redshift_age_range_gyr(redshift)
    if ages is None:
        raise ConfigError(
            f"sfh type={sfh_type!r} gives the two quench times in mixed units "
            f"({last_name!r} as {last_unit}, {flex_name!r} as {flex_unit}) and the "
            "redshift is missing or unreadable, so a fraction of age(z) cannot be "
            "converted to Gyr to order them. Pass the resolved redshift, or give "
            "both times in the same unit."
        )
    if last is None or flex is None:
        return
    if last_unit == "frac":
        last = (last[0] * ages[0], last[1] * ages[1])
        labels = (f"{labels[0]} x age(z)", labels[1])
    else:
        flex = (flex[0] * ages[0], flex[1] * ages[1])
        labels = (labels[0], f"{labels[1]} x age(z)")
    _refuse_crossed_ranges(sfh_type, last, flex, labels, " Gyr")


def _spec_public_prefix(spec) -> str:
    """The ``sfh_<abbrev>_`` prefix every parameter of an SFH spec shares.

    Parameters
    ----------
    spec : SFHModelSpec
        A registered SFH model specification.

    Returns
    -------
    str
        The shared prefix (``"sfh_norm_"``, ``"sfh_cont_"``, ``"sfh_db_"``),
        or ``""`` when the spec declares no parameters or its names share no
        such prefix.

    Notes
    -----
    **JIT-compatible**: no; build-time introspection of the registry.

    A type's public prefix is not derivable from its name alone: nine families
    abbreviate (``continuity`` declares ``sfh_cont_*``, ``dirichlet``
    ``sfh_dir_*``, ``dense_basis`` ``sfh_db_*``, ``psb_wild2020``
    ``sfh_psb_*``, ...). Every abbreviation is a single token after ``sfh_``,
    which is what makes the two candidates below exhaustive: the type's own
    name first, then the one token the first parameter spells.
    """
    names = tuple(spec.params or ())
    if not names:
        return ""
    by_type = f"sfh_{spec.name}_"
    if all(n.startswith(by_type) for n in names):
        return by_type
    parts = names[0].split("_")
    if len(parts) < 3 or parts[0] != "sfh":
        return ""
    abbrev = f"sfh_{parts[1]}_"
    return abbrev if all(n.startswith(abbrev) for n in names) else ""


def _instance_repeated_spec(spec, ordinal: int):
    """Give the ``ordinal``-th occurrence of an SFH type its own parameter names.

    Parameters
    ----------
    spec : SFHModelSpec
        The registry entry for the repeated type.
    ordinal : int
        1-based occurrence index within the composition list.

    Returns
    -------
    SFHModelSpec
        ``spec`` unchanged for ``ordinal == 1``; otherwise a copy whose public
        parameter names carry the ordinal, e.g. ``sfh_norm_log_total_mass`` ->
        ``sfh_norm_2_log_total_mass``.

    Raises
    ------
    ValueError
        If the type declares no shared public prefix to insert the ordinal
        into, so a repeat could not be named without colliding.

    Notes
    -----
    **JIT-compatible**: no; build-time.

    Only the *public* names change. The internal kwargs, the callable, the
    settings and ``spec.name`` are the type's own and stay put: the composed
    closure dispatches additive members by public name, so two instances of one
    family reach their shared internal ``log_total_mass`` from different public
    parameters, exactly as two *different* families already do (#372).
    """
    if ordinal == 1:
        return spec
    prefix = _spec_public_prefix(spec)
    if not prefix:
        raise ValueError(
            f"SFH type {spec.name!r} cannot be repeated in a composition: its "
            "parameters share no 'sfh_<type>_' prefix to number, so the second "
            "instance would collide with the first. List it once."
        )
    cut = len(prefix)

    def _numbered(name: str) -> str:
        return f"{prefix}{ordinal}_{name[cut:]}"

    # Group-transform latents belong to the plain family alone, never to a composite: a
    # numbered copy would be a free parameter nothing maps back to its physical names.
    latents = all_latent_names()
    return spec._replace(
        params={_numbered(k): v for k, v in spec.params.items() if k not in latents},
        internal_param_map={
            _numbered(k): v for k, v in spec.internal_param_map.items() if k not in latents
        },
    )


def _mix_burst_mass_fraction(t_lookback, smooth, burst_shape, f):
    r"""Mix a burst into a smooth SFH at a fixed fraction of the formed mass.

    Parameters
    ----------
    t_lookback : array_like, shape (n_age,)
        Lookback time [yr]. The evaluation grid; may ascend or descend.
    smooth : array_like, shape (n_age,)
        Summed additive (smooth) SFH on that grid [Msun/yr].
    burst_shape : array_like, shape (n_age,)
        Unnormalized, non-negative burst kernel on that grid [dimensionless].
    f : float
        Burst mass fraction, :math:`f = 10^{\log f_{\rm burst}} \in [0, 1)`.

    Returns
    -------
    ndarray, shape (n_age,)
        Mixed SFH [Msun/yr] whose time integral equals that of ``smooth``.

    Notes
    -----
    **JIT-compatible**: yes, JIT/grad/vmap-safe (no host-side branching, no
    Python floats read off traced values).

    With :math:`M = \int \mathrm{SFR}_{\rm smooth}\,\mathrm{d}t` the mass the
    smooth members form on this grid, and :math:`B(t)` the burst kernel,

    .. math::

        \mathrm{SFR}(t) = (1 - f)\,\mathrm{SFR}_{\rm smooth}(t)
                        + f\,M\,\frac{B(t)}{\int B\,\mathrm{d}t}

    where :math:`t` is lookback time [yr], :math:`\mathrm{SFR}` is [Msun/yr],
    :math:`M` is [Msun] and :math:`B` is dimensionless. Both terms integrate to
    :math:`(1-f)M` and :math:`fM`, so :math:`\int \mathrm{SFR}\,\mathrm{d}t = M`
    exactly: adding a burst redistributes formed mass in time, it never creates
    or destroys it. The burst therefore carries exactly the fraction :math:`f`
    of the formed mass its parameter is named for, and wherever :math:`B` is
    zero the history is the smooth one scaled by exactly :math:`1 - f`.

    Both integrals are trapezoidal on the caller's grid, so their ratio is
    invariant under reversing it (a descending ``t_lookback`` flips the sign of
    both). Integrating on the evaluation grid rather than reading the members'
    declared ``log_total_mass`` is what makes the conservation exact rather than
    approximate, and it is the only option that also covers the additive
    families that declare no total mass (tabulated, non-parametric,
    ``dense_basis``).

    A burst whose compact support misses the grid entirely integrates to zero;
    it then contributes nothing and the mixing fraction is zeroed with it, so
    the formed mass is still :math:`M`. The double ``where`` is the standard JAX
    safe-divide guard: a NaN in the unused branch would still poison the
    gradient.
    """
    m_smooth = formed_mass(smooth, t_lookback)
    s_burst = formed_mass(burst_shape, t_lookback)
    live = jnp.abs(s_burst) > 0.0
    safe = jnp.where(live, s_burst, 1.0)
    f_eff = jnp.where(live, f, 0.0)
    return (1.0 - f_eff) * smooth + f_eff * m_smooth * burst_shape / safe


def _member_formed_mass(kw_i, sfr, t_lookback):
    """Formed mass of one smooth member: its declared mass, else its integral.

    A member that declares ``log_total_mass`` keeps that formed mass exactly,
    ``10**log_total_mass``. A member that does not (tabulated, non-parametric,
    ``dense_basis``) contributes the trapezoidal integral of its own SFR, the
    same quantity the mixture compositor uses.
    """
    if "log_total_mass" in kw_i:
        return 10.0 ** kw_i["log_total_mass"]
    return formed_mass(sfr, t_lookback)


#: Spellings of the retired per-family age-of-universe setting. The age is a
#: function of the redshift and the cosmology, never a free setting (#2592).
_AGE_UNIVERSE_SETTING_KEYS: dict[str, str] = {
    "sfh_db_age_universe_gyr": "dense_basis",
    "sfh_dbp_age_universe_gyr": "dense_basis_pure",
}


def age_universe_setting_error(key: str) -> ConfigError:
    """The one message the age-of-universe settings get, wherever written.

    Parameters
    ----------
    key : str
        The spelling the caller wrote (a key of ``_AGE_UNIVERSE_SETTING_KEYS``).

    Returns
    -------
    ConfigError
        Stating that the tx quantiles are fractions of the age of the universe
        at the galaxy's redshift, which follows from the redshift and the
        cosmology and is not a setting (Iyer et al. 2019).
    """
    family = _AGE_UNIVERSE_SETTING_KEYS[key]
    return ConfigError(
        f"{key!r} is not a setting: the {family!r} tx quantiles are fractions of "
        f"the age of the universe at the galaxy's redshift, which is fixed by "
        f"the redshift and the cosmology (Iyer et al. 2019). Set the redshift or "
        f"the cosmology instead (#2592)."
    )


#: Removed SFH type names and what to write instead. Only refusals read this.
RETIRED_SFH_TYPES: dict[str, str] = {"double_powerlaw": "dpl"}


def resolve_sfh(
    mean_sfh_type: str | list[str],
    bin_edges_gyr: object = None,
) -> tuple[object, dict[str, ParamDef], dict[str, tuple[str, float, float]], dict[str, Any]]:
    r"""Resolve SFH specification to a composed function + params.

    Parameters
    ----------
    mean_sfh_type : str or list[str]
        Model name(s). E.g., ``"tsnorm"`` or ``["tsnorm", "burst", "field"]``.
    bin_edges_gyr : array-like, shape (n_bins+1,), optional
        Custom age bin edges [Gyr] for ``continuity`` and ``dirichlet`` models.
        When provided, overrides the default ``DEFAULT_BIN_EDGES_GYR``. Use
        ``make_agebins_from_zred`` to generate redshift-appropriate edges.
        Ignored for non-nonparametric models. Default None (use model default).

    Returns
    -------
    composed_fn : callable
        Pure JAX function ``fn(t_lookback, **all_internal_kwargs) -> SFR``
        [Msun/yr].
    merged_params : dict[str, ParamDef]
        All fittable parameters across selected models.
    merged_param_map : dict[str, tuple[str, float, float]]
        Public name -> (internal, scale, offset) for all params.
    merged_settings : dict[str, Any]
        Non-fittable settings (e.g., sfh_field_ngrid).

    Raises
    ------
    KeyError
        If a model name is not in the registry.
    ValueError
        If composition constraints are violated (e.g., >1 burst, no smooth component),
        or if ``bin_edges_gyr`` is provided for a nonparametric SFH and its bin count
        does not match the declared parameter count (see ``validate_bin_edges_gyr``).

    Notes
    -----
    **JIT-compatible**: yes, returns a JIT-compatible closure (composed_fn).

    Composition rules:

    - **Additive**: smooth models summed. E.g., ``["tsnorm", "dpl"]`` yields
      ``SFR_total = SFR_tsnorm + SFR_dpl``.
    - **Mixture** (burst): the burst takes a fraction
      :math:`f = 10^{\log f_{\rm burst}}` of the mass the smooth members form,
      and the smooth history is scaled by :math:`1 - f` to make room for it.
      With :math:`M = \int \mathrm{SFR}_{\rm smooth}\,\mathrm{d}t` [Msun] over
      the evaluation grid and :math:`B(t)` the burst kernel,

      .. math::

          \mathrm{SFR}(t) = (1 - f)\,\mathrm{SFR}_{\rm smooth}(t)
                          + f\,M\,\frac{B(t)}{\int B\,\mathrm{d}t}

      where :math:`t` is lookback time [yr] and :math:`\mathrm{SFR}` is
      [Msun/yr]. The formed mass is :math:`M` whether or not a burst is
      present, and wherever :math:`B` vanishes the history is exactly
      :math:`1 - f` times the smooth one.
    - **Modulator** (field): multiplicative GP modulation. E.g.,
      ``["tsnorm", "field"]`` yields ``SFR = SFR_tsnorm * exp(gp_x - K_0/2)``.
    - **Current episode** (``recent``, ``recent_ssfr``): a constant SFR
      :math:`\psi` over the last :math:`\Delta t`, spliced over the smooth
      history after the field step. The smooth members keep their declared
      formed mass :math:`M_S` (the sum of their ``10**log_total_mass``), so the
      total is :math:`M_S + \psi\,\Delta t`. ``recent_ssfr`` takes the
      specific SFR and inverts it with :math:`\psi = \psi_S M_S /
      (1 - \psi_S \Delta t)`. At most one episode is allowed, and it needs a
      smooth member. The GP field does not multiply the episode. Reference: BEAGLE
      (Chevallard & Charlot 2016).

    **Repeated members.** A type may appear more than once:
    ``["norm", "norm"]`` is two Gaussian bursts, ``["const", "norm", "norm"]``
    a plateau under two of them. The k-th occurrence (k >= 2) takes the type's
    public prefix with the ordinal appended -- ``sfh_norm_log_total_mass`` for
    the first, ``sfh_norm_2_log_total_mass`` for the second,
    ``sfh_norm_3_...`` for the third -- with the same priors, defaults and
    internal kwargs as the base entry, and dispatches to its own callable. The
    grammar's short key for a repeat keeps the ordinal
    (``norm_2_log_total_mass``). Only additive members can usefully repeat: a
    second ``burst`` or ``field`` is still refused by the one-mixture and
    one-modulator rules below.

    Auto-swap: ``dense_basis`` → ``dense_basis_pure`` if burst or field is
    present (to avoid SFR constraint interference with composition).

    Examples
    --------
    >>> from tengri import resolve_sfh
    >>> fn, params, param_map, settings = resolve_sfh("dpl")
    >>> "sfh_dpl_alpha" in params
    True
    >>> fn  # doctest: +ELLIPSIS
    <function ...>

    """
    if isinstance(mean_sfh_type, str):
        mean_sfh_type = [mean_sfh_type]

    mean_sfh_type = apply_compositor_swap(mean_sfh_type)

    # Look up models. A type may appear more than once -- ``["norm", "norm"]``
    # is two Gaussian bursts, a shape no single spec expresses -- so each
    # occurrence after the first is instanced under its own public names
    # (``_instance_repeated_spec``).
    specs = []
    occurrences: dict[str, int] = {}
    for name in mean_sfh_type:
        if name not in SFH_REGISTRY:
            valid = sorted(SFH_REGISTRY.keys())
            hint = f" Write {RETIRED_SFH_TYPES[name]!r}." if name in RETIRED_SFH_TYPES else ""
            raise KeyError(f"Unknown SFH model '{name}'.{hint} Valid models: {valid}")
        occurrences[name] = occurrences.get(name, 0) + 1
        specs.append(_instance_repeated_spec(SFH_REGISTRY[name], occurrences[name]))

    additive = [s for s in specs if s.composition_type == "additive"]
    mixtures = [s for s in specs if s.composition_type == "mixture"]
    modulators = [s for s in specs if s.composition_type == "modulator"]
    currents = [s for s in specs if s.composition_type == "current"]

    if len(currents) > 1:
        raise ValueError(
            "At most one current episode per composition (recent or recent_ssfr); "
            f"got {[c.name for c in currents]}"
        )
    if currents and not additive:
        raise ValueError(
            f"current episode {currents[0].name!r} needs a smooth member to splice "
            "over: list one additive SFH (e.g. 'delayed') alongside it"
        )
    if len(mixtures) > 1:
        raise ValueError("At most one mixture component (burst) allowed")
    if len(modulators) > 1:
        raise ValueError("At most one modulator component (field) allowed")
    if len(additive) == 0:
        raise ValueError("At least one additive (smooth) SFH component required")

    # Merge params, param_map, settings: check for collisions
    merged_params: dict[str, ParamDef] = {}
    merged_param_map: dict[str, tuple[str, float, float]] = {}
    merged_settings: dict[str, Any] = {}

    for s in specs:
        for pname, pdef in s.params.items():
            if pname in merged_params:
                raise ValueError(f"Parameter name collision: '{pname}' appears in multiple models")
            merged_params[pname] = pdef
        merged_param_map.update(s.internal_param_map)
        merged_settings.update(s.settings)

    # The age of the universe is derived from the redshift and cosmology, so
    # the retired settings keys are refused wherever they appear.
    for retired_key in _AGE_UNIVERSE_SETTING_KEYS:
        if retired_key in merged_settings:
            raise age_universe_setting_error(retired_key)

    # Build per-spec dispatch info for each additive component.
    #
    # Each entry holds: (callable, public->internal map, set of internal names).
    # The composer dispatches PER-COMPONENT using the public-name map so that
    # two additive SFHs sharing the same internal kwarg (e.g. ``log_total_mass``
    # for any two parametric SFHs after the 2026-05-25 normalization refactor)
    # do not collide. See #372 for the bug this fixes.
    additive_info = []
    for s in additive:
        pub_to_internal = dict(
            s.internal_param_map
        )  # public_name -> (internal_name, scale, offset)
        internal_names = {v[0] for v in pub_to_internal.values()}
        fn_i = s.fn
        if bin_edges_gyr is not None and s.name in _NONPARAM_NAMES:
            validate_bin_edges_gyr(s.name, bin_edges_gyr)
            fn_i = functools.partial(fn_i, bin_edges_gyr=bin_edges_gyr)
        additive_info.append((fn_i, pub_to_internal, internal_names))

    has_burst = len(mixtures) > 0
    burst_info = None
    if has_burst:
        bs = mixtures[0]
        burst_pub_to_internal = dict(bs.internal_param_map)
        burst_internal = {v[0] for v in burst_pub_to_internal.values()}
        burst_info = (bs.fn, burst_pub_to_internal, burst_internal)

    has_field = len(modulators) > 0

    current_info = None
    if currents:
        cs = currents[0]
        current_info = (
            dict(cs.internal_param_map),
            {v[0] for v in cs.internal_param_map.values()},
        )

    def _build_component_kw(kw, pub_to_internal, internal_names, *, skip=()):
        """Slice ``kw`` to the internal kwargs this component expects.

        Prefers per-spec public-name entries (``sfh_X_log_total_mass``) so two
        additive components sharing an internal name (``log_total_mass``) each
        get their own value. Falls back to the internal-name entry for
        backward compatibility with callers that pre-translated.

        ``kw[public]`` is assumed already scaled/offset by the upstream
        translator (``parameters/translate.py::get_internal_params``), so the
        composer copies the value verbatim under its internal kwarg name.
        """
        kw_i = {}
        for pub_name, (intl_name, _scale, _offset) in pub_to_internal.items():
            if intl_name in skip:
                continue
            if pub_name in kw:
                kw_i[intl_name] = kw[pub_name]
            elif intl_name in kw:
                kw_i[intl_name] = kw[intl_name]
        return kw_i

    def _member_kw(kw, fn_i, pub_to_internal, internal_names):
        """Keyword arguments of one additive member, its age of the universe included."""
        kw_i = _build_component_kw(kw, pub_to_internal, internal_names)
        if fn_i is psb_continuity_flex and "age_universe_yr" not in kw:
            # No silent 13.7 Gyr fallback on the registry route (#2645): the
            # fixed old bins must end at age(z), which only the caller knows.
            raise ValueError(
                "psb_continuity_flex (psb_flex, psb_suess2022) needs age_universe_yr: "
                "the age of the universe at the evaluation redshift [yr]; the "
                "registry route does not fall back to a constant 13.7 Gyr (#2645)"
            )
        if fn_i in (
            psb_wild2020,
            psb_continuity_flex,
            dense_basis_latent,
            dense_basis_pure_latent,
        ) and ("age_universe_yr" in kw):
            # Age-of-universe-dependent families anchor their time axis to
            # age(z): dense_basis_latent / dense_basis_pure_latent their tx quantiles
            # (Iyer et al. 2019), psb_wild2020 its burst (Wild et al. 2020
            # eq. 5), psb_continuity_flex its fixed old bins (#2645). The
            # stellar component injects the age; it is not a declared
            # public parameter, so _build_component_kw's pub_to_internal
            # filtering never sees it and it is forwarded by name.
            kw_i["age_universe_yr"] = kw["age_universe_yr"]
        return kw_i

    def member_knots_yr(kw):
        """Integration knots of every additive member, each from its own values [yr] (#4434)."""
        # shortcut: where a dpl onset equals another member's knot exactly, its gradient is
        # off by up to 20 % at that one point; separate the knots if a fit ever sits there.
        knots = []
        for fn_i, pub_to_internal, internal_names in additive_info:
            kw_i = _member_kw(kw, fn_i, pub_to_internal, internal_names)
            if isinstance(fn_i, functools.partial):
                fn_i, kw_i = fn_i.func, {**fn_i.keywords, **kw_i}
            edges = sfh_bin_edges_yr(fn_i, kw_i)
            if edges is not None:
                knots.append(edges)
        return jnp.concatenate(knots) if knots else None

    # Build the composed closure
    def composed_fn(t_lookback, **kw):
        """Evaluate the composed SFH: sum additive components, then apply burst and field."""
        # 1. Sum additive components (per-spec public-name dispatch; no collision)
        smooth = jnp.zeros_like(t_lookback)
        formed = 0.0
        for fn_i, pub_to_internal, internal_names in additive_info:
            kw_i = _member_kw(kw, fn_i, pub_to_internal, internal_names)
            member = fn_i(t_lookback, **kw_i)
            smooth = smooth + member
            formed = formed + _member_formed_mass(kw_i, member, t_lookback)

        # 2. Apply burst mixture
        if has_burst:
            burst_fn, burst_pub_to_internal, burst_internal = burst_info
            log_fburst = kw["log_fburst"]
            f = 10.0**log_fburst
            burst_kw = _build_component_kw(
                kw, burst_pub_to_internal, burst_internal, skip=("log_fburst",)
            )
            burst_shape = burst_fn(t_lookback, **burst_kw)
            smooth = _mix_burst_mass_fraction(t_lookback, smooth, burst_shape, f)

        # 3. Apply field modulation
        if has_field and "gp_x" in kw and "k0_half" in kw:
            smooth = smooth * jnp.exp(kw["gp_x"] - kw["k0_half"])

        # 4. Splice the current episode over the smooth history. It comes after
        # the field, so the GP modulates the smooth members only; the episode
        # replaces the modulated history over [0, Delta t] and keeps its own psi.
        if current_info is not None:
            cur_map, cur_internal = current_info
            kw_c = _build_component_kw(kw, cur_map, cur_internal)
            dt_yr = kw_c["timescale_yr"]
            if "log_ssfr" in kw_c:
                psi = psi_from_specific_sfr(kw_c["log_ssfr"], formed, dt_yr)
            else:
                psi = 10.0 ** kw_c["log_sfr"]
            smooth = splice_current_episode(t_lookback, smooth, psi, dt_yr)

        return smooth

    composed_fn.member_knots_yr = member_knots_yr
    composed_fn.member_fns = tuple(s.fn for s in additive)
    return composed_fn, merged_params, merged_param_map, merged_settings


def compute_field_gp(
    xi: jnp.ndarray,
    psd_sigma: float,
    psd_tau_yr: float,
    n_grid: int,
    d_log_age: float,
    field_model: str = "drw",
    log_age_grid: jnp.ndarray | None = None,
    centering: float = 1.0,
) -> tuple[jnp.ndarray, float]:
    """Compute GP realization and lognormal correction for the field component.

    Parameters
    ----------
    xi : array, shape (n_grid,)
        Latent vector (xi ~ N(0, I)).
    psd_sigma : float
        PSD amplitude (dex).
    psd_tau_yr : float
        PSD timescale (yr).
    n_grid : int
        Grid size.
    d_log_age : float
        Grid spacing in dex.
    field_model : str
        PSD model name. Default "drw".

    log_age_grid : array, shape (n_grid,), optional
        ``log10(age/yr)`` grid the SFH is sampled on. Required by the ``drw``
        (linear-time) path to place the covariance in physical time; if omitted
        it is reconstructed with :func:`make_log_age_grid`.

    Returns
    -------
    gp_x : array, shape (n_grid,)
        GP realization sampled on the log-age grid. The draw defines the
        modulation ``exp(gp_x - k0_half)`` of the mean history at these lookback
        nodes. Between nodes the modulation is interpolated linearly in lookback
        age (edge-clamped outside); the mean history is evaluated at every age.
        Both age kernels (``'cic'`` and ``'dsps'``) integrate that product.
    k0_half : float
        Lognormal bias correction K(0)/2 so ``exp(gp_x - k0_half)`` is
        mean-preserving. For ``drw`` this is ``(psd_sigma * ln10)^2 / 2``.

    Notes
    -----
    **JIT-compatible**: yes; ``n_grid`` (an array length) and ``centering`` must
    be static Python numbers.

    ``field_model="drw"`` builds a damped random walk stationary in **linear
    (physical) time**: the covariance ``(sigma ln10)^2 exp(-|t_i-t_j|/tau)`` at
    physical times ``t_i = 10**u_i``. ``psd_sigma`` is then the modulation
    std in dex and ``psd_tau_yr`` the physical decorrelation timescale. It is
    realized via the exact OU state-space (innovations) recursion, with no
    positive-definiteness jitter, so the realized prior is the exact ``K``. Other
    PSD models keep the Fourier/log-age construction (:func:`gp_from_xi`).

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from tengri import compute_field_gp, make_log_age_grid
    >>> n = 64
    >>> grid = make_log_age_grid(n)
    >>> d = float(grid[1] - grid[0])
    >>> xi = jnp.zeros(n)
    >>> gp_x, k0_half = compute_field_gp(xi, psd_sigma=1.0, psd_tau_yr=1e8, n_grid=n, d_log_age=d)
    >>> gp_x.shape
    (64,)

    """
    if field_model == "drw":
        # Damped random walk stationary in LINEAR (physical) time: the DRW
        # covariance is built directly in cosmic time and sampled on the
        # log-age grid (#865). ``psd_sigma`` is the modulation std in dex and
        # ``psd_tau_yr`` the physical decorrelation timescale: both mean exactly
        # what the ``field`` priors document (Caplar & Tacchella 2019 amplitude;
        # Iyer+2020 timescale). Replaces the former Fourier/log-age construction,
        # whose correlation length was fixed in dex (scale-free) and only matched
        # the physical timescale near a single reference age.
        #
        # Realized via the exact OU state-space (innovations) recursion rather
        # than a dense Cholesky. For a Markov covariance the recursion *is* the
        # Cholesky factor (lower-triangular, positive diagonal, M M^T = K; and
        # that factor is unique), so the ``xi -> SFH`` map is numerically
        # identical: O(n) instead of O(n^3), and jitter-free, so the prior is the
        # exact K rather than K + 1e-6 var I. It does NOT change the posterior
        # geometry and is therefore not a fix for the #1301 divergences; the
        # zero-rotation Fourier basis (a different prior) is tracked in #1333.
        # The dense Cholesky (``drw_linear_gp_from_xi``) is retained as the oracle.
        if log_age_grid is None:
            log_age_grid = make_log_age_grid(n_grid)
        if float(centering) == 1.0:
            # Bit-identical default: the production O(n) recursion, untouched.
            return drw_innovations_gp_from_xi(xi, psd_sigma, psd_tau_yr, log_age_grid)
        # Partial centering (#1355). ``a < 1`` moves amplitude dependence out of
        # the xi -> SFH map, which is where the funnel lives: s = L(sigma,tau) xi
        # is BILINEAR, and no fixed metric linearizes a multiplicative coupling,
        # so preconditioning cannot reach it.
        #
        # The caller MUST pair this with the matching latent log-prior
        # (drw_latent_log_prior). At a < 1 the prior on zeta is
        # N(0, sigma_s^(2-2a) I), not N(0, I); omitting the -n(1-a) log sigma_s
        # normalizer leaves a sampler that runs cleanly, reports nothing, and
        # targets a DIFFERENT posterior at every a.
        from tengri.components.stellar.sfh.gp_sfh import drw_partial_gp_from_zeta

        return drw_partial_gp_from_zeta(
            xi, psd_sigma, psd_tau_yr, log_age_grid, centering=centering
        )

    # Other PSD models (e.g. flex-PSD) keep the Fourier/log-age construction.
    sqrt_power_fn = FIELD_MODEL_REGISTRY[field_model]
    sqrt_power = sqrt_power_fn(n_grid, d_log_age, psd_sigma, psd_tau_yr)
    gp_x = gp_from_xi(xi, sqrt_power, n_grid)
    k0_half = drw_variance(psd_sigma) / 2.0
    return gp_x, k0_half

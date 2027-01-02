# SPDX-License-Identifier: BSD-3-Clause
"""DustSEDComponent: two-component attenuation + energy-balanced IR re-emission.

The Charlot & Fall (2000) two-component attenuation model with
energy-balanced IR re-emission. Reads the per-age stellar L_ν cube
published by :class:`tengri.components.stellar.StellarSEDComponent`,
applies an age-dependent extinction (birth cloud + diffuse ISM), and
produces a full attenuated + IR-re-emitted SED.

Sibling to :class:`tengri.components.dust.component.DustAttenuationSEDComponent`
(single-screen, no per-age stellar input required).

Cross-component reads
---------------------

- ``state.derived["lnu_age"]``: (n_age, n_wave) per-age L_ν cube
  (erg/s/Hz) from :class:`StellarSEDComponent`.
- ``state.derived["ssp_ages_yr"]``: (n_age,) age axis (yr) from
  :class:`StellarSEDComponent`.

Cross-component publications
----------------------------

- ``state.derived["L_ir"]`` (scalar, erg/s): total IR luminosity
  re-radiated by dust, consumed by
  :class:`tengri.components.radio.component.RadioSEDComponent` (FIR-radio
  correlation) and :class:`tengri.components.xray.component.XRaySEDComponent`.
- ``state.sed_intrinsic`` is overwritten with the attenuated stellar
  SED + IR re-emission added.

Architectural notes
-------------------
``ssp_data`` is **not** held on this component: it reads what it
needs from ``state.derived``. ``precompute()`` returns an empty
marker, consistent with every adapter except the stellar one.
The IR-emission backend is resolved lazily inside ``apply()`` so
template-grid HDF5 loading happens on first invocation.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Any, ClassVar

import jax.numpy as jnp

from tengri.components.dust._age_mixture import (
    contract_intervals,
    interval_fractions,
    interval_sums,
    mix_intervals,
    nebular_interval_weights,
)
from tengri.components.dust._apply import screen_optical_depths
from tengri.components.dust._params import (
    ATTENUATION_PARAMS,
    DEFAULT_DUST_ETA_BALANCE,
    DEFAULT_DUST_F_OBSCURATION,
    DUST_PARAMETERIZATIONS,
    SINGLE_COMPONENT_PARAMS,
    TAUV_MU_PARAMS,
)
from tengri.components.dust.attenuation import (
    merge_neb_screen_live_overrides,
    resolve_bc_diff_law_params,
    two_component_dust,
    two_component_interval_transmission,
)
from tengri.components.dust.laws._registry import select_law_kwargs
from tengri.components.lyc import LYMAN_LIMIT_AA, credited_log10_lyc
from tengri.components.template_threading import TemplateThreading
from tengri.parameters._dust_keys import NEBULAR_OWN_SCREEN, SCREEN_CHOICES
from tengri.parameters.priors import Fixed, Uniform
from tengri.protocols.component import (
    DerivedKey,
    ForwardState,
    ParamDeclaration,
    SEDComponentConfig,
    SEDComponentState,
)
from tengri.utils.physics_constants import C_AA
from tengri.utils.scale import ZERO_PEAK_PER_LUMINOSITY, apply_log10_scale, log10_magnitude, pow10


def _sum_ages(sed):
    """Sum a per-age leading axis (Cue keep_age_axis, build only); pass others through."""
    return jnp.sum(sed, axis=0) if jnp.ndim(sed) > 1 else sed


__all__ = [
    "DustSEDComponent",
    "DustSEDComponentConfig",
    "DustSEDComponentState",
]


def _own_tau_neb(choice: str, params: Mapping[str, jnp.ndarray]) -> jnp.ndarray | None:
    """``dust_tau_neb`` for the ``"own"`` nebular screen, ``None`` for every other choice."""
    return jnp.asarray(params["dust_tau_neb"]) if choice == NEBULAR_OWN_SCREEN else None


def _neb_screen_depth(choice: str, params: Mapping[str, jnp.ndarray], tau_bc):
    """The nebular screen's optical depth: ``dust_tau_neb`` under ``'own'``, else ``tau_bc``.

    Offered to the nebular law (#3178), so ``chevallard13`` on the nebular
    screen sees the depth that screen applies.
    """
    tau_neb = _own_tau_neb(choice, params)
    return tau_bc if tau_neb is None else tau_neb


def _screen_transmission(
    choice: str,
    *,
    k_bc: jnp.ndarray,
    k_diff: jnp.ndarray,
    tau_bc: jnp.ndarray,
    tau_diff: jnp.ndarray,
    f_obsc: jnp.ndarray,
    neb_weights: jnp.ndarray | None = None,
    tau_neb: jnp.ndarray | None = None,
) -> jnp.ndarray:
    r"""Dust-screen transmission for one emission source's configured choice.

    THE single evaluation of the ``nebular_screen`` / ``shock_screen`` /
    ``agn_screen`` grammar (#2234 replacement): every attenuation site in
    this module (the nebular continuum, the discrete line catalog via
    :meth:`DustSEDComponent._line_transmission`, and the shock SED) routes
    through this instead of writing its own
    ``f_obsc + (1 - f_obsc) * exp(-tau)`` formula. The fast-nebular fallback
    and the FeaturePrecomp photometry path reuse the already-attenuated
    ``sed_neb_attenuated`` / ``sed_shock_attenuated`` this produces, rather
    than re-deriving it, so there is exactly one place this formula is
    written.

    .. math::

        T_{\rm birth\_cloud} = f_{\rm obsc} + (1 - f_{\rm obsc})
            \exp\!\left[-(\tau_{\rm bc} k_{\rm bc} + \tau_{\rm diff} k_{\rm diff})\right]

        T_{\rm diffuse} = f_{\rm obsc} + (1 - f_{\rm obsc})
            \exp\!\left(-\tau_{\rm diff} k_{\rm diff}\right)

        T_{\rm own} = \exp\!\left(-\tau_{\rm neb} k_{\rm neb}\right)

        T_{\rm none} = 1

    ``neb_weights`` turns the ``"birth_cloud"`` choice into the nebular
    population mixture
    :math:`T = q_0\,T_{\rm birth\_cloud} + (1 - q_0)\,T_{\rm diffuse}`,
    with :math:`q_j` the share of the ionizing luminosity produced in age
    interval :math:`j` (``ionizing_interval_weights``):
    HII regions are lit by stars of every age, and only the stars younger than
    the birth-cloud lifetime sit inside the cloud.  ``None`` (shock and AGN,
    which are placed in the young-star screen) is the young-limit ``q = (1, 0)``.
    ``"diffuse"`` is the old-star screen and ``"none"`` is unity, whatever the
    weights.

    ``"own"`` (nebular source only, #2625) is a dedicated screen: the TOTAL
    nebular attenuation :math:`\exp(-\tau_{\rm neb} k_{\rm neb})`, read on
    the curve passed as ``k_bc`` (the nebular source's law, ``law_neb``).  It
    is not cascaded with the diffuse screen, is not age-mixed (``neb_weights``
    is ignored), and carries NO ``f_obsc`` floor: ``tau_neb`` is the whole
    nebular optical depth.

    ``choice`` is a static Python string (one of
    ``tengri.parameters._dust_keys.SCREEN_CHOICES``), read off a frozen
    component config, never a traced value: the branch below is resolved once
    at trace-build time, so a ``"none"`` source never evaluates ``exp`` at
    predict time, matching the #2234 contract ("resolved at BUILD time, never at
    predict").

    Parameters
    ----------
    choice : str
        One of ``"birth_cloud"``, ``"diffuse"``, ``"none"``, or (nebular
        source only) ``"own"``.
    k_bc : ndarray
        Birth-cloud attenuation-law curve [dimensionless], evaluated at the
        same wavelengths (or line positions) as ``k_diff``. Unused (and may
        be a placeholder) when ``choice != "birth_cloud"``.
    k_diff : ndarray
        Diffuse-ISM attenuation-law curve [dimensionless], same shape as
        ``k_bc``.
    tau_bc : ndarray
        Birth-cloud V-band optical depth [dimensionless].
    tau_diff : ndarray
        Diffuse-ISM V-band optical depth [dimensionless].
    f_obsc : ndarray
        Clumpy-geometry obscuration floor, ``dust_f_obscuration``
        [dimensionless, in [0, 1]].
    neb_weights : ndarray, shape (2,), optional
        Ionizing-luminosity share ``(q_young, q_old)`` of the two age
        intervals; only read when ``choice == "birth_cloud"``.
    tau_neb : ndarray, optional
        Own-screen V-band optical depth [dimensionless]; required (and only
        read) when ``choice == "own"``.

    Returns
    -------
    ndarray
        Transmission in ``[0, 1]``, broadcast shape of ``k_bc`` / ``k_diff``.

    Raises
    ------
    ValueError
        If ``choice`` is not one of :data:`SCREEN_CHOICES`. Structural
        (build-time) validation upstream (``normalize_screen_choice``,
        ``resolve_screen_choices``) means a live model can never reach this;
        it exists so a component built directly with a typo fails loudly
        rather than silently applying an unattenuated (or doubly-attenuated)
        screen.

    Notes
    -----
    **JIT-compatible**: yes; ``choice`` must be a static (non-traced) Python
    string, never a JAX array.
    """
    if choice == "none":
        return jnp.ones_like(jnp.asarray(k_diff))
    if choice == "birth_cloud":
        tau = jnp.asarray(tau_bc) * jnp.asarray(k_bc) + jnp.asarray(tau_diff) * jnp.asarray(k_diff)
        if neb_weights is not None:
            f_obsc = jnp.asarray(f_obsc)
            t_young = f_obsc + (1.0 - f_obsc) * jnp.exp(-tau)
            t_old = f_obsc + (1.0 - f_obsc) * jnp.exp(-jnp.asarray(tau_diff) * jnp.asarray(k_diff))
            return neb_weights[0] * t_young + neb_weights[1] * t_old
    elif choice == "diffuse":
        tau = jnp.asarray(tau_diff) * jnp.asarray(k_diff)
    elif choice == NEBULAR_OWN_SCREEN:
        if tau_neb is None:
            raise ValueError("_screen_transmission: choice='own' requires tau_neb.")
        # Total nebular attenuation: no cascade, no age mixture, no f_obsc floor.
        return jnp.exp(-jnp.asarray(tau_neb) * jnp.asarray(k_bc))
    else:
        raise ValueError(
            f"_screen_transmission: choice must be one of "
            f"{(*SCREEN_CHOICES, NEBULAR_OWN_SCREEN)!r}, got {choice!r}."
        )
    f_obsc = jnp.asarray(f_obsc)
    return f_obsc + (1.0 - f_obsc) * jnp.exp(-tau)


def _warn_grouped_fallback() -> None:
    """Warn (once per process) that grouped dust is regrouping the per-age cube itself."""
    if _GROUPED_FALLBACK_WARNED:
        return
    _GROUPED_FALLBACK_WARNED.append(True)
    warnings.warn(
        "DustSEDComponent(age_mixture='grouped'): the stellar component did not publish "
        "'lnu_interval' (StellarSEDComponentConfig.publish_interval_spectra is off: the chain "
        "was applied component by component, not through tengri.forward.run_components, "
        "which wires it), so the interval spectra are summed from the per-age cube. The "
        "result is exact; the speedup is lost.",
        stacklevel=3,
    )


_GROUPED_FALLBACK_WARNED: list[bool] = []

#: Evaluation orders of the two-component age mixture
#: (:attr:`DustSEDComponentConfig.age_mixture`).
AGE_MIXTURES: tuple[str, ...] = ("per_node", "grouped")


@dataclass(frozen=True, kw_only=True)
class DustSEDComponentConfig(SEDComponentConfig):
    """Frozen knobs for :class:`DustSEDComponent`.

    Parameters
    ----------
    law_bc : str
        Attenuation-law registry key for the birth-cloud (young star)
        component. Grammar builds require explicit specification; no default
        is applied. Flat-kwarg builds use power_law. Required.
    law_diff : str
        Attenuation-law registry key for the diffuse ISM (old star)
        component. Grammar builds require explicit specification; no default
        is applied. Flat-kwarg builds use power_law. Required.
    name : str
        Diagnostic identifier. Default ``"dust"``.
    law_neb : str or None
        Attenuation-law registry key for the **nebular** birth-cloud
        screen. ``None`` (default) inherits ``law_bc``: the nebular
        continuum is then reddened by exactly the same young-limit screen
        as the youngest stars (Charlot & Fall 2000; bagpipes/FSPS/CIGALE
        behavior). Set it to give HII-region emission a *different*
        birth-cloud law from the stars while still sharing the diffuse ISM
        screen (``law_diff``). See ``neb_law_overrides`` for the matching
        per-parameter knob.
    t_birth_yr : float
        Birth-cloud dispersal age [yr]. Default 1e7 (10 Myr) per Charlot &
        Fall (2000); pcigale's ``separation_age`` (Myr) is the same quantity.
    transition_width_dex : float
        Width [dex] of the log-logistic spread of the dispersal age; ``0``
        (default) is the hard step.  The young share of an SSP node is the
        exact fraction of its formed mass younger than ``t_birth_yr``
        (:mod:`tengri.components.stellar.age_boundary`).
    nebular_screen : str
        Which screen attenuates the nebular continuum, the discrete line
        catalog, and the fast-nebular fallback grid (#2234): ``"birth_cloud"``
        (default; Charlot & Fall 2000, bagpipes/FSPS/CIGALE behavior),
        ``"diffuse"``, ``"none"``, or ``"own"`` (a dedicated screen with its
        own optical depth ``dust_tau_neb`` and law ``law_neb``, #2625; see
        :class:`DustSEDComponent`). One of
        ``tengri.parameters._dust_keys.SCREEN_CHOICES`` or ``"own"``.
    shock_screen : str
        Which screen attenuates the MAPPINGS V shock SED (#851, #1434):
        ``"birth_cloud"``, ``"diffuse"`` (default -- shocked gas from an
        AGN-driven outflow is not, in general, still inside the star-forming
        birth cloud the young-star screen models), or ``"none"``. One of
        ``tengri.parameters._dust_keys.SCREEN_CHOICES``.
    agn_screen : str
        Which screen attenuates AGN light (#2260). ``"none"`` (default): the
        AGN component runs after dust in the pipeline (stellar, nebular,
        shock, dust, AGN, radio, X-ray, IGM), unattenuated, and carries its
        own polar-dust screen, matching the CIGALE convention. ``"birth_cloud"``
        or ``"diffuse"``: AGN runs BEFORE dust instead (this component then
        declares ``sed_agn`` an optional input, moving AGN earlier in the
        topological sort), so the galaxy's own dust screens attenuate the AGN
        SED and the absorbed AGN power joins the energy balance below.
        Refused together with ``agn_norm="cigale_joint"`` (see the cycle-rule
        check in ``Parameters.__init__``), which already reads that same
        energy balance to normalize the AGN torus.
    parameterization : str
        How the two screen depths are declared (#3176): ``"tau_bc_diff"``
        (default; native ``dust_tau_bc`` / ``dust_tau_diff``) or ``"tauv_mu"``
        (``dust_tau_v`` / ``dust_mu``, Charlot & Fall 2000). One of
        ``tengri.components.dust._params.DUST_PARAMETERIZATIONS``. Static.
    age_mixture : str
        How the per-node mixture of the two populations' transmissions is
        evaluated; the same model either way. ``"grouped"`` (default) takes
        the sum in the order ``T_young L_young + T_old L_old`` with ``L_young =
        sum_a y(a) L(a)`` and ``L_old = sum_a (1 - y(a)) L(a)`` formed by the
        stellar component (``lnu_interval``): two attenuated spectra instead of
        ``n_age``, equal to floating-point reassociation, including the soft
        boundary and the Lyman-continuum branch. ``"per_node"`` attenuates every
        SSP node, ``sum_a L(a) [y(a) T_young + (1 - y(a)) T_old]``, and stays
        selectable. Grammar key ``dust_attenuation={'age_mixture': ...}``.
        Static; enters ``compile_signature``.
    """

    # Defaults are a low-level construction convenience only (component
    # tests that build DustSEDComponentConfig()/DustSEDComponent() directly
    # to exercise pipeline mechanics, not curve choice); the public grammar
    # (SEDModel.build / Parameters) always resolves and passes law_bc/
    # law_diff explicitly before reaching this dataclass. "power_law" matches
    # build_components()'s own dust_law_bc/dust_law_diff kwarg defaults, the
    # other low-level entry point at this same layer.
    law_bc: str = "power_law"
    law_diff: str = "power_law"
    name: str = "dust"
    law_neb: str | None = None
    t_birth_yr: float = 1e7
    transition_width_dex: float = 0.0
    #: Per-source dust-screen choice (#2234 replacement). Defaults match
    #: the pre-#2234 behavior for ``nebular_screen`` (young-limit screen,
    #: unconditional) and are a NEW default for ``shock_screen`` (previously
    #: unconditionally birth_cloud too; now diffuse-only, #1434 re-baseline).
    #: ``agn_screen`` defaults to ``"none"`` (unscreened, CIGALE convention);
    #: ``"birth_cloud"`` / ``"diffuse"`` are read in :meth:`apply` §2e
    #: (#2260) and refused together with ``agn_norm="cigale_joint"``.
    nebular_screen: str = "birth_cloud"
    shock_screen: str = "diffuse"
    agn_screen: str = "none"
    #: Per-component law-parameter overrides (birth cloud / diffuse ISM), as a
    #: hashable tuple of ``(law_kwarg, value)`` pairs so the frozen config stays
    #: usable as a static JIT key. Empty -> both components share the global
    #: ``dust_slope`` / ``dust_bump_strength`` / ``dust_delta`` / ``dust_Rv``.
    #: e.g. ``bc_law_overrides=(("dust_slope", -1.0),)`` for the FSPS birth cloud.
    bc_law_overrides: tuple[tuple[str, float], ...] = ()
    diff_law_overrides: tuple[tuple[str, float], ...] = ()
    #: Per-parameter overrides for the **nebular** birth-cloud screen, same
    #: ``(law_kwarg, value)`` tuple form. Empty -> the nebular birth cloud
    #: inherits the *stellar* birth-cloud parameters (default = identical to the
    #: youngest stars). Layered on top of the resolved stellar ``bc`` params, so
    #: an override changes only the nebular screen. e.g.
    #: ``neb_law_overrides=(("dust_delta", 0.2),)``.
    neb_law_overrides: tuple[tuple[str, float], ...] = ()
    #: Zero the attenuation curve (stellar BC + diffuse, and the nebular screen)
    #: below this wavelength [Å]. ``0.0`` -> disabled: the ``calzetti`` /
    #: ``leitherer02`` polynomials extrapolate through the FUV. Set to ``912.0``
    #: (the H Lyman limit) to reproduce CIGALE's ``dustatt_modified_starburst``,
    #: which clips its curve there on the assumption that LyC photons ionize H
    #: rather than heat dust. Static, non-fittable; enters ``compile_signature``.
    lyman_cutoff_aa: float = 0.0
    #: Which stellar populations have their Lyman continuum (λ < 912 Å) absorbed
    #: by ``neb_fesc``. ``'young'`` (default) is **young/birth-cloud only**: only
    #: stars inside birth clouds (weighted by the young indicator) have their LyC
    #: reprocessed, so the old/diffuse stellar LyC passes through (matches
    #: bagpipes ``model_galaxy``, which zeros only ``spectrum_bc[<912]``, and is
    #: consistent with ``neb_fesc`` being a birth-cloud escape fraction).
    #: ``'all'``: **all** stellar LyC absorbed (old + young), matching FSPS
    #: (``frac_obrun`` on the whole spectrum) and CIGALE (absorbed_old +
    #: absorbed_young). Static, non-fittable; enters ``compile_signature``.
    lyc_reprocessed_by: str = "young"
    #: Include the Lyman continuum (λ < 912 Å) in the dust energy-balance
    #: integral. ``False`` (default): canonical LyC-masked ``L_absorbed``
    #: (#922): LyC photons ionize H and re-emerge as nebular emission, not
    #: dust heating (CIGALE convention). ``True``: all absorbed energy heats
    #: dust, matching FSPS/Prospector, whose ``add_dust_emission`` re-emits
    #: the full absorbed luminosity (measured ~10 % higher L_IR at the
    #: star-forming reproduction fiducial, #961). Grammar key
    #: ``dust_attenuation={'lyc_in_energy_balance': True}``. Static,
    #: non-fittable; enters ``compile_signature``.
    lyc_in_energy_balance: bool = False
    #: Age-selective LyC escape geometry (#2529). ``'screened'`` (default):
    #: pre-#2529 behavior, bit-identical -- ``neb_fesc`` never touches the
    #: dust screen, only the nebular-reprocessing budget
    #: (:func:`tengri.components.lyc.lyc_shares`). ``'birth_cloud_holes'`` /
    #: ``'clear'``: a covering fraction ``neb_fesc`` of the young
    #: population's light (every wavelength, not just the Lyman continuum)
    #: bypasses the birth-cloud screen through a hole -- see
    #: :func:`tengri.components.lyc.escape_geometry_transmission` for the
    #: formula and :meth:`apply` §2a for how its output composes with the
    #: nebular-reprocessing gate. Refused together with
    #: ``lyc_reprocessed_by='all'`` (both would drive a reduction from the
    #: same ``neb_fesc`` for the young population). Grammar key
    #: ``dust_attenuation={'lyc_escape_geometry': ...}``. Static,
    #: non-fittable; enters ``compile_signature``.
    lyc_escape_geometry: str = "screened"
    #: Flat shape-parameter names a caller actually asked for, resolved from
    #: spec provenance by ``SEDModel._requested_law_shape_params``. Names
    #: outside the set are not passed to the attenuation law, so the law's own
    #: published default stands. #1833: injecting the shared ``Fixed(0.0)``
    #: unconditionally deleted ``kriek_conroy``'s 2175 Å bump and overrode
    #: ``narayanan_z`` / ``tea``'s ``dust_delta=-0.2``. Mirrors
    #: :attr:`DustAttenuationSEDComponentConfig.live_shape_params` (#1808).
    #:
    #: ``None`` (the default) means *unset*, not *empty*: a component built
    #: directly has no spec to ask, so it keeps the historical pass-all rather
    #: than silently pinning every law to its signature default. Only
    #: ``SEDModel`` sets it, because only ``SEDModel`` knows who asked. The
    #: single-screen config spells its default ``frozenset()`` for the same
    #: reason in reverse: passing nothing is *its* historical behavior.
    live_shape_params: frozenset[str] | None = None
    #: Whether the caller declared ``dust_log_L_ir`` (the total dust IR budget
    #: override, #2187-series), resolved from spec provenance by
    #: ``SEDModel._requested_dust_log_L_ir`` and frozen here the same way
    #: :attr:`live_shape_params` is (#1808/#1833). ``True`` makes :meth:`apply`
    #: replace ``log_L_ir = log_L_absorbed + log10(dust_eta_balance)`` outright
    #: with ``params["dust_log_L_ir"] + LOG10_L_SUN``; ``False`` (default,
    #: including a component built directly with no spec to ask) keeps
    #: strict/relaxed energy balance exactly as before. A static Python bool,
    #: not a traced value, so both branches stay JIT-clean.
    log_l_ir_requested: bool = False
    #: Whether the HII-region dust-heating credit (#2539 item 3) can ever be
    #: nonzero, resolved from spec provenance by
    #: ``SEDModel._fdust_credit_active`` and frozen here the same way
    #: :attr:`log_l_ir_requested` is. ``True`` when ``neb_fdust_frac`` is a
    #: FREE parameter or Fixed at a nonzero value; ``False`` when it is
    #: Fixed at exactly 0 or not declared at all (BakedIn backend, or no
    #: nebular component built). ``False`` makes :meth:`apply` skip forming
    #: ``energy_balance.log10_add_fdust_credit`` entirely -- including the
    #: ``lyc_reprocessed_by='young'`` young-weighted credit's own per-age
    #: reduction, which (unlike the whole-population ``log_L_lyc`` key the
    #: single/wg00 screens read) is recomputed locally every time and so is
    #: NOT already elided by the absence of a nebular component -- via a
    #: static Python ``if``, never a runtime ``where`` on a traced
    #: ``f_dust``. ``True`` (default, including a component built directly
    #: with no spec to ask) keeps the smooth combine, unchanged.
    fdust_credit_active: bool = True
    #: ``"per_node"`` or ``"grouped"``: see the class docstring.
    age_mixture: str = "grouped"
    #: Screen-depth parameterization (#3176); see :class:`DustSEDComponent`.
    parameterization: str = "tau_bc_diff"

    def __post_init__(self):
        """Refuse an unknown ``parameterization`` or ``age_mixture``."""
        if self.parameterization not in DUST_PARAMETERIZATIONS:
            raise ValueError(
                f"DustSEDComponentConfig.parameterization must be one of "
                f"{DUST_PARAMETERIZATIONS}; got {self.parameterization!r}."
            )
        if self.age_mixture not in AGE_MIXTURES:
            raise ValueError(
                f"DustSEDComponentConfig.age_mixture must be one of {AGE_MIXTURES}; "
                f"got {self.age_mixture!r}."
            )

    @property
    def age_boundaries_yr(self) -> tuple[float, ...]:
        """Age boundaries [yr] the stellar component publishes younger-than fractions for."""
        return (float(self.t_birth_yr),)

    @property
    def age_boundary_width_dex(self) -> float:
        """Dispersal width [dex] of the survival function at those boundaries."""
        return float(self.transition_width_dex)


@dataclass(frozen=True)
class DustSEDComponentState(SEDComponentState):
    """State for the dust component: the component name, and nothing else.

    This class carried a ``dust_emission_templates`` field until 2026-08,
    documented as holding pre-loaded IR templates so they would thread through
    JIT as Parameter ops rather than bake into HLO Constants. Nothing ever set
    it: the only construction site passes ``name`` alone, and no reader existed
    anywhere in the package. The docstring described a mechanism that never ran,
    which is worse than no docstring: it answers "are the dust templates
    threaded?" with a confident yes.

    They are not. Threading dust IR templates is still open work, tracked
    alongside the AGN torus case (#1383, fixed for AGN by the declarative
    ``template_loader`` in #1595). Removing the inert field does not change
    behavior; it stops the field from standing in as evidence that the job
    is done.
    """

    name: str = "dust"


@dataclass(frozen=True)
class DustSEDComponent(TemplateThreading):
    r"""SEDComponent adapter for two-component dust + energy-balanced IR.

    **Own nebular screen** (``nebular_screen='own'``, #2625): the nebular
    continuum and every line see ONE dedicated screen,

    .. math::

        T_{\rm neb}(\lambda) = \exp\!\left[-\tau_{\rm neb}\,k_{\rm neb}(\lambda)\right],

    with :math:`k_{\rm neb}` the ``law_neb`` curve (default ``law_bc``; the
    ``*_neb`` shape overrides apply to it), normalized to
    :math:`k(5500\,\mathrm{\AA}) = 1`, and :math:`\tau_{\rm neb}` the declared
    ``dust_tau_neb`` (same prior and default as ``dust_tau_bc``, Fixed unless
    set or freed; refused with any other ``nebular_screen``).  It is the TOTAL
    nebular attenuation, the CIGALE ``E(B-V)_lines`` convention: not cascaded
    with the diffuse screen, not mixed over the age intervals, and without the
    ``dust_f_obscuration`` floor.  The nebular energy it absorbs,
    :math:`\int (1 - T_{\rm neb}) L_{\nu}^{\rm neb}\,d\nu`, joins the dust
    budget through the same ``sed_neb`` minus attenuated ``sed_neb`` integral as
    the other choices.  Prospector/FSPS and BAGPIPES have no separate nebular
    depth.

    **Depth parameterization** (``config.parameterization``, #3176). The two
    screen depths are either the native pair
    :math:`(\tau_{\rm BC}, \tau_{\rm ISM})` = (``dust_tau_bc``,
    ``dust_tau_diff``), or the total V-band depth :math:`\hat\tau_V` and the
    diffuse-ISM fraction :math:`\mu` of Charlot & Fall (2000),

    .. math::

        \tau_{\rm BC} = (1-\mu)\,\hat\tau_V, \qquad
        \tau_{\rm ISM} = \mu\,\hat\tau_V,

    declared as ``dust_tau_v`` and ``dust_mu`` (default :math:`\mu = 0.3`) in
    place of the pair. Under ``"tauv_mu"`` the declared defaults
    (:math:`\hat\tau_V = 1.0`, :math:`\mu = 0.3`) resolve to screen depths
    (0.7, 0.3), not the native (1.0, 0.3).

    Cross-code: the native pair is the Prospector ``dust1`` / ``dust2`` form;
    :math:`(\hat\tau_V, \mu)` is the MAGPHYS / BEAGLE ``tauV_eff`` / ``mu`` form;
    BAGPIPES uses :math:`(A_V, \eta)`; CIGALE ``dustatt_2powerlaws`` uses
    :math:`(A_V^{\rm BC}, \text{BC-to-ISM factor})`. BEAGLE (>= 0.27) counts the
    dust inside its H II templates as part of :math:`\tau_{\rm BC}`; tengri
    applies the full birth-cloud screen.

    Notes
    -----
    **JIT-compatible**: yes, :meth:`apply` is pure JAX once the
    attenuation-law registry lookup completes (these registries return
    plain JAX functions that fold cleanly into the JIT trace).
    **Pipeline ordering**: dust runs after stellar (and after nebular
    if a nebular component publishes its emission with BC dust applied
    in-place). Reads ``state.derived["lnu_age"]`` and
    ``["ssp_ages_yr"]``; overwrites ``state.sed_intrinsic`` with the
    attenuated stellar SED plus the IR re-emission.
    """

    #: The component carries its SED as hat = L_nu / U in float32 (#1388).
    supports_sed_unit: ClassVar[bool] = True

    config: DustSEDComponentConfig = field(default_factory=DustSEDComponentConfig)
    #: The nebular screen is the ionizing-luminosity mixture of the age intervals,
    #: so a stateless caller (no ForwardState) must supply the interval weights
    #: (``SEDModel._nebular_interval_weights``) to ``attenuate_line_catalog``.
    needs_nebular_interval_weights: ClassVar[bool] = True
    name: str = "dust"
    parameter_prefix: str = "dust_"
    #: Whether the per-Q_H grid supplies the nebular bands and, unless heating is exact,
    #: the absorbed energy.
    nebular_from_grid: bool = False
    #: Optical-depth nodes ``(tau_a, tau_b)`` of the grid's energy-balance channel,
    #: as tuples of floats; set with ``nebular_from_grid``.
    nebular_eb_tau_grids: tuple | None = None
    #: Age-interval weight vectors the nebular grid's energy-balance table keeps one
    #: channel for: the absorbed energy is linear in the nebular screen, which is the
    #: ionizing-luminosity mixture of the young and old screens, so the table bakes the
    #: two pure screens and the runtime mixes them.
    nebular_weight_channels: tuple = ((1.0, 0.0), (0.0, 1.0))
    exact_nebular_energy_balance: bool = False

    def materialized(self) -> DustSEDComponent:
        """Return a copy with nebular_from_grid reset to False for full-state exact path.

        The orchestrator calls this on every component when building the
        materialized SED chain for predict_state (observables_only=False),
        so the dust component reads the full sed_nebular continuum for
        the exact path even when the fast path has set this flag.
        """
        return (
            replace(
                self,
                nebular_from_grid=False,
                nebular_eb_tau_grids=None,
                exact_nebular_energy_balance=False,
            )
            if self.nebular_from_grid
            else self
        )

    def citations(self) -> tuple[str, ...]:
        """Structurally implements Charlot & Fall (2000) two-component dust;
        per-leaf attenuation laws are config-driven via
        :data:`tengri.citations.associations.DUST_LAW_CITATIONS`."""
        return ("charlot_fall2000",)

    def outputs(self) -> tuple[DerivedKey, ...]:
        """Dust attenuation-derived quantities: absorbed luminosity and spectra.

        Publishes:

        - L_ir: the dust IR budget (erg/s) downstream emission components
          re-radiate: under strict/relaxed energy balance this equals
          ``L_absorbed * dust_eta_balance``; a declared ``dust_log_L_ir``
          (#2187-series) replaces it outright.
        - L_absorbed: the ABSORBED UV/optical/NIR luminosity (erg/s) --
          formerly documented as an alias for L_ir, which was true only
          while ``dust_eta_balance == 1`` and no override existed.
        - sed_dust_attenuated: stellar SED after two-component attenuation.
        - sed_nebular: re-published after dust reddening (same name as nebular,
          not declared to avoid duplicate-publisher conflict; consumed by
          implementations that apply dust-reddened nebular).

        """
        return (
            DerivedKey(
                "L_ir",
                "erg/s",
                "Dust IR budget: L_absorbed * dust_eta_balance unless a "
                "dust_log_L_ir override is declared (#2187-series)",
            ),
            DerivedKey(
                "L_absorbed",
                "erg/s",
                "Absorbed UV/optical/NIR luminosity; equals L_ir only under "
                "strict energy balance (eta == 1, no dust_log_L_ir override)",
            ),
            DerivedKey(
                "log_L_ir",
                "dex",
                "log10(L_ir / (erg/s)); the float32-safe form of L_ir",
            ),
            DerivedKey(
                "log_L_ir_offset",
                "dex",
                "Logarithmic scale offset for dust-IR unit-spectrum restoration",
            ),
            DerivedKey(
                "L_ir_factor",
                "",
                "Linear factor on dust-IR unit-luminosity arrays",
            ),
            DerivedKey(
                "log_L_absorbed",
                "dex",
                "log10(L_absorbed / (erg/s)); the ABSORBED stellar+nebular energy "
                "budget, independent of dust_eta_balance and of any declared "
                "dust_log_L_ir override. log_L_ir = log_L_absorbed + "
                "log10(dust_eta_balance) under strict/relaxed energy balance, or "
                "is replaced outright by a declared dust_log_L_ir; log_L_absorbed "
                "itself never moves. Use this key (not log_L_ir) to read the "
                "absorbed energy (#1837/#2187-series split).",
            ),
            DerivedKey("sed_dust_attenuated", "erg/s/Hz", "Attenuated stellar SED"),
            DerivedKey(
                "log_line_lums_attenuated",
                "dex",
                "log10 of the discrete line catalog after the nebular screen; absent when no "
                "photoionized backend published one (#1867)",
            ),
        )

    def optional_inputs(self) -> tuple[DerivedKey, ...]:
        """Optional cross-component reads (nebular, shock, AGN).

        Declaring these as optional inputs makes the pipeline topological sort
        (ADR-0006) place upstream components in the correct order: nebular
        before dust (so dust can redden it), shock before dust (so dust can
        redden it), and AGN before dust (when AGN is screened, so dust can
        redden it).

        When a source is not screened (screen choice is "none"), its optional
        input is omitted, allowing it to run after dust in the pipeline.

        When ``nebular_from_grid`` is True, the nebular continuum is read from
        the per-Q_H grid channels instead of the full SED.
        """
        keys: list[DerivedKey] = [
            DerivedKey(
                "lyc_transmission",
                "",
                "Stellar LyC survival fraction where(λ<912, neb_fesc, 1); absent for BakedIn",
            ),
            DerivedKey(
                "lyc_fdust",
                "",
                "Absolute HII-region dust-absorption share (#2539 item 2), "
                "lyc_shares(neb_fesc, neb_fdust_frac)[1] (#2436); read "
                "(instead of the unreachable params['neb_fdust_frac']) when "
                "lyc_reprocessed_by='young' to compute the young-weighted HII-region "
                "dust credit locally. Absent/0.0 for BakedIn or when "
                "neb_fdust_frac is at its Fixed(0.0) default.",
            ),
            DerivedKey(
                "line_waves",
                "Angstrom",
                "Discrete nebular line wavelengths (Cue/CloudyGrid); absent for BakedIn",
            ),
            DerivedKey(
                "log_line_lums",
                "dex",
                "INTRINSIC log10 line luminosities to redden (#1867); absent for BakedIn",
            ),
            DerivedKey(
                "log_L_lyc",
                "dex",
                "RAW (pre-fdust) LyC luminosity of the whole stellar population "
                "(#2539 item 3); read only when lyc_reprocessed_by='all' (full-population "
                "credit matches this component's population there), combined with "
                "lyc_fdust via the smooth log10_add_fdust_credit. Read via the "
                "sed_nebular edge above for ordering; when lyc_reprocessed_by='young' this "
                "component recomputes its own young-weighted raw LyC term instead "
                "(see apply()).",
            ),
            DerivedKey(
                "lyc_fesc",
                "",
                "Raw neb_fesc value (#2539 item 1): the WavePrecomp energy-balance "
                "LUT branch reads this to combine its precomputed A_0 + fesc*A_1 "
                "stellar tables (energy_balance_precompute.lut_l_absorbed_stellar_log10). "
                "Absent for BakedIn / no live nebular component, matching the "
                "always-fesc=1 behavior in that case.",
            ),
            DerivedKey(
                "sed_shock",
                "erg/s/Hz",
                "Shock SED to attenuate (#1434); creates topological edge so ShockNebular "
                "runs before DustSEDComponent. Undeclared reads of state.derived keys are "
                "invisible to topological_sort and can silently return None, defeating the fix.",
            ),
        ]
        sed_nebular = DerivedKey(
            "sed_nebular",
            "erg/s/Hz",
            "Nebular continuum to attenuate (Cue/CloudyGrid); zeros for BakedIn",
        )
        if self.nebular_from_grid:
            keys = [
                DerivedKey(
                    "nebular_phot_lnu_subband_precomp",
                    "erg/s/Hz",
                    "Intrinsic nebular L_nu per sub-band chunk from the per-Q_H grid; "
                    "screened here at the chunk nodes",
                ),
                DerivedKey(
                    "nebular_subband_waves_rest_precomp",
                    "Angstrom",
                    "Rest wavelength of each nebular sub-band chunk",
                ),
                DerivedKey(
                    "nebular_cont_shape_precomp",
                    "dimensionless",
                    "Normalized continuum shape at the middle nebular-grid node",
                ),
                DerivedKey(
                    "nebular_cont_shape_waves_rest_precomp",
                    "Angstrom",
                    "Rest wavelengths of the normalized continuum shape",
                ),
                DerivedKey(
                    "nebular_restband_lnu_subband_precomp",
                    "erg/s/Hz",
                    "Rest-frame twin of the sub-band nebular photometry",
                ),
                DerivedKey(
                    "nebular_restband_subband_waves_precomp",
                    "Angstrom",
                    "Rest-frame twin of the chunk wavelengths",
                ),
                sed_nebular
                if self.exact_nebular_energy_balance
                else DerivedKey(
                    "nebular_eb_absorbed_per_qh_grid_precomp",
                    "erg/s per (photon/s)",
                    "Absorbed nebular luminosity per unit Q_H on the energy-balance tau "
                    "grid, through the nebular screen",
                ),
                *keys,
            ]
        else:
            keys = [sed_nebular, *keys]
        # AGN SED: declare as optional input only when screened, so AGN runs
        # before dust when a screen is active. When agn_screen == "none" this
        # is omitted, and AGN runs after dust (pre-PR-D2 behavior).
        if self.config.agn_screen != "none":
            keys.append(
                DerivedKey(
                    "sed_agn",
                    "erg/s/Hz",
                    "AGN SED to attenuate; creates topological edge so AGNSEDComponent "
                    "runs before DustSEDComponent when agn_screen != 'none'.",
                )
            )
        return tuple(keys)

    def _depth_declarations(self) -> list[ParamDeclaration]:
        """The screen-depth declarations of ``config.parameterization``.

        ``tau_bc_diff`` declares the native pair; ``tauv_mu`` replaces it with
        ``dust_tau_v`` (reused from :data:`SINGLE_COMPONENT_PARAMS`) and
        ``dust_mu``, the same conditional mechanism as ``dust_tau_neb``.
        """
        if self.config.parameterization == "tauv_mu":
            return [
                next(d for d in SINGLE_COMPONENT_PARAMS if d.name == "dust_tau_v"),
                next(d for d in TAUV_MU_PARAMS if d.name == "dust_mu"),
            ]
        return [
            ParamDeclaration(
                "dust_tau_bc",
                # default 1.0: Charlot & Fall (2000) canonical birth-cloud tau_V
                # (Prospector dust1 ~ 1). Explicit default so '*': Fixed(DEFAULT) does
                # not silently fall back to the prior midpoint (#478 / surfaced by #844).
                Uniform(0.0, 4.0, default=1.0),
                "Birth-cloud V-band optical depth [dimensionless]",
            ),
            ParamDeclaration(
                "dust_tau_diff",
                # default 0.3: Charlot & Fall (2000) canonical diffuse-ISM tau_V
                # (Prospector dust2 ~ 0.3).
                Uniform(0.0, 3.0, default=0.3),
                "Diffuse ISM V-band optical depth [dimensionless]",
            ),
        ]

    def declared_parameters(self) -> list[ParamDeclaration]:
        """Free parameters this component owns (attenuation-only).

        Mirrors the canonical ``dust_*`` attenuation priors in
        ``tengri.parameters._builders``. Users may override any
        entry as :class:`Fixed` to drop it from the prior.

        Emission-specific parameters (dust_T, dust_beta_ir, dust_alpha_dale,
        dust_umin, etc.) are now owned by the dust emission components
        (modified_blackbody, dale2014, etc.) and are no longer declared here.
        """
        decls = [
            *self._depth_declarations(),
            ParamDeclaration(
                "dust_slope",
                Fixed(-0.7),
                "Power-law attenuation slope (Charlot-Fall convention) [dimensionless]",
            ),
            ParamDeclaration(
                "dust_eta_balance",
                Fixed(1.0),
                "Energy-balance relaxation factor (1.0 = strict balance) [dimensionless]",
            ),
            ParamDeclaration(
                "dust_f_obscuration",
                Fixed(0.0),
                "Clumpy-geometry obscuration fraction [dimensionless, in [0, 1]]",
            ),
            ParamDeclaration(
                "dust_bump_strength",
                Fixed(0.0),
                "2175 Å UV bump strength (Kriek-Conroy) [dimensionless]",
            ),
            ParamDeclaration(
                "dust_delta",
                Fixed(0.0),
                "Kriek-Conroy attenuation slope deviation [dimensionless]",
            ),
            ParamDeclaration(
                "dust_Rv",
                Fixed(3.1),
                "Cardelli total-to-selective extinction R_V [dimensionless]",
            ),
        ]
        if self.config.nebular_screen == NEBULAR_OWN_SCREEN:
            # The one declaration of dust_tau_neb (nebular_screen='own' only).
            decls.append(next(d for d in ATTENUATION_PARAMS if d.name == "dust_tau_neb"))
        return decls

    def _screen_depths(self, params: Mapping[str, jnp.ndarray]) -> tuple[jnp.ndarray, jnp.ndarray]:
        """The two screen depths ``(tau_bc, tau_diff)``, read once per call.

        The only read of the depths in this component: every method unpacks
        through here, so a new parameterization changes one helper.
        """
        tau_bc, tau_diff = screen_optical_depths(params, self.config.parameterization)
        return jnp.asarray(tau_bc), jnp.asarray(tau_diff)

    def precompute(
        self,
        ssp_data: Any | None = None,
        wave_grid: jnp.ndarray | None = None,
        approx: dict[str, bool] | None = None,
        filters: tuple[tuple[jnp.ndarray, jnp.ndarray], ...] | None = None,
    ) -> DustSEDComponentState:
        r"""Return an empty state (emission is now handled by separate components).

        This component is attenuation-only; IR emission is now handled by
        dedicated dust emission components in the pipeline. This method
        accepts arguments for Protocol uniformity but does not load any state.

        Parameters
        ----------
        ssp_data : Any | None
            Unused; accepted for Protocol uniformity.
        wave_grid : ndarray | None
            Unused; accepted for Protocol uniformity.
        approx : dict[str, bool] | None
            Unused; accepted for Protocol uniformity.
        filters : tuple of (wave, trans) pairs | None
            Unused; accepted for Protocol uniformity.

        Returns
        -------
        DustSEDComponentState
            Empty state marker.
        """
        del ssp_data, wave_grid, approx, filters

        return DustSEDComponentState(name=self.name)

    def compute_transmission(
        self,
        params: Mapping[str, jnp.ndarray],
        wavelength: jnp.ndarray,
        younger_fraction: jnp.ndarray,
        ssp_ages_yr: jnp.ndarray,
    ) -> jnp.ndarray:
        r"""Age-resolved two-component transmission :math:`T(\lambda, a)` of every SSP node.

        The single source of this component's dust screen. :meth:`apply` calls it
        on the full SSP wave grid; the FeaturePrecomp path
        (:meth:`SEDModel.predict_spectral_indices` with ``approx=True``) calls it at
        the index window centers: so the LUT path applies **exactly** the dust
        the forward applies, with no second implementation to keep in sync.

        Resolves per-component (birth-cloud vs diffuse) law parameters: the
        shared ``dust_<x>`` params with any config overrides layered on top; empty
        overrides reproduce the original single-slope Charlot & Fall (2000)
        behavior exactly: then evaluates :func:`two_component_dust`.

        Parameters
        ----------
        params : mapping
            Receives ``dust_tau_bc`` / ``dust_tau_diff`` (+ optional
            ``dust_f_obscuration`` and per-law override keys).
        wavelength : ndarray, shape (n_wave,)
            Rest-frame wavelengths [Å] at which to evaluate the screen.
        younger_fraction : ndarray, shape (1, n_age)
            The stellar component's ``age_boundary_younger_fraction`` for
            ``config.age_boundaries_yr``: per-node formed-mass fraction
            younger than ``t_birth_yr`` [dimensionless].
        ssp_ages_yr : ndarray, shape (n_age,)
            SSP node ages [yr]. The Charlot & Fall screen reads only
            ``younger_fraction``; an age-dependent screen reads this.

        Returns
        -------
        ndarray, shape (n_age, n_wave)
            Transmission in ``[0, 1]``: the mixture ``y T_young + (1 - y)
            T_old`` of the birth-cloud + diffuse and the diffuse-only
            populations each node holds.

        Notes
        -----
        **JIT-compatible**: yes, pure ``jnp`` + registry law resolution.
        """
        tau_bc, tau_diff = self._screen_depths(params)
        bc_law_params, diff_law_params = resolve_bc_diff_law_params(
            params,
            dict(self.config.bc_law_overrides),
            dict(self.config.diff_law_overrides),
            self.config.live_shape_params,
            bc_law=self.config.law_bc,
            diff_law=self.config.law_diff,
            redshift=params.get("redshift"),
            tau_bc=tau_bc,
            tau_diff=tau_diff,
        )
        return self._transmission_from_law_params(
            params,
            wavelength,
            jnp.asarray(younger_fraction)[0],
            jnp.asarray(ssp_ages_yr),
            bc_law_params,
            diff_law_params,
        )

    def _transmission_from_law_params(
        self, params, wavelength, younger_fraction, ssp_ages_yr, bc_law_params, diff_law_params
    ) -> jnp.ndarray:
        """:func:`two_component_dust` evaluated with pre-resolved law params.

        The single call site of the two-component screen. :meth:`apply` resolves
        ``bc_law_params`` / ``diff_law_params`` once (it reuses them for the
        nebular-continuum block) and passes them here; :meth:`compute_transmission`
        resolves and delegates for the fast path.

        A screen that varies continuously with stellar age belongs here: it
        reads ``ssp_ages_yr`` (shape (n_age,), [yr]) and returns (n_age, n_wave).
        The Charlot & Fall screen reads only ``younger_fraction``. ``grouped``
        age mixing and the photometry and energy-balance tables evaluate the
        young/old pair (:meth:`_interval_transmissions`) instead, so they do
        not see the ages.
        """
        tau_bc, tau_diff = self._screen_depths(params)
        return two_component_dust(
            wavelength=jnp.asarray(wavelength),
            younger_fraction=jnp.asarray(younger_fraction),
            tau_v1=tau_bc,
            tau_v2=tau_diff,
            law_bc=self.config.law_bc,
            law_diff=self.config.law_diff,
            f_obscuration=jnp.asarray(
                params.get("dust_f_obscuration", DEFAULT_DUST_F_OBSCURATION)
            ),
            bc_params={k: jnp.asarray(v) for k, v in bc_law_params.items()},
            diff_params={k: jnp.asarray(v) for k, v in diff_law_params.items()},
            lyman_cutoff_aa=self.config.lyman_cutoff_aa,
        )  # (n_age, n_wave), in [0, 1]

    def _interval_transmissions(
        self, params, wavelength, bc_law_params, diff_law_params
    ) -> jnp.ndarray:
        """The two populations' transmissions, shape ``(2, n_wave)``: young then old.

        The one curve evaluation behind :meth:`_transmission_from_law_params`
        and :meth:`apply`; row 0 is the birth cloud plus the diffuse ISM, row 1
        the diffuse ISM only, each with its own ``f_obscuration`` mixture.
        """
        tau_bc, tau_diff = self._screen_depths(params)
        return two_component_interval_transmission(
            wavelength=jnp.asarray(wavelength),
            tau_v1=tau_bc,
            tau_v2=tau_diff,
            law_bc=self.config.law_bc,
            law_diff=self.config.law_diff,
            f_obscuration=jnp.asarray(
                params.get("dust_f_obscuration", DEFAULT_DUST_F_OBSCURATION)
            ),
            bc_params={k: jnp.asarray(v) for k, v in bc_law_params.items()},
            diff_params={k: jnp.asarray(v) for k, v in diff_law_params.items()},
            lyman_cutoff_aa=self.config.lyman_cutoff_aa,
        )

    def _line_transmission(
        self,
        params: Mapping[str, jnp.ndarray],
        line_wave: jnp.ndarray,
        neb_law: str,
        neb_bc_params: Mapping[str, jnp.ndarray],
        diff_law_kw: Mapping[str, jnp.ndarray],
        neb_weights: jnp.ndarray,
        source: str = "nebular",
    ) -> jnp.ndarray:
        r"""``self.config.nebular_screen`` transmission at discrete line wavelengths.

        ``source="shock"`` gives the ``self.config.shock_screen`` transmission
        instead, evaluated exactly as the shock SED's (no ionizing-luminosity
        weights, no own nebular depth), so shock lines and ``sed_shock`` sit behind
        the same screen (#3924).

        Pure evaluation from already-resolved law-kwarg dicts: no second
        ``resolve_bc_diff_law_params`` call. :meth:`apply` (§2c) and
        :meth:`attenuate_line_catalog` both call this with ``neb_bc_params`` /
        ``diff_law_kw`` bound the same way ``apply()``'s §2b nebular-continuum
        screen binds them, and both route through :func:`_screen_transmission`
        with the SAME ``self.config.nebular_screen`` choice, so the line and
        nebular-continuum channels are always on the identical curve (#2234:
        ``nebular_screen`` governs both).

        Parameters
        ----------
        params : mapping
            Receives ``dust_tau_bc`` / ``dust_tau_diff`` (required) and
            optionally ``dust_f_obscuration``.
        line_wave : ndarray, shape (n_lines,)
            Rest-frame line wavelengths [Å].
        neb_law : str
            Registry key for the nebular birth-cloud law (``config.law_neb or
            config.law_bc``).
        neb_bc_params : mapping
            Birth-cloud law kwargs, narrowed to what ``neb_law`` declares.
        diff_law_kw : mapping
            Diffuse-ISM law kwargs, narrowed to what ``config.law_diff``
            declares.
        neb_weights : ndarray, shape (2,)
            Ionizing-luminosity share ``(q_young, q_old)`` of the two age
            intervals (``ionizing_interval_weights``);
            the ``"birth_cloud"`` choice mixes the two screens by it.

        Returns
        -------
        ndarray, shape (n_lines,)
            Transmission in ``[0, 1]``.

        Notes
        -----
        **JIT-compatible**: yes, all operations use ``jnp`` primitives plus a
        build-time registry lookup (``neb_law`` / ``config.law_diff`` are
        static Python strings, never traced).
        """
        from tengri.components.dust.attenuation import (
            apply_lyman_cutoff as _lyman_clip,
            resolve_dust_law as _resolve_law,
        )

        k_bc = _lyman_clip(
            _resolve_law(neb_law)(line_wave, **neb_bc_params),
            line_wave,
            self.config.lyman_cutoff_aa,
        )
        k_diff = _lyman_clip(
            _resolve_law(self.config.law_diff)(line_wave, **diff_law_kw),
            line_wave,
            self.config.lyman_cutoff_aa,
        )
        tau_bc, tau_diff = self._screen_depths(params)
        f_obsc = jnp.asarray(params.get("dust_f_obscuration", DEFAULT_DUST_F_OBSCURATION))
        if source == "shock":
            return _screen_transmission(
                self.config.shock_screen,
                k_bc=k_bc,
                k_diff=k_diff,
                tau_bc=tau_bc,
                tau_diff=tau_diff,
                f_obsc=f_obsc,
            )
        return _screen_transmission(
            self.config.nebular_screen,
            k_bc=k_bc,
            k_diff=k_diff,
            tau_bc=tau_bc,
            tau_diff=tau_diff,
            f_obsc=f_obsc,
            neb_weights=neb_weights,
            tau_neb=_own_tau_neb(self.config.nebular_screen, params),
        )

    @staticmethod
    def _add_shock_lines_through_shock_screen(
        derived, log_attenuated, nebular_transmission, shock_transmission
    ):
        """Redden the shock part of the line catalog through ``shock_screen`` (#3924).

        ``ShockNebular`` adds its lines into ``log_line_lums`` and publishes the two
        parts (``log_line_lums_nebular``, ``log_shock_line_lums``). The nebular
        screen alone is right only for the photoionized part; this recombines
        ``nebular * T_neb + shock * T_shock``. Without a published shock part it
        returns ``log_attenuated`` unchanged.

        Parameters
        ----------
        derived : DerivedState
            The state's derived keys.
        log_attenuated : ndarray, shape (n_lines,)
            ``log_line_lums`` reddened by the nebular screen [dex, erg/s].
        nebular_transmission : ndarray, shape (n_lines,)
            The nebular-screen transmission at the line wavelengths.
        shock_transmission : callable
            Returns the shock-screen transmission at the line wavelengths.

        Returns
        -------
        ndarray, shape (n_lines,)
            Attenuated line luminosities [dex, erg/s].
        """
        log_shock = derived.get("log_shock_line_lums")
        log_neb = derived.get("log_line_lums_nebular")
        if log_shock is None or log_neb is None:
            return log_attenuated
        log_shock = jnp.asarray(log_shock)
        has_shock = jnp.isfinite(log_shock)
        neb_part = jnp.asarray(log_neb) + log10_magnitude(nebular_transmission)
        shock_part = jnp.where(has_shock, log_shock, 0.0) + log10_magnitude(shock_transmission())
        ln10 = jnp.log(10.0)
        return jnp.where(
            has_shock,
            jnp.logaddexp(neb_part * ln10, shock_part * ln10) / ln10,
            log_attenuated,
        )

    def nebular_screen_transmission(
        self,
        params: Mapping[str, jnp.ndarray],
        wavelength: jnp.ndarray,
        neb_weights: jnp.ndarray,
    ) -> jnp.ndarray:
        r"""``config.nebular_screen`` transmission at arbitrary rest wavelengths.

        Resolves the nebular birth-cloud and diffuse ISM attenuation laws
        exactly as :meth:`apply` §2b resolves them, then evaluates the screen
        transmission via :func:`_screen_transmission`. This is the single source
        of the nebular continuum attenuation; the dust-grid fast path calls this
        to screen each sub-band chunk.

        Parameters
        ----------
        params : mapping
            Receives ``dust_tau_bc`` / ``dust_tau_diff`` (required),
            the shared ``dust_*`` shape parameters, the bare ``redshift``,
            and optionally ``dust_f_obscuration``.
        wavelength : ndarray, shape (n_wave,)
            Rest-frame wavelengths [Å] at which to evaluate the transmission.
        neb_weights : ndarray, shape (2,)
            Ionizing-luminosity share ``(q_young, q_old)`` of the two age
            intervals; see :meth:`_line_transmission`.

        Returns
        -------
        ndarray, shape (n_wave,)
            Transmission in ``[0, 1]``.

        Notes
        -----
        **JIT-compatible**: yes, pure ``jnp`` plus build-time registry lookups.
        """
        tau_bc, tau_diff = self._screen_depths(params)
        bc_law_params, diff_law_params = resolve_bc_diff_law_params(
            params,
            dict(self.config.bc_law_overrides),
            dict(self.config.diff_law_overrides),
            self.config.live_shape_params,
            bc_law=self.config.law_bc,
            diff_law=self.config.law_diff,
            redshift=params.get("redshift"),
            tau_bc=tau_bc,
            tau_diff=tau_diff,
        )
        neb_law = self.config.law_neb or self.config.law_bc
        neb_overrides = merge_neb_screen_live_overrides(
            params,
            self.config.neb_law_overrides,
            self.config.live_shape_params,
            neb_law=neb_law,
            tau_v=_neb_screen_depth(self.config.nebular_screen, params, tau_bc),
        )
        neb_bc_params = {
            k: jnp.asarray(v)
            for k, v in select_law_kwargs(neb_law, {**bc_law_params, **neb_overrides}).items()
        }
        diff_law_kw = {k: jnp.asarray(v) for k, v in diff_law_params.items()}

        return self._line_transmission(
            params, jnp.asarray(wavelength), neb_law, neb_bc_params, diff_law_kw, neb_weights
        )

    def _screened_subband_sum(
        self,
        params: Mapping[str, jnp.ndarray],
        phi_sub: jnp.ndarray,
        lam_sub: jnp.ndarray,
        neb_law: str,
        neb_bc_params: Mapping[str, jnp.ndarray],
        diff_law_kw: Mapping[str, jnp.ndarray],
        neb_weights: jnp.ndarray,
    ) -> jnp.ndarray:
        """``sum_k Phi_k T(lambda_k)`` per filter, from already-resolved law kwargs.

        ``phi_sub`` and ``lam_sub`` are ``(n_filter, K)``: the intrinsic band
        integral of each sub-band chunk and its rest wavelength. The screen is
        the one :meth:`nebular_screen_transmission` evaluates.
        """
        return jnp.sum(
            self._screened_subband_chunks(
                params, phi_sub, lam_sub, neb_law, neb_bc_params, diff_law_kw, neb_weights
            ),
            axis=-1,
        )

    def _screened_subband_chunks(
        self, params, phi_sub, lam_sub, neb_law, neb_bc_params, diff_law_kw, neb_weights
    ) -> jnp.ndarray:
        """``Phi_k T(lambda_k)`` per filter and chunk, shape ``(n_filter, K)``."""
        phi = jnp.asarray(phi_sub)
        lam = jnp.asarray(lam_sub)
        t_sub = self._line_transmission(
            params, lam.reshape(-1), neb_law, neb_bc_params, diff_law_kw, neb_weights
        ).reshape(lam.shape)
        return phi * t_sub

    def attenuate_line_catalog(
        self,
        params: Mapping[str, jnp.ndarray],
        line_wave: jnp.ndarray,
        log_line_lums: jnp.ndarray,
        neb_weights: jnp.ndarray,
    ) -> jnp.ndarray:
        """THE single source of the two-component line screen (#1867, #2223).

        Resolves the same birth-cloud/diffuse law parameters :meth:`apply`
        resolves for its §2b/§2c blocks (same ``resolve_bc_diff_law_params``
        call, including ``redshift``), so a caller with no
        :class:`~tengri.protocols.component.ForwardState` (the no-state
        fallback in ``SEDModel._attenuate_line_catalog``, used when
        ``dust_model`` is off/wg00 or on the #950 ``enable_fast_nebular()``
        grid path) gets exactly the law kwargs, per-screen overrides, Lyman
        clip and ``dust_f_obscuration`` the live forward pass would have
        given it. There is no second implementation of this screen to drift.

        Parameters
        ----------
        params : mapping
            Receives ``dust_tau_bc`` / ``dust_tau_diff`` (required), the
            shared ``dust_*`` shape parameters, the bare ``redshift``, and
            optionally ``dust_f_obscuration``.
        line_wave : ndarray, shape (n_lines,)
            Rest-frame line wavelengths [Å].
        log_line_lums : ndarray, shape (n_lines,)
            log10 of the INTRINSIC line luminosities [dex, erg/s]. The log
            form, never the linear one: line luminosities (~1e40-1e43 erg/s)
            overflow float32 (#1534/#1837).
        neb_weights : ndarray, shape (2,)
            Ionizing-luminosity share ``(q_young, q_old)`` of the two age
            intervals: the lines are lit by stars of every age, so the
            birth-cloud screen weighs in by where the ionizing photons come
            from. A caller with no state gets it from
            ``SEDModel._nebular_interval_weights``.

        Returns
        -------
        ndarray, shape (n_lines,)
            log10 of the ATTENUATED line luminosities [dex, erg/s].

        Notes
        -----
        **JIT-compatible**: yes, pure ``jnp`` plus build-time registry lookups.
        """
        tau_bc, tau_diff = self._screen_depths(params)
        bc_law_params, diff_law_params = resolve_bc_diff_law_params(
            params,
            dict(self.config.bc_law_overrides),
            dict(self.config.diff_law_overrides),
            self.config.live_shape_params,
            bc_law=self.config.law_bc,
            diff_law=self.config.law_diff,
            redshift=params.get("redshift"),
            tau_bc=tau_bc,
            tau_diff=tau_diff,
        )
        neb_law = self.config.law_neb or self.config.law_bc
        # Live *_neb per-screen overrides layered on the static ones -- see
        # merge_neb_screen_live_overrides for why this cannot be a naive
        # stem.replace("dust_", "") (#2428).
        _neb_overrides_for_line = merge_neb_screen_live_overrides(
            params,
            self.config.neb_law_overrides,
            self.config.live_shape_params,
            neb_law=neb_law,
            tau_v=_neb_screen_depth(self.config.nebular_screen, params, tau_bc),
        )
        neb_bc_params = {
            k: jnp.asarray(v)
            for k, v in select_law_kwargs(
                neb_law, {**bc_law_params, **_neb_overrides_for_line}
            ).items()
        }
        diff_law_kw = {k: jnp.asarray(v) for k, v in diff_law_params.items()}
        transmission = self._line_transmission(
            params, jnp.asarray(line_wave), neb_law, neb_bc_params, diff_law_kw, neb_weights
        )
        return jnp.asarray(log_line_lums) + log10_magnitude(transmission)

    def _nebular_grid_absorbed(self, state, tau_a, tau_b, neb_weights):
        """(log10 magnitude, sign) of the absorbed nebular luminosity read from the grid."""
        from tengri.components.dust.energy_balance_precompute import nebular_grid_absorbed_log10

        if self.nebular_eb_tau_grids is None:
            raise ValueError(
                f"{type(self).__name__}: nebular_from_grid is set without nebular_eb_tau_grids; "
                "both are set together by SEDModel._chain_with_nebular_grid."
            )
        return nebular_grid_absorbed_log10(
            jnp.asarray(state.derived["nebular_eb_absorbed_per_qh_grid_precomp"]),
            jnp.asarray(state.derived["log_nion"]),
            self.nebular_eb_tau_grids,
            tau_a,
            tau_b,
            weights=neb_weights,
        )

    def apply(
        self,
        state: ForwardState,
        params: Mapping[str, jnp.ndarray],
        ssp_data: Any | None = None,
        template_data: Any | None = None,
        ztable_data: Any | None = None,
    ) -> ForwardState:
        """Apply two-component attenuation + IR re-emission.

        ``ssp_data`` is accepted for Protocol uniformity but unused: this
        component reads only from ``state`` and ``params``.

        Parameters
        ----------
        state : ForwardState
            Must carry ``wave`` and have stellar published
            ``lnu_age`` (n_age, n_wave) and ``ssp_ages_yr`` (n_age,)
            in its ``derived`` dict.
        params : mapping
            Receives ``dust_*`` keys plus the bare ``redshift``.

        Returns
        -------
        ForwardState
            New state with ``sed_intrinsic`` set to the attenuated
            stellar SED plus IR re-emission, and ``L_ir`` published
            to ``derived``.
        """
        tau_bc, tau_diff = self._screen_depths(params)
        if "lnu_age" not in state.derived or "ssp_ages_yr" not in state.derived:
            raise ValueError(
                "DustSEDComponent.apply requires upstream stellar publications "
                "(state.derived['lnu_age'] and ['ssp_ages_yr']). Place "
                "StellarSEDComponent before DustSEDComponent in the chain."
            )

        wave = state.wave
        lnu_age = jnp.asarray(state.derived["lnu_age"])  # (n_age, n_wave)

        # ── 1. Two-component transmission T(λ, age) ─────────────────────
        # Every SSP node holds a mixture of two stellar populations: the
        # fraction ``y`` of its formed mass younger than the birth-cloud
        # lifetime (published by stellar, exact on every age kernel) sees the
        # birth cloud AND the diffuse ISM; the rest only the diffuse ISM. The
        # node's transmission is the mass-weighted mixture of the two
        # populations' own transmissions (see ``_age_mixture``).
        younger = state.derived.get("age_boundary_younger_fraction")
        if younger is None:
            raise ValueError(
                "DustSEDComponent.apply requires the stellar component's "
                "age_boundary_younger_fraction (state.derived). SEDModel asks stellar for "
                "it at build time via config.age_boundaries_yr; a hand-built chain must "
                "set StellarSEDComponentConfig(age_boundaries_yr=(t_birth_yr,), "
                "age_boundary_width_dex=transition_width_dex)."
            )
        younger = jnp.asarray(younger)  # (1, n_age)
        y_age = younger[0]  # (n_age,): the one definition of "young"
        fractions = interval_fractions(younger)  # (2, n_age): young, old
        # Where the ionizing photons come from: the nebular continuum and lines
        # are lit by stars of every age, so the birth-cloud screen weighs in by
        # each interval's share of the ionizing luminosity, not by mass.
        neb_weights = nebular_interval_weights(
            state.derived, fractions, from_grid=self.nebular_from_grid
        )
        # Resolve per-component (birth-cloud vs diffuse) law parameters once:
        # reused below for the nebular-continuum screen. The screen itself is
        # single-sourced with the FeaturePrecomp fast path via
        # :meth:`_transmission_from_law_params` (see :meth:`compute_transmission`).
        bc_law_params, diff_law_params = resolve_bc_diff_law_params(
            params,
            dict(self.config.bc_law_overrides),
            dict(self.config.diff_law_overrides),
            self.config.live_shape_params,
            bc_law=self.config.law_bc,
            diff_law=self.config.law_diff,
            redshift=params.get("redshift"),
            tau_bc=tau_bc,
            tau_diff=tau_diff,
        )
        # The ONE binding for every curve evaluation in this method. Hoisted to
        # method scope on purpose: the photometry LUT and the spectroscopy pixel
        # block are siblings (a spectroscopy-only model has ``filter_eff is
        # None``), so a binding built inside either one is not reliably in scope
        # for the other. #1833 is what happens when two evaluations of "the same"
        # screen are bound separately -- do not re-derive these locally.
        bc_kw = {k: jnp.asarray(v) for k, v in bc_law_params.items()}
        diff_kw = {k: jnp.asarray(v) for k, v in diff_law_params.items()}
        t_int = self._interval_transmissions(params, wave, bc_law_params, diff_law_params)

        # ── 2. Apply transmission per age and aggregate ────────────────
        # ``per_node``: attenuate every node, then sum over ages. ``grouped``:
        # the same sum regrouped by interval, sum_j T_j L_j, on the stellar
        # component's interval spectra L_j = sum_a F_j(a) lnu_age(a); exact to
        # reassociation since T(a) = sum_j F_j(a) T_j (see ``_age_mixture``).
        grouped = self.config.age_mixture == "grouped"
        if grouped:
            lnu_int = state.derived.get("lnu_interval")
            if lnu_int is None or jnp.shape(lnu_int)[0] != fractions.shape[0]:
                # A chain whose stellar component was not asked for them (applied
                # outside run_components, so never wired): same sums from the cube,
                # exact, but the per-age cube is formed and the speedup is lost.
                _warn_grouped_fallback()
                lnu_int = interval_sums(fractions, lnu_age)
            lnu_int = jnp.asarray(lnu_int)  # (n_interval, n_wave)
            sed_attenuated = contract_intervals(t_int, lnu_int)
            sed_intrinsic_stellar = jnp.sum(lnu_int, axis=0)
        else:
            transmission = self._transmission_from_law_params(
                params,
                wave,
                y_age,
                jnp.asarray(state.derived["ssp_ages_yr"]),
                bc_law_params,
                diff_law_params,
            )  # (n_age, n_wave), in [0, 1]
            sed_attenuated = jnp.sum(lnu_age * transmission, axis=0)
            sed_intrinsic_stellar = jnp.sum(lnu_age, axis=0)

        # ── 2a. Lyman-continuum escape (neb_fesc) ──────────────────────
        # Stellar LyC (λ < 912 Å) is absorbed by the gas that powers the nebular
        # emission; only the escaping fraction ``neb_fesc`` survives. A
        # photoionized backend publishes ``lyc_transmission = where(λ<912,
        # neb_fesc, 1)``. This path rebuilds the stellar SED from the *unmasked*
        # per-age ``lnu_age`` cube, so without applying the mask here the nebular
        # component's fesc mask on ``state.sed_intrinsic`` is bypassed: the LyC
        # leaks into ``sed_dust_attenuated`` and reappears as a phantom
        # ``-stellar_LyC`` in ``non_stellar_other`` (negative flux at fesc<1;
        # #824). Absent (BakedIn / no photoionized nebular) -> no factor.
        #
        # ``sed_intrinsic_stellar`` mirrors the nebular component's *uniform*
        # mask on ``state.sed_intrinsic`` (all ages × neb_fesc below 912) so the
        # ``non_stellar_other`` bookkeeping below stays clean; the below-912
        # region is excluded from the energy-balance integral BY DEFAULT, so
        # this uniform bookkeeping value never feeds L_ir there. It DOES feed
        # ``non_stellar_pre_dust`` (§4 below) unconditionally, so it must stay
        # the uniform (all-ages) mask -- do not repoint it at the per-age
        # split below.
        #
        # ``sed_attenuated`` (the actual stellar output) uses the physical rule:
        #   * default (``lyc_reprocessed_by='young'``): **young/birth-cloud only**.
        #     ``neb_fesc`` is a birth-cloud escape fraction, so only stars inside
        #     birth clouds (young indicator ``y(a)``) have their LyC reprocessed;
        #     the old/diffuse stellar LyC passes through. Matches bagpipes.
        #     Per-age factor ``1 - y(a)·(1 - lyc_t(λ))`` -> young→neb_fesc,
        #     old→1 below 912; both →1 above 912.
        #   * ``lyc_reprocessed_by='all'``: all stellar LyC absorbed (FSPS/CIGALE).
        #
        # ``sed_intrinsic_stellar_eb``: the pre-screen input the energy-balance
        # integral (§3 below) uses is a SEPARATE quantity from the uniform
        # bookkeeping one above (sibling defect to #2539, found by its own
        # closure test). With ``lyc_in_energy_balance=True`` the LyC region enters
        # that integral, so the integral's "intrinsic" side must be the SAME
        # per-age, gas-reprocessed population ``sed_attenuated`` itself is the
        # dust-screen output of -- i.e. ``lnu_age * lyc_factor`` (the exact
        # pre-transmission input §2a already forms for ``sed_attenuated``),
        # not the uniform all-ages mask. For ``lyc_reprocessed_by='all'`` the two
        # already agree (both apply ``_lyc_t`` uniformly across every age), so
        # this is a no-op there. With ``lyc_in_energy_balance=False`` (default) the
        # ionizing region is masked out of that integral regardless of what
        # this array holds there (``_eb_cutoff=LYMAN_LIMIT_AA``, see §3), so
        # switching to this quantity is bit-identical at the default.
        _lyc_t = state.derived.get("lyc_transmission")
        sed_intrinsic_stellar_eb = sed_intrinsic_stellar
        if _lyc_t is not None:
            _lyc_t = jnp.asarray(_lyc_t)
            sed_intrinsic_stellar = sed_intrinsic_stellar * _lyc_t
            # The gas that reprocesses the ionizing photons surrounds the young
            # population: its interval gets the gate on both the intrinsic and
            # the observed side, the old interval passes untouched (or every
            # interval, under ``lyc_reprocessed_by='all'``). Mixed with the SAME
            # node fractions as the screen. #2529: a hole-geometry fraction
            # ``f_esc`` of the young population's light bypasses the birth-cloud
            # screen at every wavelength and never meets the gas.
            from tengri.components.dust._age_mixture import lyc_interval_transmissions
            from tengri.components.lyc import ionizing_mask

            if self.config.lyc_escape_geometry == "screened":
                covered_raw = hole_raw = jnp.ones_like(wave)
            else:
                from tengri.components.dust.attenuation import (
                    apply_lyman_cutoff as _lyman_clip,
                    resolve_dust_law as _resolve_law,
                )

                k_bc_full = _lyman_clip(
                    _resolve_law(self.config.law_bc)(
                        wave, **select_law_kwargs(self.config.law_bc, bc_kw)
                    ),
                    wave,
                    self.config.lyman_cutoff_aa,
                )
                k_diff_full = _lyman_clip(
                    _resolve_law(self.config.law_diff)(
                        wave, **select_law_kwargs(self.config.law_diff, diff_kw)
                    ),
                    wave,
                    self.config.lyman_cutoff_aa,
                )
                t_bc_raw = jnp.exp(-jnp.asarray(tau_bc) * k_bc_full)
                t_diff_raw = jnp.exp(-jnp.asarray(tau_diff) * k_diff_full)
                covered_raw = t_bc_raw * t_diff_raw
                hole_raw = (
                    t_diff_raw
                    if self.config.lyc_escape_geometry == "birth_cloud_holes"
                    else jnp.ones_like(t_diff_raw)
                )
            observed_int, intrinsic_int = lyc_interval_transmissions(
                t_int,
                lyc_t=_lyc_t,
                mode=self.config.lyc_reprocessed_by,
                geometry=self.config.lyc_escape_geometry,
                f_esc=state.derived.get("lyc_fesc", 0.0),
                f_obscuration=params.get("dust_f_obscuration", DEFAULT_DUST_F_OBSCURATION),
                ionizing=ionizing_mask(wave),
                covered_raw=covered_raw,
                hole_raw=hole_raw,
            )
            if grouped:
                sed_attenuated = contract_intervals(observed_int, lnu_int)
                sed_intrinsic_stellar_eb = contract_intervals(intrinsic_int, lnu_int)
            else:
                observed = mix_intervals(fractions, observed_int)
                if self.config.lyc_escape_geometry == "screened":
                    # The gas acts below the Lyman edge only: redward of it the
                    # node keeps its own, possibly age-dependent, transmission.
                    observed = jnp.where(ionizing_mask(wave) > 0, observed, transmission)
                sed_attenuated = jnp.sum(lnu_age * observed, axis=0)
                sed_intrinsic_stellar_eb = jnp.sum(
                    lnu_age * mix_intervals(fractions, intrinsic_int), axis=0
                )

        # ── 2b. Nebular continuum attenuation (birth-cloud + diffuse) ──────
        # Nebular emission from HII regions is reddened by the same dust as the
        # youngest stars (Charlot & Fall 2000). Photoionized backends (Cue,
        # CloudyGrid) publish a separate ``sed_nebular`` and, via this
        # component's ``optional_inputs``, run *before* dust; their continuum is
        # reddened here with the young-limit transmission (sigmoid weight -> 1,
        # i.e. both screens), matching the emission-LINE treatment in §2c
        # (``_line_transmission``, both screens). BakedIn nebular is already
        # inside ``lnu_age`` (attenuated above) and publishes nothing here (#3868)
        # -> no-op.
        from tengri.components.dust.attenuation import (
            apply_lyman_cutoff as _lyman_clip,
            resolve_dust_law as _resolve_law,
        )

        _sed_neb = state.derived.get("sed_nebular")
        sed_neb = jnp.zeros_like(wave) if _sed_neb is None else jnp.asarray(_sed_neb)
        # Nebular birth cloud: its own law/params, defaulting to the *stellar*
        # birth cloud (``law_bc`` + the resolved ``bc_law_params``) so the
        # default reddens the continuum exactly like the youngest stars. Setting
        # ``law_neb`` / ``neb_law_overrides`` decouples only the nebular
        # birth-cloud screen; the diffuse ISM screen (``law_diff`` +
        # ``diff_law_params``) is always shared with the stars: HII regions sit
        # in their own clouds behind the same foreground ISM.
        neb_law = self.config.law_neb or self.config.law_bc
        # Live *_neb per-screen overrides layered on the static ones -- see
        # merge_neb_screen_live_overrides for why this cannot be a naive
        # stem.replace("dust_", "") (#2428).
        _neb_overrides = merge_neb_screen_live_overrides(
            params,
            self.config.neb_law_overrides,
            self.config.live_shape_params,
            neb_law=neb_law,
            tau_v=_neb_screen_depth(self.config.nebular_screen, params, tau_bc),
        )
        # Start from the stellar birth-cloud params, then layer every nebular
        # override on top. Merging rather than iterating ``bc_law_params`` keys:
        # since #1833 that dict omits shape parameters nobody requested, and a
        # comprehension over its keys would drop a ``neb_law_overrides`` entry
        # for an omitted one: an explicit setting silently ignored, which is
        # the failure class #1833 itself is.
        # Narrowed to what ``neb_law`` declares: the stellar birth-cloud dict is
        # scoped to ``law_bc``, and a decoupled nebular law reads a different
        # set. The laws no longer swallow the difference (#2185); the grammar
        # refuses a ``*_neb`` override the nebular law does not read, so nothing
        # a user wrote is dropped here.
        neb_bc_params = {
            k: jnp.asarray(v)
            for k, v in select_law_kwargs(neb_law, {**bc_law_params, **_neb_overrides}).items()
        }
        diff_law_kw = {k: jnp.asarray(v) for k, v in diff_law_params.items()}
        k_bc_neb = _resolve_law(neb_law)(wave, **neb_bc_params)
        k_diff_neb = _resolve_law(self.config.law_diff)(wave, **diff_law_kw)
        # Same Lyman-limit clip as the stellar screen, so the nebular continuum
        # below 912 Å is treated consistently when the cutoff is enabled.
        k_bc_neb = _lyman_clip(k_bc_neb, wave, self.config.lyman_cutoff_aa)
        k_diff_neb = _lyman_clip(k_diff_neb, wave, self.config.lyman_cutoff_aa)
        # Bound once at the head of apply, shared with the shock block (§2d) and the
        # energy-balance step (§3) below: the same screen depths and
        # ``dust_f_obscuration`` values, never re-read from ``params``.
        _f_obsc = jnp.asarray(params.get("dust_f_obscuration", DEFAULT_DUST_F_OBSCURATION))
        # #2234: nebular_screen picks which of the two screens (or neither)
        # reddens the continuum; the pre-#2234 behavior (unconditional
        # birth-cloud + diffuse) is the default, so an untouched model is
        # bit-identical to before.

        sed_neb_screen = _screen_transmission(
            self.config.nebular_screen,
            k_bc=k_bc_neb,
            k_diff=k_diff_neb,
            tau_bc=tau_bc,
            tau_diff=tau_diff,
            f_obsc=_f_obsc,
            neb_weights=neb_weights,
            tau_neb=_own_tau_neb(self.config.nebular_screen, params),
        )
        sed_neb_attenuated = sed_neb * sed_neb_screen

        # Build mode (Cue keep_age_axis): the stellar total, the energy balance and the band
        # projections take the age sum (one screen for every age). The published
        # sed_nebular keeps the per-age axis.
        sed_neb_total = _sum_ages(sed_neb)
        sed_neb_att_total = _sum_ages(sed_neb_attenuated)

        # ── 2c. Emission-line catalog attenuation (#1867, #2223) ───────────
        # The discrete line catalog gets the SAME screen as the nebular
        # continuum in 2b, evaluated at the line wavelengths: same law, same
        # resolved parameters, same Lyman clip, same covering-fraction form.
        # Reusing `neb_law` / `neb_bc_params` / `diff_law_kw` rather than
        # re-deriving them is the point: a second derivation is a second
        # thing that can disagree, which is #1858. `_line_transmission` is
        # THE evaluation this block and `attenuate_line_catalog` (the no-state
        # entry point) both call, so a caller with no `ForwardState` gets
        # exactly this formula too (#2223).
        #
        # Publishing it here rather than leaving each consumer to remember is
        # what #1867 was: `Prediction._ensure_lines` reddened into a cache key
        # the accessors never read, so `pred.lines.*` AND
        # `predict_properties(names=("halpha", ...))` both returned intrinsic
        # luminosities while documented as observed. The Balmer decrement sat
        # at 2.7886 across a tau_diff sweep of 0.8 -> 2.5 on which
        # `predict_line_fluxes(redden=True)` correctly ran 4.3282 -> 7.3814.
        #
        # A model with no dust component publishes nothing here and every
        # consumer falls back to the intrinsic catalog, which is the right
        # answer there: so the fallback is not a silent failure.
        #
        # Reads and publishes the LOG companion, never the linear `line_lums`.
        # Line luminosities are ~1e40-1e43 erg/s, past float32's 3.4e38 ceiling
        # (#1534/#1837), so the linear array is already `inf` there and a screen
        # applied to it produces `inf * 0.3`. `log_line_lums` is exact in
        # float32. `tests/regression/precision/test_no_raw_erg_s_derived_read.py`
        # holds this line, and caught the first draft of this block reading the
        # linear key.
        #
        # Computed here, beside the bindings it shares; published with the rest
        # of `derived_overrides` further down, which is where that dict is
        # built. Kept as a local on purpose -- `derived_overrides` does not
        # exist yet at this point in `apply`.
        _line_waves = state.derived.get("line_waves")
        _log_line_lums = state.derived.get("log_line_lums")
        log_line_lums_attenuated = None
        if _line_waves is not None and _log_line_lums is not None:
            line_wave = jnp.asarray(_line_waves)
            # Transmission is O(1) and dimensionless, so its log10 is
            # representable in float32 for any tau. A fully opaque screen gives
            # -inf, the catalog's existing "genuinely dark line" sentinel.
            line_transmission = self._line_transmission(
                params, line_wave, neb_law, neb_bc_params, diff_law_kw, neb_weights
            )
            log_line_lums_attenuated = jnp.asarray(_log_line_lums) + log10_magnitude(
                line_transmission
            )
            log_line_lums_attenuated = self._add_shock_lines_through_shock_screen(
                state.derived,
                log_line_lums_attenuated,
                line_transmission,
                lambda: self._line_transmission(
                    params,
                    line_wave,
                    neb_law,
                    neb_bc_params,
                    diff_law_kw,
                    neb_weights,
                    source="shock",
                ),
            )

        # ── 2d. Shock SED attenuation (#851, #1434) ────────────────────────
        # Computed here, BEFORE the energy-balance integral (§3), so the
        # absorbed shock power can enter that integral: pre-#2234 this block
        # ran after §3 (as part of §4's SED assembly), which is exactly why
        # the shock term was never counted in ``L_absorbed`` (a pre-existing
        # gap this PR closes -- see §3 below).
        #
        # #2234: ``shock_screen`` picks which screen reddens the shock SED.
        # Shocked gas sits behind a dust column whether the shock is
        # star-formation related (``norm='frac'``) or AGN-outflow related
        # (``norm='lhalpha'``), but an AGN-driven outflow shock is not, in
        # general, still inside the compact birth cloud the young-star screen
        # models: ``"diffuse"`` is the new default (#1434 re-baseline; it was
        # unconditionally the birth-cloud form before). Gate on
        # ``sed_shock_unatt`` (the intrinsic form), not ``sed_shock`` (which
        # falls back to zeros_like if intrinsic was absent), so nothing is
        # published below unless ShockNebular actually emitted something.
        sed_shock_unatt = state.derived.get("sed_shock")
        sed_shock = (
            jnp.zeros_like(wave) if sed_shock_unatt is None else jnp.asarray(sed_shock_unatt)
        )
        sed_shock_screen = _screen_transmission(
            self.config.shock_screen,
            k_bc=k_bc_neb,
            k_diff=k_diff_neb,
            tau_bc=tau_bc,
            tau_diff=tau_diff,
            f_obsc=_f_obsc,
        )
        sed_shock_attenuated = sed_shock * sed_shock_screen

        # ── 2e. AGN SED attenuation (#2260, PR-D2) ──────────────────────────
        # #2260: ``agn_screen`` picks which screen reddens the AGN SED. When
        # agn_screen != "none", AGNSEDComponent runs before DustSEDComponent
        # (via topological_sort edge from optional_inputs above), so the AGN
        # light can be attenuated by the galaxy's dust. When screened, the
        # absorbed AGN power enters the energy-balance integral below. The
        # screening must be refused together with agn_norm="cigale_joint"
        # (see cycle rule in parse_groups / Parameters._init_dust_config), so
        # dust-agn power coupling and galaxy dust-agn screening never compete.
        sed_agn_unatt = state.derived.get("sed_agn")
        sed_agn = jnp.zeros_like(wave) if sed_agn_unatt is None else jnp.asarray(sed_agn_unatt)
        sed_agn_attenuated = sed_agn * _screen_transmission(
            self.config.agn_screen,
            k_bc=k_bc_neb,
            k_diff=k_diff_neb,
            tau_bc=tau_bc,
            tau_diff=tau_diff,
            f_obsc=_f_obsc,
        )
        # AGN line-only light (#2565): when the AGN ran before this component
        # (``agn_screen != "none"``) it takes the same screen as ``sed_agn``;
        # when it runs after, nothing reaches here and its own publication
        # stands. Re-published under the AGN's key, as ``sed_nebular`` is.
        sed_agn_lines_unatt = state.derived.get("sed_agn_lines_attenuated")
        sed_agn_lines_attenuated = (
            None
            if sed_agn_lines_unatt is None
            else jnp.asarray(sed_agn_lines_unatt)
            * _screen_transmission(
                self.config.agn_screen,
                k_bc=k_bc_neb,
                k_diff=k_diff_neb,
                tau_bc=tau_bc,
                tau_diff=tau_diff,
                f_obsc=_f_obsc,
            )
        )

        # ── 3. Energy balance: ∫ (L_nu_intrinsic - L_nu_attenuated) dν ──
        # ν = c/λ. trapezoid(integrand, x=ν) with ν descending returns a
        # negative signed area; abs() recovers the positive erg/s.
        # Mirrors forward/pipeline.py:815.
        #
        # Lyman-continuum exclusion: photons at λ < 912 Å are absorbed by
        # H ionization (→ nebular emission), not by dust grains: they
        # don't contribute to the dust IR re-emission pool. Matches
        # CIGALE ``dustatt_modified_starburst`` (a_vs_ebv clips at 91.2
        # nm, so its energy-balance ∫ stops at 912 Å) without forcing
        # ``calzetti`` / ``leitherer02`` to zero the polynomial there
        #: users querying the curve at any wavelength still get a
        # value, only the dust energy-balance integral excludes those
        # photons.
        nu = C_AA / wave
        # Stellar + nebular + shock + AGN absorbed light all feed the dust IR
        # re-emission pool (energy balance): the nebular continuum (§2b),
        # shock SED (§2d), and AGN SED (§2e) reddened above are absorbed by the
        # same grains. Before #1434 the shock term was omitted entirely (a
        # pre-existing energy-balance gap). Before PR-D2 the AGN term was
        # omitted when screened. A source whose ``*_screen`` choice is ``"none"``
        # is unattenuated (``sed_*_attenuated == sed_*`` bit-for-bit, see
        # :func:`_screen_transmission`), so it contributes exactly zero to this
        # integral automatically: no separate on/off branch is needed.
        eb_lut = None
        if isinstance(template_data, dict):
            _dir = template_data.get("dust_ir")
            if isinstance(_dir, dict):
                eb_lut = _dir.get("energy_balance_lut")
        jw = state.derived.get("met_exact_joint")
        # The log10 offset, not the linear ~1e43 scale: the latter is ``inf``
        # in pure float32 for any galaxy above ~9e4 Msun, and logging it here
        # would recover ``inf`` rather than the finite value the producer
        # already has (#1206). Stellar publishes both keys together.
        log_mass_scale = state.derived.get("log_stellar_mass_scale")
        # FSPS-parity toggle (#961): None disables the canonical LyC mask so
        # all absorbed energy heats dust. The fast-path LUT bakes the same
        # choice at build time (sed_model passes config.lyc_in_energy_balance).
        _eb_cutoff = None if self.config.lyc_in_energy_balance else LYMAN_LIMIT_AA
        if eb_lut is not None and jw is not None and log_mass_scale is not None:
            # Fast path (WavePrecomp): the stellar bolometric absorption comes
            # from a precomputed (tau_bc, tau_diff) LUT contracted with the
            # runtime DSPS weights: no full-wavelength stellar cube. The
            # nebular term is a single-SED integral (cheap), kept exact. Same
            # signed ∫(L_intrinsic - L_attenuated) dν, then abs(); when the
            # full cube is not otherwise needed XLA dead-code-eliminates it.
            from tengri.components.dust.energy_balance_precompute import (
                collapse_lut_alpha,
                lut_l_absorbed_stellar_log10,
                read_lut_met,
            )
            from tengri.forward.energy_balance import bolometric_absorbed_log10
            from tengri.utils.scale import log10_add, log10_add_signed

            # A table built from a 4D [alpha/Fe] grid collapses its alpha axis at the
            # stellar component's bracket (absent on a 3D grid), before the contraction.
            _alpha_ia = state.derived.get("stellar_alpha_bracket_index")
            if _alpha_ia is not None:
                eb_lut = collapse_lut_alpha(
                    eb_lut, _alpha_ia, state.derived["stellar_alpha_bracket_fraction"]
                )

            # ``lut_l_absorbed_stellar_log10``'s own ``fesc`` combine is a
            # no-op unless the LUT was BUILT with the A_0/A_1 fesc-exact
            # family (``SEDModel._energy_balance_lut``, #2539 item 1 -- only
            # when lyc_in_energy_balance=True and a live photoionized nebular
            # component is in the chain): passing ``lyc_fesc`` here is always
            # safe, it is simply ignored otherwise.
            eb_lut, jw = read_lut_met(
                eb_lut, jw, state.derived["met_exact_z"], state.derived["met_exact_lgmet"]
            )
            log_stellar, sign_stellar = lut_l_absorbed_stellar_log10(
                eb_lut,
                jnp.asarray(jw),
                jnp.asarray(log_mass_scale),
                jnp.asarray(tau_bc),
                jnp.asarray(tau_diff),
                fesc=state.derived.get("lyc_fesc"),
                younger_fraction=y_age,
                # A LUT tabulated over redshift (a law that reads z) is read at
                # the redshift this evaluation runs at, the same params value
                # the exact path hands the law.
                redshift=params.get("redshift")
                if getattr(eb_lut, "ln1pz", None) is not None
                else None,
            )
            # Nebular + shock + AGN combined into ONE integral (rather than
            # multiple log10_add terms) so no intermediate sign has to be
            # invented for a partial sum: bolometric_absorbed_log10 already
            # returns the sign of ITS integral, exactly like the stellar term does.
            if self.nebular_from_grid and not self.exact_nebular_energy_balance:
                # The nebular half comes from the per-Q_H grid: absorbed power
                # per unit Q_H on the stellar LUT's (tau_bc, tau_diff) grid,
                # contracted with the same two-node brackets, then scaled by
                # Q_H in the log domain. Shock + AGN keep their exact integral
                # and join through log10_add_signed, each term keeping the sign of
                # its own integral.
                log_neb_grid, sign_neb_grid = self._nebular_grid_absorbed(
                    state, tau_bc, tau_diff, neb_weights
                )
                log_other, sign_other = bolometric_absorbed_log10(
                    sed_shock + sed_agn,
                    sed_shock_attenuated + sed_agn_attenuated,
                    nu,
                    wave=wave,
                    lyman_cutoff_aa=_eb_cutoff,
                    sed_unit_log10=state.sed_unit_log10,
                )
                log_neb, sign_neb = log10_add_signed(
                    log_neb_grid, log_other, sign_a=sign_neb_grid, sign_b=sign_other
                )
            else:
                log_neb, sign_neb = bolometric_absorbed_log10(
                    sed_neb_total + sed_shock + sed_agn,
                    sed_neb_att_total + sed_shock_attenuated + sed_agn_attenuated,
                    nu,
                    wave=wave,
                    lyman_cutoff_aa=_eb_cutoff,
                    sed_unit_log10=state.sed_unit_log10,
                )
            # Signed log-space sum: reproduces abs(stellar + neb + shock + agn)
            # exactly, including the case where the terms carry opposite signs.
            log_L_absorbed = log10_add(log_stellar, log_neb, sign_a=sign_stellar, sign_b=sign_neb)
        else:
            from tengri.forward.energy_balance import bolometric_absorbed_log10

            # Exact path: ``sed_intrinsic_stellar_eb`` (not the uniformly
            # masked ``sed_intrinsic_stellar``) is the correct pre-screen
            # side here -- see the §2a comment above for why. Outside the LyC
            # region (or whenever ``lyc_in_energy_balance=False`` masks it out of
            # this integral via ``_eb_cutoff``) the two are identical, so this
            # is bit-identical at the default.
            log_L_absorbed, sign_all = bolometric_absorbed_log10(
                sed_intrinsic_stellar_eb + sed_neb_total + sed_shock + sed_agn,
                sed_attenuated + sed_neb_att_total + sed_shock_attenuated + sed_agn_attenuated,
                nu,
                wave=wave,
                lyman_cutoff_aa=_eb_cutoff,
                sed_unit_log10=state.sed_unit_log10,
            )
            if self.nebular_from_grid and not self.exact_nebular_energy_balance:
                # ``sed_nebular`` is all zeros here; its absorbed share comes from the grid.
                from tengri.utils.scale import log10_add

                log_neb_grid, sign_neb_grid = self._nebular_grid_absorbed(
                    state,
                    jnp.asarray(tau_bc),
                    jnp.asarray(tau_diff),
                    neb_weights,
                )
                log_L_absorbed = log10_add(
                    log_L_absorbed, log_neb_grid, sign_a=sign_all, sign_b=sign_neb_grid
                )

        # Add Lyman-continuum energy absorbed by dust in HII regions (#2539).
        # The absolute f_dust share (lyc_shares(neb_fesc, neb_fdust_frac)[1],
        # #2436) assigns a fraction of LyC photons to dust heating; the
        # credited luminosity must be the LyC of the SAME stellar population
        # the nebular escape/dust k-factor was actually applied to (item 2),
        # not gated on lyc_in_energy_balance (which concerns only the screen's own
        # LyC absorption, a different channel).
        #
        # lyc_reprocessed_by='all' routes ALL stellar LyC through the gas (§2a
        # above: ``sed_attenuated = sed_attenuated * _lyc_t`` over every age),
        # matching CIGALE/FSPS and matching the WHOLE-population integral
        # NebularSEDComponent already publishes as log_L_lyc -- read it
        # directly.
        #
        # lyc_reprocessed_by='young' (default, bagpipes parity) routes only the
        # YOUNG/birth-cloud population's LyC through the gas: the per-age
        # ``lyc_factor = 1 - y_age*(1 - lyc_t)`` in §2a leaves old-star LyC
        # untouched by neb_fesc/the f_dust share (old stars sit outside their
        # birth clouds, so no HII-region gas reprocesses their ionizing
        # photons).
        # Crediting the WHOLE-population key here would also credit dust for
        # old-star LyC that never reached any gas to be dust-absorbed in the
        # first place -- energy invented from nothing. Recompute the credit
        # from the SAME lnu_age cube and the SAME y_age weighting §2a used, so
        # the credited population always matches the population the k-factor
        # was actually applied to.
        #
        # Both branches combine via log10_add_fdust_credit (#2539 item 3), a
        # smooth log1p form that is bit-identical to log_L_absorbed at
        # f_dust == 0 but -- unlike log10_add-ing the already
        # fdust-multiplied log_L_lyc_dust -- has a nonzero gradient there too
        # (L_absorbed is linear in fdust).
        #
        # Static elision (#2539 last FLOP guard): when fdust_credit_active is
        # False (neb_fdust_frac Fixed at exactly 0, or not declared at all),
        # the credit is structurally zero for every evaluation of this
        # model. Unlike the single/wg00 screens, the lyc_reprocessed_by='young'
        # branch below does not read the whole-population log_L_lyc key --
        # it recomputes its own young-weighted reduction from lnu_age_ion
        # every call, so it is NOT already elided by the absence of a
        # nebular component and must be skipped explicitly here. A static
        # Python bool, not a runtime where on the traced value of f_dust.
        # The credit exists only where a photoionized nebular backend published
        # its HII-dust share ``lyc_fdust``: no publisher, no HII-region dust
        # channel, so nothing is credited (and the stellar ionizing keys below
        # are not read). The same gate the single-screen and WG00 attenuators use.
        _lyc_fdust = state.derived.get("lyc_fdust") if self.config.fdust_credit_active else None
        if _lyc_fdust is not None:
            from tengri.forward.energy_balance import log10_add_fdust_credit

            # NOT params.get("neb_fdust_frac", ...): this component's
            # parameter_prefix is "dust_", so slice_params_for_component
            # (ADR-0006) never hands it a "neb_"-prefixed key -- that read would
            # always, silently see the 0.0 default (measured: the young-weighted
            # credit below was a permanent no-op through that path).
            # NebularSEDComponent publishes the absolute share (#2436:
            # lyc_shares(neb_fesc, neb_fdust_frac)[1]) as ``lyc_fdust`` for
            # exactly this cross-component reason (#2539 item 2, same pattern as
            # ``lyc_transmission`` above).
            f_dust = jnp.asarray(_lyc_fdust)

            _log_l_lyc_credited = credited_log10_lyc(
                state.derived, y_age, self.config.lyc_reprocessed_by
            )

            if _log_l_lyc_credited is not None:
                log_L_absorbed = log10_add_fdust_credit(
                    log_L_absorbed, _log_l_lyc_credited, f_dust
                )

        from tengri.forward.energy_balance import warn_if_corrupt

        warn_if_corrupt(log_L_absorbed, component="two_component")
        if self.config.log_l_ir_requested:
            # Total dust IR budget override (#2187-series): declaring
            # ``dust_log_L_ir`` at all replaces the energy-balance ``log_L_ir``
            # outright. This is a STATIC branch (``self.config.log_l_ir_requested``
            # is a build-time Python bool, frozen from spec provenance -- see
            # ``SEDModel._requested_dust_log_L_ir``), so both branches stay
            # JIT-clean; only the traced VALUE of ``dust_log_L_ir`` is fittable.
            # ``dust_eta_balance`` is inert here by construction -- ``SEDModel``
            # raises at build time if it is freed or user-Fixed away from 1.0
            # alongside a declared override (see ``_validate_dust_log_l_ir_override``).
            from tengri.utils.sed_quantities import LOG10_L_SUN

            log_L_ir = jnp.asarray(params["dust_log_L_ir"]) + LOG10_L_SUN
            log_L_ir_offset = log_L_ir
            L_ir_factor = jnp.asarray(1.0)
        else:
            eta_balance = jnp.asarray(params.get("dust_eta_balance", DEFAULT_DUST_ETA_BALANCE))
            # ``eta_balance`` relaxes energy balance multiplicatively, so it is a
            # log offset. A non-positive factor means no re-emitted energy at all,
            # which is -inf in log space (and exactly 0.0 back in linear space):
            # matching the ``jnp.maximum(..., 0.0)`` clip of the linear form.
            eta_positive = eta_balance > 0
            log_L_ir = jnp.where(
                eta_positive,
                log_L_absorbed + jnp.log10(jnp.where(eta_positive, eta_balance, 1.0)),
                -jnp.inf,
            )
            log_L_ir_offset = log_L_absorbed
            L_ir_factor = jnp.where(eta_balance < 0.0, 0.0, eta_balance)
        L_absorbed = pow10(log_L_absorbed)
        L_ir = apply_log10_scale(L_ir_factor, log_L_ir_offset, zero_peak=ZERO_PEAK_PER_LUMINOSITY)

        # ── 4. Combine stellar + nebular SEDs (emission handled by components) ─
        # Preserve any non-stellar contribution that may have been added
        # to ``sed_intrinsic`` by an upstream component (e.g. AGN,
        # Nebular). The stellar contribution at this point is what Stellar
        # published as its SED: ``sum(lnu_age, axis=0)`` under ``per_node``,
        # ``sum(lnu_interval, axis=0)`` under ``grouped`` (the same sum
        # regrouped; equal to reassociation). ``sed_intrinsic_stellar`` is
        # formed the same way in each mode, so ``state.sed_intrinsic -
        # sed_intrinsic_stellar`` isolates the non-stellar portion. Stellar dust does not attenuate
        # AGN/nebular/radio/xray.
        #
        # IR re-emission is now handled by separate dust emission components
        # in the pipeline (modified_blackbody, dale2014, etc.), not by this
        # attenuation component. Those components read L_ir from state.derived
        # and produce sed_dust_ir, which is summed into the total SED via the
        # orchestrator.
        if state.sed_intrinsic is None:
            non_stellar_pre_dust = jnp.zeros_like(wave)
        else:
            non_stellar_pre_dust = state.sed_intrinsic - sed_intrinsic_stellar
        # The nebular continuum (sed_neb) is part of non_stellar_pre_dust but is
        # reddened per its ``nebular_screen`` choice (§2b). Shock (§2d) is reddened
        # per its own ``shock_screen`` choice (#2234). AGN (§2e) is optionally
        # reddened per its own ``agn_screen`` choice (#2260, PR-D2); when unscreened
        # it runs after dust (pre-PR-D2 behavior). Radio/X-ray are unattenuated by
        # stellar dust. Swap the bare nebular, shock, and AGN for their
        # already-computed attenuated forms (§2b, §2d, §2e).
        non_stellar_other = non_stellar_pre_dust - sed_neb_total - sed_shock - sed_agn
        sed_total = (
            non_stellar_other
            + sed_neb_att_total
            + sed_shock_attenuated
            + sed_agn_attenuated
            + sed_attenuated
        )

        # ── Diffuse dust transmission on full wave grid ──────────────────
        # Publish the full-grid diffuse-screen transmission T(λ) for downstream
        # dust-emission components that apply the single-pass attenuation when
        # diffuse_screen=True. Evaluate the diffuse law on the full wavelength
        # grid with the same Lyman clip applied to the stellar/nebular screens.
        k_diff_full = _resolve_law(self.config.law_diff)(
            wave, **select_law_kwargs(self.config.law_diff, diff_kw)
        )
        k_diff_full = _lyman_clip(k_diff_full, wave, self.config.lyman_cutoff_aa)
        dust_diff_transmission = _screen_transmission(
            "diffuse",
            k_bc=jnp.zeros_like(k_diff_full),  # unused for diffuse branch
            k_diff=k_diff_full,
            tau_bc=tau_bc,
            tau_diff=tau_diff,
            f_obsc=jnp.asarray(params.get("dust_f_obscuration", DEFAULT_DUST_F_OBSCURATION)),
        )

        # Per-filter LUTs for two-component attenuation.
        # T(a, λ) factorizes as T_diff(λ) × T_bc(λ)^y(a). For the filter-level
        # path we publish A_diff = exp(-τ_diff·k_diff(λ_eff)) and
        # A_bc = exp(-τ_bc·k_bc(λ_eff)) at each filter pivot, plus their
        # wavelength derivatives via central finite difference. The young
        # indicator ``y(a)`` is exposed for downstream consumers.
        derived_overrides = dict(
            dust_diff_transmission=dust_diff_transmission,
            L_ir=L_ir,
            L_absorbed=L_absorbed,
            log_L_ir=log_L_ir,
            log_L_ir_offset=log_L_ir_offset,
            L_ir_factor=L_ir_factor,
            log_L_absorbed=log_L_absorbed,
            sed_dust_attenuated=sed_attenuated,
        )
        # Re-publish the nebular continuum as its dust-reddened (observed)
        # form, consistent with ``sed_dust_attenuated`` being the observed
        # stellar SED. Consumers that sum the published per-component SEDs
        # (e.g. the reproduction notebooks:
        # ``sed_dust_attenuated + sed_dust_ir + sed_nebular``) then recover
        # the true observed total. Unattenuated when dust is off / zero-τ.
        # Skipped when the nebular component published nothing at all (the
        # template-mode baked-in backend, #3868): re-publishing zeros here
        # would resurrect the key every reader then projects.
        if _sed_neb is not None:
            derived_overrides["sed_nebular"] = sed_neb_attenuated
            derived_overrides["sed_nebular_screen"] = sed_neb_screen
        if sed_agn_lines_attenuated is not None:
            derived_overrides["sed_agn_lines_attenuated"] = sed_agn_lines_attenuated
        if sed_shock_unatt is not None:
            derived_overrides["sed_shock_attenuated"] = sed_shock_attenuated
            derived_overrides["sed_shock_screen"] = sed_shock_screen
        # Discrete emission-line catalog, reddened in 2c with the same screen
        # as the nebular continuum above (#1867). Absent when no photoionized
        # backend published a catalog; consumers then fall back to the
        # intrinsic `log_line_lums`.
        if log_line_lums_attenuated is not None:
            derived_overrides["log_line_lums_attenuated"] = log_line_lums_attenuated
        filter_eff = state.derived.get("filter_eff_waves")
        if filter_eff is not None:
            from tengri.components.dust.attenuation import resolve_dust_law

            # The SAME resolved law parameters as the full-grid screen above,
            # splatted whole. This site used to thread `dust_slope` alone:
            # "matching its existing surface": which silently dropped
            # dust_bump_strength / dust_delta / dust_Rv, so the per-filter
            # attenuation LUT evaluated a *different curve* from the screen in
            # the same model whenever any of the three was non-default. Every
            # other call site (the screen at :meth:`_transmission_from_law_params`
            # and the nebular screen below) passes the whole dict; this one is
            # now consistent with them. Found by #1833's exact-vs-precompute
            # test, which the narrowing turned from a silent divergence into a
            # loud KeyError. ``bc_kw`` / ``diff_kw`` are bound once at method
            # scope above, shared with the spectroscopy block below.
            law_bc_fn = resolve_dust_law(self.config.law_bc)
            law_diff_fn = resolve_dust_law(self.config.law_diff)
            d_lambda = jnp.asarray(1.0)
            # Evaluate k_bc and k_diff at the filter pivots and ±δλ for
            # the finite-difference slope.
            k_bc_at = law_bc_fn(filter_eff, **bc_kw)
            k_diff_at = law_diff_fn(filter_eff, **diff_kw)
            k_bc_plus = law_bc_fn(filter_eff + d_lambda, **bc_kw)
            k_bc_minus = law_bc_fn(filter_eff - d_lambda, **bc_kw)
            k_diff_plus = law_diff_fn(filter_eff + d_lambda, **diff_kw)
            k_diff_minus = law_diff_fn(filter_eff - d_lambda, **diff_kw)
            k_bc_slope = (k_bc_plus - k_bc_minus) / (2.0 * d_lambda)
            k_diff_slope = (k_diff_plus - k_diff_minus) / (2.0 * d_lambda)
            a_bc = jnp.exp(-tau_bc * k_bc_at)
            a_diff = jnp.exp(-tau_diff * k_diff_at)
            a_bc_slope = -tau_bc * k_bc_slope * a_bc
            a_diff_slope = -tau_diff * k_diff_slope * a_diff
            derived_overrides["dust_bc_attenuation_precomp"] = a_bc
            derived_overrides["dust_bc_attenuation_slope_precomp"] = a_bc_slope
            derived_overrides["dust_diff_attenuation_precomp"] = a_diff
            derived_overrides["dust_diff_attenuation_slope_precomp"] = a_diff_slope

            # #2529 hole geometry: publish T_hole(λ_eff) (absent -> 'screened',
            # the observation.py consumer's existing a_diff·a_bc^y formula is
            # untouched) and the per-filter ionizing flag the consumer needs
            # to gate the covered sub-beam's Lyman continuum the same way
            # the exact path's apply() §2a does. A single λ_eff evaluation
            # per filter -- the SAME granularity the non-subband Taylor path
            # already uses for everything else here; the sub-band quadrature
            # block below does the exact-wavelength equivalent.
            if self.config.lyc_escape_geometry != "screened":
                from tengri.components.lyc import ionizing_mask

                derived_overrides["dust_hole_attenuation_precomp"] = (
                    a_diff
                    if self.config.lyc_escape_geometry == "birth_cloud_holes"
                    else jnp.ones_like(a_diff)
                )
                derived_overrides["dust_ionizing_flag_precomp"] = ionizing_mask(filter_eff).astype(
                    a_diff.dtype
                )

            # The nebular bucket's screen, integrated THROUGH the band rather than
            # sampled at λ_eff (#1738). ``A(λ_eff)·Φ_neb`` is only correct where the
            # screen is flat across the filter, and nebular emission is line-dominated:
            # a line sits where it sits, not at λ_eff, so the sampled screen is wrong
            # by the screen's own variation across the band. Measured on a real FSPS
            # SSP through SDSS griz, that error inflated the precomp-vs-exact gap by up
            # to 26x over the stellar-only floor while nebular carried only 0.8-3.5 %
            # of the band flux.
            #
            # This is EXACT, not the K-point convergent form the stellar continuum
            # uses (#1122): ``sed_neb_attenuated`` is the reddened continuum on the
            # full grid, so its band integral is the answer ``predict()`` computes.
            # Affordable for the same reason it is needed: a dusty model that cannot
            # take the nebular from the grid already materializes the nebular
            # continuum (``DustSEDComponent`` declares ``sed_nebular`` an input, which
            # sets ``must_materialize_sed`` per #1281/#1748), so the dense array is
            # already live in the compiled graph and no dead-code elimination is given
            # up. Where it is NOT materialized there is no dust consumer, hence no
            # screen, hence nothing to correct. A dust component flagged to take the
            # nebular from the grid declares the grid channels as inputs instead
            # (``inputs()`` reads ``nebular_from_grid``). Guarded on the
            # bucket this term REPLACES, not on the continuum it reads:
            # keying off the continuum does not discriminate -- a
            # ``neb={'type': 'none'}``/``'ssp'`` model publishes no
            # ``sed_nebular`` at all (#3868) -- and the projection
            # READS the dense grid: on a dust-only model it resurrects the
            # full-resolution chain XLA had eliminated, measured at 197,365 ->
            # 1,285,037 gradient FLOPs (6.5x). That elimination is the entire point of
            # the LUT (#1109), and spending it to integrate zeros is the worst
            # available trade. ``nebular_phot_lnu_precomp`` is absent exactly when
            # there is no λ_eff screening to correct: including BakedIn nebular,
            # whose emission is already inside the stellar LUT.
            _neb_phot = state.derived.get("nebular_phot_lnu_precomp")
            if self.nebular_from_grid:
                # The per-Q_H grid supplies the intrinsic band integral of each sub-band chunk and
                # the chunk's flux-weighted rest wavelength, and the screen is
                # applied at those nodes, ``sum_k Phi_k T(lambda_k)``, the same
                # K-point form the stellar continuum uses (#1122).
                _chunks = self._screened_subband_chunks(
                    params,
                    state.derived["nebular_phot_lnu_subband_precomp"],
                    state.derived["nebular_subband_waves_rest_precomp"],
                    neb_law,
                    neb_bc_params,
                    diff_law_kw,
                    neb_weights,
                )
                derived_overrides["nebular_phot_lnu_attenuated_precomp"] = jnp.sum(
                    _chunks, axis=-1
                )
                # Per chunk, for the IGM at each chunk's node (#2679).
                derived_overrides["nebular_phot_lnu_subband_screened_precomp"] = _chunks
                # The continuum behind the same screen weights the IGM in a band (#4568).
                _cont_shape = state.derived.get("nebular_cont_shape_precomp")
                if _cont_shape is not None:
                    derived_overrides["nebular_cont_shape_attenuated_precomp"] = (
                        _cont_shape
                        * self._line_transmission(
                            params,
                            state.derived["nebular_cont_shape_waves_rest_precomp"],
                            neb_law,
                            neb_bc_params,
                            diff_law_kw,
                            neb_weights,
                        )
                    )
            elif _neb_phot is not None and _sed_neb is not None:
                from tengri.components._band_projection import (
                    project_additive_onto_photometry,
                )
                from tengri.observation.line_projection import nebular_line_split
                from tengri.parameters.resolve import require_redshift

                z_neb = jnp.asarray(
                    require_redshift(params, "components.dust.two_component.apply")
                )
                bands = state.derived.get("phot_band_spec")
                # The rendered lines enter as lines, not as node spikes (#4255).
                neb_lines = nebular_line_split(
                    state.derived,
                    sed_neb_att_total,
                    wave,
                    intrinsic=_sed_neb,
                    screen=sed_neb_screen,
                )
                derived_overrides["nebular_phot_lnu_attenuated_precomp"] = (
                    project_additive_onto_photometry(
                        None,  # no band response: a multiplicative screen is not rank-1
                        sed_neb_att_total,
                        wave,
                        filter_eff,
                        bands,
                        z_neb,
                        lyc_gate=state.derived.get("lyc_transmission") is not None,
                        lines=neb_lines,
                    )
                )
                # The spectrum inside the band, for the IGM weighting in predict_via_precomp.
                derived_overrides["sed_nebular_attenuated_precomp"] = sed_neb_attenuated
            # Shock photometry attenuation (#1434): publish the attenuated form so both
            # exact and precomp paths read the same value, not two independent
            # multiplications that can drift. Dust attenuates shock the same way as
            # nebular continuum: young-limit screen (tau_bc·k_bc + tau_diff·k_diff).
            # Gate on sed_shock_unatt (the intrinsic form), not sed_shock (which falls back
            # to zeros_like if intrinsic was absent). This way, publish happens only if
            # ShockNebular actually emitted something (sed_shock_unatt is not None).
            if sed_shock_unatt is not None:
                from tengri.components._band_projection import (
                    project_additive_onto_photometry,
                )
                from tengri.parameters.resolve import require_redshift

                z_shock = jnp.asarray(
                    require_redshift(params, "components.dust.two_component.apply")
                )
                bands = state.derived.get("phot_band_spec")
                from tengri.observation.line_projection import shock_line_split

                shock_lines = shock_line_split(
                    state.derived,
                    sed_shock_attenuated,
                    wave,
                    intrinsic=sed_shock,
                    screen=sed_shock_screen,
                )
                derived_overrides["shock_phot_lnu_attenuated_precomp"] = (
                    project_additive_onto_photometry(
                        None,  # no band response: a multiplicative screen is not rank-1
                        sed_shock_attenuated,
                        wave,
                        filter_eff,
                        bands,
                        z_shock,
                        lines=shock_lines,
                    )
                )
                shock_rb_eff = state.derived.get("filter_restband_eff_waves")
                if shock_rb_eff is not None:
                    derived_overrides["shock_restband_lnu_attenuated_precomp"] = (
                        project_additive_onto_photometry(
                            None,
                            sed_shock_attenuated,
                            wave,
                            shock_rb_eff,
                            bands,
                            jnp.zeros_like(z_shock),
                            lines=shock_lines,
                        )
                    )
                # The spectrum inside the band, for the IGM weighting in predict_via_precomp.
                derived_overrides["sed_shock_attenuated_precomp"] = sed_shock_attenuated
            # AGN photometry attenuated by dust (PR-D2): parallel to shock.
            # sed_agn_unatt and sed_agn_attenuated are computed in §2e above.
            # Gate on agn_screen != "none" and presence of intrinsic AGN.
            if sed_agn_unatt is not None and self.config.agn_screen != "none":
                from tengri.components._band_projection import (
                    project_additive_onto_photometry,
                )
                from tengri.parameters.resolve import require_redshift

                z_agn = jnp.asarray(
                    require_redshift(params, "components.dust.two_component.apply")
                )
                bands = state.derived.get("phot_band_spec")
                derived_overrides["agn_phot_lnu_attenuated_precomp"] = (
                    project_additive_onto_photometry(
                        None,
                        sed_agn_attenuated,
                        wave,
                        filter_eff,
                        bands,
                        z_agn,
                    )
                )
                agn_rb_eff = state.derived.get("filter_restband_eff_waves")
                if agn_rb_eff is not None:
                    derived_overrides["agn_restband_lnu_attenuated_precomp"] = (
                        project_additive_onto_photometry(
                            None,
                            sed_agn_attenuated,
                            wave,
                            agn_rb_eff,
                            bands,
                            jnp.zeros_like(z_agn),
                        )
                    )
                # The spectrum inside the band, for the IGM weighting in predict_via_precomp.
                derived_overrides["sed_agn_attenuated_precomp"] = sed_agn_attenuated
            # Log-derivatives d(ln A)/dλ = −τ·k'(λ_eff), published directly (no
            # division by A) so the two-component Taylor projection (#617) is
            # NaN-safe where A → 0 (e.g. X-ray/UV bands far off the dust curve):
            # there T_a' = T_a·(logslope_diff + y·logslope_bc) with T_a = A_diff·A_bc^y → 0,
            # avoiding the A_bc^(y−1) pole.
            derived_overrides["dust_bc_log_attenuation_slope_precomp"] = -tau_bc * k_bc_slope
            derived_overrides["dust_diff_log_attenuation_slope_precomp"] = -tau_diff * k_diff_slope

            # Sub-band quadrature (#1122). The attenuation is EVALUATED at each
            # sub-band's quadrature node instead of being Taylor-extrapolated away
            # from λ_eff: the extrapolation is what diverges in the rest-UV, where
            # the curve steepens (GALEX FUV +45 % at z=0.05, +215 % at z=1).
            #
            # The law is evaluated live on the (n_age, n_filter, K) node grid, not
            # baked into a table, so ``dust_slope`` (and any other shape parameter)
            # stays FREE. Measured cheaper than pre-baking it: the baked form has
            # to stream two extra tensors, while this one is compute-bound and XLA
            # fuses it into the contraction.
            #
            # "Any other shape parameter" was aspirational until #1833: every
            # evaluation in this block passed ``dust_slope=`` alone, so a free
            # ``dust_delta`` / ``dust_bump_strength`` / ``dust_Rv`` moved the
            # full-grid screen and not the LUT the fit actually reads. They all
            # splat the resolved dicts now, which is what makes the claim true.
            sub_waves = state.derived.get("stellar_subband_waves_rest_precomp")
            if sub_waves is not None:
                a_bc_sub = jnp.exp(-tau_bc * law_bc_fn(sub_waves, **bc_kw))
                a_diff_sub = jnp.exp(-tau_diff * law_diff_fn(sub_waves, **diff_kw))
                derived_overrides["dust_bc_attenuation_subband_precomp"] = a_bc_sub
                derived_overrides["dust_diff_attenuation_subband_precomp"] = a_diff_sub
                # The same screens where the IGM-surviving light sits (exact fold).
                igm_waves = state.derived.get("stellar_subband_waves_rest_igm_precomp")
                if igm_waves is not None:
                    derived_overrides["dust_bc_attenuation_subband_igm_precomp"] = jnp.exp(
                        -tau_bc * law_bc_fn(igm_waves, **bc_kw)
                    )
                    derived_overrides["dust_diff_attenuation_subband_igm_precomp"] = jnp.exp(
                        -tau_diff * law_diff_fn(igm_waves, **diff_kw)
                    )

                # #2529 hole geometry, exact-node equivalent of the λ_eff
                # publish above. Presence of this key is the signal
                # observation.py's combine uses to switch formulas entirely
                # -- it does NOT also read ``stellar_subband_lyc_factor_precomp``
                # in that case, so skip overwriting that key below with the
                # (wrong, pre-#2529) scalar-factor rule; NebularSEDComponent's
                # own flat publish of it is simply unused on this path.
                if self.config.lyc_escape_geometry != "screened":
                    from tengri.components.lyc import ionizing_mask

                    derived_overrides["dust_hole_attenuation_subband_precomp"] = (
                        a_diff_sub
                        if self.config.lyc_escape_geometry == "birth_cloud_holes"
                        else jnp.ones_like(a_diff_sub)
                    )
                    derived_overrides["dust_ionizing_flag_subband_precomp"] = ionizing_mask(
                        sub_waves
                    ).astype(a_diff_sub.dtype)

                # Lyman-continuum sub-band factor (#2439, #2427, R2):
                # overwrites NebularSEDComponent's flat publish (SAME key,
                # ``derived_overrides`` from a later component in the chain
                # wins) with this component's own birth-cloud-graded rule,
                # matching the dense ``lyc_factor`` in §2a exactly:
                # ``1 - y(a)*(1-fesc)`` under the default
                # ``lyc_reprocessed_by='young'`` (only birth-cloud/young stars
                # reprocess LyC; old/diffuse stellar LyC passes through), or
                # the flat rule under ``lyc_reprocessed_by='all'`` (matching §2a's
                # ``sed_attenuated = sed_attenuated * _lyc_t`` there). Gated
                # on the SAME ``lyc_transmission`` signal §2a reads: absent ->
                # no nebular component -> nothing to correct, and this key is
                # not published (a model without a live mask stays
                # bit-for-bit identical to before this fix, R1/R3(b)).
                if _lyc_t is not None:
                    # NOT ``params.get("neb_fesc", ...)``: this component's own
                    # ``params`` mapping is scoped to ``dust_*`` keys plus the
                    # bare ``redshift`` (see this method's docstring) -- "neb_fesc"
                    # is never in it, so that read would silently and always take
                    # the 0.0 default regardless of the model's actual escape
                    # fraction (caught by mutation testing: the K-sweep floor at
                    # neb_fesc=1 failed to converge, staying pinned at the
                    # fesc=0 answer instead of shrinking with K). ``_lyc_t`` is
                    # already the correctly-resolved ``where(λ<912, fesc, 1)``
                    # step (state.derived, not params-scoped) on the dense
                    # ``wave`` grid nebular built it on; interpolating it onto
                    # the sparse per-node ``sub_waves`` reads off the same
                    # step exactly (off the 912 Å discontinuity itself, which
                    # R1's forced edge keeps every node off of when the mask is
                    # live) without re-deriving fesc at all.
                    #
                    # Sub-band nodes are not SSP nodes: interpolating the step across
                    # the SSP cell that straddles 912 A hands a node inside that cell
                    # a fractional value (neither fesc nor 1), and which K puts a node
                    # there is an accident of the quadrature (K=32 of the 2439 NUV
                    # row: -1.85% against -0.09% at K=5 and -0.01% at K=64). The
                    # nebular component evaluates the same step exactly at its own
                    # nodes (``ionizing_mask(sub_waves)``); do the same, from the
                    # published ``lyc_fesc``.
                    # ``lyc_fesc`` is published by the nebular component in the same
                    # place as ``lyc_transmission`` (the gate of this branch), so it is
                    # read directly: a missing key is a broken chain and must raise.
                    lyc_chunk = jnp.where(
                        ionizing_mask(sub_waves),
                        jnp.asarray(state.derived["lyc_fesc"], dtype=_lyc_t.dtype),
                        jnp.ones_like(sub_waves),
                    )
                    if self.config.lyc_reprocessed_by == "all":
                        lyc_factor_sub = lyc_chunk
                    else:
                        # Population-level gate of the YOUNG interval (the gas
                        # around the birth clouds) for the observed mixture in
                        # ``predict_via_precomp``, plus the per-node intrinsic
                        # factor ``1 - y (1 - lyc_t)`` it implies.
                        derived_overrides["dust_young_lyc_gate_subband_precomp"] = lyc_chunk
                        lyc_factor_sub = 1.0 - y_age[:, None, None] * (1.0 - lyc_chunk)
                    derived_overrides["stellar_subband_lyc_factor_precomp"] = lyc_factor_sub

            # The same screen on the REST band (#1148). ``phot_rest_fnu`` projects at
            # z=0, so its filter samples rest λ_pivot, not rest λ_pivot/(1+z): a
            # different set of wavelengths, and the galaxy's own dust must be
            # evaluated THERE. The law is analytic, so this is the same expression on
            # a different grid; τ, δ and the bump stay free.
            rb_eff = state.derived.get("filter_restband_eff_waves")
            if rb_eff is not None:
                derived_overrides["dust_bc_restband_attenuation_precomp"] = jnp.exp(
                    -tau_bc * law_bc_fn(rb_eff, **bc_kw)
                )
                derived_overrides["dust_diff_restband_attenuation_precomp"] = jnp.exp(
                    -tau_diff * law_diff_fn(rb_eff, **diff_kw)
                )
            # The rest-frame twin of the band-integrated nebular screen above (#1738).
            # Emitted HERE, beside its observed-frame partner, because emitting only
            # one is #1665: every rest-frame consumer silently kept the λ_eff screen
            # and 13/13 spectral indices moved with nothing raised. ``redshift=0``
            # puts the filter in the rest frame, where ``phot_rest_fnu`` projects.
            if rb_eff is not None and self.nebular_from_grid:
                derived_overrides["nebular_restband_lnu_attenuated_precomp"] = (
                    self._screened_subband_sum(
                        params,
                        state.derived["nebular_restband_lnu_subband_precomp"],
                        state.derived["nebular_restband_subband_waves_precomp"],
                        neb_law,
                        neb_bc_params,
                        diff_law_kw,
                        neb_weights,
                    )
                )
            elif rb_eff is not None and _neb_phot is not None and _sed_neb is not None:
                from tengri.observation.line_projection import nebular_line_split

                derived_overrides["nebular_restband_lnu_attenuated_precomp"] = (
                    project_additive_onto_photometry(
                        None,
                        sed_neb_att_total,
                        wave,
                        rb_eff,
                        bands,
                        jnp.zeros_like(z_neb),
                        lyc_gate=state.derived.get("lyc_transmission") is not None,
                        lines=nebular_line_split(
                            state.derived,
                            sed_neb_att_total,
                            wave,
                            intrinsic=_sed_neb,
                            screen=sed_neb_screen,
                        ),
                    )
                )

            rb_sub_waves = state.derived.get("stellar_restband_subband_waves_precomp")
            if rb_sub_waves is not None:
                derived_overrides["dust_bc_restband_attenuation_subband_precomp"] = jnp.exp(
                    -tau_bc * law_bc_fn(rb_sub_waves, **bc_kw)
                )
                derived_overrides["dust_diff_restband_attenuation_subband_precomp"] = jnp.exp(
                    -tau_diff * law_diff_fn(rb_sub_waves, **diff_kw)
                )

            # IR re-emission is now handled by separate dust emission components.
            # This component no longer computes or publishes photometric
            # dust emission: the emission components handle that via their own
            # precompute paths.

            # Young-population fraction on the SSP age grid: the same row the
            # exact screen mixes with (the LUT consumers' contract).
            derived_overrides["dust_young_indicator"] = y_age

        # SpectrumPrecomp: BC + diffuse transmission at the centers of the spectrum
        # lattice cells (15 km/s wide, so one wavelength each and no Taylor slope).
        # ``predict_spectrum_via_precomp`` applies the BC layer to the young sum that stellar
        # publishes with the same y(a).
        spec_eff = state.derived.get("spec_eff_waves")
        if spec_eff is not None:
            from tengri.components.dust.attenuation import resolve_dust_law

            # Same binding as the full-grid screen and the photometry LUT. This
            # block used to build its own ``dust_slope`` from
            # ``params.get("dust_slope", -0.7)`` and pass nothing else, so a
            # spectroscopic fit reddened its pixels with a different curve from
            # the one attenuating the model it was fitting -- the #1833 defect
            # on the SpectrumPrecomp path.
            law_bc_fn = resolve_dust_law(self.config.law_bc)
            law_diff_fn = resolve_dust_law(self.config.law_diff)
            t_bc_pix = jnp.exp(-tau_bc * law_bc_fn(spec_eff, **bc_kw))
            t_diff_pix = jnp.exp(-tau_diff * law_diff_fn(spec_eff, **diff_kw))
            derived_overrides["dust_spec_bc_transmission_precomp"] = t_bc_pix
            derived_overrides["dust_spec_diff_transmission_precomp"] = t_diff_pix
            # The nebular emission's screen on the same cells: the same one-place
            # dispatch as the continuum and the lines.
            derived_overrides["dust_spec_neb_transmission_precomp"] = (
                self.nebular_screen_transmission(params, spec_eff, neb_weights)
            )
            if sed_agn_unatt is not None and self.config.agn_screen != "none":
                from tengri.observation.spectrum import lattice_cell_lnu

                derived_overrides["agn_spec_lnu_attenuated_precomp"] = lattice_cell_lnu(
                    spec_eff, wave, sed_agn_attenuated
                )

            # IR re-emission is now handled by separate dust emission components.

            # Young-population fraction y(a) on the SSP age grid.
            derived_overrides["dust_young_indicator"] = y_age

        return state.with_(
            sed_intrinsic=sed_total,
            derived=state.derived.with_(**derived_overrides),
        )


# Register in the unified component dispatch table so the grammar type
# ``dust_attenuation={'type': 'two_component'}`` resolves via _resolve_registry_component
# (the single dispatch seam), not a hardcoded class in build_components (#844).
from tengri.components.sed_model_component import _REGISTRY

_REGISTRY["two_component"] = DustSEDComponent

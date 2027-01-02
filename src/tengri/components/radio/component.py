# SPDX-License-Identifier: BSD-3-Clause
"""RadioSEDComponent: SEDComponent adapter around radio physics.

Radio synchrotron and free-free emission from AGN and star formation.
Implements the SEDComponent protocol over the radio bands (3 mm to 30 cm).
Supports multiple AGN radio models (power-law and double power-law with
aging cutoff) and star-formation-driven thermal emission.

AGN-radio model selection
-------------------------
The AGN radio component is selected via
:attr:`RadioSEDComponentConfig.agn_radio_model`:

- ``"powerlaw"`` (default): single power-law (:func:`radio_total`).
  Backwards-compatible default; behavior bit-identical to pre-aging
  releases. Reads ``radio_log_nu_cut`` (synchrotron-aging cutoff).
- ``"dpl"``: AGNfitter-rx broken double power-law with phenomenological
  ``exp(-nu/nu_cut)`` aging cutoff (:func:`radio_total_dpl`,
  Martinez-Ramirez+2024 Eq. (2)). Uses ``radio_alpha_thin``,
  ``radio_alpha_thick``, ``radio_log_nu_t``, ``radio_log_nu_cut`` (shared with power-law).

Physical synchrotron-aging kernels (Jaffe & Perola 1973;
Kardashev/Pacholczyk; Tribble 1993), namely ``"JP"``, ``"KP"`` and ``"tribble"``,
are not yet implemented. Selecting them raises :class:`ValueError` at
construction. The physics + precomputed pitch-angle integrals (validated
against BRATS, Harwood+2013) land together in a follow-up PR alongside
the two free parameters they consume (``radio_alpha_inj``,
``radio_log_nu_break``).

Cross-component reads
---------------------
Radio depends on quantities owned by other components:

- ``L_ir`` (erg/s): produced by the dust component as the integrated
  absorbed luminosity. Read from ``state.derived["L_ir"]`` with a
  fallback to 0.0 when no dust component has run yet.
- ``L_agn_bol`` (erg/s): produced by the AGN component. Read from
  ``state.derived["L_agn_bol"]`` with a fallback to 0.0.
- ``log_mstar`` (log10 M_⊙): produced by the stellar component. Read
  from ``state.derived["log_mstar"]`` with a fallback to 10.0.
- ``redshift``: bare parameter from :data:`BARE_NAME_ALLOWLIST`.

This is the canonical pattern documented in
:class:`tengri.protocols.ForwardState`'s "Cross-component reads" section:
**published derived quantity + documented fallback**, not a free
parameter snooped from another component's namespace.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, ClassVar

import jax
import jax.numpy as jnp
import numpy as np

from tengri.components._term_response import (
    term_band_response as _term_band_response,
    term_shape_response as _term_shape_response,
)
from tengri.components.radio._params import PARAMS as _RADIO_PARAMS
from tengri.components.radio.radio import (
    radio_freefree,
    radio_sfr_bell2003_split_thermal,
    radio_total_dpl_terms,
    radio_total_terms,
)
from tengri.components.template_threading import TemplateThreading
from tengri.parameters.resolve import require_redshift
from tengri.protocols.component import (
    DerivedKey,
    ForwardState,
    ParamDeclaration,
    SEDComponentConfig,
    SEDComponentState,
)

__all__ = ["RadioSEDComponent", "RadioSEDComponentConfig"]

# Mode strings for the AGN radio sub-model. Kept as a module-level
# constant so tests and downstream code can import it without
# instantiating the dataclass.
#
# - ``"none"`` (new 2026-06): AGN radio turned off; SF component only.
# - ``"powerlaw"`` (default): single power-law AGN radio
# - ``"dpl"``: double power-law AGN radio with aging cutoff
#
# JP / KP / tribble (Jaffe & Perola 1973; Kardashev/Pacholczyk; Tribble
# 1993) are NOT in this tuple: they require precomputed pitch-angle
# integrals validated against BRATS (Harwood+2013). When that physics
# lands, the kernel names and their two free parameters (radio_alpha_inj,
# radio_log_nu_break) get added together in the same PR.
AGN_RADIO_MODELS: tuple[str, ...] = ("none", "powerlaw", "dpl")
#: Luminosity the AGN radio loudness is referenced to (#2663). ``"4400"`` is the
#: B-band disc luminosity of AGNfitter-rX (the default); ``"2500_30deg"`` is the
#: disc 2500 A luminosity at a 30 deg line of sight, the anchor of CIGALE's
#: ``R_agn``. Only a composable AGN publishes the 2500 A value.
AGN_LOUDNESS_REFS: tuple[str, ...] = ("4400", "2500_30deg")

# Mode strings for the star-formation radio sub-model, the sibling axis to
# :data:`AGN_RADIO_MODELS`. Named here rather than spelled inline at each
# check so the grammar validator (``parameters.groups._translate_radio``) and
# the discovery menu (``registry.list_radio_blocks``) read the *same* tuple;
# a hand-copied second list is how the dust menu and the radio error message
# both drifted out of agreement with what the builder actually accepts.
#
# - ``"none"``: SF synchrotron turned off; AGN radio only.
# - ``"bell2003"`` (default): fixed-q FIR-radio correlation.
# - ``"bell2003_split"``: AGNFITTER-RX parity mode -- the Bell(2003) total
#   L(1.4 GHz) split 90%/10% non-thermal/thermal (see radio.py module
#   docstring for how this differs from tengri's default architecture).
# - ``"delvecchio2021"``: mass- and z-dependent FIRRC at 1.4 GHz.
# - ``"mccheyne2022"``: mass- and z-dependent FIRRC at 150 MHz.
SF_RADIO_MODELS: tuple[str, ...] = (
    "none",
    "bell2003",
    "bell2003_split",
    "delvecchio2021",
    "mccheyne2022",
)


# Rest-wavelength windows [Angstrom] over which the dust-emission SED is
# integrated to form the ``L_IR`` that the q-based star-formation models
# calibrate against. ``"total"`` is the dust power itself, ``L_ir`` as the
# dust components publish it (CIGALE's convention, no band integral).
# ``"tir"`` is the total infrared 8-1000 um of Bell (2003), Delvecchio et al.
# (2021) and McCheyne et al. (2022). ``"fir"`` is the 42.5-122.5 um
# far-infrared band of Helou et al. (1985) (nominal IRAS band).
IR_WINDOWS_AA: dict[str, tuple[float, float] | None] = {
    "total": None,
    "tir": (8.0e4, 1.0e7),
    "fir": (4.25e5, 1.225e6),
}
IR_WINDOWS: tuple[str, ...] = tuple(IR_WINDOWS_AA)

# Window each q-based star-formation model defaults to when the user names none:
# the IR band its own paper defines q on. ``bell2003`` / ``bell2003_split``:
# Bell (2003), TIR 8-1000 um. ``delvecchio2021``: Delvecchio et al. (2021),
# q_IR on rest 8-1000 um. ``mccheyne2022``: McCheyne et al. (2022), q_TIR with
# L_TIR the 8-1000 um MAGPHYS luminosity (their Sect. 5, Eq. 4, Fig. 11).
# ``"none"`` calibrates nothing against L_IR.
SF_DEFAULT_IR_WINDOW: dict[str, str] = {
    "none": "total",
    "bell2003": "tir",
    "bell2003_split": "tir",
    "delvecchio2021": "tir",
    "mccheyne2022": "tir",
}


@dataclass(frozen=True)
class RadioSEDComponentConfig(SEDComponentConfig):
    r"""Frozen knobs for :class:`RadioSEDComponent`.

    Attributes
    ----------
    name : str
        Diagnostic identifier. Default ``"radio"``.
    sfr_mode : str
        Star-formation synchrotron mode. One of :data:`SF_RADIO_MODELS`:
        ``{"none", "bell2003", "bell2003_split", "delvecchio2021",
        "mccheyne2022"}``. The ``"none"`` mode turns off the SF component
        entirely (pure AGN radio). Default ``"bell2003"``.
    include_freefree : bool or None
        Add Murphy+2011 thermal free-free component. ``None`` (default) means
        "auto": resolves to ``True`` for every ``sfr_mode`` except
        ``"bell2003_split"``, where it resolves to ``False`` (see below).
        The factory also resolves ``None`` to ``False`` when the declared
        nebular backend carries a free-free continuum (``"cue"``,
        ``"cloudy_grid"``; issue #2346) to avoid double-counting the thermal
        term. Passing an explicit ``True``/``False`` pins it; explicit ``True``
        together with ``sfr_mode="bell2003_split"`` raises
        :class:`~tengri.config.exceptions.ConfigError` (see below).
    q_is_total : bool or None
        Whether the q calibration of a total-q mode is the TOTAL luminosity at its
        reference frequency. The three total-q modes are ``sfr_mode="bell2003"``
        (``radio_q_ir``, 1.4 GHz, Bell 2003 Eq. 1), ``"delvecchio2021"`` (1.4 GHz) and
        ``"mccheyne2022"`` (150 MHz). ``True``: the synchrotron term is the calibrated
        total minus the Murphy+2011 free-free term at the same frequency, whichever
        component supplies the thermal term (this block's own, or the nebular
        continuum). ``False``: the calibration is the non-thermal term alone and the
        synchrotron carries all of it (CIGALE's convention). ``"bell2003_split"`` does
        not use this flag. ``None`` (default) follows the resolved ``include_freefree``;
        the factory sets it ``False`` only for an explicit ``freefree: False``.
    ir_window : str
        Rest-wavelength window of the dust-emission SED that is integrated to
        form the ``L_IR`` the q-based star-formation models (``"bell2003"``,
        ``"bell2003_split"``, ``"delvecchio2021"``, ``"mccheyne2022"``) and the
        thermal free-free term calibrate against. One of :data:`IR_WINDOWS`:
        ``"total"`` uses the dust power ``L_ir`` as published (CIGALE's
        convention); ``"tir"`` integrates 8-1000 um (Bell 2003; Delvecchio et al.
        2021; McCheyne et al. 2022); ``"fir"`` integrates 42.5-122.5 um (Helou
        et al. 1985, nominal IRAS band). ``None`` (default) resolves, at
        construction, to the window of the selected ``sfr_mode``'s own paper
        (:data:`SF_DEFAULT_IR_WINDOW`, read as :attr:`resolved_ir_window`); an
        explicit ``"total"`` is kept. A window other than ``"total"`` reads
        ``sed_dust_ir`` (the dust-emission block). When the window was named
        explicitly and that block is absent, evaluation raises; when it came
        from the per-model default and no dust-emission SED exists, the dust
        power ``L_ir`` as published is used instead. A rest wavelength grid that
        does not span the window raises either way.
    agn_radio_model : str
        AGN radio sub-model. One of :data:`AGN_RADIO_MODELS`:
        ``{"none", "powerlaw", "dpl"}``. The ``"none"`` mode disables
        the AGN radio component (SF synchrotron + optional free-free only).
        Default ``"powerlaw"`` preserves the pre-aging-cutoff behavior
        bit-identically. Physical-aging kernels ``"JP"``, ``"KP"``,
        ``"tribble"`` are reserved names rejected at construction with a
        :class:`ValueError`; the physics lands in a follow-up PR.
    sf_nu_ref : float
        Frequency [Hz] at which ``radio_q_ir`` anchors the ``"bell2003"`` synchrotron.
        Default 1.4 GHz, where Bell (2003) defines q. CIGALE anchors at 21 cm
        (1.42758 GHz); ``radio.sf.nu_ref = "21cm"`` selects that point (#2762).
    agn_loudness_ref : str
        Luminosity the AGN radio loudness is referenced to. One of
        :data:`AGN_LOUDNESS_REFS`: ``"4400"`` (default) is the 4400 A disc
        luminosity, ``radio_loudness = log10(L_5GHz / L_4400)`` (AGNfitter-rX);
        ``"2500_30deg"`` is the disc 2500 A luminosity at 30 deg, CIGALE's
        anchor, ``radio_loudness = log10(L_5GHz / L_2500)``. CIGALE's linear
        ``R_agn`` is ``10 ** radio_loudness`` for either anchor.
    split_thermal : bool
        ``"bell2003_split"`` only. ``True`` (default) keeps the split's own 10 %
        thermal power law. ``False`` drops it because the nebular continuum
        already carries the free-free; the synchrotron stays 90 % of the Bell
        total, so one component owns the thermal emission (#2764). The build sets
        it ``False`` beside a nebular backend that carries free-free (``"cue"``,
        ``"cloudy_grid"``, or a ``NebularContinuumFallback`` object; #2962).
    freefree_wave_min : float or None
        Rest wavelength [Angstrom] below which the thermal free-free term is
        zero; the term is on at and above it. ``None`` (default) leaves the term on its own lower
        limit (100 um). The factory sets it to the SSP grid edge when the SSP
        is flagged nebular-included (``ssp_data.nebular == "included"``: its
        flux already holds the nebular continuum) and ``include_freefree``
        was left unset, so the SSP serves the thermal continuum up to its
        edge and this term serves it beyond (#2574). For ``"bell2003_split"`` the
        window applies to the split's own thermal law, which is then the term
        (#2962). Requires the term to be on.

    Notes
    -----
    **``"bell2003_split"`` forces ``include_freefree=False``.**
    :func:`tengri.components.radio.radio.radio_sfr_bell2003_split` already
    allocates 10% of the Bell (2003) *total* L(1.4 GHz) to a thermal
    component (see its docstring); the separately-normalized
    :func:`tengri.components.radio.radio.radio_freefree` (Murphy+2011) term
    this component would otherwise add on top is a SECOND, independently
    calibrated thermal component -- double counting, measured at
    ff/sf ~ 0.33-0.36 (33-36% excess thermal flux) at L_ir=1e44 erg/s. This
    class refuses to construct that combination silently: an explicit
    ``include_freefree=True`` with ``sfr_mode="bell2003_split"`` raises
    rather than being overridden quietly (explicit-over-silent, ADR-0011).
    """

    name: str = "radio"
    sfr_mode: str = "bell2003"
    include_freefree: bool | None = None
    q_is_total: bool | None = None
    agn_radio_model: str = "powerlaw"
    freefree_wave_min: float | None = None
    ir_window: str | None = None
    sf_nu_ref: float = 1.4e9
    split_thermal: bool = True
    agn_loudness_ref: str = "4400"

    @property
    def _thermal_term_on(self) -> bool:
        """Whether this block carries a thermal term at all (#2962).

        The Murphy+2011 free-free term when ``include_freefree`` is on, or the
        ``bell2003_split`` construction's own thermal law when ``split_thermal`` is on.
        """
        return bool(self.include_freefree) or (
            self.sfr_mode == "bell2003_split" and self.split_thermal
        )

    @property
    def resolved_ir_window(self) -> str:
        """The window in force: ``ir_window``, else the ``sfr_mode``'s own paper window."""
        if self.ir_window is not None:
            return self.ir_window
        return SF_DEFAULT_IR_WINDOW.get(self.sfr_mode, "total")

    def __post_init__(self) -> None:
        if self.agn_radio_model not in AGN_RADIO_MODELS:
            raise ValueError(
                f"Unknown agn_radio_model {self.agn_radio_model!r}. "
                f"Choose one of {AGN_RADIO_MODELS}."
            )
        if self.ir_window is not None and self.ir_window not in IR_WINDOWS:
            raise ValueError(f"Unknown ir_window {self.ir_window!r}. Choose one of {IR_WINDOWS}.")
        # ``sfr_mode`` went unchecked here while its AGN sibling was validated.
        # A typo did still raise, but only later and further away: inside
        # ``radio._dispatch_sfr`` during a forward pass, naming a function
        # argument rather than the config field the user actually set. Checking
        # at construction keeps both radio axes failing at the same boundary.
        if self.sfr_mode not in SF_RADIO_MODELS:
            raise ValueError(
                f"Unknown sfr_mode {self.sfr_mode!r}. Choose one of {SF_RADIO_MODELS}."
            )
        # Validate include_freefree is bool or None
        if self.include_freefree is not None and not isinstance(self.include_freefree, bool):
            raise TypeError(
                f"include_freefree must be bool or None, "
                f"got {type(self.include_freefree).__name__}"
            )
        # bell2003_split already allocates a thermal fraction of the Bell
        # (2003) TOTAL (radio_sfr_bell2003_split); adding the independently
        # normalized radio_freefree term on top double-counts the thermal
        # emission (measured ff/sf ~ 0.33-0.36 at L_ir=1e44 erg/s). Force it
        # off for this mode; an explicit request to include it anyway raises
        # rather than being silently overridden (explicit-over-silent).
        if self.sfr_mode == "bell2003_split":
            if self.include_freefree is True:
                from tengri.config.exceptions import ConfigError

                raise ConfigError(
                    "radio: include_freefree=True is incompatible with "
                    "sfr_mode='bell2003_split'. radio_sfr_bell2003_split "
                    "already allocates 10% of the Bell (2003) TOTAL L(1.4 GHz) "
                    "to a thermal component; adding radio_freefree "
                    "(Murphy+2011) on top double-counts the thermal emission "
                    "(measured ff/sf ~ 0.33-0.36 excess). Leave include_freefree "
                    "unset (it resolves to False automatically for this mode) "
                    "or pass include_freefree=False explicitly."
                )
            object.__setattr__(self, "include_freefree", False)
        elif self.include_freefree is None:
            object.__setattr__(self, "include_freefree", True)
        if self.q_is_total is not None and not isinstance(self.q_is_total, bool):
            raise TypeError(
                f"q_is_total must be bool or None, got {type(self.q_is_total).__name__}"
            )
        if self.q_is_total is None:
            object.__setattr__(self, "q_is_total", bool(self.include_freefree))
        # Reference frequency of the bell2003 synchrotron anchor (#2762)
        if isinstance(self.sf_nu_ref, bool) or not isinstance(self.sf_nu_ref, (int, float)):
            raise TypeError(
                f"sf_nu_ref must be a real number [Hz], got {type(self.sf_nu_ref).__name__}"
            )
        if not (math.isfinite(self.sf_nu_ref) and self.sf_nu_ref > 0.0):
            raise ValueError(f"sf_nu_ref must be finite and positive [Hz], got {self.sf_nu_ref!r}")
        if self.sf_nu_ref != 1.4e9 and self.sfr_mode != "bell2003":
            from tengri.config.exceptions import ConfigError

            raise ConfigError(
                f"radio: a reference frequency (sf_nu_ref={self.sf_nu_ref!r} Hz) applies to "
                f"sfr_mode='bell2003' only, got {self.sfr_mode!r}; the other star-formation "
                "relations are anchored at the frequency their calibration was published at."
            )
        if self.agn_loudness_ref not in AGN_LOUDNESS_REFS:
            raise ValueError(
                f"Unknown agn_loudness_ref {self.agn_loudness_ref!r}. "
                f"Choose one of {AGN_LOUDNESS_REFS}."
            )
        # Validate freefree_wave_min
        if self.freefree_wave_min is not None:
            if isinstance(self.freefree_wave_min, bool) or not isinstance(
                self.freefree_wave_min, (int, float)
            ):
                raise TypeError(
                    "freefree_wave_min must be a real number [Angstrom] or None, "
                    f"got {type(self.freefree_wave_min).__name__}"
                )
            if not (math.isfinite(self.freefree_wave_min) and self.freefree_wave_min > 0.0):
                raise ValueError(
                    "freefree_wave_min must be finite and positive [Angstrom], "
                    f"got {self.freefree_wave_min!r}"
                )
            if not self._thermal_term_on:
                from tengri.config.exceptions import ConfigError

                raise ConfigError(
                    "radio: freefree_wave_min is a lower wavelength for the thermal "
                    "free-free term, but that term is off (include_freefree=False). "
                    "Leave freefree_wave_min unset."
                )


@dataclass(frozen=True)
class RadioSEDComponentState(SEDComponentState):
    r"""Radio has no precomputed tensors: typed marker only."""

    name: str = "radio"


@dataclass(frozen=True)
class RadioSEDComponent(TemplateThreading):
    r"""SEDComponent adapter around the radio physics module.

    Notes
    -----
    **JIT-compatible**: yes for every model in :data:`AGN_RADIO_MODELS`.

    **Additive**: writes ``sed_intrinsic = sed_intrinsic + L_radio(λ)``.
    Initializes ``sed_intrinsic`` from zeros if upstream did not.
    """

    #: Forms every radio luminosity in the state's SED unit (#1388): hat arrays in float32.
    supports_sed_unit: ClassVar[bool] = True

    config: RadioSEDComponentConfig = field(default_factory=RadioSEDComponentConfig)
    name: str = "radio"
    parameter_prefix: str = "radio_"

    def citations(self) -> tuple[str, ...]:
        """No structurally-mandatory paper for this wrapper; the FIR-radio
        correlation citations are config-driven via
        :mod:`tengri.citations.associations`."""
        return ()

    def declared_parameters(self) -> list[ParamDeclaration]:
        r"""Free parameters this component owns.

        Returns the canonical :data:`PARAMS` tuple from
        ``tengri.components.radio._params``. The legacy
        ``_RADIO_PARAMS`` bucket in ``tengri.parameters._builders``
        is derived from the same tuple, so the two registration paths
        are guaranteed to agree.

        The power-law model reads ``radio_log_nu_cut`` (the synchrotron-aging
        cutoff). The three turnover parameters (``radio_alpha_thin``,
        ``radio_alpha_thick``, ``radio_log_nu_t``) are read by the ``dpl`` model
        only and are ``Fixed`` by default.
        """
        return list(_RADIO_PARAMS)

    def outputs(self) -> tuple[DerivedKey, ...]:
        """Cross-component derived keys this radio component publishes.

        See :func:`tengri.forward.orchestrator.validate_pipeline`.

        """
        return (
            DerivedKey(
                "sed_radio",
                "erg/s/Hz",
                "Radio luminosity contribution on pipeline wave grid",
            ),
            DerivedKey(
                "radio_L_ir_input",
                "Lsun",
                "L_IR the radio q relations were normalized on: the ir_window band "
                "luminosity, equal to L_ir under ir_window='total'",
            ),
            DerivedKey(
                "radio_log_L_ir_input",
                "dex",
                "log10 of radio_L_ir_input [Lsun]",
            ),
        )

    def optional_inputs(self) -> tuple[DerivedKey, ...]:
        """Cross-component derived keys radio reads *opportunistically*.

        Read from ``state.derived`` with documented fallbacks so radio
        remains usable in pipelines that omit the upstream publisher
        (photometry-only fits without dust or AGN). The validator does
        NOT require an upstream publisher for these, but it WILL check
        that if one is present, its units match. Catches a future
        publisher rename or unit drift. Phase B of #21: see ADR-0004.
        """
        return (
            DerivedKey("L_ir", "erg/s", "Read from dust if present; falls back to 0.0"),
            DerivedKey("log_L_ir_offset", "dex", "log10 scale of L_ir; read with L_ir_factor"),
            DerivedKey("L_ir_factor", "", "L_ir = L_ir_factor * 10**log_L_ir_offset"),
            DerivedKey("L_agn_bol", "erg/s", "Read from AGN if present; falls back to 0.0"),
            DerivedKey(
                "L_4400_intrinsic",
                "erg/s/Hz",
                "Read from AGN if present; drives radio loudness normalization",
            ),
            DerivedKey(
                "L_2500_intrinsic",
                "erg/s/Hz",
                "Read from a composable AGN if present; the 2500 A loudness anchor when "
                "agn_loudness_ref='2500_30deg' (#2663)",
            ),
            DerivedKey("log_mstar", "dex", "Read from stellar if present; falls back to 10.0"),
        )

    #: Cross-component scalars this emitter reads off ``state.derived``, with two
    #: deliberately distant probe draws. The build-time band-response builder
    #: (``tengri.components._term_response_table.additive_term_band_response``) evaluates
    #: :meth:`emission_terms` at both and requires every term to come back
    #: *proportional*: a term whose spectral **shape** (not merely its amplitude)
    #: responds to a runtime input is not rank-1, so no constant band response
    #: exists for it and the emitter drops to the dense per-call filter integral.
    #: Verifying the property beats declaring it (#1107: BOSA's template shape
    #: tracked its own luminosity and returned fluxes 13 % wrong, silently).
    #:
    #: Every value is nonzero on purpose. A term that stays identically zero across
    #: both draws is zero for a *structural* reason: ``include_freefree=False``, or
    #: ``radio_loudness = 0`` (the default, i.e. radio-quiet): never because a probe
    #: happened to zero it out.
    EMITTER_PROBE_INPUTS: ClassVar[tuple[dict[str, float], dict[str, float]]] = (
        {
            "L_ir": 1.0e44,
            "L_agn_bol": 1.0e45,
            "L_4400_intrinsic": 1.0e28,
            "L_2500_intrinsic": 8.0e27,
            "log_mstar": 10.0,
        },
        {
            "L_ir": 8.0e45,
            "L_agn_bol": 6.0e46,
            "L_4400_intrinsic": 5.0e30,
            "L_2500_intrinsic": 4.0e30,
            "log_mstar": 11.5,
        },
    )

    def emitter_inputs(
        self,
        derived: Mapping[str, Any],
        wave: jnp.ndarray | None = None,
        log_window_fraction: jnp.ndarray | None = None,
        sed_unit_log10: float = 0.0,
    ) -> dict[str, jnp.ndarray]:
        """Read this emitter's cross-component scalars off the derived state.

        Parameters
        ----------
        derived : mapping
            ``state.derived``. Missing keys take the documented fallbacks, a model
            with no dust block publishes no ``L_ir``, and radio must still build.
        wave : array_like, optional
            Rest wavelength grid [Angstrom] of ``derived["sed_dust_ir"]``. Required
            when ``config.ir_window`` is not ``"total"``, ignored otherwise.
        log_window_fraction : array_like, optional
            ``log10`` of the share of the dust power inside the window [dex], the
            build-time constant the dust-emission block tabulates for a fixed shape
            (the dust adapter's ``_emission_band_response``). When given, the
            windowed luminosity is ``L_ir`` times that share and the dust SED is not
            integrated.
        sed_unit_log10 : float, optional
            log10 of the SED unit ``sed_dust_ir`` is carried in [dex] (#1388), added back
            to the windowed integral so the returned luminosities are physical. Default 0.0.

        Returns
        -------
        dict
            Keyword arguments for :meth:`emission_terms`: ``L_ir`` [erg/s],
            ``L_agn_bol`` [erg/s], ``L_4400_intrinsic`` [erg/s/Hz], ``log_mstar``
            [dex Msun]. When the dust / AGN components publish the float32-safe
            log companions ``log_L_ir`` / ``log_L_agn_bol`` (#1206), they are
            forwarded too so :meth:`emission_terms` can bypass the ~1e43 / ~1e46
            linear luminosities that overflow float32. ``log_L_ir_offset`` [dex] and
            ``L_ir_factor`` are forwarded when published:
            ``L_ir = L_ir_factor * 10**log_L_ir_offset``.
        """
        inputs = {
            "L_ir": jnp.asarray(derived.get("L_ir", 0.0)),
            "L_agn_bol": jnp.asarray(derived.get("L_agn_bol", 0.0)),
            "L_4400_intrinsic": jnp.asarray(derived.get("L_4400_intrinsic", 0.0)),
            "L_2500_intrinsic": jnp.asarray(derived.get("L_2500_intrinsic", 0.0)),
            "log_mstar": jnp.asarray(derived.get("log_mstar", 10.0)),
        }
        # Only forward a log the upstream actually published. The component base class
        # injects ``-inf`` for a missing ``log_L_*`` input; with the gate removed that
        # sentinel would mask a finite linear L_ir/L_agn_bol instead of letting the
        # kernels' linear fallback handle it (#4082).
        log_L_ir = derived.get("log_L_ir")
        if log_L_ir is not None:
            inputs["log_L_ir"] = jnp.asarray(log_L_ir)
        offset, factor = derived.get("log_L_ir_offset"), derived.get("L_ir_factor")
        if offset is not None and factor is not None:
            inputs["log_L_ir_offset"] = jnp.asarray(offset)
            inputs["L_ir_factor"] = jnp.asarray(factor)
        if self.config.resolved_ir_window != "total":
            inputs.update(self._windowed_l_ir(derived, wave, log_window_fraction, sed_unit_log10))
        log_L_agn_bol = derived.get("log_L_agn_bol")
        if log_L_agn_bol is not None:
            inputs["log_L_agn_bol"] = jnp.asarray(log_L_agn_bol)
        return inputs

    def _windowed_l_ir(
        self,
        derived: Mapping[str, Any],
        wave: jnp.ndarray | None,
        log_window_fraction: jnp.ndarray | None = None,
        sed_unit_log10: float = 0.0,
    ) -> dict[str, jnp.ndarray]:
        r"""``L_ir`` / ``log_L_ir`` re-formed over ``config.ir_window``.

        Integrates the dust-emission SED ``derived["sed_dust_ir"]`` over the window
        (edge-exact, :func:`tengri.utils.sed_quantities.log10_band_luminosity`)
        and returns it as the ``L_ir`` [erg/s] and ``log_L_ir`` [dex] the radio
        kernels read, so every consumer of ``L_ir`` (the three SF calibrations,
        the free-free term, the band-response amplitudes of the LUT path) sees
        the same windowed luminosity. The log companion is always returned:
        the linear value is ~1e43 erg/s and overflows float32. The pair
        ``log_L_ir_offset`` / ``L_ir_factor`` is re-formed over the window too.

        Raises
        ------
        ConfigError
            If ``sed_dust_ir`` or the wavelength grid is unavailable.
        """
        from tengri.config.exceptions import ConfigError
        from tengri.utils.scale import add_sed_unit, pow10
        from tengri.utils.sed_quantities import (
            band_luminosity_offset_and_factor,
            log10_band_luminosity,
        )

        window = self.config.resolved_ir_window
        if log_window_fraction is not None:
            # Fixed dust shape: the window holds a constant share of the dust power.
            log_l_ir = derived.get("log_L_ir")
            if log_l_ir is None:
                log_l_ir = jnp.log10(jnp.asarray(derived["L_ir"]))
            log_l = jnp.asarray(log_l_ir) + log_window_fraction
            windowed = {"L_ir": pow10(log_l), "log_L_ir": log_l}
            offset = derived.get("log_L_ir_offset")
            if offset is not None:  # the linear factor does not depend on the window
                windowed["log_L_ir_offset"] = jnp.asarray(offset) + log_window_fraction
            return windowed
        sed_ir = derived.get("sed_dust_ir")
        if sed_ir is None and self.config.ir_window is None:
            # No dust-emission SED to integrate: a defaulted window falls back to the
            # published L_ir (0 when there is no dust block at all); an explicit one raises.
            return {}
        if sed_ir is None or wave is None:
            raise ConfigError(
                f"radio: ir_window={window!r} integrates the dust-emission "
                "SED over that band, but no dust-emission block published 'sed_dust_ir'. "
                "Add dust_emission, or leave ir_window at 'total'."
            )
        lo_aa, hi_aa = IR_WINDOWS_AA[window]
        try:
            w_lo, w_hi = float(np.min(np.asarray(wave))), float(np.max(np.asarray(wave)))
        except jax.errors.TracerArrayConversionError:  # traced grid: validated at build
            w_lo, w_hi = lo_aa, hi_aa
        if w_lo > lo_aa or w_hi < hi_aa:
            raise ConfigError(
                f"radio: ir_window={window!r} needs the rest wavelength grid to "
                f"span {lo_aa:.3g}-{hi_aa:.3g} Angstrom, but it covers {w_lo:.3g}-{w_hi:.3g}. "
                "Extend the grid, or pass ir_window='total'."
            )
        # sed_dust_ir is carried in the SED unit (#1388): the integral is physical once the
        # unit is added back, and the radio kernels read a physical L_ir.
        band = (jnp.asarray(sed_ir), jnp.asarray(wave), lo_aa, hi_aa)
        log_l = add_sed_unit(log10_band_luminosity(*band), sed_unit_log10)
        offset, factor = band_luminosity_offset_and_factor(*band)
        return {
            "L_ir": pow10(log_l),
            "log_L_ir": log_l,
            "log_L_ir_offset": add_sed_unit(jnp.asarray(offset), sed_unit_log10),
            "L_ir_factor": factor,
        }

    def _table_log_window_fraction(self, template_data: Any, z: jnp.ndarray) -> jnp.ndarray | None:
        """``log10`` share of the dust power in the window, from the build-time table.

        Present only under ``WavePrecomp`` with a fixed dust-emission shape, where the
        dust block tabulates it beside its band response (``None`` otherwise, and the
        window is integrated from ``sed_dust_ir``). Read at the evaluation redshift.
        """
        window = self.config.resolved_ir_window
        if window == "total" or not isinstance(template_data, Mapping):
            return None
        dust_ir = template_data.get("dust_ir")
        table = dust_ir.get("emission_band_response") if isinstance(dust_ir, Mapping) else None
        if not isinstance(table, Mapping):
            return None
        per_window = table.get("log_window_fraction")
        if not isinstance(per_window, Mapping) or window not in per_window:
            return None
        from tengri.components._z_response import interp_z_table

        return interp_z_table({"ln1pz": table["ln1pz"], "values": per_window[window]}, z)

    @staticmethod
    def _l_ir_input_outputs(inputs: Mapping[str, jnp.ndarray]) -> dict[str, jnp.ndarray]:
        """``radio_L_ir_input`` [Lsun] and ``radio_log_L_ir_input`` [dex] from the kernel inputs.

        Read off the same ``L_ir`` / ``log_L_ir`` the kernels receive, so they carry the
        windowed band luminosity under ``"tir"`` / ``"fir"`` and the published dust power
        under ``"total"``. The log companion is used when present (float32-safe).
        """
        from tengri.utils.physics_constants import L_SUN
        from tengri.utils.sed_quantities import derived_luminosity_lsun

        if "L_ir_factor" in inputs:
            l_lsun = inputs["L_ir_factor"] * derived_luminosity_lsun(
                inputs, "L_ir", "log_L_ir_offset"
            )
        else:
            l_lsun = derived_luminosity_lsun(inputs, "L_ir", "log_L_ir")
        log_in = inputs.get("log_L_ir")
        if log_in is not None:
            log_lsun = jnp.asarray(log_in) - math.log10(L_SUN)
        else:
            log_lsun = jnp.log10(l_lsun)  # -inf for no dust power
        return {"radio_L_ir_input": l_lsun, "radio_log_L_ir_input": log_lsun}

    @property
    def _split_thermal_windowed(self) -> bool:
        """Whether the split's thermal law is windowed as the free-free term (#2962).

        A ``bell2003_split`` block on a nebular-included SSP keeps its thermal law from
        the SSP edge up, and the SSP holds it below: the law is then a thermal term
        like the free-free one, and takes the same window.
        """
        return (
            self.config.sfr_mode == "bell2003_split"
            and self.config.split_thermal
            and self.config.freefree_wave_min is not None
        )

    def _window_freefree(
        self,
        terms: dict[str, jnp.ndarray],
        wave: jnp.ndarray,
        thermal: jnp.ndarray | None = None,
        l_ir_factor: jnp.ndarray | None = None,
    ) -> dict[str, jnp.ndarray]:
        r"""Zero the thermal term below ``config.freefree_wave_min`` [Angstrom] (#2574).

        ``thermal`` is a windowed-thermal share that is added to the ``"ff"`` term
        before the window, when :attr:`_split_thermal_windowed` (#2962).
        ``l_ir_factor`` multiplies the two terms proportional to ``L_ir``, ``"sf"`` and
        ``"ff"``, when they were evaluated at ``log_L_ir_offset``.

        The term is kept at the limit itself: the grid node at the SSP edge must
        carry it so that the term is complete across the first grid cell above
        the edge, where the SSP has no flux. The limit is a static config value,
        so this adds no traced branch; key order is preserved because the
        band-response path indexes terms by position.
        """
        ff = terms["ff"] if thermal is None else terms["ff"] + thermal
        if l_ir_factor is not None:
            terms, ff = {**terms, "sf": terms["sf"] * l_ir_factor}, ff * l_ir_factor
        wave_min = self.config.freefree_wave_min
        if wave_min is None:
            return {**terms, "ff": ff}
        return {**terms, "ff": jnp.where(wave >= wave_min, ff, 0.0)}

    def emission_terms(
        self,
        params: Mapping[str, jnp.ndarray],
        wave: jnp.ndarray,
        *,
        L_ir: jnp.ndarray,
        L_agn_bol: jnp.ndarray,
        L_4400_intrinsic: jnp.ndarray,
        log_mstar: jnp.ndarray,
        log_L_ir: jnp.ndarray | None = None,
        log_L_agn_bol: jnp.ndarray | None = None,
        log_L_ir_offset: jnp.ndarray | None = None,
        L_ir_factor: jnp.ndarray | None = None,
        L_2500_intrinsic: jnp.ndarray | float = 0.0,
        sed_unit_log10: float = 0.0,
    ) -> dict[str, jnp.ndarray]:
        r"""The additive terms of the radio SED, unsummed.

        Single source of truth: :meth:`apply` sums these to build the SED, and the
        build-time band-response precompute integrates *these same terms* through the
        filters. Two paths, one definition: so they cannot drift, which is exactly
        how #1107 nearly shipped a band response built from the wrong parameters.

        Parameters
        ----------
        params : mapping
            Full (un-sliced) parameter dict; reads the ``radio_*`` keys and the bare
            ``redshift``.
        wave : array_like, shape (n_wave,)
            Rest-frame wavelength grid [Angstrom]. Any grid: the full model grid in
            :meth:`apply`, or the per-term reference wavelengths under the LUT.
        L_ir : array_like, scalar
            Dust-reradiated IR luminosity [erg/s], drives the SF synchrotron and
            free-free amplitudes via the FIR-radio correlation.
        L_agn_bol : array_like, scalar
            AGN bolometric luminosity [erg/s].
        L_4400_intrinsic : array_like, scalar
            Un-reddened AGN B-band luminosity [erg/s/Hz], the radio-loudness reference.
        L_2500_intrinsic : array_like, scalar
            Un-reddened AGN 2500 A luminosity at 30 deg [erg/s/Hz]; the loudness
            reference when ``agn_loudness_ref='2500_30deg'`` (#2663). Zero for a
            monolithic AGN, which the build refuses with that option.
        log_mstar : array_like, scalar
            log10 stellar mass [dex Msun]; used by the mass-evolving FIRRC modes.
        sed_unit_log10 : float, optional
            log10 of the SED unit the terms are returned in [dex] (#1388): each term is
            ``L_nu / 10**sed_unit_log10``. Default 0.0, physical [erg/s/Hz].
        log_L_ir_offset, L_ir_factor : array_like, scalar, optional
            ``L_ir = L_ir_factor * 10**log_L_ir_offset`` [dex, linear]. When both are given
            they replace ``log_L_ir``, and ``"sf"`` and ``"ff"`` are linear in the factor.

        Returns
        -------
        dict of ndarray, each shape (n_wave,)
            ``{"sf", "ff", "agn"}``: star-forming synchrotron, free-free, and the AGN
            jet [erg/s/Hz]. ``"agn"`` is zeros when ``agn_radio_model == "none"``, and
            ``"ff"`` is zeros when ``include_freefree`` is off.

        Notes
        -----
        **JIT/grad/vmap-safe.** Pure ``jnp``; the model branch is a static config read.

        Each term is *rank-1* in wavelength, a scalar amplitude times a spectral shape
        set only by the shape parameters (``alpha_sf``, ``alpha_agn``/``alpha_thin``/
        ``alpha_thick``, ``log_nu_t``, ``log_nu_cut``, ``T_e``, ``alpha_ff``). The
        *total* is not: three power laws of different index do not share a shape. That
        is why the terms are exposed separately, the band integral factorizes per term
        and not on the sum (#1109).

        The ``"ff"`` term is zero below ``config.freefree_wave_min`` when that is set
        (#2574).
        """
        model = self.config.agn_radio_model
        z = jnp.asarray(require_redshift(params, "components.radio.component.emission_terms"))
        # The AGN loudness anchor (#2663): the 4400 A disc luminosity by default, or the
        # 2500 A one at 30 deg (CIGALE). Static config selects the branch under JIT.
        l_anchor = (
            L_2500_intrinsic if self.config.agn_loudness_ref == "2500_30deg" else L_4400_intrinsic
        )

        # Prefer the published log companions in every precision (#4082): the linear
        # ``L_ir`` (~1e43) / ``L_agn_bol`` (~1e46) overflow float32, and AGN's linear
        # ``L_agn_bol`` is stop_gradient'ed, so in float64 the linear AGN jet path had
        # d(radio)/d(agn_log_lbol) == 0. The kernels form the representable ~1e28
        # radio luminosity from the logs via ``pow10`` and keep the derivative; their
        # linear-value fallback still covers components publishing no log companion.
        # The star-forming terms are proportional to ``L_ir``: evaluate them at the offset and
        # multiply by the linear factor, whose slope survives at ``dust_eta_balance`` = 0.
        factored = log_L_ir_offset is not None and L_ir_factor is not None
        _log_L_ir = log_L_ir_offset if factored else log_L_ir
        _l_ir_factor = L_ir_factor if factored else None
        _log_L_agn = log_L_agn_bol

        # FIRRC evolution coefficients for the evolving SF-radio models. The
        # active ``sfr_mode`` (static config) selects which model-specific
        # triplet is consumed; bell2003 / none ignore them (pass None → the
        # SF functions fall through to their literature defaults / zeros).
        firrc_q0, firrc_mass_slope, firrc_z_slope = self._firrc_overrides(params)

        # #2962: a windowed split thermal law leaves the split's synchrotron in "sf" and
        # travels with the free-free term, so the SSP owns it below the edge.
        split_thermal = self.config.split_thermal and not self._split_thermal_windowed
        thermal = (
            radio_sfr_bell2003_split_thermal(
                wave,
                L_ir,
                jnp.asarray(params["radio_q_ir"]),
                log_L_ir=_log_L_ir,
                sed_unit_log10=sed_unit_log10,
            )
            if self._split_thermal_windowed
            else None
        )

        if model == "none":
            from tengri.components.radio.radio import _dispatch_sfr

            sf = _dispatch_sfr(
                wave,
                L_ir=L_ir,
                sfr_mode=self.config.sfr_mode,
                q_ir=jnp.asarray(params["radio_q_ir"]),
                alpha_sf=jnp.asarray(params["radio_alpha_sf"]),
                log_mstar=log_mstar,
                redshift=z,
                q0=firrc_q0,
                mass_slope=firrc_mass_slope,
                z_slope=firrc_z_slope,
                log_L_ir=_log_L_ir,
                q_is_total=self.config.q_is_total,
                sf_nu_ref=self.config.sf_nu_ref,
                split_thermal=split_thermal,
                T_e=jnp.asarray(params["radio_T_e"]),
                alpha_ff=jnp.asarray(params["radio_alpha_ff"]),
                sed_unit_log10=sed_unit_log10,
            )
            ff = (
                radio_freefree(
                    wave,
                    L_ir,
                    jnp.asarray(params["radio_T_e"]),
                    jnp.asarray(params["radio_alpha_ff"]),
                    log_L_ir=_log_L_ir,
                    sed_unit_log10=sed_unit_log10,
                )
                if self.config.include_freefree
                else jnp.zeros_like(wave)
            )
            return self._window_freefree(
                {"sf": sf, "ff": ff, "agn": jnp.zeros_like(wave)}, wave, thermal, _l_ir_factor
            )

        if model == "powerlaw":
            return self._window_freefree(
                radio_total_terms(
                    wave,
                    L_ir=L_ir,
                    L_agn_bol=L_agn_bol,
                    q_ir=jnp.asarray(params["radio_q_ir"]),
                    alpha_sf=jnp.asarray(params["radio_alpha_sf"]),
                    radio_loudness=jnp.asarray(params["radio_loudness"]),
                    alpha_agn=jnp.asarray(params["radio_alpha_agn"]),
                    sfr_mode=self.config.sfr_mode,
                    log_mstar=log_mstar,
                    redshift=z,
                    q0=firrc_q0,
                    mass_slope=firrc_mass_slope,
                    z_slope=firrc_z_slope,
                    include_freefree=self.config.include_freefree,
                    q_is_total=self.config.q_is_total,
                    sf_nu_ref=self.config.sf_nu_ref,
                    split_thermal=split_thermal,
                    T_e=jnp.asarray(params["radio_T_e"]),
                    alpha_ff=jnp.asarray(params["radio_alpha_ff"]),
                    l_bband=l_anchor,
                    log_nu_cut=jnp.asarray(params["radio_log_nu_cut"]),
                    log_L_ir=_log_L_ir,
                    log_L_agn_bol=_log_L_agn,
                    sed_unit_log10=sed_unit_log10,
                ),
                wave,
                thermal,
                _l_ir_factor,
            )

        # model == "dpl"
        return self._window_freefree(
            radio_total_dpl_terms(
                wave,
                L_ir=L_ir,
                L_agn_bol=L_agn_bol,
                q_ir=jnp.asarray(params["radio_q_ir"]),
                alpha_sf=jnp.asarray(params["radio_alpha_sf"]),
                radio_loudness=jnp.asarray(params["radio_loudness"]),
                alpha1=jnp.asarray(params["radio_alpha_thin"]),
                alpha2=jnp.asarray(params["radio_alpha_thick"]),
                log_nu_t=jnp.asarray(params["radio_log_nu_t"]),
                log_nu_cut=jnp.asarray(params["radio_log_nu_cut"]),
                sfr_mode=self.config.sfr_mode,
                log_mstar=log_mstar,
                redshift=z,
                q0=firrc_q0,
                mass_slope=firrc_mass_slope,
                z_slope=firrc_z_slope,
                include_freefree=self.config.include_freefree,
                q_is_total=self.config.q_is_total,
                sf_nu_ref=self.config.sf_nu_ref,
                split_thermal=split_thermal,
                T_e=jnp.asarray(params["radio_T_e"]),
                alpha_ff=jnp.asarray(params["radio_alpha_ff"]),
                l_bband=l_anchor,
                log_L_ir=_log_L_ir,
                log_L_agn_bol=_log_L_agn,
                sed_unit_log10=sed_unit_log10,
            ),
            wave,
            thermal,
            _l_ir_factor,
        )

    #: Term order of :meth:`emission_terms`, the order the shape-only tables are read in.
    TERM_NAMES: ClassVar[tuple[str, ...]] = ("sf", "ff", "agn")

    def term_shape_keys(self) -> dict[str, str]:
        """Registry key of each term whose shape-only band table this emitter can use.

        Empty when the emitter has no such table: the ``sfr_mode`` shape is not the
        bell2003 one the adapter tabulates, the free-free window is set (the adapter's
        shape carries no window), or the AGN model is the double power law. A model with
        an empty map keeps the dense per-call filter integral.

        Returns
        -------
        dict of str to str
            ``{term: registry key}`` in :attr:`TERM_NAMES` order.

        Notes
        -----
        **JIT-compatible**: no, configuration read.
        """
        if self.config.sfr_mode != "bell2003" or self.config.freefree_wave_min is not None:
            return {}
        if self.config.agn_radio_model not in ("powerlaw", "none"):
            return {}
        return {
            "sf": "radio_synchrotron",
            "ff": "radio_freefree",
            "agn": "radio_agn_jet",
        }

    def precompute(
        self,
        ssp_data: Any | None = None,
        wave_grid: jnp.ndarray | None = None,
        approx: Mapping[str, bool] | None = None,
        filters: tuple[tuple[jnp.ndarray, jnp.ndarray], ...] | None = None,
    ) -> RadioSEDComponentState:
        r"""No-op precompute. Radio is a closed-form function of (λ, params)."""
        del ssp_data, wave_grid, filters
        return RadioSEDComponentState(name=self.name)

    def _firrc_overrides(
        self, params: Mapping[str, jnp.ndarray]
    ) -> tuple[jnp.ndarray | None, jnp.ndarray | None, jnp.ndarray | None]:
        r"""Resolve the FIRRC ``(q0, mass_slope, z_slope)`` triplet for the
        active ``sfr_mode``.

        Returns the model-specific ``radio_delv_*`` or ``radio_mcch_*``
        parameters when an evolving SF-radio model is selected, or
        ``(None, None, None)`` for ``bell2003`` / ``none`` (the SF functions
        then use their own literature defaults). Selection is on the static
        ``self.config.sfr_mode`` string, so this introduces no traced branch.

        Parameters
        ----------
        params : mapping
            Receives all declared ``radio_*`` keys.

        Returns
        -------
        tuple
            ``(q0, mass_slope, z_slope)`` as JAX arrays, or ``(None, None,
            None)`` when the active mode does not consume them.
        """
        mode = self.config.sfr_mode
        if mode == "delvecchio2021":
            prefix = "radio_delv_"
        elif mode == "mccheyne2022":
            prefix = "radio_mcch_"
        else:
            return None, None, None
        return (
            jnp.asarray(params[f"{prefix}q0"]),
            jnp.asarray(params[f"{prefix}mass_slope"]),
            jnp.asarray(params[f"{prefix}z_slope"]),
        )

    def apply(
        self,
        state: ForwardState,
        params: Mapping[str, jnp.ndarray],
        ssp_data: Any | None = None,
        template_data: Any | None = None,
        ztable_data: Any | None = None,
    ) -> ForwardState:
        r"""Add radio emission to ``state.sed_intrinsic``.

        Dispatches to :func:`radio_total` (powerlaw) or
        :func:`radio_total_dpl` (dpl) based on
        :attr:`RadioSEDComponentConfig.agn_radio_model`.

        Parameters
        ----------
        state : ForwardState
            Must carry rest-frame ``wave`` (Å). If ``sed_intrinsic`` is
            ``None`` it is initialized to zeros of the same shape.
        params : mapping
            Receives ``radio_*`` keys plus the bare ``redshift`` from
            the allowlist. Cross-component scalars (``L_ir``,
            ``L_agn_bol``, ``log_mstar``) are read from
            ``state.derived`` with documented fallbacks.

        Returns
        -------
        ForwardState
            New state with ``sed_intrinsic`` updated.
        """
        # JP / KP / tribble were previously dispatched here with a runtime
        # NotImplementedError. They now fail earlier, at construction,
        # because they are no longer in AGN_RADIO_MODELS. That validation
        # lives in RadioSEDComponentConfig.__post_init__.
        wave = state.wave
        z = jnp.asarray(require_redshift(params, "components.radio.component.apply"))
        inputs = self.emitter_inputs(
            state.derived,
            wave,
            self._table_log_window_fraction(template_data, z),
            sed_unit_log10=state.sed_unit_log10,
        )

        # #1388: every radio luminosity is formed in the state's SED unit (hat units when on).
        unit = state.sed_unit_log10

        def _emit(w):
            t = self.emission_terms(params, w, **inputs, sed_unit_log10=unit)
            return t["sf"] + t["ff"] + t["agn"]

        L_radio = _emit(wave)
        derived_overrides = {"sed_radio": L_radio, **self._l_ir_input_outputs(inputs)}

        # Precompute LUT families (#624): radio is additive and unattenuated,
        # summed by predict_via_precomp / predict_spectrum_via_precomp.
        # Spectroscopy: a pixel is a point-sample, so evaluating at the pixel
        # wavelength is exact.
        from tengri.components._band_projection import project_additive_onto_photometry

        filter_eff = state.derived.get("filter_eff_waves")
        if filter_eff is not None:
            band = _term_band_response(template_data, "radio", params)
            bands = state.derived.get("phot_band_spec")

            # Compute precomputed photometry if band response is available.
            precomputed = None
            shape = None
            if band is None:
                # A shape parameter is free: the exact response has no constant to hold, so
                # each term's band flux comes from its shape-only table at the current shape,
                # times the term evaluated at its own reference wavelength (the amplitude).
                shape = _term_shape_response(template_data, "radio", params, self.TERM_NAMES)
            if shape is not None:
                ref = self.emission_terms(params, shape["lam_ref"], **inputs, sed_unit_log10=unit)
                amps = jnp.stack([t[i] for i, t in enumerate(ref.values())])
                precomputed = amps @ shape["R"]
            if band is not None:
                # Exact fast path. Radio is a sum of rank-1 terms; SF synchrotron,
                # free-free, AGN jet: each a scalar amplitude times a spectral shape
                # fixed by the (fixed) shape parameters. The filter integral is linear,
                # so the band flux is sum_k A_k * R_kf with R_kf integrated once at
                # build time through the true filter transmission. Recover each A_k
                # from a single-wavelength evaluation rather than the dense grid: that
                # is what lets XLA dead-code-eliminate the full-resolution SED, which
                # is where the whole WavePrecomp speedup lives (#1109).
                ref = self.emission_terms(params, band["lam_ref"], **inputs, sed_unit_log10=unit)
                amps = jnp.stack([t[i] for i, t in enumerate(ref.values())]) / band["S_ref"]
                precomputed = amps @ band["R"]

            # Project onto observed-frame photometric filters.
            derived_overrides["radio_phot_lnu_precomp"] = project_additive_onto_photometry(
                precomputed,
                L_radio,
                wave,
                filter_eff,
                bands,
                z,
                fallback_fn=_emit,
            )

            # The REST band (#1148): ``phot_rest_fnu`` projects at z=0, so its
            # filter samples the pivot itself, not pivot/(1+z). Same emission,
            # different wavelengths: reusing the observed-band value here is
            # what made the LUT report a different quantity from the exact path.
            _rb_eff = state.derived.get("filter_restband_eff_waves")
            if _rb_eff is not None:
                derived_overrides["radio_restband_lnu_precomp"] = _emit(_rb_eff)
        spec_eff = state.derived.get("spec_eff_waves")
        if spec_eff is not None:
            derived_overrides["radio_spec_lnu_precomp"] = _emit(spec_eff)

        return state.add_intrinsic(L_radio).with_(
            derived=state.derived.with_(**derived_overrides),
        )


# ─────────────────────────────────────────────────────────────────────
# Radio group property registration (Phase 1B)
# ─────────────────────────────────────────────────────────────────────

_TINY = 1e-30  # Floor for safe division


from tengri.utils.physics_constants import WAVE_1P4GHZ_AA


def _l_1p4ghz_fn(state, params):
    """1.4 GHz radio flux [erg/s/Hz]."""
    derived = state.derived
    if "sed_radio" not in derived:
        return jnp.asarray(jnp.nan)

    L_radio = jnp.asarray(derived["sed_radio"])
    wave = state.wave
    return jnp.interp(WAVE_1P4GHZ_AA, wave, L_radio)


def _l_thermal_fn(state, params):
    """Radio thermal (free-free) luminosity [erg/s/Hz]."""
    from tengri.utils.sed_quantities import compute_l_radio_thermal_from_log_qh

    derived = state.derived
    log_nion = jnp.asarray(derived["log_nion"])
    return compute_l_radio_thermal_from_log_qh(log_nion)


def _l_nonthermal_fn(state, params):
    """Radio non-thermal synchrotron luminosity [erg/s/Hz]."""
    from tengri.utils.sed_quantities import compute_l_radio_thermal_from_log_qh

    derived = state.derived
    if "sed_radio" not in derived:
        return jnp.asarray(jnp.nan)

    L_radio = jnp.asarray(derived["sed_radio"])
    wave = state.wave
    l_1p4ghz = jnp.interp(WAVE_1P4GHZ_AA, wave, L_radio)

    log_nion = jnp.asarray(derived["log_nion"])
    l_thermal = compute_l_radio_thermal_from_log_qh(log_nion)
    return l_1p4ghz - l_thermal


def _q_ir_fn(state, params):
    """Radio-infrared correlation parameter [dimensionless]."""
    from tengri.utils.sed_quantities import compute_q_ir, derived_luminosity_lsun

    derived = state.derived
    if "sed_radio" not in derived:
        return jnp.asarray(jnp.nan)

    L_radio = jnp.asarray(derived["sed_radio"])
    wave = state.wave
    l_1p4ghz = jnp.interp(WAVE_1P4GHZ_AA, wave, L_radio)

    # Same seam as ``l_dust_absorbed``: the linear ``L_ir`` is ~3.6e43 erg/s and
    # is ``inf`` in float32, while q_IR is a dex ratio of order 2 (#1837).
    l_tir_lsun = derived_luminosity_lsun(derived, "L_ir", "log_L_ir")
    return compute_q_ir(l_tir_lsun, l_1p4ghz)


from tengri.forward.properties import Property, register_properties

_RADIO_PROPERTIES = {
    "l_1p4ghz": Property(
        units="erg/s/Hz",
        group="radio",
        doc="1.4 GHz radio flux",
        fn=_l_1p4ghz_fn,
    ),
    "l_thermal": Property(
        units="erg/s/Hz",
        group="radio",
        doc="Radio thermal (free-free) luminosity",
        fn=_l_thermal_fn,
    ),
    "l_nonthermal": Property(
        units="erg/s/Hz",
        group="radio",
        doc="Radio non-thermal synchrotron luminosity",
        fn=_l_nonthermal_fn,
    ),
    "q_ir": Property(
        units="",
        group="radio",
        doc="Radio-infrared correlation parameter",
        fn=_q_ir_fn,
    ),
}

register_properties("radio", _RADIO_PROPERTIES)

del Property, register_properties, _RADIO_PROPERTIES


# Register in the unified component dispatch table so build_components resolves
# the radio component via _resolve_registry_component (single dispatch, #845)
# instead of importing the class directly.
from tengri.components.sed_model_component import _REGISTRY

_REGISTRY["radio"] = RadioSEDComponent

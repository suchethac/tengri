# SPDX-License-Identifier: BSD-3-Clause
"""WG00AttenuationSEDComponent: Witt & Gordon (2000) screen attenuation (``dust_type=3``).

The live-pipeline SEDComponent for the WG00 Monte-Carlo radiative-transfer
attenuation curves (FSPS ``dust_type=3``). It is the WG00 analog of
:class:`tengri.components.dust.component.DustAttenuationSEDComponent`: a
single-screen transform that reads ``sed_intrinsic`` and writes
``sed_attenuated = sed_intrinsic * exp(-A(λ; τ_V))``.

Unlike a fixed ``k(λ)`` law scaled by ``τ_V``, the WG00 *curve shape* depends on
``τ_V`` (high-τ sightlines self-shield → grayer attenuation), so the full
``A(λ; τ_V)`` table is interpolated (triweight in ``τ_V``) and applied directly.
The structural choices: dust grain population (MW/SMC), large-scale geometry
(shell/cloudy/dusty), and local density (homogeneous/clumpy): are static
selectors carried on :class:`WG00AttenuationSEDComponentConfig`; the single
free parameter is ``dust_tau_v``.

Data source: Witt & Gordon 2000 (ApJ 528, 799), as reformatted and distributed
by FSPS (Conroy & Gunn 2010) in ``$SPS_HOME/dust/alldirty_{h,c}.dat``: the same
tables FSPS reads for ``dust_type=3``. Vendored into
``data/wg00_attenuation_grid.h5`` by ``scripts/build_wg00_grid.py``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, ClassVar

import jax.numpy as jnp

from tengri.components.dust._params import DEFAULT_DUST_ETA_BALANCE
from tengri.components.lyc import LYMAN_LIMIT_AA
from tengri.components.template_threading import TemplateThreading
from tengri.parameters.priors import Fixed
from tengri.protocols.component import (
    DerivedKey,
    ForwardState,
    ParamDeclaration,
    SEDComponentConfig,
    SEDComponentState,
)

__all__ = [
    "WG00AttenuationSEDComponent",
    "WG00AttenuationSEDComponentConfig",
]


@dataclass(frozen=True)
class WG00AttenuationSEDComponentConfig(SEDComponentConfig):
    """Frozen structural knobs for :class:`WG00AttenuationSEDComponent`.

    Attributes
    ----------
    name : str
        Diagnostic identifier. Default ``"wg00_attenuation"``.
    dust_curve : {"mw", "smc"}
        Underlying dust grain population. Default ``"mw"``.
    geometry : {"shell", "cloudy", "dusty"}
        Large-scale star-dust geometry. Default ``"shell"`` (foreground screen).
    structure : {"homogeneous", "clumpy"}
        Local density structure. Default ``"homogeneous"``.
    """

    name: str = "wg00_attenuation"
    dust_curve: str = "mw"
    geometry: str = "shell"
    structure: str = "homogeneous"
    #: Whether the caller declared ``dust_log_L_ir`` (total dust IR budget
    #: override, #2187-series), resolved from spec provenance by
    #: ``SEDModel._requested_dust_log_L_ir`` and frozen here the same way the
    #: two-component/single-component screens carry it. ``True`` makes
    #: :meth:`WG00AttenuationSEDComponent.apply` replace ``log_L_ir =
    #: log_L_absorbed + log10(dust_eta_balance)`` outright with
    #: ``params["dust_log_L_ir"] + LOG10_L_SUN``; ``False`` (default, including
    #: a component built directly with no spec to ask) keeps strict/relaxed
    #: energy balance unchanged. A static Python bool, not a traced value.
    log_l_ir_requested: bool = False
    #: FSPS/Prospector-parity toggle (#961, #2539 item 1): include the Lyman
    #: continuum in the energy-balance integral instead of the canonical
    #: LyC-masked ``L_absorbed`` (default; #922). Threaded from
    #: ``dust={'lyc_in_energy_balance': True}`` the same way
    #: ``DustAttenuationSEDComponentConfig.lyc_in_energy_balance`` /
    #: ``DustSEDComponentConfig.lyc_in_energy_balance`` are: WG00's absorbed-energy
    #: integral (:meth:`WG00AttenuationSEDComponent.apply`) calls the SAME
    #: :func:`tengri.forward.energy_balance.bolometric_absorbed_log10` with
    #: the SAME Lyman-edge switch point as ``single_component``, so there is one
    #: physical choice to thread, not a second convention to invent. Before
    #: this field existed the grammar accepted the key for ``dust_type=3``
    #: (wg00) but ``component_factory.py`` never passed it through: a silent
    #: no-op. Static, non-fittable.
    lyc_in_energy_balance: bool = False
    #: Whether the HII-region dust-heating credit (#2539 item 3) can ever be
    #: nonzero, resolved from spec provenance by
    #: ``SEDModel._fdust_credit_active`` and frozen here the same way
    #: :attr:`log_l_ir_requested` is: ``True`` when ``neb_fdust_frac`` is a
    #: FREE parameter or Fixed at a nonzero value, ``False`` when it is
    #: Fixed at exactly 0 or not declared at all (BakedIn backend, or no
    #: nebular component built). ``False`` makes :meth:`apply` skip forming
    #: ``energy_balance.log10_add_fdust_credit`` entirely via a static
    #: Python ``if`` -- the credit is structurally zero for every possible
    #: evaluation of this model, not a runtime ``where`` on a traced
    #: ``f_dust``. ``True`` (default, including a component built directly
    #: with no spec to ask) keeps the smooth combine, unchanged.
    fdust_credit_active: bool = True


@dataclass(frozen=True)
class WG00AttenuationSEDComponentState(SEDComponentState):
    """Cached WG00 interpolation closure.

    Attributes
    ----------
    wg00_fn : callable or None
        ``fn(wave, tau_v) -> A(λ)`` from
        :func:`tengri.components.dust.wg00.create_wg00_from_grid`, or ``None``
        if the vendored grid is unavailable (apply() then no-ops).
    """

    name: str = "wg00_attenuation"
    wg00_fn: Any | None = None


@dataclass(frozen=True)
class WG00AttenuationSEDComponent(TemplateThreading):
    r"""SEDComponent for Witt & Gordon (2000) screen attenuation (FSPS dust_type=3).

    Notes
    -----
    **JIT-compatible**: yes, :meth:`apply` is pure JAX once the grid closure is
    built; the structural selectors are resolved to static indices at
    construction.

    **Gradient-safe**: yes, ``dust_tau_v`` is interpolated with a C²-continuous
    triweight kernel.

    **Transforms**: writes ``sed_attenuated = sed_intrinsic * exp(-A(λ; τ_V))``
    and publishes ``L_ir`` / ``L_absorbed`` (frequency-space integral of the
    absorbed luminosity) for downstream dust-IR re-emission.

    The single-screen model is intentional (WG00 is a foreground/mixed screen on
    the integrated stellar SED, not an age-resolved two-component law).

    References
    ----------
    .. [1] A. N. Witt and K. D. Gordon, "Multiple Scattering in Clumpy Media.
       II. Galactic Environments," ApJ, 528, 799 (2000).
       https://doi.org/10.1086/308197
    """

    #: The component carries its SED as hat = L_nu / U in float32 (#1388).
    supports_sed_unit: ClassVar[bool] = True

    config: WG00AttenuationSEDComponentConfig = field(
        default_factory=WG00AttenuationSEDComponentConfig
    )
    name: str = "wg00_attenuation"
    parameter_prefix: str = "dust_"
    _state: WG00AttenuationSEDComponentState | None = None

    def citations(self) -> tuple[str, ...]:
        """WG00 attenuation cites Witt & Gordon (2000)."""
        return ("witt_gordon2000",)

    def declared_parameters(self) -> list[ParamDeclaration]:
        """Free parameters: ``dust_tau_v`` (V-band optical depth, 0.25–10)."""
        return [
            ParamDeclaration(
                "dust_tau_v",
                Fixed(1.0),
                "V-band optical depth (WG00 grid range 0.25–10) [dimensionless]",
            ),
        ]

    def outputs(self) -> tuple[DerivedKey, ...]:
        """Cross-component derived keys published by the WG00 screen."""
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
                "Dust-absorbed luminosity, LyC-masked; equals L_ir only under "
                "strict energy balance (dust_eta_balance == 1, no dust_log_L_ir "
                "override)",
            ),
            DerivedKey("log_L_ir", "dex", "log10(L_ir / (erg/s)); float32-safe form"),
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
                "log10(L_absorbed / (erg/s)); the ABSORBED energy budget, "
                "independent of dust_eta_balance and of any declared "
                "dust_log_L_ir override (#1837/#2187-series split). "
                "log_L_ir = log_L_absorbed + log10(dust_eta_balance) under "
                "strict/relaxed energy balance, or is replaced outright by a "
                "declared dust_log_L_ir; log_L_absorbed itself never moves.",
            ),
            DerivedKey("dust_attenuation_factor", "", "exp(-A(lambda; tau_v)) on pipeline grid"),
            DerivedKey("sed_dust_attenuated", "erg/s/Hz", "Attenuated stellar SED"),
            DerivedKey(
                "log_line_lums_attenuated",
                "dex",
                "log10 of dust-attenuated emission-line luminosities [erg/s] (#2541)",
            ),
        )

    def optional_inputs(self) -> tuple[DerivedKey, ...]:
        """Nebular and shock emission read opportunistically, for ordering only.

        Declaring ``sed_nebular`` an optional input makes the pipeline
        topological sort (ADR-0006) place the nebular component *before*
        this single screen, so the WG00 attenuation reddens the nebular
        continuum (folded into ``sed_intrinsic`` by the nebular component)
        together with the stellar light: matching bagpipes/FSPS/CIGALE.
        Without it the stable sort left dust *before* nebular, leaving the
        continuum unattenuated (the single-screen analog of the
        two-component bug fixed in #668). BakedIn backends publish zeros, so
        this is a no-op there; the screen acts on the summed
        ``sed_intrinsic`` and does not read the key directly. ``sed_shock``
        is declared for the same reason.
        """
        return (
            DerivedKey(
                "sed_nebular",
                "erg/s/Hz",
                "Nebular continuum folded into sed_intrinsic before the screen",
            ),
            DerivedKey(
                "sed_shock",
                "erg/s/Hz",
                "Shock emission folded into sed_intrinsic before the screen",
            ),
            DerivedKey(
                "log_L_lyc",
                "dex",
                "RAW (pre-fdust) LyC luminosity of the whole stellar population "
                "(#2539 item 3), combined with lyc_fdust below into log_L_absorbed "
                "unconditionally (not gated on lyc_in_energy_balance, which concerns only "
                "the screen's own LyC absorption); read via the sed_nebular edge "
                "above for ordering. Absent when sed_intrinsic was not yet "
                "populated when the nebular component ran.",
            ),
            DerivedKey(
                "lyc_fdust",
                "",
                "Absolute HII-region dust-absorption share (#2539 item 2/3), "
                "lyc_shares(neb_fesc, neb_fdust_frac)[1] (#2436), the "
                "cross-prefix analog of lyc_transmission; combined with "
                "log_L_lyc above via the smooth log10_add_fdust_credit. "
                "Absent/0.0 for BakedIn or at the neb_fdust_frac Fixed(0.0) "
                "default.",
            ),
        )

    def _build_curve_fn(self) -> Any | None:
        """Build (or reuse) the WG00 ``A(λ; τ_V)`` interpolation closure."""
        if self._state is not None and self._state.wg00_fn is not None:
            return self._state.wg00_fn
        from tengri.components.dust.wg00 import _find_wg00_grid, create_wg00_from_grid

        try:
            grid_path = _find_wg00_grid()
            return create_wg00_from_grid(
                grid_path,
                dust_curve=self.config.dust_curve,
                geometry=self.config.geometry,
                structure=self.config.structure,
            )
        except (FileNotFoundError, OSError, KeyError):
            return None

    def precompute(
        self,
        ssp_data: Any | None = None,
        wave_grid: jnp.ndarray | None = None,
        approx: Mapping[str, bool] | None = None,
        filters: tuple[tuple[jnp.ndarray, jnp.ndarray], ...] | None = None,
    ) -> WG00AttenuationSEDComponentState:
        """Load the WG00 grid closure into component state.

        Parameters
        ----------
        ssp_data, wave_grid, approx, filters
            Unused / Protocol-conformance arguments. The WG00 closure
            interpolates onto any target grid at apply() time.

        Returns
        -------
        WG00AttenuationSEDComponentState
            Holds the cached interpolation closure (``None`` if the grid is
            unavailable: apply() then passes the SED through unchanged).
        """
        del ssp_data, wave_grid, approx, filters
        return WG00AttenuationSEDComponentState(name=self.name, wg00_fn=self._build_curve_fn())

    def apply(
        self,
        state: ForwardState,
        params: Mapping[str, jnp.ndarray],
        ssp_data: Any | None = None,
        template_data: Any | None = None,
        ztable_data: Any | None = None,
    ) -> ForwardState:
        r"""Apply WG00 screen attenuation to ``state.sed_intrinsic``.

        Parameters
        ----------
        state : ForwardState
            Must carry rest-frame ``wave``. No-op if ``sed_intrinsic`` is
            ``None`` or the WG00 grid is unavailable.
        params : mapping
            Receives ``dust_tau_v``.

        Returns
        -------
        ForwardState
            New state with ``sed_attenuated`` populated and ``L_ir`` /
            ``L_absorbed`` / ``dust_attenuation_factor`` published.
        """
        del template_data, ssp_data
        if state.sed_intrinsic is None:
            return state

        wg00_fn = self._state.wg00_fn if self._state is not None else None
        if wg00_fn is None:
            wg00_fn = self._build_curve_fn()
        if wg00_fn is None:
            # Grid unavailable: transparent pass-through (documented).
            return state

        tau_v = jnp.asarray(params["dust_tau_v"])
        a_lambda = wg00_fn(state.wave, tau_v)
        attenuation = jnp.exp(-a_lambda)
        attenuated = state.sed_intrinsic * attenuation

        # Energy balance: L_ir = ∫ (L_nu_intrinsic − L_nu_attenuated) dν,
        # LyC-masked (the ionizing side of the Lyman edge ionizes H, it does
        # not heat dust: #922), unless lyc_in_energy_balance opts into the
        # FSPS/Prospector convention (#2539 item 1): None disables the mask
        # so all absorbed energy heats dust, the same expression
        # DustAttenuationSEDComponent/DustSEDComponent use, so every dust
        # model agrees on which convention is active.
        from tengri.forward.energy_balance import (
            bolometric_absorbed_log10,
            warn_if_corrupt,
        )
        from tengri.utils.physics_constants import C_AA
        from tengri.utils.scale import ZERO_PEAK_PER_LUMINOSITY, apply_log10_scale, pow10

        nu = C_AA / state.wave
        _eb_cutoff = None if self.config.lyc_in_energy_balance else LYMAN_LIMIT_AA
        # Log-space integral: ~1e43 erg/s is outside float32 (#1206).
        log_l_absorbed, _ = bolometric_absorbed_log10(
            state.sed_intrinsic,
            attenuated,
            nu,
            wave=state.wave,
            lyman_cutoff_aa=_eb_cutoff,
            sed_unit_log10=state.sed_unit_log10,
        )

        # Add Lyman-continuum energy absorbed by dust in HII regions (#2539).
        # The absolute f_dust share (lyc_shares(neb_fesc, neb_fdust_frac)[1],
        # #2436) assigns a fraction of LyC photons to dust heating;
        # NebularSEDComponent publishes the RAW (pre-fdust) LyC luminosity as
        # log_L_lyc and that absolute share as lyc_fdust (#2539 item 3),
        # combined here with the smooth (log1p) log10_add_fdust_credit -- see
        # that function's docstring for why log10_add-ing the already
        # fdust-multiplied form has a gradient defect at fdust == 0. This
        # energy enters the dust IR budget unconditionally (not gated on
        # lyc_in_energy_balance). Static elision (#2539 last FLOP guard): when
        # fdust_credit_active is False (neb_fdust_frac Fixed at exactly 0,
        # or not declared at all), the credit is structurally zero for
        # every evaluation of this model, so skip forming it at all rather
        # than computing a smooth combine that always evaluates to the
        # unchanged log_l_absorbed. A static Python bool, not a runtime
        # where on the traced value of f_dust.
        # The credit exists only where a photoionized nebular backend published
        # both its HII-dust share ``lyc_fdust`` and the LyC luminosity it applies to.
        if self.config.fdust_credit_active:
            _log_l_lyc = state.derived.get("log_L_lyc")
            _f_dust = state.derived.get("lyc_fdust")
            if _log_l_lyc is not None and _f_dust is not None:
                from tengri.forward.energy_balance import log10_add_fdust_credit

                log_l_absorbed = log10_add_fdust_credit(
                    log_l_absorbed, _log_l_lyc, jnp.asarray(_f_dust)
                )

        warn_if_corrupt(log_l_absorbed, component="wg00")
        if self.config.log_l_ir_requested:
            # Total dust IR budget override (#2187-series): a STATIC branch
            # (see ``WG00AttenuationSEDComponentConfig.log_l_ir_requested``),
            # so both branches stay JIT-clean; only the traced value of
            # ``dust_log_L_ir`` is fittable. ``dust_eta_balance`` is inert
            # here by construction -- ``SEDModel`` raises at build time if it
            # is freed or user-Fixed away from 1.0 alongside a declared
            # override (see ``_validate_dust_log_l_ir_override``).
            from tengri.utils.sed_quantities import LOG10_L_SUN

            log_l_ir = jnp.asarray(params["dust_log_L_ir"]) + LOG10_L_SUN
            log_l_ir_offset = log_l_ir
            l_ir_factor = jnp.asarray(1.0)
        else:
            # dust_eta_balance: L_IR = eta * L_absorbed. Same log-space
            # treatment as component.py/two_component.py, so the parameter
            # means one thing regardless of which dust_attenuation type is
            # selected. eta<=0 has no re-emitted energy at all (-inf in log
            # space, 0.0 linear), matching the jnp.maximum(..., 0.0) clip the
            # linear form carries. Default eta=1.0 makes jnp.log10(1.0) == 0,
            # so L_ir reproduces L_absorbed bit-for-bit -- this wiring changes
            # no existing default SED.
            eta_balance = jnp.asarray(params.get("dust_eta_balance", DEFAULT_DUST_ETA_BALANCE))
            eta_positive = eta_balance > 0
            log_l_ir = jnp.where(
                eta_positive,
                log_l_absorbed + jnp.log10(jnp.where(eta_positive, eta_balance, 1.0)),
                -jnp.inf,
            )
            log_l_ir_offset = log_l_absorbed
            l_ir_factor = jnp.where(eta_balance < 0.0, 0.0, eta_balance)
        l_ir = apply_log10_scale(l_ir_factor, log_l_ir_offset, zero_peak=ZERO_PEAK_PER_LUMINOSITY)
        l_absorbed = pow10(log_l_absorbed)

        derived_overrides = dict(
            dust_attenuation_factor=attenuation,
            dust_diff_transmission=attenuation,
            L_ir=l_ir,
            L_absorbed=l_absorbed,
            log_L_ir=log_l_ir,
            log_L_ir_offset=log_l_ir_offset,
            L_ir_factor=l_ir_factor,
            log_L_absorbed=log_l_absorbed,
        )
        # The nebular light and the shock light are republished through the same screen as
        # the total, as the single-screen component does: the exact band projection reads the
        # lines through the node-by-node ratio of these to their intrinsic forms (#4255).
        _sed_neb = state.derived.get("sed_nebular")
        stellar_attenuated = attenuated
        if _sed_neb is not None:
            derived_overrides["sed_nebular"] = jnp.asarray(_sed_neb) * attenuation
            derived_overrides["sed_nebular_screen"] = attenuation
            stellar_attenuated = stellar_attenuated - derived_overrides["sed_nebular"]
        _sed_shock = state.derived.get("sed_shock")
        if _sed_shock is not None:
            derived_overrides["sed_shock_attenuated"] = jnp.asarray(_sed_shock) * attenuation
            derived_overrides["sed_shock_screen"] = attenuation
            stellar_attenuated = stellar_attenuated - derived_overrides["sed_shock_attenuated"]
        # The gas light has its own keys, so the published parts add up to the total.
        derived_overrides["sed_dust_attenuated"] = stellar_attenuated
        # Attenuate line catalog if present in state (#2541).
        _line_waves = state.derived.get("line_waves")
        _log_line_lums = state.derived.get("log_line_lums")
        if _line_waves is not None and _log_line_lums is not None:
            log_line_lums_attenuated = self.attenuate_line_catalog(
                params, _line_waves, _log_line_lums
            )
            derived_overrides["log_line_lums_attenuated"] = log_line_lums_attenuated
        return state.with_(
            sed_intrinsic=attenuated,
            sed_attenuated=attenuated,
            derived=state.derived.with_(**derived_overrides),
        )

    def attenuate_line_catalog(
        self,
        params: Mapping[str, jnp.ndarray],
        line_wave: jnp.ndarray,
        log_line_lums: jnp.ndarray,
    ) -> jnp.ndarray:
        """THE single source of the WG00 line attenuation (#2541).

        Reuses the WG00 interpolation closure evaluated at the line wavelengths,
        using the identical transmission calculation as :meth:`apply`: same
        structural selectors, same ``τ_V`` interpolation, so the line and
        continuum are attenuated by the same function evaluated at their
        respective wavelengths. A caller with no
        :class:`~tengri.protocols.component.ForwardState` (the no-state
        fallback in ``SEDModel._attenuate_line_catalog``, used on the #950
        ``enable_fast_nebular()`` grid path) gets exactly the ``τ_V`` and
        closure the live forward pass calls for its continuum, since both
        call this same method.

        Parameters
        ----------
        params : mapping
            Receives ``dust_tau_v`` (required).
        line_wave : ndarray, shape (n_lines,)
            Rest-frame line wavelengths [Å].
        log_line_lums : ndarray, shape (n_lines,)
            log10 of the INTRINSIC line luminosities [dex, erg/s]. The log
            form, never the linear one, which overflows float32 at typical
            line luminosities (#1206/#1837).

        Returns
        -------
        ndarray, shape (n_lines,)
            log10 of the ATTENUATED line luminosities [dex, erg/s].

        Notes
        -----
        **JIT-compatible**: yes, pure ``jnp`` plus the grid closure.
        """
        wg00_fn = self._state.wg00_fn if self._state is not None else None
        if wg00_fn is None:
            wg00_fn = self._build_curve_fn()
        if wg00_fn is None:
            # Grid unavailable: return unattenuated lines (consistent with apply()).
            return jnp.asarray(log_line_lums)
        tau_v = jnp.asarray(params["dust_tau_v"])
        a_lambda = wg00_fn(jnp.asarray(line_wave), tau_v)
        log10_e = 1.0 / jnp.log(10.0)
        return jnp.asarray(log_line_lums) - a_lambda * log10_e


# Register in the unified component dispatch table so the grammar type
# ``dust_attenuation={'type': 'wg00'}`` resolves via _resolve_registry_component
# (the single dispatch seam), not a hardcoded class in build_components (#844).
from tengri.components.sed_model_component import _REGISTRY

_REGISTRY["wg00"] = WG00AttenuationSEDComponent

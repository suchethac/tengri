# SPDX-License-Identifier: BSD-3-Clause
"""DustAttenuationSEDComponent: screen-style dust attenuation as a SEDComponent.

The first SED component in the pipeline that **transforms** the SED rather than
adding to it: reads ``sed_intrinsic``, writes ``sed_attenuated``.

Scope (intentionally small)
---------------------------
Wraps a *single-component screen* attenuation law: picked at construction
time from the catalog in :mod:`tengri.components.dust.attenuation`
(default: Calzetti+2000). For two-component (birth-cloud + diffuse ISM)
attenuation that needs the per-age stellar luminosity grid, see the
sibling :class:`DustSEDComponent` in
:mod:`tengri.components.dust.two_component`.

Cross-component reads
---------------------

- ``sed_intrinsic`` (erg/s/Hz): produced by upstream emitters (stellar +
  AGN + radio + X-ray etc.). If ``None`` this adapter is a no-op.

"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Any, ClassVar

import jax.numpy as jnp

from tengri.components.dust._params import DEFAULT_DUST_ETA_BALANCE
from tengri.components.dust.attenuation import calzetti, resolve_dust_law
from tengri.components.dust.laws._registry import select_law_kwargs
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

__all__ = ["DustAttenuationSEDComponent", "DustAttenuationSEDComponentConfig"]


@dataclass(frozen=True, kw_only=True)
class DustAttenuationSEDComponentConfig(SEDComponentConfig):
    r"""Frozen knobs for :class:`DustAttenuationSEDComponent`.

    Attributes
    ----------
    law : str
        Attenuation law name resolved by
        :func:`tengri.components.dust.attenuation.resolve_dust_law`.
        Examples: ``"calzetti"``, ``"cardelli"``, ``"smc"``, ``"lmc"``,
        ``"prevot_smc"``, ``"li08"``, etc. Default ``"calzetti"``. This
        default is a low-level construction convenience only (component
        tests that build ``DustAttenuationSEDComponent()`` directly to
        exercise pipeline mechanics, not curve choice); the public grammar
        (``SEDModel.build`` / ``Parameters``) always resolves and passes
        ``law`` explicitly before reaching this dataclass, so it never
        observes this default.
    name : str
        Diagnostic identifier. Default ``"dust_attenuation"``.

    Notes
    -----
    The law is resolved eagerly into a callable ``k(λ)`` at construction
    time so :meth:`apply` does not perform a registry lookup inside the
    JIT scope.
    """

    law: str = "calzetti"
    name: str = "dust_attenuation"
    lyman_cutoff_aa: float = 0.0
    """Lyman clip applied to the attenuation curve, mirroring two_component."""
    lyc_in_energy_balance: bool = False
    """FSPS-parity toggle (#961), mirroring ``DustSEDComponentConfig``.

    ``False`` applies the canonical LyC mask to the energy-balance integral --
    ionizing photons ionize H rather than heat dust (#922). ``True`` keeps the
    LyC in, so all absorbed energy heats dust.

    The toggle has to reach BOTH the exact integral in :meth:`apply` and the
    build-time LUT, because they must integrate the same thing: a LUT baked
    with one choice and a runtime using the other disagreed by 2e-2 to 1e-1 in
    photometry, and at a LUT node -- where interpolation is exact -- by 2e3.
    """
    live_shape_params: frozenset[str] = frozenset()
    r"""Shape parameters somebody actually asked for, resolved at build time.

    The screen used to call its law with no arguments at all, so every law
    shape parameter was unreachable and unfittable (#1808). Passing the spec's
    values unconditionally is not the fix: the spec declares ONE shared
    ``dust_delta`` / ``dust_bump_strength``, both ``Fixed(0.0)``, while each law
    carries its paper's value in its own signature: ``kriek_conroy``
    ``dust_bump_strength = 1.0``, ``narayanan_z`` ``dust_delta = -0.2``.
    Overriding those collapses three distinct published laws onto one curve
    (measured).

    So only parameters with a provenance of ``user_fixed`` / ``user_prior`` /
    ``user_free`` / ``wildcard_free`` land here; ``registry_default`` and
    ``wildcard_fixed`` do not, and for those the law's own default stands.
    ``SEDModel._build_component_chain`` computes the set: it has the spec, and
    deciding once at build time keeps this a static Python branch rather than a
    comparison against a traced value inside ``apply()``.
    """

    log_l_ir_requested: bool = False
    r"""Whether the caller declared ``dust_log_L_ir`` (total dust IR budget
    override, #2187-series), resolved from spec provenance by
    ``SEDModel._requested_dust_log_L_ir`` and frozen here the same way
    :attr:`live_shape_params` is. ``True`` makes :meth:`DustAttenuationSEDComponent.apply`
    replace ``log_L_ir = log_L_absorbed + log10(dust_eta_balance)`` outright with
    ``params["dust_log_L_ir"] + LOG10_L_SUN``; ``False`` (default, including a
    component built directly with no spec to ask) keeps strict/relaxed energy
    balance unchanged. A static Python bool, not a traced value.
    """

    fdust_credit_active: bool = True
    r"""Whether the HII-region dust-heating credit (#2539 item 3) can ever be
    nonzero, resolved from spec provenance by
    ``SEDModel._fdust_credit_active`` and frozen here the same way
    :attr:`log_l_ir_requested` is. ``True`` when ``neb_fdust_frac`` is a FREE
    parameter or Fixed at a nonzero value; ``False`` when it is Fixed at
    exactly 0 or not declared at all (BakedIn backend, or no nebular
    component built). ``False`` makes :meth:`DustAttenuationSEDComponent.apply`
    skip forming ``energy_balance.log10_add_fdust_credit`` entirely via a
    static Python ``if`` -- the credit is structurally zero for every
    possible evaluation of this model, not a runtime ``where`` on a traced
    ``f_dust``. ``True`` (default, including a component built directly with
    no spec to ask) keeps the smooth combine, unchanged.
    """


@dataclass(frozen=True)
class DustAttenuationSEDComponentState(SEDComponentState):
    r"""Cached attenuation curve evaluated on the pipeline wave grid.

    Attributes
    ----------
    k_lambda : jnp.ndarray, shape (n_wave,) | None
        Pre-evaluated normalized attenuation curve k(λ) (with k(5500 Å) = 1).
        ``None`` until :meth:`DustAttenuationSEDComponent.precompute` runs.
    """

    name: str = "dust_attenuation"
    k_lambda: jnp.ndarray | None = None


@dataclass(frozen=True)
class DustAttenuationSEDComponent(TemplateThreading):
    r"""SEDComponent adapter for a single-component screen attenuation law.

    Notes
    -----
    **JIT-compatible**: yes, :meth:`apply` is pure JAX once the
    attenuation curve is precomputed.
    **Transforms**: writes ``sed_attenuated = sed_intrinsic * exp(-tau_v * k(λ))``.
    Reads ``state.sed_intrinsic`` and is a no-op if it is ``None``.

    The single-component model is intentional; see module docstring.
    Two-component (Charlot & Fall 2000) attenuation will be a separate
    adapter once the stellar component publishes per-age luminosities.
    """

    #: The component carries its SED as hat = L_nu / U in float32 (#1388).
    supports_sed_unit: ClassVar[bool] = True

    config: DustAttenuationSEDComponentConfig = field(
        default_factory=DustAttenuationSEDComponentConfig
    )
    name: str = "dust_attenuation"
    parameter_prefix: str = "dust_"
    _state: DustAttenuationSEDComponentState | None = None
    nebular_from_grid: bool = False
    #: Optical-depth nodes ``(tau_a, tau_b)`` of the grid's energy-balance channel,
    #: as tuples of floats; set with ``nebular_from_grid``.
    nebular_eb_tau_grids: tuple | None = None
    exact_nebular_energy_balance: bool = False

    def materialized(self) -> DustAttenuationSEDComponent:
        """Return a copy with nebular_from_grid reset to False for full-state exact path."""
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

    def nebular_screen_transmission(
        self,
        params: Mapping[str, jnp.ndarray],
        wavelength: jnp.ndarray,
    ) -> jnp.ndarray:
        """Dust transmission at arbitrary rest wavelengths: exp(-dust_tau_v * k(lambda))."""
        curve = self._curve(params)
        tau_v = jnp.asarray(params["dust_tau_v"])
        return jnp.exp(-tau_v * curve(jnp.asarray(wavelength)))

    def citations(self) -> tuple[str, ...]:
        """Attenuation-law citations (Calzetti, Cardelli, SMC, …) are
        config-driven via
        :data:`tengri.citations.associations.DUST_LAW_CITATIONS`."""
        return ()

    def declared_parameters(self) -> list[ParamDeclaration]:
        r"""Free parameters this component owns.

        Returns ``dust_tau_v`` only: the law shape is fixed by
        :attr:`config.law` and is not a free parameter (changing the
        attenuation law mid-fit would require re-precomputing).
        """
        return [
            ParamDeclaration(
                "dust_tau_v",
                Fixed(0.3),
                "V-band optical depth at 5500 Å [dimensionless]",
            ),
        ]

    def outputs(self) -> tuple[DerivedKey, ...]:
        """Cross-component derived keys this dust component publishes.

        See :func:`tengri.forward.orchestrator.validate_pipeline`.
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
            DerivedKey(
                "dust_attenuation_factor",
                "",
                "exp(-tau_v * k(lambda)) on pipeline wave grid",
            ),
            DerivedKey("sed_dust_attenuated", "erg/s/Hz", "Attenuated stellar SED"),
            DerivedKey(
                "log_line_lums_attenuated",
                "dex",
                "log10 of the discrete line catalog after this screen; absent when no "
                "photoionized backend published one (#1867)",
            ),
        )

    def optional_inputs(self) -> tuple[DerivedKey, ...]:
        """Nebular continuum read opportunistically, for ordering only.

        Declaring ``sed_nebular`` an optional input makes the pipeline
        topological sort (ADR-0006) place the nebular component *before*
        this single screen. The nebular component folds its continuum into
        ``sed_intrinsic``; running first means the screen reddens the
        nebular continuum together with the stellar light: the single law
        attenuates HII-region emission by the same curve as the stars,
        matching bagpipes/FSPS/CIGALE. Without this declaration the stable
        sort kept dust *before* nebular, leaving the continuum unattenuated
        (the single-screen analog of the two-component bug fixed in #668).

        BakedIn (template-mode) backends publish no ``sed_nebular`` at all
        (#3868; the emission is already in the SSP grid), so this is a no-op
        there. The screen acts on
        the already-summed ``sed_intrinsic``; it also reads ``sed_nebular``
        together with ``nebular_phot_lnu_precomp`` to publish the reddened
        nebular continuum integrated through each observed and rest-frame band
        (``nebular_phot_lnu_attenuated_precomp`` and
        ``nebular_restband_lnu_attenuated_precomp``), so the photometry
        projectors apply the screen where the emission is.

        ``sed_shock`` is declared for the same two reasons: the shock component
        must run before the screen for its light to be reddened and to heat the
        dust, and :meth:`apply` reads it for the band integrals.

        ``line_waves`` / ``line_lums`` ARE read directly: :meth:`apply`
        reddens the discrete catalog and publishes ``line_lums_attenuated``
        (#1867). The ``sed_nebular`` edge already sequences nebular first, so
        declaring them adds no new constraint: they are declared because
        ADR-0009 says a component states what it reads. An undeclared read
        works until someone reorders the pipeline, and then fails silently.

        When ``nebular_from_grid`` is True, the nebular continuum is read from
        the per-Q_H grid channels instead of the full SED.
        """
        lyc_keys = (
            DerivedKey(
                "log_L_lyc",
                "dex",
                "RAW (pre-fdust) LyC luminosity of the whole stellar population "
                "(#2539 item 3), combined with lyc_fdust below into log_L_absorbed "
                "unconditionally (not gated on lyc_in_energy_balance, which concerns only "
                "the screen's own LyC absorption); read via the sed_nebular/per-Q_H-grid "
                "edge above for ordering. Absent when sed_intrinsic was not yet "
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
        sed_shock = DerivedKey(
            "sed_shock",
            "erg/s/Hz",
            "Shock emission folded into sed_intrinsic before the screen",
        )
        sed_nebular = DerivedKey(
            "sed_nebular",
            "erg/s/Hz",
            "Nebular continuum folded into sed_intrinsic before the screen",
        )
        if self.nebular_from_grid:
            return (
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
                sed_shock,
                *lyc_keys,
            )
        else:
            return (
                sed_nebular,
                DerivedKey(
                    "nebular_phot_lnu_precomp",
                    "erg/s/Hz",
                    "Nebular band-integrated flux at filter effective wavelengths; "
                    "screened by this component at the emission wavelengths and published "
                    "as nebular_phot_lnu_attenuated_precomp",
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
                sed_shock,
                *lyc_keys,
            )

    def _curve(self, params: Mapping[str, jnp.ndarray]):
        r"""``k(lambda)`` for the selected law, with requested shape parameters.

        Returns ONE bound callable for the whole of :meth:`apply`. The screen
        evaluates its curve at six places: the SED, the filter LUT, that LUT's
        finite-difference slope, the sub-band quadrature, the rest band and the
        spectroscopy pixels: and every one must use the same curve with the
        same parameters. Six independent call sites are six chances for one to
        keep the old behavior and put two different screens in one model.
        """
        from tengri.components.dust._apply import _TWO_COMPONENT_LAW_PARAMS

        law_fn = calzetti if self.config.law == "calzetti" else resolve_dust_law(self.config.law)
        live = self.config.live_shape_params
        if not live:
            return law_fn

        tabled = {flat for _, flat, _ in _TWO_COMPONENT_LAW_PARAMS}
        kwargs: dict[str, jnp.ndarray] = {
            law_kw: jnp.asarray(params[flat])
            for law_kw, flat, _ in _TWO_COMPONENT_LAW_PARAMS
            if flat in live and flat in params
        }
        # Shape parameters a law names directly rather than through the shared
        # table (``dust_bump_x0`` and friends).
        for flat in live - tabled:
            if flat in params:
                kwargs[flat] = jnp.asarray(params[flat])
        # ``live`` is the union over every law slot in play, so on a model whose
        # screens carry different laws it can hold a keyword THIS law does not
        # declare. The laws no longer absorb one in a ``**kwargs`` catch-all
        # (#2185), so narrow before binding.
        kwargs = select_law_kwargs(law_fn, kwargs)
        if not kwargs:
            return law_fn

        def _bound(wave: jnp.ndarray) -> jnp.ndarray:
            return law_fn(wave, **kwargs)

        return _bound

    def attenuate_line_catalog(
        self,
        params: Mapping[str, jnp.ndarray],
        line_wave: jnp.ndarray,
        log_line_lums: jnp.ndarray,
    ) -> jnp.ndarray:
        """THE single source of the single-screen line attenuation (#1867, #2223).

        Reuses :meth:`_curve`, evaluated at the line wavelengths, never the
        cached ``k_lambda`` (bound to the pipeline wave grid, not the line
        wavelengths). A caller with no
        :class:`~tengri.protocols.component.ForwardState` (the no-state
        fallback in ``SEDModel._attenuate_line_catalog``, used when
        ``dust_model`` is off/wg00 or on the #950 ``enable_fast_nebular()``
        grid path) gets exactly the shape parameters :meth:`apply` would have
        given it, since both call this same method.

        Parameters
        ----------
        params : mapping
            Receives ``dust_tau_v`` (required) plus the bare ``redshift``,
            which :meth:`_curve` forwards to a law that declares it.
        line_wave : ndarray, shape (n_lines,)
            Rest-frame line wavelengths [Å].
        log_line_lums : ndarray, shape (n_lines,)
            log10 of the INTRINSIC line luminosities [dex, erg/s]. The log
            form, never the linear one, which overflows float32 at typical
            line luminosities (#1534/#1837).

        Returns
        -------
        ndarray, shape (n_lines,)
            log10 of the ATTENUATED line luminosities [dex, erg/s].

        Notes
        -----
        **JIT-compatible**: yes, pure ``jnp`` plus a build-time registry
        lookup inside :meth:`_curve`.
        """
        curve = self._curve(params)
        tau_v = jnp.asarray(params["dust_tau_v"])
        log10_e = 1.0 / jnp.log(10.0)
        return jnp.asarray(log_line_lums) - tau_v * curve(jnp.asarray(line_wave)) * log10_e

    def precompute(
        self,
        ssp_data: Any | None = None,
        wave_grid: jnp.ndarray | None = None,
        approx: Mapping[str, bool] | None = None,
        filters: tuple[tuple[jnp.ndarray, jnp.ndarray], ...] | None = None,
    ) -> DustAttenuationSEDComponentState:
        r"""Evaluate the attenuation curve k(λ) on the pipeline wave grid.

        Parameters
        ----------
        ssp_data : object | None
            Unused (this adapter does not depend on SSP data). Kept in
            the signature to match the :class:`SEDComponent` Protocol.
        wave_grid : jnp.ndarray, shape (n_wave,) | None
            Rest-frame wavelength grid in Å. Required.

        Returns
        -------
        DustAttenuationSEDComponentState
            Holds the cached k(λ) tensor.
        """
        del ssp_data, filters
        if wave_grid is None:
            # Permissive path: contract tests call precompute() with no
            # args. Return an unprimed state; apply() will compute
            # k(λ) lazily on first call.
            return DustAttenuationSEDComponentState(name=self.name, k_lambda=None)
        if self.config.live_shape_params:
            # A curve cached here is frozen before any parameter value exists,
            # and apply() prefers the cached array: which is what made the
            # requested shape parameters unreachable (#1808). When somebody has
            # asked for one, leave the state unprimed and let apply() build the
            # curve from params. Laws with nothing requested (calzetti and the
            # parameter-free curves: the default and common case) keep the
            # cache and the fast path unchanged.
            return DustAttenuationSEDComponentState(name=self.name, k_lambda=None)
        if self.config.law == "calzetti":
            # Avoid a registry lookup on the most common path.
            k = calzetti(wave_grid)
        else:
            law_fn = resolve_dust_law(self.config.law)
            k = law_fn(wave_grid)
        return DustAttenuationSEDComponentState(name=self.name, k_lambda=k)

    def _nebular_grid_absorbed(self, state, tau_a, tau_b):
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
            weights=jnp.ones((1,)),  # one screen, one channel
        )

    def apply(
        self,
        state: ForwardState,
        params: Mapping[str, jnp.ndarray],
        ssp_data: Any | None = None,
        template_data: Any | None = None,
        ztable_data: Any | None = None,
    ) -> ForwardState:
        r"""Apply screen attenuation to ``state.sed_intrinsic``.

        Parameters
        ----------
        state : ForwardState
            Must carry rest-frame ``wave``. If ``sed_intrinsic`` is
            ``None`` this method is a no-op (returns the input
            unchanged).
        params : mapping
            Receives ``dust_*`` keys plus the bare ``redshift``, which
            :meth:`_curve` forwards to a law that declares it (``narayanan_z``
            is the one that does, #2199) and withholds from every law that does
            not.

        Returns
        -------
        ForwardState
            New state with ``sed_attenuated`` populated.

        Notes
        -----
        Computes :math:`k(\lambda)` lazily inside :meth:`apply` if
        :meth:`precompute` was not called: this keeps the adapter
        usable in tests that drive components directly without an
        orchestrator that schedules precompute.
        """
        if state.sed_intrinsic is None:
            return state

        # One curve for the whole method; see :meth:`_curve`.
        curve = self._curve(params)
        if self._state is not None and self._state.k_lambda is not None:
            k = self._state.k_lambda
        else:
            k = curve(state.wave)

        tau_v = jnp.asarray(params["dust_tau_v"])
        attenuation = jnp.exp(-tau_v * k)
        attenuated = state.sed_intrinsic * attenuation

        # Energy balance: integrate the absorbed luminosity in frequency
        # space and publish for downstream consumers (dust emission components
        # re-emit it; RadioSEDComponent uses it to set the SF radio
        # amplitude via the FIR-radio correlation). LyC photons ionize H
        # rather than heat dust, so the canonical integral excludes the
        # ionizing side of the Lyman edge (#922; edge at LYMAN_LIMIT_AA,
        # one Lyman edge -- ``tengri.components.lyc``).
        from tengri.forward.energy_balance import (
            bolometric_absorbed_log10,
            warn_if_corrupt,
        )
        from tengri.utils.physics_constants import C_AA
        from tengri.utils.scale import (
            ZERO_PEAK_PER_LUMINOSITY,
            apply_log10_scale,
            log10_add,
            log10_add_signed,
            pow10,
        )

        nu = C_AA / state.wave  # Hz
        # Absorbed luminosities are ~1e43 erg/s (outside float32) so the
        # integral is done in log space and the linear form derived from it
        # (#1206). The sign follows L_nu_intr - L_nu_att; the energy is |L|.

        # Try to use the energy-balance LUT (fast path) if available.
        # The LUT was built with the stellar SED only; for single-component
        # models without a nebular component (the canonical case), it captures
        # the full absorption.
        _sed_shock = state.derived.get("sed_shock")
        eb_lut = None
        if isinstance(template_data, dict):
            _dir = template_data.get("dust_ir")
            if isinstance(_dir, dict):
                eb_lut = _dir.get("energy_balance_lut")

        jw = state.derived.get("met_exact_joint")
        log_mass_scale = state.derived.get("log_stellar_mass_scale")
        # FSPS-parity toggle (#961), the same expression DustSEDComponent uses:
        # None disables the canonical LyC mask so all absorbed energy heats
        # dust. The fast-path LUT bakes the same choice at build time
        # (sed_model passes config.lyc_in_energy_balance), so the two agree either way.
        _eb_cutoff = None if self.config.lyc_in_energy_balance else LYMAN_LIMIT_AA

        if eb_lut is not None and jw is not None and log_mass_scale is not None:
            # Fast path: use precomputed LUT with degenerate two-component mapping.
            # Single-screen tau_v maps to tau_diff; tau_bc is pinned at 0.0.
            from tengri.components.dust.energy_balance_precompute import (
                collapse_lut_alpha,
                lut_l_absorbed_stellar_log10,
                read_lut_met,
            )

            # A table built from a 4D [alpha/Fe] grid collapses its alpha axis at the
            # stellar component's bracket (absent on a 3D grid), before the contraction.
            _alpha_ia = state.derived.get("stellar_alpha_bracket_index")
            if _alpha_ia is not None:
                eb_lut = collapse_lut_alpha(
                    eb_lut, _alpha_ia, state.derived["stellar_alpha_bracket_fraction"]
                )

            eb_lut, jw = read_lut_met(
                eb_lut, jw, state.derived["met_exact_z"], state.derived["met_exact_lgmet"]
            )
            log_stellar, sign_stellar = lut_l_absorbed_stellar_log10(
                eb_lut,
                jnp.asarray(jw),
                jnp.asarray(log_mass_scale),
                jnp.asarray(0.0),  # tau_bc = 0.0 (degenerate)
                jnp.asarray(params["dust_tau_v"]),  # tau_diff = tau_v
                redshift=params.get("redshift")
                if getattr(eb_lut, "ln1pz", None) is not None
                else None,
            )

            # The nebular continuum is absorbed by the SAME screen, so its
            # contribution is added rather than dropped. The LUT term covers
            # the stellar light only -- it is built from the SSP cube -- and
            # assigning all absorption to it loses whatever the nebular
            # backend emits: measured 7.7e-2 relative photometry error AT a
            # LUT node (where interpolation is exact) for single_component
            # with a Cue backend, which is the shape configurations II and V
            # of the paper grid use.
            #
            # This mirrors DustSEDComponent, which integrates its nebular term
            # separately and combines in the log domain. Unlike the
            # two-component case there is only one screen here, so the same
            # ``attenuation`` applies to both terms and no second curve is
            # needed. ``log10_add`` carries each integral's own sign rather
            # than inventing one for a partial sum.
            #
            # BakedIn (template mode) publishes no ``sed_nebular`` at all
            # (#3868), so the absent-key branch below skips the integral.
            _sed_neb = state.derived.get("sed_nebular")
            if self.nebular_from_grid and not self.exact_nebular_energy_balance:
                log_neb, sign_neb = self._nebular_grid_absorbed(
                    state, jnp.asarray(0.0), jnp.asarray(params["dust_tau_v"])
                )
                log_l_absorbed, sign_absorbed = log10_add_signed(
                    log_stellar, log_neb, sign_a=sign_stellar, sign_b=sign_neb
                )
            elif _sed_neb is None:
                log_l_absorbed, sign_absorbed = log_stellar, sign_stellar
            else:
                sed_neb = jnp.asarray(_sed_neb)
                log_neb, sign_neb = bolometric_absorbed_log10(
                    sed_neb,
                    sed_neb * attenuation,
                    nu,
                    wave=state.wave,
                    lyman_cutoff_aa=_eb_cutoff,
                    sed_unit_log10=state.sed_unit_log10,
                )
                log_l_absorbed, sign_absorbed = log10_add_signed(
                    log_stellar, log_neb, sign_a=sign_stellar, sign_b=sign_neb
                )
            # The table holds stellar light only, so the shock's share is added too.
            if _sed_shock is not None:
                log_shock, sign_shock = bolometric_absorbed_log10(
                    _sed_shock,
                    _sed_shock * attenuation,
                    nu,
                    wave=state.wave,
                    lyman_cutoff_aa=_eb_cutoff,
                    sed_unit_log10=state.sed_unit_log10,
                )
                log_l_absorbed = log10_add(
                    log_l_absorbed, log_shock, sign_a=sign_absorbed, sign_b=sign_shock
                )
        else:
            # Full integral: ``state.sed_intrinsic`` is the sum of every emitter that ran
            # before this component, the nebular emission included, so one integral counts
            # each of them once.
            log_l_absorbed, sign_all = bolometric_absorbed_log10(
                state.sed_intrinsic,
                attenuated,
                nu,
                wave=state.wave,
                lyman_cutoff_aa=_eb_cutoff,
                sed_unit_log10=state.sed_unit_log10,
            )
            if self.nebular_from_grid and not self.exact_nebular_energy_balance:
                # ``sed_nebular`` is all zeros here; its absorbed share comes from the grid.
                from tengri.utils.scale import log10_add

                log_neb_grid, sign_neb_grid = self._nebular_grid_absorbed(
                    state, jnp.asarray(0.0), jnp.asarray(params["dust_tau_v"])
                )
                log_l_absorbed = log10_add(
                    log_l_absorbed, log_neb_grid, sign_a=sign_all, sign_b=sign_neb_grid
                )

        # Add Lyman-continuum energy absorbed by dust in HII regions (#2539).
        # The absolute f_dust share (lyc_shares(neb_fesc, neb_fdust_frac)[1],
        # #2436) assigns a fraction of LyC photons to dust heating;
        # NebularSEDComponent publishes the RAW (pre-fdust) LyC luminosity as
        # log_L_lyc and that absolute share as lyc_fdust (#2539 item 3),
        # combined here with the smooth (log1p) log10_add_fdust_credit rather
        # than log10_add-ing an already fdust-multiplied term: L_absorbed is
        # linear in fdust, so the combined gradient must be nonzero at
        # fdust == 0 too (log10_add_fdust_credit's docstring). This energy
        # enters the dust IR budget unconditionally (not gated on
        # lyc_in_energy_balance, which concerns the screen's own LyC absorption, not
        # HII-region dust). Placed AFTER the fast/slow branches converge to a
        # single log_l_absorbed (one post-sum edit covers both paths,
        # including a LUT-served nebular term landing in the same closing
        # log10_add). Static elision (#2539 last FLOP guard): when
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

        warn_if_corrupt(log_l_absorbed, component=type(self).__name__)
        if self.config.log_l_ir_requested:
            # Total dust IR budget override (#2187-series): a STATIC branch
            # (see ``DustAttenuationSEDComponentConfig.log_l_ir_requested``),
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
            # dust_eta_balance: L_IR = eta * L_absorbed. Declared
            # ``components/dust/_params.py`` and already wired on the
            # two-component path (``two_component.py``); this mirrors that
            # exact log-space treatment so the single-screen path is no longer
            # a silently dead parameter. eta<=0 has no re-emitted energy at all
            # (-inf in log space, 0.0 linear), matching the
            # ``jnp.maximum(..., 0.0)`` clip the linear form carries. Default
            # eta=1.0 makes ``jnp.log10(1.0) == 0``, so L_ir reproduces
            # L_absorbed bit-for-bit -- this wiring changes no existing
            # default SED.
            eta_balance = jnp.asarray(params.get("dust_eta_balance", DEFAULT_DUST_ETA_BALANCE))
            eta_positive = eta_balance > 0
            log_l_ir = jnp.where(
                eta_positive,
                log_l_absorbed + jnp.log10(jnp.where(eta_positive, eta_balance, 1.0)),
                -jnp.inf,
            )
            log_l_ir_offset = log_l_absorbed
            l_ir_factor = jnp.where(eta_balance < 0.0, 0.0, eta_balance)
        l_ir = apply_log10_scale(
            l_ir_factor, log_l_ir_offset, zero_peak=ZERO_PEAK_PER_LUMINOSITY
        )  # erg/s
        l_absorbed = pow10(log_l_absorbed)  # erg/s

        # Filter-level A(λ_eff) and A'(λ_eff) LUTs.
        # Published only when an upstream component (stellar) has put
        # ``filter_eff_waves`` into ``state.derived``: i.e. only when
        # ``approx=WavePrecomp()`` is set on SEDModel.

        # AGN line-only light, when the AGN ran before this screen: it is part of
        # ``sed_intrinsic`` and so takes the same transmission (#2565). When the
        # AGN runs after the screen (the canonical order) it is never screened
        # here and the AGN's own publication stands.
        sed_agn_lines_unatt = state.derived.get("sed_agn_lines_attenuated")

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
        if sed_agn_lines_unatt is not None:
            derived_overrides["sed_agn_lines_attenuated"] = sed_agn_lines_unatt * attenuation
        _sed_neb_unatt = state.derived.get("sed_nebular")
        stellar_attenuated = attenuated
        if _sed_neb_unatt is not None:
            # Republished reddened, as two-component dust does, so the spectrum split gives the
            # attenuated lines to the instrument-only kernel (#3438).
            derived_overrides["sed_nebular"] = jnp.asarray(_sed_neb_unatt) * attenuation
            derived_overrides["sed_nebular_screen"] = attenuation
            stellar_attenuated = stellar_attenuated - derived_overrides["sed_nebular"]
        if _sed_shock is not None:
            derived_overrides["sed_shock_attenuated"] = _sed_shock * attenuation
            derived_overrides["sed_shock_screen"] = attenuation
            stellar_attenuated = stellar_attenuated - derived_overrides["sed_shock_attenuated"]
        # The gas light has its own keys, so the published parts add up to the total.
        derived_overrides["sed_dust_attenuated"] = stellar_attenuated

        # Discrete emission-line catalog, reddened with this component's single
        # screen (#1867, #2223). The two-component component does the same in
        # its §2c; omitting it here would leave every single-screen model
        # reading INTRINSIC line luminosities from `pred.lines.*` and
        # `predict_properties`, which is the half-fix #1867 warns about.
        #
        # `attenuate_line_catalog` re-evaluates `_curve(params)` at the line
        # wavelengths, never the cached `k_lambda`: that array is bound to
        # `state.wave` and means nothing at line wavelengths. It is also the
        # SAME method the no-state fallback (`SEDModel._attenuate_line_catalog`)
        # calls, so there is one implementation of this screen (#2223).
        _line_waves = state.derived.get("line_waves")
        _log_line_lums = state.derived.get("log_line_lums")
        if _line_waves is not None and _log_line_lums is not None:
            derived_overrides["log_line_lums_attenuated"] = self.attenuate_line_catalog(
                params, _line_waves, _log_line_lums
            )

        filter_eff = state.derived.get("filter_eff_waves")
        if filter_eff is not None:
            # Evaluate the attenuation law at the filter pivots and at a
            # finite-difference offset to compute the slope analytically.
            k_at = curve(filter_eff)
            a_lut = jnp.exp(-tau_v * k_at)
            # k'(λ) via central finite difference. δλ = 1 Å is small
            # compared with filter widths (~100–10000 Å) and gives an
            # accurate slope for smooth analytic dust laws.
            d_lambda = jnp.asarray(1.0)
            k_plus = curve(filter_eff + d_lambda)
            k_minus = curve(filter_eff - d_lambda)
            k_slope = (k_plus - k_minus) / (2.0 * d_lambda)
            # A'(λ) = d/dλ exp(-τ·k(λ)) = -τ · k'(λ) · A(λ).
            a_slope_lut = -tau_v * k_slope * a_lut
            derived_overrides["dust_attenuation_precomp"] = a_lut
            derived_overrides["dust_attenuation_slope_precomp"] = a_slope_lut

            # Sub-band quadrature (#1122). Same treatment the two-component screen
            # gets: EVALUATE the law at each sub-band's quadrature node instead of
            # extrapolating it from λ_eff. Wiring this here is not optional: the
            # quadrature supersedes ``taylor_correction``, so a single-component
            # model whose sub-bands were never published would fall back to the bare
            # ``A(λ_eff)·Φ`` form and be *worse* than before.
            sub_waves = state.derived.get("stellar_subband_waves_rest_precomp")
            if sub_waves is not None:
                k_sub = curve(sub_waves)
                derived_overrides["dust_attenuation_subband_precomp"] = jnp.exp(-tau_v * k_sub)
                # The same screen where the IGM-surviving light sits (exact fold).
                igm_waves = state.derived.get("stellar_subband_waves_rest_igm_precomp")
                if igm_waves is not None:
                    derived_overrides["dust_attenuation_subband_igm_precomp"] = jnp.exp(
                        -tau_v * curve(igm_waves)
                    )

            # The grid's band integral is the sum over screened sub-band chunks.
            _neb_phot = state.derived.get("nebular_phot_lnu_precomp")
            _sed_neb = state.derived.get("sed_nebular")
            if self.nebular_from_grid:
                for _phi_key, _lam_key, _out_key in (
                    (
                        "nebular_phot_lnu_subband_precomp",
                        "nebular_subband_waves_rest_precomp",
                        "nebular_phot_lnu_attenuated_precomp",
                    ),
                    (
                        "nebular_restband_lnu_subband_precomp",
                        "nebular_restband_subband_waves_precomp",
                        "nebular_restband_lnu_attenuated_precomp",
                    ),
                ):
                    _lam = jnp.asarray(state.derived[_lam_key])
                    _t = self.nebular_screen_transmission(params, _lam.reshape(-1)).reshape(
                        _lam.shape
                    )
                    _chunks = jnp.asarray(state.derived[_phi_key]) * _t
                    derived_overrides[_out_key] = jnp.sum(_chunks, axis=-1)
                    if _out_key == "nebular_phot_lnu_attenuated_precomp":
                        # Per chunk, for the IGM at each chunk's node (#2679).
                        derived_overrides["nebular_phot_lnu_subband_screened_precomp"] = _chunks
                # The continuum behind the same screen weights the IGM in a band (#4568).
                _cont_shape = state.derived.get("nebular_cont_shape_precomp")
                if _cont_shape is not None:
                    derived_overrides["nebular_cont_shape_attenuated_precomp"] = (
                        _cont_shape
                        * self.nebular_screen_transmission(
                            params, state.derived["nebular_cont_shape_waves_rest_precomp"]
                        )
                    )
            elif _neb_phot is not None and _sed_neb is not None:
                # The reddened continuum integrated through each band: the screen is
                # applied where the emission is. ``A(lambda_eff) * Phi_neb`` is only
                # correct where the screen is flat across the filter, and nebular
                # emission is line-dominated.
                from tengri.components._band_projection import project_additive_onto_photometry
                from tengri.observation.line_projection import nebular_line_split
                from tengri.parameters.resolve import require_redshift

                z_neb = jnp.asarray(require_redshift(params, "components.dust.component.apply"))
                bands = state.derived.get("phot_band_spec")
                sed_neb_reddened = jnp.asarray(_sed_neb) * attenuation
                lyc_gate = state.derived.get("lyc_transmission") is not None
                # The rendered lines enter as lines, not as node spikes (#4255).
                neb_lines = nebular_line_split(
                    state.derived,
                    sed_neb_reddened,
                    state.wave,
                    intrinsic=_sed_neb,
                    screen=attenuation,
                )
                derived_overrides["nebular_phot_lnu_attenuated_precomp"] = (
                    project_additive_onto_photometry(
                        None,
                        sed_neb_reddened,
                        state.wave,
                        filter_eff,
                        bands,
                        z_neb,
                        lyc_gate=lyc_gate,
                        lines=neb_lines,
                    )
                )
                _rb_eff = state.derived.get("filter_restband_eff_waves")
                if _rb_eff is not None:
                    derived_overrides["nebular_restband_lnu_attenuated_precomp"] = (
                        project_additive_onto_photometry(
                            None,
                            sed_neb_reddened,
                            state.wave,
                            _rb_eff,
                            bands,
                            jnp.zeros_like(z_neb),
                            lyc_gate=lyc_gate,
                            lines=neb_lines,
                        )
                    )

            if _sed_shock is not None:
                from tengri.components._band_projection import project_additive_onto_photometry
                from tengri.observation.line_projection import shock_line_split
                from tengri.parameters.resolve import require_redshift

                # Screened where the shock lines are, as for the nebular emission above.
                sed_shock_reddened = _sed_shock * attenuation
                derived_overrides["sed_shock_attenuated_precomp"] = sed_shock_reddened
                shock_bands = state.derived.get("phot_band_spec")
                z_shock = jnp.asarray(require_redshift(params, "components.dust.component.apply"))
                shock_lines = shock_line_split(
                    state.derived,
                    sed_shock_reddened,
                    state.wave,
                    intrinsic=_sed_shock,
                    screen=attenuation,
                )
                derived_overrides["shock_phot_lnu_attenuated_precomp"] = (
                    project_additive_onto_photometry(
                        None,
                        sed_shock_reddened,
                        state.wave,
                        filter_eff,
                        shock_bands,
                        z_shock,
                        lines=shock_lines,
                    )
                )
                shock_rb_eff = state.derived.get("filter_restband_eff_waves")
                if shock_rb_eff is not None:
                    derived_overrides["shock_restband_lnu_attenuated_precomp"] = (
                        project_additive_onto_photometry(
                            None,
                            sed_shock_reddened,
                            state.wave,
                            shock_rb_eff,
                            shock_bands,
                            jnp.zeros_like(z_shock),
                            lines=shock_lines,
                        )
                    )

            # The same screen on the REST band (#1148). ``phot_rest_fnu`` projects at
            # z=0, so its filter samples rest λ_pivot, not rest λ_pivot/(1+z): a
            # different set of wavelengths, and the galaxy's own dust belongs THERE.
            _law = curve
            rb_eff = state.derived.get("filter_restband_eff_waves")
            if rb_eff is not None:
                derived_overrides["dust_restband_attenuation_precomp"] = jnp.exp(
                    -tau_v * _law(rb_eff)
                )
            rb_sub_waves = state.derived.get("stellar_restband_subband_waves_precomp")
            if rb_sub_waves is not None:
                derived_overrides["dust_restband_attenuation_subband_precomp"] = jnp.exp(
                    -tau_v * _law(rb_sub_waves)
                )

        # SpectrumPrecomp: the transmission at the centers of the spectrum lattice
        # cells. A cell is 15 km/s wide, so the curve is read at one wavelength
        # with no Taylor slope (contrast the filter branch above).
        spec_eff = state.derived.get("spec_eff_waves")
        if spec_eff is not None:
            k_pix = curve(spec_eff)
            derived_overrides["dust_spec_transmission_precomp"] = jnp.exp(-tau_v * k_pix)

        if self.exact_nebular_energy_balance:
            # The IGM must weight only the screened chunks, not also the heating SED.
            derived_overrides["sed_nebular"] = jnp.zeros_like(state.wave)

        return state.with_(
            sed_intrinsic=attenuated,
            sed_attenuated=attenuated,
            derived=state.derived.with_(**derived_overrides),
        )


# Register in the unified component dispatch table so the grammar type
# ``dust_attenuation={'type': 'single_component'}`` resolves via _resolve_registry_component
# (the single dispatch seam), not a hardcoded class in build_components (#844).
from tengri.components.sed_model_component import _REGISTRY

_REGISTRY["single_component"] = DustAttenuationSEDComponent

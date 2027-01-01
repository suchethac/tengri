# SPDX-License-Identifier: BSD-3-Clause
"""GRAHSPSEDComponent: composable SEDComponent adapter for the GRAHSP model.

Mirrors the canonical adapter pattern of :mod:`tengri.components.radio.component`.
The component publishes (all under ``state.derived``):

- ``sed_grahsp``: :math:`L_\\nu` [erg/s/Hz] of the full GRAHSP AGN-side SED.
- ``L_agn_bol`` [erg/s] and ``log_L_agn_bol`` [dex re erg/s]: bolometric BBB luminosity
  (paper §2.1.4 ``lumBolBBB``). The erg/s key is the one the radio component reads, and the
  X-ray component reads ``log_L_agn_bol``; the erg/s key is ``inf`` in float32, where the
  log key is the value.
- ``log_L_agn_bol_ionizing``: log10 of the BBB-side power emitted below upstream's 91.1753 nm
  cut, from the X-ray floor (the sub-912 A share of the accretion power) [dex re erg/s].
  ``log_L_agn_bol`` plus this is the whole emitted BBB side (NAMING_CONTRACT 4c).
- ``log_L_agn_torus``: log10 torus bolometric luminosity (``lumBolTOR``) [dex re erg/s].
- ``log_L_agn_absorbed``: log10 of the energy absorbed by the AGN bi-attenuation (the
  intrinsic-minus-attenuated integral over the AGN-side spectrum) [dex re erg/s]. Useful
  for energy-budget diagnostics; see "Energy balance" below.

Composition
-----------
Users compose via :class:`GRAHSPSEDComponentConfig`:

- ``include_bbb``: include the smooth bending power-law BBB.
- ``include_lines``: include broad/narrow line Gaussians.
- ``include_feii``: include the Bruhweiler+Verner 2008 FeII forest.
- ``include_torus``: include the cool+hot log-Gaussian dust continuum.
- ``include_si``: include the Mullaney 2011 Si difference template.
- ``apply_attenuation``: attenuate the AGN side with E(B-V) + E(B-V)-AGN.

This makes it possible to mix GRAHSP pieces with **other** tengri AGN
models (e.g. SKIRTOR torus + GRAHSP BBB; or QSOgen + GRAHSP attenuation).

Energy balance
--------------
Two notes that matter for getting realistic IR SEDs:

1. **Galaxy attenuation is *not* this component's job.** In the upstream
   CIGALE ``biattenuation`` module, ``E(B-V)`` attenuates *both* galaxy
   and AGN. In tengri's component model the galaxy SED is owned by the
   stellar+dust pipeline and is attenuated by :mod:`tengri.components.dust`.
   This component's ``agn_grahsp_ebv`` is therefore the **AGN baseline
   line-of-sight extinction**, not the galaxy's. To reproduce upstream
   behavior, configure ``dust_*`` with the same E(B-V) and an SMC-like
   law (see :func:`tengri.components.dust.attenuation.prevot_smc`).
2. **The AGN side does not need an explicit re-emission loop.** GRAHSP's
   torus parameters (``fcov``, cool/hot log-Gaussians) already empirically
   model the dust re-radiation of absorbed UV/optical AGN light (paper
   §2.1.5). We publish ``log_L_agn_absorbed`` for diagnostics only: it is
   *not* fed into the Dale 2014 dust-emission component, since doing so
   would double-count the torus contribution.

Parameter contract
------------------
All free parameters carry the ``agn_grahsp_`` prefix
(NAMING_CONTRACT §3.2; CI-enforced).
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, ClassVar

import jax
import jax.numpy as jnp
from jax import Array

from tengri.components.agn._params import (
    DEFAULT_AGN_GRAHSP_A_BC,
    DEFAULT_AGN_GRAHSP_CUTOFF_NM,
    DEFAULT_AGN_GRAHSP_TOR_CUTOFF_UM,
    DEFAULT_AGN_GRAHSP_TOR_TEMP,
)
from tengri.components.agn._publication import with_lsun_siblings
from tengri.components.agn.grahsp.attenuation import attenuation_factors
from tengri.components.agn.grahsp.balmer import balmer_continuum
from tengri.components.agn.grahsp.bbb import floor_disc_xray, sbpl_bbb
from tengri.components.agn.grahsp.disc import netzer_disc, select_disc_model
from tengri.components.agn.grahsp.lines import feii_forest, gaussian_lines
from tengri.components.agn.grahsp.published import PublishedLuminosities
from tengri.components.agn.grahsp.templates import (
    GRAHSPTemplates,
    load_grahsp_templates,
)
from tengri.components.agn.grahsp.torus import (
    floor_si_feature,
    si_feature,
    torus_dust_continuum,
    torus_mn12_continuum,
    torus_mn12_si,
)
from tengri.parameters.priors import Fixed, LogUniform, Uniform
from tengri.protocols.component import (
    DerivedKey,
    ForwardState,
    ParamDeclaration,
    SEDComponentConfig,
    SEDComponentState,
)
from tengri.utils.physics_constants import C_NM_PER_S as _C_NM_PER_S
from tengri.utils.scale import apply_log10_scale, log10_magnitude, pow10, sub_sed_unit

__all__ = [
    "L5100_REFERENCE_ERG_S",
    "GRAHSPSEDComponent",
    "GRAHSPSEDComponentConfig",
    "GRAHSPSEDComponentState",
]


# Speed of light in nm * Hz (== c in nm / s) for L_lambda <-> L_nu conversion.

#: ``lambda L_lambda(5100 A)`` [erg/s] at which the model is evaluated in float32. The model
#: is linear in ``l5100``, and 1e44 erg/s is ``inf`` in float32; at 1e10 erg/s the integrals
#: and the squares of the internal sums stay far inside the float32 range.
L5100_REFERENCE_ERG_S: float = 1.0e10
_LOG10_L5100_REF: float = 10.0


@dataclass(frozen=True)
class GRAHSPSEDComponentConfig(SEDComponentConfig):
    """Composable knobs for :class:`GRAHSPSEDComponent`.

    Attributes
    ----------
    name : str
        Diagnostic identifier.
    agn_type : int
        ``1`` Sy1 / QSO (broad+narrow_sy2+FeII), ``2`` Sy2 (narrow_sy2 only),
        ``3`` LINER (narrow_liner only).
    include_bbb, include_lines, include_feii : bool
        Which AGN-side components to include in the BBB-side SED.
    include_torus, include_si : bool
        Whether to include the IR torus continuum and the Si difference
        feature.
    include_balmer : bool
        Include the Grandi 1982 Balmer continuum (only added for
        ``agn_type == 1``; controlled in strength by ``agn_grahsp_a_bc``).
    apply_attenuation : bool
        Apply the GRAHSP bi-attenuation curve to the AGN spectrum. When
        ``False`` the component emits the intrinsic SED only.
    torus_model : {"gaussian", "mn12"}
        ``"gaussian"`` -> empirical log-Gaussian torus (``activategtorus``);
        ``"mn12"`` -> Mor & Netzer 2012 template torus (``activatetorus``).
        **Static** (structural choice).
    feii_template : {"bruhweiler2008", "veroncetty2004"}
        FeII forest template. **Static**.
    disc_model : {None, "netzer"}
        ``None`` -> smooth bending power-law BBB; ``"netzer"`` -> Netzer
        accretion-disc grid (replaces the BBB). **Static**.
    disc_m, disc_a, disc_mdot : str
        Netzer disc grid selection (log10 M_BH/Msun, spin, Eddington ratio).
        Only used when ``disc_model == "netzer"``. **Static**.
    template_path : str | None
        Override path to ``grahsp_templates.h5``. ``None`` -> default.
    """

    name: str = "agn_grahsp"
    agn_type: int = 1
    include_bbb: bool = True
    include_lines: bool = True
    include_feii: bool = True
    include_torus: bool = True
    include_si: bool = True
    include_balmer: bool = True
    apply_attenuation: bool = True
    torus_model: str = "gaussian"
    feii_template: str = "bruhweiler2008"
    disc_model: str | None = None
    disc_m: str = "8.0"
    disc_a: str = "0"
    disc_mdot: str = "0.3"
    template_path: str | None = None


@dataclass(frozen=True)
class GRAHSPSEDComponentState(SEDComponentState):
    r"""Cached templates for :class:`GRAHSPSEDComponent`.

    Holds every GRAHSP template tensor so :meth:`GRAHSPSEDComponent.apply`
    reads pre-loaded JAX arrays under JIT (no eager file I/O in the traced
    path). The Mor & Netzer 2012 template torus, Veron-Cetty 2004 FeII and
    Netzer disc tensors are ``None`` when an older bundle lacks them.
    """

    name: str = "agn_grahsp"
    feii_wave_nm: Array | None = None
    feii_lumin: Array | None = None
    line_wave_nm: Array | None = None
    line_broad: Array | None = None
    line_narrow_sy2: Array | None = None
    line_narrow_liner: Array | None = None
    feii_vc04_wave_nm: Array | None = None
    feii_vc04_lumin: Array | None = None
    torus_mn12_wave_nm: Array | None = None
    torus_mn12_avg: Array | None = None
    torus_mn12_lo: Array | None = None
    torus_mn12_hi: Array | None = None
    torus_mn12_si_wave_nm: Array | None = None
    torus_mn12_si_lumin: Array | None = None
    disc_wave_nm: Array | None = None
    disc_lumin: Array | None = None
    disc_m: tuple[str, ...] | None = None
    disc_a: tuple[str, ...] | None = None
    disc_mdot: tuple[str, ...] | None = None


@dataclass(frozen=True)
class GRAHSPSEDComponent(PublishedLuminosities):
    r"""SEDComponent adapter wrapping the GRAHSP AGN model.

    Notes
    -----
    **JIT-compatible**: yes (``agn_type`` and component toggles are static).
    **Additive**: writes ``sed_intrinsic = sed_intrinsic + L_nu_grahsp``,
    initializing from zeros if upstream did not.
    **Wavelength convention**: tengri uses Å rest-frame; GRAHSP uses nm. The
    adapter performs the unit conversion internally.
    **Output convention**: tengri's ``sed_intrinsic`` is :math:`L_\nu`
    [erg/s/Hz]; GRAHSP returns :math:`L_\lambda` [erg/s/nm]. Conversion:
    :math:`L_\nu = L_\lambda \, \lambda^2 / c`.
    """

    #: Forms its SED in the state's SED unit (#1388 stage 3): hat arrays in float32.
    supports_sed_unit: ClassVar[bool] = True

    config: GRAHSPSEDComponentConfig = field(default_factory=GRAHSPSEDComponentConfig)
    name: str = "agn_grahsp"
    parameter_prefix: str = "agn_grahsp_"

    def citations(self) -> tuple[str, ...]:
        """Registry keys for GRAHSP and the active empirical sub-models.

        Returns the GRAHSP paper (Buchner+2024) plus one key per
        *enabled* sub-model, so a run only advertises what it actually
        uses (the "cite what you use" policy of
        :func:`tengri.citations.collect_citations`).

        Returns
        -------
        tuple of str
            Registry keys present in ``references.bib``:

            - ``buchner2024``: always (the GRAHSP model itself).
            - ``grandi1982``: if ``include_balmer``.
            - ``bruhweiler_verner2008`` / ``veron_cetty2004``: if
              ``include_feii``, selected by ``feii_template``.
            - ``mor_netzer2012``: if ``include_torus`` and
              ``torus_model == "mn12"`` (template torus).
            - ``netzer_trakhtenbrot2014``: if ``disc_model == "netzer"``.

        Notes
        -----
        **JIT-compatible**: no, reads ``self.config`` (static metadata).
        """
        cfg = self.config
        keys: list[str] = ["buchner2024"]
        if cfg.include_balmer:
            keys.append("grandi1982")
        if cfg.include_feii:
            if cfg.feii_template == "veroncetty2004":
                keys.append("veron_cetty2004")
            else:
                keys.append("bruhweiler_verner2008")
        if cfg.include_torus and cfg.torus_model == "mn12":
            keys.append("mor_netzer2012")
        if cfg.disc_model == "netzer":
            keys.append("netzer_trakhtenbrot2014")
        return tuple(keys)

    def declared_parameters(self) -> list[ParamDeclaration]:
        """Free parameters this component owns.

        All names start with ``agn_grahsp_`` per NAMING_CONTRACT §3.2.
        Defaults track Buchner+ 2024 Table parameters in §2.1.6.
        """
        return [
            ParamDeclaration(
                "agn_grahsp_log_l5100",
                Uniform(38.0, 50.0),
                "log10 of lambda*L_lambda(5100 A) [dex re erg/s]",
            ),
            ParamDeclaration(
                "agn_grahsp_uvslope",
                Fixed(0.0),
                "BBB UV slope alpha_1 [dimensionless]",
            ),
            ParamDeclaration(
                "agn_grahsp_plslope",
                Uniform(-2.7, -1.0),
                "BBB optical slope alpha_2 [dimensionless]",
            ),
            ParamDeclaration(
                "agn_grahsp_plbendloc_nm",
                Uniform(50.0, 150.0),
                "BBB bend wavelength [nm]",
            ),
            ParamDeclaration(
                "agn_grahsp_plbendwidth",
                LogUniform(0.1, 10.0),
                "BBB bend width Lambda [dex]",
            ),
            ParamDeclaration(
                "agn_grahsp_cutoff_nm",
                Fixed(10000.0),
                "BBB IR cutoff [nm]; <0 disables",
            ),
            ParamDeclaration(
                "agn_grahsp_a_lines",
                LogUniform(0.3, 20.0),
                "Line strength scale Alines [dimensionless]",
            ),
            ParamDeclaration(
                "agn_grahsp_a_feii",
                LogUniform(0.6, 32.0),
                "FeII forest strength relative to broad H-beta",
            ),
            ParamDeclaration(
                "agn_grahsp_linewidth_kms",
                Fixed(10000.0),
                "Line FWHM [km/s]",
            ),
            ParamDeclaration(
                "agn_grahsp_fcov",
                Uniform(0.05, 0.95),
                "Torus covering factor at 12 um",
            ),
            ParamDeclaration(
                "agn_grahsp_si",
                Uniform(-4.0, 4.0),
                "Si feature strength [dimensionless]",
            ),
            ParamDeclaration(
                "agn_grahsp_cool_lam_um",
                Uniform(10.0, 30.0),
                "Cool dust peak wavelength [um]",
            ),
            ParamDeclaration(
                "agn_grahsp_cool_width",
                Uniform(0.2, 0.65),
                "Cool dust log-Gaussian standard deviation [dex]",
            ),
            ParamDeclaration(
                "agn_grahsp_hot_lam_um",
                Uniform(1.0, 5.5),
                "Hot dust peak wavelength [um]",
            ),
            ParamDeclaration(
                "agn_grahsp_hot_width",
                Uniform(0.2, 0.65),
                "Hot dust log-Gaussian standard deviation [dex]",
            ),
            ParamDeclaration(
                "agn_grahsp_hot_fcov",
                LogUniform(0.04, 10.0),
                "Hot/cool peak ratio in lambda*L_lambda",
            ),
            ParamDeclaration(
                "agn_grahsp_ebv",
                LogUniform(0.01, 10.0),
                "Galaxy E(B-V) [mag] (also seen by AGN)",
            ),
            ParamDeclaration(
                "agn_grahsp_ebv_agn",
                LogUniform(0.01, 0.1),
                "AGN-only additional E(B-V) [mag]",
            ),
            ParamDeclaration(
                "agn_grahsp_a_bc",
                Fixed(0.0),
                "Balmer continuum strength relative to powerlaw (Grandi 1982); 0 disables",
            ),
            ParamDeclaration(
                "agn_grahsp_tor_temp",
                Uniform(-1.0, 1.0),
                "MN12 template-torus temperature blend [-1, +1] (torus_model='mn12')",
            ),
            ParamDeclaration(
                "agn_grahsp_tor_cutoff_um",
                Fixed(1.2),
                "MN12 template-torus short-lambda cutoff [um] (torus_model='mn12')",
            ),
        ]

    def outputs(self) -> tuple[DerivedKey, ...]:
        """Cross-component derived keys this GRAHSP AGN component publishes.

        See :func:`tengri.forward.orchestrator.validate_pipeline`.

        Notes
        -----
        Listed as an alternate publisher of ``L_agn_bol`` in
        ``tengri.forward.orchestrator._ALTERNATE_PUBLISHERS`` alongside
        :class:`AGNSEDComponent`. The pipeline factory chooses one variant
        by configuration; only one ever runs at a time.
        """
        return (
            DerivedKey("L_agn_bol", "erg/s", "AGN bolometric luminosity (GRAHSP variant)"),
            DerivedKey(
                "log_L_agn_bol",
                "dex",
                "log10(L_agn_bol / (erg/s)); float32-safe form "
                "(L_agn_bol ~1e44 overflows float32)",
            ),
            DerivedKey(
                "log_L_agn_bol_ionizing",
                "dex",
                "log10 BBB-side power below 91.1753 nm, from the X-ray floor [dex re erg/s]",
            ),
            DerivedKey("log_L_agn_torus", "dex", "log10 torus thermal luminosity [dex re erg/s]"),
            DerivedKey(
                "log_L_agn_absorbed",
                "dex",
                "log10 power removed by the AGN bi-attenuation screen [dex re erg/s]",
            ),
            *(
                DerivedKey(key, "Lsun", f"{key.removesuffix('_lsun')} in solar luminosities")
                for key in (
                    "L_agn_bol_lsun",
                    "L_agn_bol_ionizing_lsun",
                    "L_agn_torus_lsun",
                    "L_agn_absorbed_lsun",
                )
            ),
            DerivedKey("sed_grahsp", "erg/s/Hz", "Full GRAHSP AGN SED on pipeline wave grid"),
        )

    def precompute(
        self,
        ssp_data: Any | None = None,
        wave_grid: Array | None = None,
    ) -> GRAHSPSEDComponentState:
        """Load the HDF5 template bundle once and cache it as JAX arrays.

        Parameters
        ----------
        ssp_data : ignored
        wave_grid : ignored; templates are independent of the user grid.
        """
        del ssp_data, wave_grid
        if self.config.template_path is not None:
            templates: GRAHSPTemplates = load_grahsp_templates(self.config.template_path)
        else:
            templates = load_grahsp_templates()
        return GRAHSPSEDComponentState(
            name=self.name,
            feii_wave_nm=templates.feii_wave_nm,
            feii_lumin=templates.feii_lumin,
            line_wave_nm=templates.line_wave_nm,
            line_broad=templates.line_broad,
            line_narrow_sy2=templates.line_narrow_sy2,
            line_narrow_liner=templates.line_narrow_liner,
            feii_vc04_wave_nm=templates.feii_vc04_wave_nm,
            feii_vc04_lumin=templates.feii_vc04_lumin,
            torus_mn12_wave_nm=templates.torus_mn12_wave_nm,
            torus_mn12_avg=templates.torus_mn12_avg,
            torus_mn12_lo=templates.torus_mn12_lo,
            torus_mn12_hi=templates.torus_mn12_hi,
            torus_mn12_si_wave_nm=templates.torus_mn12_si_wave_nm,
            torus_mn12_si_lumin=templates.torus_mn12_si_lumin,
            disc_wave_nm=templates.disc_wave_nm,
            disc_lumin=templates.disc_lumin,
            disc_m=templates.disc_m,
            disc_a=templates.disc_a,
            disc_mdot=templates.disc_mdot,
        )

    def apply(
        self,
        state: ForwardState,
        params: Mapping[str, Array],
        templates_state: GRAHSPSEDComponentState | None = None,
        ssp_data: Any | None = None,
        template_data: Any | None = None,
        ztable_data: Any | None = None,
    ) -> ForwardState:
        r"""Add GRAHSP AGN emission to ``state.sed_intrinsic``.

        ``ssp_data`` is accepted for Protocol uniformity but unused: this
        component reads only from ``state`` and ``params``.

        Parameters
        ----------
        state : ForwardState
            ``state.wave`` is rest-frame Å.
        params : mapping
            ``agn_grahsp_*`` keys.
        templates_state : GRAHSPSEDComponentState, optional
            Pre-loaded template tensors. If ``None``, a fresh bundle is
            loaded (eager file I/O: avoid in JITed paths).

        Returns
        -------
        ForwardState
            Updated with ``sed_intrinsic`` augmented and ``derived``
            keys ``sed_grahsp``, ``L_agn_bol``, ``log_L_agn_bol``, ``log_L_agn_torus`` and
            ``log_L_agn_absorbed``.

        Notes
        -----
        Every luminosity published here is linear in :math:`\lambda L_\lambda(5100\,\mathrm{\AA})`
        (``l5100``), a parameter carried as ``agn_grahsp_log_l5100`` because ``l5100`` of
        1e44 erg/s is ``inf`` in float32. The component evaluates the model at
        ``l5100 = 10**log_l5100`` in float64 and at the reference ``1e10`` erg/s in float32,
        then restores the magnitude in log space: the SED through
        :func:`~tengri.utils.scale.apply_log10_scale` and the powers as ``log_*`` keys.
        ``L_agn_bol`` is the one erg/s key kept, because the radio component reads it (the
        X-ray component reads ``log_L_agn_bol``); it is ``inf`` in float32 (read
        ``log_L_agn_bol`` there) and carries no gradient in float32.
        """
        if templates_state is None:
            templates_state = self.precompute()

        wave_nm = state.wave * 0.1
        eval_params, offset, use_ref = self._at_evaluation_scale(params, state.wave.dtype)
        _unit = state.sed_unit_log10
        bbb_intrinsic, torus_intrinsic = self._pieces(wave_nm, eval_params, templates_state)
        factor_agn = self._attenuation(wave_nm, params)
        if factor_agn is None:
            bbb_total, torus_total = bbb_intrinsic, torus_intrinsic
        else:
            bbb_total = bbb_intrinsic * factor_agn
            torus_total = torus_intrinsic * factor_agn

        # L_lambda [erg/s/nm] -> L_nu [erg/s/Hz]: L_nu = L_lambda * lambda^2 / c
        L_nu = (bbb_total + torus_total) * wave_nm**2 / _C_NM_PER_S
        if use_ref or _unit != 0.0:
            # #1388 stage 3: GRAHSP converts at source (hat = L_nu / U); log10 powers stay physical
            L_nu = apply_log10_scale(L_nu, sub_sed_unit(offset, _unit))
        powers = self._published_luminosities(eval_params, templates_state)
        log_bol = log10_magnitude(powers["L_agn_bol"]) + offset
        published = {
            # The erg/s key the radio and X-ray components read: the value in float64, an
            # ``inf`` stop_gradient'd constant in float32 (as AGNSEDComponent publishes it).
            "L_agn_bol": jax.lax.stop_gradient(pow10(log_bol)) if use_ref else powers["L_agn_bol"],
            "log_L_agn_bol": log_bol,
            "log_L_agn_bol_ionizing": log10_magnitude(powers["L_agn_bol_ionizing"]) + offset,
            "log_L_agn_torus": log10_magnitude(powers["L_agn_torus"]) + offset,
            "log_L_agn_absorbed": log10_magnitude(powers["L_agn_absorbed"]) + offset,
        }
        published = with_lsun_siblings(published)
        return state.add_intrinsic(L_nu).with_(
            derived=state.derived.with_(sed_grahsp=L_nu, **published),
        )

    def _at_evaluation_scale(
        self, params: Mapping[str, Array], dtype
    ) -> tuple[Mapping[str, Array], Array | float, bool]:
        r"""``params`` with a linear ``agn_grahsp_l5100`` at the scale the model is evaluated at.

        Parameters
        ----------
        params : mapping
            ``agn_grahsp_*`` keys, with ``agn_grahsp_log_l5100`` [dex re erg/s].
        dtype : dtype
            Floating dtype of the rest-frame wavelength grid.

        Returns
        -------
        eval_params : mapping
            ``params`` plus ``agn_grahsp_l5100`` [erg/s]: ``10**log_l5100`` in float64, the
            reference :data:`L5100_REFERENCE_ERG_S` in float32.
        offset : float or ndarray
            ``log_l5100`` minus the log of the evaluated ``l5100`` [dex]: zero in float64.
        use_ref : bool
            True in float32, where every output is rescaled by ``offset``.

        Notes
        -----
        **JIT-compatible**: yes. Every output of the model is linear in ``l5100`` (the
        bending power law, the lines, the FeII forest, the Balmer continuum, the Netzer disc
        and the torus all scale with it), so evaluating at a reference and rescaling is exact.
        """
        if "agn_grahsp_log_l5100" not in params and "agn_grahsp_l5100" in params:
            warnings.warn(
                "GRAHSPSEDComponent: the linear parameter 'agn_grahsp_l5100' [erg/s] is "
                "deprecated and will be removed in tengri v1.0. A value of 1e44 erg/s is `inf` "
                "in float32 before any physics runs. Pass 'agn_grahsp_log_l5100' = "
                "log10(agn_grahsp_l5100) [dex re erg/s] instead.",
                DeprecationWarning,
                stacklevel=3,
            )
            log_l5100 = jnp.log10(jnp.asarray(params["agn_grahsp_l5100"]))
        else:
            log_l5100 = jnp.asarray(params["agn_grahsp_log_l5100"])
        if dtype == jnp.float32:
            reference = jnp.asarray(L5100_REFERENCE_ERG_S, dtype=dtype)
            return {**params, "agn_grahsp_l5100": reference}, log_l5100 - _LOG10_L5100_REF, True
        return {**params, "agn_grahsp_l5100": 10.0**log_l5100}, 0.0, False

    def _pieces(
        self,
        wave_nm: Array,
        params: Mapping[str, Array],
        templates_state: GRAHSPSEDComponentState,
    ) -> tuple[Array, Array]:
        """Intrinsic AGN-side L_lambda [erg/s/nm] of the BBB side and of the torus side.

        Parameters
        ----------
        wave_nm : array_like, shape (n_wave,)
            Rest-frame wavelength [nm]; the caller's grid for the emitted SED.
        params : mapping
            ``agn_grahsp_*`` keys.
        templates_state : GRAHSPSEDComponentState
            Pre-loaded template tensors.

        Returns
        -------
        bbb_intrinsic : ndarray, shape (n_wave,)
            BBB + lines + FeII + Balmer continuum [erg/s/nm], before attenuation.
        torus_intrinsic : ndarray, shape (n_wave,)
            Torus continuum + Si feature [erg/s/nm], before attenuation.

        Notes
        -----
        **JIT-compatible**: yes. Pointwise in ``wave_nm``.
        """
        cfg = self.config
        l5100 = jnp.asarray(params["agn_grahsp_l5100"])
        zeros = jnp.zeros_like(wave_nm)
        bbb = self._disc_raw(wave_nm, params, templates_state) if cfg.include_bbb else zeros
        # GRAHSP has no X-ray physics: floor the disc below the alpha_ox corona's blue edge
        # so it does not double-count with the corona (#1168). No-op for the netzer branch
        # (already bounded via interp).
        bbb = floor_disc_xray(wave_nm, bbb)
        if cfg.include_lines:
            broad, narrow = gaussian_lines(
                wave_nm=wave_nm,
                line_wave_nm=templates_state.line_wave_nm,
                line_broad=templates_state.line_broad,
                line_narrow_sy2=templates_state.line_narrow_sy2,
                line_narrow_liner=templates_state.line_narrow_liner,
                l5100=l5100,
                a_lines=jnp.asarray(params["agn_grahsp_a_lines"]),
                linewidth_kms=jnp.asarray(params["agn_grahsp_linewidth_kms"]),
                agn_type=cfg.agn_type,
            )
        else:
            broad = zeros
            narrow = zeros
        # --- FeII forest: Bruhweiler+Verner 2008 (default) or Veron-Cetty 2004. ---
        feii_wave, feii_lumin = self._feii_template(templates_state)
        feii = (
            feii_forest(
                wave_nm=wave_nm,
                template_wave_nm=feii_wave,
                template_lumin=feii_lumin,
                l5100=l5100,
                a_lines=jnp.asarray(params["agn_grahsp_a_lines"]),
                a_feii=jnp.asarray(params["agn_grahsp_a_feii"]),
            )
            if cfg.include_feii and cfg.agn_type == 1
            else zeros
        )
        # --- Balmer continuum (Grandi 1982); only for broad-line AGN (type 1). ---
        balmer = (
            balmer_continuum(
                wave_nm=wave_nm,
                l5100=l5100,
                a_bc=jnp.asarray(params.get("agn_grahsp_a_bc", DEFAULT_AGN_GRAHSP_A_BC)),
                linewidth_kms=jnp.asarray(params["agn_grahsp_linewidth_kms"]),
            )
            if cfg.include_balmer and cfg.agn_type == 1
            else zeros
        )
        torus, si = self._torus_at(wave_nm, params, templates_state)
        # Mirror upstream ``mask_negative``: clip si so total torus stays >= 0.
        si = floor_si_feature(si, torus)

        return bbb + broad + narrow + feii + balmer, torus + si

    def _feii_template(self, templates_state: GRAHSPSEDComponentState) -> tuple[Array, Array]:
        """Selected FeII template: native wavelengths [nm] and L_lambda per unit amplitude."""
        if self.config.feii_template == "veroncetty2004":
            return templates_state.feii_vc04_wave_nm, templates_state.feii_vc04_lumin
        return templates_state.feii_wave_nm, templates_state.feii_lumin

    def _disc_raw(
        self,
        wave_nm: Array,
        params: Mapping[str, Array],
        templates_state: GRAHSPSEDComponentState,
    ) -> Array:
        """Big blue bump L_lambda [erg/s/nm] before the X-ray floor: SBPL or Netzer disc."""
        cfg = self.config
        l5100 = jnp.asarray(params["agn_grahsp_l5100"])
        if cfg.disc_model == "netzer":
            idx = select_disc_model(
                templates_state.disc_m,
                templates_state.disc_a,
                templates_state.disc_mdot,
                m=cfg.disc_m,
                a=cfg.disc_a,
                mdot=cfg.disc_mdot,
            )
            return netzer_disc(
                wave_nm=wave_nm,
                l5100=l5100,
                disc_wave_nm=templates_state.disc_wave_nm,
                disc_lumin_model=templates_state.disc_lumin[idx],
            )
        return sbpl_bbb(
            wave_nm=wave_nm,
            l5100=l5100,
            uvslope=jnp.asarray(params["agn_grahsp_uvslope"]),
            plslope=jnp.asarray(params["agn_grahsp_plslope"]),
            plbendloc_nm=jnp.asarray(params["agn_grahsp_plbendloc_nm"]),
            plbendwidth=jnp.asarray(params["agn_grahsp_plbendwidth"]),
            cutoff_nm=jnp.asarray(
                params.get("agn_grahsp_cutoff_nm", DEFAULT_AGN_GRAHSP_CUTOFF_NM)
            ),
        )

    def _torus_at(
        self,
        wave_nm: Array,
        params: Mapping[str, Array],
        templates_state: GRAHSPSEDComponentState,
    ) -> tuple[Array, Array]:
        """Torus continuum and Si feature L_lambda [erg/s/nm], before the ``mask_negative`` clip.

        Log-Gaussian torus (default) or the Mor & Netzer 2012 template; zeros for both when
        ``include_torus`` is off, and zeros for the Si feature when ``include_si`` is off.
        """
        cfg = self.config
        zeros = jnp.zeros_like(wave_nm)
        if not cfg.include_torus:
            return zeros, zeros
        l5100 = jnp.asarray(params["agn_grahsp_l5100"])
        fcov = jnp.asarray(params["agn_grahsp_fcov"])
        if cfg.torus_model == "mn12":
            torus = torus_mn12_continuum(
                wave_nm=wave_nm,
                l5100=l5100,
                fcov=fcov,
                tor_temp=jnp.asarray(
                    params.get("agn_grahsp_tor_temp", DEFAULT_AGN_GRAHSP_TOR_TEMP)
                ),
                tor_cutoff_um=jnp.asarray(
                    params.get("agn_grahsp_tor_cutoff_um", DEFAULT_AGN_GRAHSP_TOR_CUTOFF_UM)
                ),
                mn12_wave_nm=templates_state.torus_mn12_wave_nm,
                mn12_avg=templates_state.torus_mn12_avg,
                mn12_lo=templates_state.torus_mn12_lo,
                mn12_hi=templates_state.torus_mn12_hi,
            )
            si = (
                torus_mn12_si(
                    wave_nm=wave_nm,
                    l5100=l5100,
                    fcov=fcov,
                    si=jnp.asarray(params["agn_grahsp_si"]),
                    si_wave_nm=templates_state.torus_mn12_si_wave_nm,
                    si_lumin=templates_state.torus_mn12_si_lumin,
                )
                if cfg.include_si
                else zeros
            )
            return torus, si
        torus = torus_dust_continuum(
            wave_nm=wave_nm,
            l5100=l5100,
            fcov=fcov,
            cool_lam_um=jnp.asarray(params["agn_grahsp_cool_lam_um"]),
            cool_width=jnp.asarray(params["agn_grahsp_cool_width"]),
            hot_lam_um=jnp.asarray(params["agn_grahsp_hot_lam_um"]),
            hot_width=jnp.asarray(params["agn_grahsp_hot_width"]),
            hot_fcov=jnp.asarray(params["agn_grahsp_hot_fcov"]),
        )
        si = (
            si_feature(
                wave_nm=wave_nm,
                l5100=l5100,
                fcov=fcov,
                si=jnp.asarray(params["agn_grahsp_si"]),
            )
            if cfg.include_si
            else zeros
        )
        return torus, si

    def _attenuation(self, wave_nm: Array, params: Mapping[str, Array]) -> Array | None:
        """AGN-side bi-attenuation factor 10**(-(E(B-V)+E(B-V)_AGN) A_SMC / 2.5), or None.

        Parameters
        ----------
        wave_nm : array_like, shape (n_wave,)
            Rest-frame wavelength [nm].
        params : mapping
            ``agn_grahsp_ebv`` and ``agn_grahsp_ebv_agn``.

        Returns
        -------
        ndarray, shape (n_wave,) or None
            The factor [dimensionless]; None when ``apply_attenuation`` is off.
        """
        if not self.config.apply_attenuation:
            return None
        _, factor_agn = attenuation_factors(
            wave_nm=wave_nm,
            ebv=jnp.asarray(params["agn_grahsp_ebv"]),
            ebv_agn=jnp.asarray(params["agn_grahsp_ebv_agn"]),
        )
        return factor_agn

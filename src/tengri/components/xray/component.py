# SPDX-License-Identifier: BSD-3-Clause
"""XRaySEDComponent: SEDComponent adapter around :func:`xray_total`.

X-ray coronal and AGN emission. Implements the SEDComponent protocol
over the X-ray bands (0.1 keV to 100 keV). Reads AGN bolometric
luminosity, stellar mass, and SFR from upstream components to compute
accretion-driven and star-formation-driven X-ray fluxes.

Cross-component reads
---------------------
X-ray depends on quantities owned by other components:

- ``sfr_100myr`` (M_⊙/yr): the SFR averaged over the last 100 Myr, produced
  by the stellar component. X-CIGALE 2022 and later read it for the HMXB and
  hot-gas terms (pcigale ``yang20.py``; Yang et al. 2022, Sect. 3.3). Read from
  ``state.derived["sfr_100myr"]``; only when the SFH publishes no 100 Myr
  average does the instantaneous ``state.derived["sfr"]`` stand in, and
  failing that 1.0.
- ``log_mstar`` (log10 M_⊙): produced by the stellar component.
  Read from ``state.derived["log_mstar"]`` with a fallback to 10.0
  (i.e. 10¹⁰ M_⊙). X-ray's ``xray_total`` consumes the linear stellar
  mass in M_⊙, so the adapter exponentiates: ``M_* = 10**log_mstar``.
- ``log_L_agn_bol`` (dex re erg/s): produced by the AGN component. Read from
  ``state.derived["log_L_agn_bol"]``; absent means no AGN. The erg/s ``L_agn_bol`` is not read:
  ~1e44 erg/s is ``inf`` in float32.
- ``log_L_12um`` (dex re erg/s): νL_ν at 12 µm of the AGN disc, torus and polar
  dust, produced by the AGN component; anchors the ``lopez24`` corona. Absent
  means no AGN, and the corona is exactly zero.
- ``log_metallicity_history`` (dex, absolute log10(Z)): produced by the
  stellar component. Its present-day bin drives the Fragos+2013 HMXB
  metallicity term; falls back to :data:`~tengri.utils.physics_constants.Z_SUN`
  when no stellar component is present (#1755).
- ``redshift``: bare parameter from :data:`BARE_NAME_ALLOWLIST`,
  passed through but consumed by the observation model rather than
  by ``xray_total`` itself.

The contract publishes ``log_mstar`` (not ``stellar_mass``) to match
:class:`tengri.components.radio.component.RadioSEDComponent` and the
:class:`StellarSEDComponent` planned in
:doc:`/dev/phase_ii_2_stellar_migration`.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, ClassVar

import jax.numpy as jnp

from tengri.components._term_response import (
    term_band_response as _term_band_response,
    term_shape_response as _term_shape_response,
)
from tengri.components.template_threading import TemplateThreading
from tengri.components.xray._params import PARAMS as _XRAY_PARAMS
from tengri.components.xray.xray import (
    COS_INC_REF_30DEG,
    alpha_ox_from_l2500,
    corona_l_2500,
    lmxb_stellar_age_gyr,
    metallicity_from_history,
    xray_total_log_band_luminosities,
    xray_total_lopez24_log_band_luminosities,
    xray_total_lopez24_terms,
    xray_total_terms,
)
from tengri.parameters.resolve import require_redshift
from tengri.protocols.component import (
    DerivedKey,
    ForwardState,
    ParamDeclaration,
    SEDComponentConfig,
    SEDComponentState,
)
from tengri.utils.scale import log10_add

__all__ = ["XRaySEDComponent", "XRaySEDComponentConfig"]


@dataclass(frozen=True)
class XRaySEDComponentConfig(SEDComponentConfig):
    r"""Frozen knobs for :class:`XRaySEDComponent`.

    Attributes
    ----------
    name : str
        Diagnostic identifier. Default ``"xray"``.
    model : str
        X-ray corona prescription. ``"yang20"``/``"simple"`` (default) ties the
        corona to the disc ``L_2500`` via the α_ox relation; ``"lopez24"`` ties
        it to the AGN 12 µm luminosity via the α_IRX relation (Lopez+2024).
    alpha_ox_mode : str
        How the yang20 corona's α_ox is declared. ``"delta"`` (default) reads the
        offset ``xray_delta_alpha_ox`` from the Just+2007 relation; ``"absolute"``
        reads ``xray_alpha_ox`` and forms the offset per draw as
        ``xray_alpha_ox - relation(L_2500)``. Set by the grammar from which of the
        two keys the ``xray`` group names. Ignored by ``"lopez24"``.
    """

    name: str = "xray"
    model: str = "yang20"
    alpha_ox_mode: str = "delta"

    def __post_init__(self) -> None:
        if self.alpha_ox_mode not in ("delta", "absolute"):
            raise ValueError(
                f"alpha_ox_mode must be 'delta' or 'absolute', got {self.alpha_ox_mode!r}"
            )


@dataclass(frozen=True)
class XRaySEDComponentState(SEDComponentState):
    r"""X-ray has no precomputed tensors: typed marker only."""

    name: str = "xray"


@dataclass(frozen=True)
class XRaySEDComponent(TemplateThreading):
    r"""SEDComponent adapter around :func:`xray_total`.

    Notes
    -----
    **JIT-compatible**: yes, :meth:`apply` is pure JAX.
    **Additive**: writes ``sed_intrinsic = sed_intrinsic + L_xray(λ)``.
    Initializes ``sed_intrinsic`` from zeros if upstream did not.

    The physics covers two channels combined inside :func:`xray_total`:

    - X-ray binaries (HMXB + LMXB) scaling with SFR and M_*
      (Fragos et al. 2013, as adopted by Yang et al. 2020, 2022).
    - AGN corona via the alpha_ox–L_2500 relation (Lusso & Risaliti 2016).

    Both default to small (or zero) contributions when the cross-component
    reads fall back to defaults: i.e. a galaxy without an AGN gets
    XRB-only X-rays automatically.
    """

    #: Forms every X-ray luminosity in the state's SED unit (#1388): hat arrays in float32.
    supports_sed_unit: ClassVar[bool] = True

    config: XRaySEDComponentConfig = field(default_factory=XRaySEDComponentConfig)
    name: str = "xray"
    parameter_prefix: str = "xray_"

    def citations(self) -> tuple[str, ...]:
        """X-ray sub-blocks (XRB scaling, AGN corona) carry their citations
        via :mod:`tengri.citations.associations`; no always-required
        wrapper paper."""
        return ()

    def declared_parameters(self) -> list[ParamDeclaration]:
        r"""Free parameters this component owns.

        Returns the canonical :data:`PARAMS` tuple from
        ``tengri.components.xray._params``. The legacy ``_XRAY_PARAMS``
        bucket in ``tengri.parameters._builders`` is a derived view
        of the same tuple, so the two registration paths agree by
        construction.
        """
        return list(_XRAY_PARAMS)

    def outputs(self) -> tuple[DerivedKey, ...]:
        """Cross-component derived keys this X-ray component publishes.

        See :func:`tengri.forward.orchestrator.validate_pipeline`.

        """
        return (
            DerivedKey(
                "sed_xray",
                "erg/s/Hz",
                "X-ray luminosity contribution on pipeline wave grid",
            ),
            DerivedKey(
                "log_L_x_xrb_2_10",
                "dex",
                "log10 of the 2-10 keV luminosity of the emitted HMXB + LMXB terms "
                "[dex re erg/s]; read by the log_l_x_xrb property",
            ),
            DerivedKey(
                "log_L_x_agn_2_10",
                "dex",
                "log10 of the 2-10 keV luminosity of the emitted AGN corona "
                "[dex re erg/s]; -inf without an AGN; read by the log_l_x_agn property",
            ),
            DerivedKey(
                "log_L_x_hmxb_2_10",
                "dex",
                "log10 of the 2-10 keV luminosity of the emitted HMXB term "
                "[dex re erg/s]; read by the log_l_x_hmxb_2_10 property",
            ),
            DerivedKey(
                "log_L_x_lmxb_2_10",
                "dex",
                "log10 of the 2-10 keV luminosity of the emitted LMXB term "
                "[dex re erg/s]; read by the log_l_x_lmxb_2_10 property",
            ),
            DerivedKey(
                "log_L_x_hotgas_0p5_2",
                "dex",
                "log10 of the 0.5-2 keV luminosity of the emitted hot-gas term "
                "[dex re erg/s]; read by the log_l_x_hotgas_0p5_2 property",
            ),
            DerivedKey(
                "log_L_x_agn_total",
                "dex",
                "log10 of the unabsorbed AGN corona integrated over 0.25-1240 keV, the "
                "pcigale yang20 grid [dex re erg/s]; -inf without an AGN; read by the "
                "log_l_x_agn_total property",
            ),
            DerivedKey(
                "log_L_x_agn_14_150",
                "dex",
                "log10 of the unabsorbed AGN corona integrated over 14-150 keV [dex re erg/s]; "
                "-inf without an AGN; read by the log_l_x_agn_14_150 property and by the "
                "Kawamuro+2022 mm-core anchor",
            ),
            DerivedKey(
                "log_Lnu_2keV_30deg",
                "dex",
                "log10 of the intrinsic 2 keV monochromatic L_nu at an inclination of 30 "
                "deg (cos i = 0.866), the "
                "alpha_ox anchor [dex re erg/s/Hz]; -inf without an AGN and under lopez24; "
                "read by the log_lnu_2kev_30deg property",
            ),
        )

    def optional_inputs(self) -> tuple[DerivedKey, ...]:
        """Cross-component derived keys X-ray reads *opportunistically*.

        Read from ``state.derived`` with documented fallbacks. The
        validator does NOT require an upstream publisher, but it WILL
        check that if one is present, its units match. Catches a future
        publisher rename or unit drift without forcing every pipeline
        to instantiate stellar + AGN. Phase B of #21: see ADR-0004.
        """
        return (
            DerivedKey(
                "sfr_100myr",
                "Msun/yr",
                "SFR averaged over the last 100 Myr (stellar); scales the HMXB and "
                "hot-gas terms (as in pcigale yang20; Yang+2022 Sect. 3.3)",
            ),
            DerivedKey(
                "sfr",
                "Msun/yr",
                "Instantaneous SFR; stands in for sfr_100myr only when the SFH "
                "publishes no 100 Myr average. Falls back to 1.0",
            ),
            DerivedKey(
                "log_mstar",
                "dex",
                "Read from stellar if present; falls back to 10.0",
            ),
            DerivedKey(
                "log_L_agn_bol",
                "dex",
                "Read from AGN if present; absent means no AGN",
            ),
            DerivedKey(
                "L_2500_intrinsic",
                "erg/s/Hz",
                "Read from AGN if present; else fall back to L_2500_30deg, else L_bol->L_2500 BC",
            ),
            DerivedKey(
                "L_2500_30deg",
                "erg/s/Hz",
                "Fallback when L_2500_intrinsic unavailable (e.g. SKIRTOR monolithic path)",
            ),
            DerivedKey(
                "log_L_12um",
                "dex",
                "log10 nu L_nu(12 um) [dex re erg/s] of the AGN disc + torus + polar "
                "dust; drives the lopez24 alpha_IRX corona. Absent: no AGN, no corona",
            ),
            DerivedKey(
                "agn_cos_inc",
                "dimensionless",
                "AGN cos(i) (composable models); corona anisotropy tilt: "
                "falls back to the Yang+2020 30-degree anchor (#980)",
            ),
            DerivedKey(
                "age_weights_surviving",
                "Msun",
                "SSP surviving-mass weights (stellar): the mass-weighted age that drives "
                "the LMXB scaling",
            ),
            DerivedKey(
                "age_weights",
                "Msun",
                "SSP formed-mass weights (stellar): the fallback when no surviving "
                "weights are published",
            ),
            DerivedKey(
                "ssp_ages_yr",
                "yr",
                "SSP age grid (stellar); with age_weights gives the LMXB stellar age",
            ),
            DerivedKey(
                "log_metallicity_history",
                "dex",
                "log10(Z) per SFH bin (stellar); its present-day bin drives the "
                "Fragos+2013 HMXB metallicity term",
            ),
        )

    def precompute(
        self,
        ssp_data: Any | None = None,
        wave_grid: jnp.ndarray | None = None,
        approx: Mapping[str, bool] | None = None,
        filters: tuple[tuple[jnp.ndarray, jnp.ndarray], ...] | None = None,
    ) -> XRaySEDComponentState:
        r"""No-op precompute. X-ray is a closed-form function of (λ, params)."""
        del ssp_data, wave_grid, filters
        return XRaySEDComponentState(name=self.name)

    #: Term order of :meth:`emission_terms`, the order the shape-only tables are read in.
    TERM_NAMES: ClassVar[tuple[str, ...]] = ("hmxb", "lmxb", "hotgas", "agn")

    def term_shape_keys(self) -> dict[str, str]:
        """Registry key of each term whose shape-only band table this emitter can use.

        The XRB terms (HMXB, LMXB, hot gas) share the ``xray_xrb`` adapter; the AGN corona
        uses ``xray_corona`` (Yang+20 alpha_ox) or ``xray_corona_lopez24`` (alpha_IRX), by
        ``config.model``. Every term has an adapter, so the emitter gets all four or none.

        Returns
        -------
        dict of str to str
            ``{term: registry key}`` in :attr:`TERM_NAMES` order.

        Notes
        -----
        **JIT-compatible**: no, configuration read.
        """
        agn_key = "xray_corona_lopez24" if self.config.model == "lopez24" else "xray_corona"
        return {
            "hmxb": "xray_xrb",
            "lmxb": "xray_xrb",
            "hotgas": "xray_xrb",
            "agn": agn_key,
        }

    def apply(
        self,
        state: ForwardState,
        params: Mapping[str, jnp.ndarray],
        ssp_data: Any | None = None,
        template_data: Any | None = None,
        ztable_data: Any | None = None,
    ) -> ForwardState:
        r"""Add X-ray emission to ``state.sed_intrinsic``.

        Parameters
        ----------
        state : ForwardState
            Must carry rest-frame ``wave`` (Å). If ``sed_intrinsic`` is
            ``None`` it is initialized to zeros of the same shape.
        params : mapping
            Receives ``xray_*`` keys plus the bare ``redshift`` from
            the allowlist. Cross-component scalars (``sfr``,
            ``log_mstar``, ``L_agn_bol``) are read from
            ``state.derived`` with documented fallbacks.

        Returns
        -------
        ForwardState
            New state with ``sed_intrinsic`` updated and
            ``derived["sed_xray"]`` published for downstream readers, plus
            ``derived["log_L_x_xrb_2_10"]`` and ``derived["log_L_x_agn_2_10"]``,
            the 2-10 keV luminosities of the emitted XRB and corona terms.
        """
        wave = state.wave
        inputs = self.emitter_inputs(state.derived)

        # #1388: every X-ray luminosity is formed in the state's SED unit (hat units when on).
        unit = state.sed_unit_log10

        def _emit(w):
            t = self.emission_terms(params, w, **inputs, sed_unit_log10=unit)
            return t["hmxb"] + t["lmxb"] + t["hotgas"] + t["agn"]

        L_xray = _emit(wave)
        band_logs = self.log_band_luminosities(params, **inputs)
        derived_overrides = {
            "sed_xray": L_xray,
            "log_L_x_xrb_2_10": log10_add(band_logs["hmxb"], band_logs["lmxb"]),
            "log_L_x_agn_2_10": band_logs["agn"],
            "log_L_x_hmxb_2_10": band_logs["hmxb"],
            "log_L_x_lmxb_2_10": band_logs["lmxb"],
            "log_L_x_hotgas_0p5_2": band_logs["hotgas"],
            "log_L_x_agn_total": band_logs["agn_total"],
            "log_L_x_agn_14_150": band_logs["agn_14_150"],
            "log_Lnu_2keV_30deg": band_logs["lnu_2kev_30deg"],
        }

        # Precompute LUT families (#624): X-ray is additive and unattenuated.
        # Spectroscopy: a pixel is a point-sample, so evaluating at the pixel
        # wavelength is exact.
        from tengri.components._band_projection import project_additive_onto_photometry

        filter_eff = state.derived.get("filter_eff_waves")
        if filter_eff is not None:
            band = _term_band_response(template_data, "xray", params)
            bands = state.derived.get("phot_band_spec")

            # Compute precomputed photometry if band response is available.
            precomputed = None
            shape = None
            if band is None:
                # A shape parameter is free: each term's band flux comes from its shape-only
                # table at the current shape, times the term at its own reference wavelength.
                shape = _term_shape_response(template_data, "xray", params, self.TERM_NAMES)
            if shape is not None:
                ref = self.emission_terms(params, shape["lam_ref"], **inputs, sed_unit_log10=unit)
                amps = jnp.stack([t[i] for i, t in enumerate(ref.values())])
                precomputed = amps @ shape["R"]
            if band is not None:
                # Exact fast path. X-ray is a sum of rank-1 terms; HMXB, LMXB, hot
                # gas, corona: each a scalar amplitude times a spectral shape fixed
                # by the (fixed) shape parameters. Their *sum* is not rank-1: HMXB
                # (Gamma=2.0) and LMXB (Gamma=1.56) carry different photon indices, so
                # the mix shifts with SFR and stellar mass. Integrating each term
                # separately at build time is therefore exact where integrating the
                # total would not be. See
                # tengri.components._term_response_table.additive_term_band_response.
                ref = self.emission_terms(params, band["lam_ref"], **inputs, sed_unit_log10=unit)
                amps = jnp.stack([t[i] for i, t in enumerate(ref.values())]) / band["S_ref"]
                precomputed = amps @ band["R"]

            # Resolved only for the dense branch, which is the only one that reads
            # it. ``require_redshift`` RAISES on a params dict without 'redshift',
            # so hoisting it above this condition would make a band-response model
            # fail where it used to work.
            z_xray = (
                jnp.asarray(require_redshift(params, "components.xray.component.apply"))
                if precomputed is None and bands is not None
                else None
            )

            # Project onto observed-frame photometric filters.
            derived_overrides["xray_phot_lnu_precomp"] = project_additive_onto_photometry(
                precomputed,
                L_xray,
                wave,
                filter_eff,
                bands,
                z_xray,
                fallback_fn=_emit,
            )

            # The REST band (#1148): ``phot_rest_fnu`` projects at z=0, so its
            # filter samples the pivot itself, not pivot/(1+z). Same emission,
            # different wavelengths: reusing the observed-band value here is
            # what made the LUT report a different quantity from the exact path.
            _rb_eff = state.derived.get("filter_restband_eff_waves")
            if _rb_eff is not None:
                derived_overrides["xray_restband_lnu_precomp"] = _emit(_rb_eff)
        spec_eff = state.derived.get("spec_eff_waves")
        if spec_eff is not None:
            derived_overrides["xray_spec_lnu_precomp"] = _emit(spec_eff)

        return state.add_intrinsic(L_xray).with_(
            derived=state.derived.with_(**derived_overrides),
        )

    #: Cross-component scalars this emitter reads off ``state.derived``, with two
    #: deliberately distant probe draws: see
    #: ``tengri.components._term_response_table.additive_term_band_response``. Every term
    #: must come back *proportional* between the two, or it is not rank-1 and earns no
    #: constant band response. Every value is nonzero on purpose, so a term that stays identically
    #: zero across both draws is zero for a structural reason, not a probe artifact.
    EMITTER_PROBE_INPUTS: ClassVar[tuple[dict[str, float], dict[str, float]]] = (
        {
            "sfr": 1.0,
            "stellar_mass": 1.0e10,
            "stellar_age_gyr": 1.0,
            # Not Z_SUN, deliberately: these are probe draws, not a solar
            # anchor, and writing the constant here would invite someone to
            # import it and couple the probe to a value it has no stake in.
            "metallicity_z": 0.0150,
            "l_2500": 1.0e29,
            "cos_inc": 0.9,
            "log_l_12um": 43.0,
        },
        {
            "sfr": 50.0,
            "stellar_mass": 3.0e11,
            "stellar_age_gyr": 8.0,
            # Deliberately not the other draw's Z: metallicity scales the HMXB
            # amplitude only (Gamma_HMXB is a shape parameter and is untouched),
            # so the term stays rank-1 across the pair while the probe actually
            # exercises the axis. Equal values would let a metallicity-blind
            # HMXB pass the proportionality check unnoticed.
            "metallicity_z": 0.0040,
            "l_2500": 7.0e31,
            "cos_inc": 0.3,
            "log_l_12um": 45.5,
        },
    )

    def emitter_inputs(self, derived: Mapping[str, Any]) -> dict[str, jnp.ndarray]:
        r"""Reduce ``state.derived`` to the scalars :meth:`emission_terms` needs.

        Owns the two fallback chains, so they exist in exactly one place.

        Parameters
        ----------
        derived : mapping
            ``state.derived``.

        Returns
        -------
        dict
            ``sfr`` [Msun/yr], ``stellar_mass`` [Msun], ``stellar_age_gyr`` [Gyr],
            ``metallicity_z`` [mass fraction], ``l_2500`` [erg/s/Hz],
            ``cos_inc`` [dimensionless], ``log_l_12um`` [dex re erg/s].
        """
        # X-CIGALE >= 2022 reads ``sfh.sfr100Myrs`` for the HMXB and hot-gas terms
        # (pcigale yang20.py:164; Yang+2022, Sect. 3.3): HMXB emission varies on
        # ~10 Myr timescales, so the instantaneous SFR is not the adopted
        # quantity. The instantaneous value stands in only for an SFH
        # that publishes no 100 Myr average.
        sfr = jnp.asarray(derived.get("sfr_100myr", derived.get("sfr", 1.0)))
        # Contract: stellar publishes log_mstar (log10 M_⊙). xray_total
        # takes M_* in M_⊙; exponentiate at the boundary.
        log_mstar = jnp.asarray(derived.get("log_mstar", 10.0))
        stellar_mass = 10.0**log_mstar
        _log_l_bol_pub = derived.get("log_L_agn_bol")
        log_l_agn_bol = (
            jnp.asarray(-jnp.inf) if _log_l_bol_pub is None else jnp.asarray(_log_l_bol_pub)
        )

        # The LMXB scaling is a steep polynomial in the stellar-population age
        # (Fragos+2013, Eq. 4: L_X/M_star against the "mass-weighted mean stellar
        # age of the population"), so it must see the galaxy's actual age, not
        # the 1 Gyr default; without it the LMXB, which dominates the galaxy
        # X-ray, over-predicts by ~3x for an evolved (~3 Gyr) population.
        #
        # The age is weighted by the SURVIVING mass per SSP age bin, the same
        # stellar mass (``log_mstar``) the LMXB luminosity multiplies, so the
        # relation's age and mass describe one population. Weighting by the
        # formed mass (``age_weights``) overstated the age by 1.7% on a delayed
        # tau = 1 Gyr, 5 Gyr SFH (3.1755 against 3.1247 Gyr) and so understated
        # the LMXB by about 2%. CIGALE's ``stellar.age_m_star`` is also
        # surviving-mass weighted (``bc03.py``: weights ``m_star * sfh``), but
        # that is agreement, not the definition. Falls back to the formed-mass
        # weights when the stellar component publishes no surviving ones, and to
        # 1 Gyr only if there are no weights at all.
        # A declared-but-unpublished optional input arrives as a 0-d zero, not as
        # a missing key; the shared helper reads "absent" as "sums to zero".
        stellar_age_gyr = lmxb_stellar_age_gyr(
            derived.get("age_weights_surviving", 0.0),
            derived.get("age_weights", 0.0),
            derived.get("ssp_ages_yr", 0.0),
        )

        # The HMXB half of Fragos+2013 (Eq. 3) is a quartic in Z, and steeper than the
        # LMXB age term above: an 18x spread across met_logzsol in [-1, +0.3].
        # HMXBs trace the instantaneous SFR, so the metallicity that matters is
        # the one the *young* population was born with, the present-day bin of
        # the history, index 0, the same reduction the nebular component uses.
        # Published in absolute log10(Z), which is what xray_xrb wants and what
        # makes this correct for every SSP library: BASTI calls 0.0200 solar
        # and MIST 0.0142, but both tabulate absolute Z, so nothing here has to
        # know which grid is loaded.
        #
        # Until #1755 this read the key "metallicity_z", which no component has
        # ever published, so the fallback was the only reachable value and the
        # fitted metallicity moved the HMXB term not at all. Same failure as the
        # det_hmxb/det_lmxb offsets in #1706, one argument over.
        metallicity_z = metallicity_from_history(derived.get("log_metallicity_history"))

        # Compute l_2500_30deg with fallback chain:
        # 1. L_2500_intrinsic from composable AGN (un-reddened disc shape)
        # 2. L_2500_30deg from SKIRTOR or other torus models
        # 3. L_bol -> L_2500 via BC = 5.15 (Shen+2008, 3000 A value) as last resort
        l_2500 = corona_l_2500(
            derived.get("L_2500_intrinsic", 0.0),
            derived.get("L_2500_30deg", 0.0),
            log_l_agn_bol,
        )
        # The α_ox relations predict the corona seen at the Yang+2020 30°
        # reference; ``xray_anisotropy`` then tilts it to the model's own AGN
        # sightline, exactly as X-CIGALE reads cos i from its AGN module
        # (yang20.py). Components only see their prefix-matched param slice,
        # so the inclination arrives on the derived channel like L_2500.
        # Without this the corona was stuck face-on (a flat ×1.072) and
        # ``agn_cos_inc`` was a silent no-op for the X-ray block (#980).
        # No published AGN inclination → stay at the anchor (factor 1).
        cos_inc = jnp.asarray(derived.get("agn_cos_inc", COS_INC_REF_30DEG))
        # Lopez+2024 (lopez24) ties the corona to the nuclear 12 µm luminosity of
        # the AGN components, L(2-10 keV) = νLν(12 µm) / 10^α_IRX. The AGN
        # publishes it in log space (νLν ~ 1e45 erg/s is past the float32
        # ceiling); absent means there is no AGN in the model, and -inf is the
        # exact-zero sentinel the corona emitter reads.
        _log_l_12um_pub = derived.get("log_L_12um")
        log_l_12um = (
            jnp.asarray(-jnp.inf) if _log_l_12um_pub is None else jnp.asarray(_log_l_12um_pub)
        )

        return {
            "sfr": sfr,
            "stellar_mass": stellar_mass,
            "stellar_age_gyr": stellar_age_gyr,
            "metallicity_z": metallicity_z,
            "l_2500": l_2500,
            "cos_inc": cos_inc,
            "log_l_12um": log_l_12um,
        }

    def emission_terms(
        self,
        params: Mapping[str, jnp.ndarray],
        wave: jnp.ndarray,
        *,
        sfr: jnp.ndarray,
        stellar_mass: jnp.ndarray,
        stellar_age_gyr: jnp.ndarray,
        metallicity_z: jnp.ndarray,
        l_2500: jnp.ndarray,
        cos_inc: jnp.ndarray,
        log_l_12um: jnp.ndarray,
        sed_unit_log10: float = 0.0,
    ) -> dict[str, jnp.ndarray]:
        r"""The additive terms of the X-ray SED, unsummed.

        Single source of truth: :meth:`apply` sums these to build the SED, and the
        build-time band-response precompute integrates *these same terms* through the
        filters. Two paths, one definition: so they cannot drift.

        Parameters
        ----------
        params : mapping
            Full (un-sliced) parameter dict; reads the ``xray_*`` keys.
        wave : array_like, shape (n_wave,)
            Rest-frame wavelength grid [Angstrom].
        sfr : array_like, scalar
            SFR averaged over the last 100 Myr [Msun/yr] (as in pcigale yang20;
            Yang et al. 2022, Sect. 3.3): sets the HMXB and hot-gas amplitudes.
        stellar_mass : array_like, scalar
            Stellar mass [Msun]: sets the LMXB amplitude.
        stellar_age_gyr : array_like, scalar
            Surviving-mass-weighted stellar age [Gyr]: Fragos+2013 Eq. 4 LMXB age term.
        metallicity_z : array_like, scalar
            Present-day metallicity [mass fraction, absolute Z]: Fragos+2013
            HMXB metallicity term. []
        l_2500 : array_like, scalar
            Disc L_nu at rest-frame 2500 A seen at 30 deg [erg/s/Hz]; drives the
            corona through the alpha_ox relation (``yang20``).
        cos_inc : array_like, scalar
            Cosine of the AGN inclination [dimensionless]; a Yang+2022 anisotropy
            factor, hence a pure *amplitude* term, not a spectral shape.
        log_l_12um : array_like, scalar
            ``log10`` of the AGN nu L_nu at 12 micron [dex re erg/s]; drives the
            corona through alpha_IRX (``lopez24``). ``-inf``: no AGN.
        sed_unit_log10 : float, optional
            log10 of the SED unit the terms are returned in [dex] (#1388): each term is
            ``L_nu / 10**sed_unit_log10``. Default 0.0, physical [erg/s/Hz].

        Returns
        -------
        dict of ndarray, each shape (n_wave,)
            ``{"hmxb", "lmxb", "hotgas", "agn"}`` [erg/s/Hz].

        Notes
        -----
        **JIT/grad/vmap-safe.** Pure ``jnp``; the model branch is a static config read.

        Each term is *rank-1* in wavelength, a scalar amplitude times a spectral shape
        set only by the shape parameters (photon indices, the corona's ``E_cut``, ``log_nh``;
        the XRB cutoff is the fixed 100 keV of Yang+2020). The
        amplitudes need not be *linear* in their inputs, and are not: ``alpha_ox``
        depends on ``log10(l_2500)``, so the corona amplitude is a power law in it. That
        is irrelevant: it is still a scalar, and a scalar is all the factorization needs.

        The *total* is not rank-1: HMXB (Gamma=2.0) and LMXB (Gamma=1.56) carry different
        photon indices, so the HMXB/LMXB mix (and hence the summed spectral shape)
        shifts with SFR and stellar mass. That is why the terms are exposed separately.
        """
        if self.config.model == "lopez24":
            # α_IRX corona (Lopez+2024): L_X(2-10 keV) = νLν(12µm) / 10^α_IRX,
            # shared Fragos+2013 XRBs (age-aware LMXB, #854) + hot gas.
            return xray_total_lopez24_terms(
                wave,
                sfr=sfr,
                stellar_mass=stellar_mass,
                stellar_age_gyr=stellar_age_gyr,
                metallicity_z=metallicity_z,
                log_l_12um_erg=log_l_12um,
                alpha_irx=jnp.asarray(params["xray_alpha_irx"]),
                gamma_hmxb=jnp.asarray(params["xray_gamma_hmxb"]),
                gamma_lmxb=jnp.asarray(params["xray_gamma_lmxb"]),
                gamma_agn=jnp.asarray(params["xray_gamma_agn"]),
                E_cut=jnp.asarray(params["xray_E_cut"]),
                log_nh=jnp.asarray(params["xray_log_nh"]),
                log_L_hmxb_offset=jnp.asarray(params["xray_det_hmxb"]),
                log_L_lmxb_offset=jnp.asarray(params["xray_det_lmxb"]),
                sed_unit_log10=sed_unit_log10,
            )
        # ``alpha_ox`` is derived from ``l_2500_30deg`` via the Just+2007
        # relation inside ``xray_total`` (#722, the disc 2500 A now drives
        # the X-ray corona). ``xray_delta_alpha_ox`` is now a live *offset* knob
        # (default 0.0 = pure empirical alpha_ox(L_2500); negative hardens
        # the corona, positive softens it). See ADR-0009 / xray_precompute.py
        # line 149 for the delta semantics.
        return xray_total_terms(
            wave,
            sfr=sfr,
            stellar_mass=stellar_mass,
            stellar_age_gyr=stellar_age_gyr,
            metallicity_z=metallicity_z,
            l_2500_30deg=l_2500,
            gamma_hmxb=jnp.asarray(params["xray_gamma_hmxb"]),
            gamma_lmxb=jnp.asarray(params["xray_gamma_lmxb"]),
            gamma_agn=jnp.asarray(params["xray_gamma_agn"]),
            E_cut=jnp.asarray(params["xray_E_cut"]),
            delta_alpha_ox=self._delta_alpha_ox(params, l_2500),
            cos_inc=cos_inc,
            a1=jnp.asarray(params["xray_a1"]),
            a2=jnp.asarray(params["xray_a2"]),
            log_nh=jnp.asarray(params["xray_log_nh"]),
            # Fragos+2013 XRB luminosity offsets (#1706). ``xray_xrb_terms`` has
            # accepted these all along; the component simply never passed them,
            # so both were free parameters that nothing read.
            log_L_hmxb_offset=jnp.asarray(params["xray_det_hmxb"]),
            log_L_lmxb_offset=jnp.asarray(params["xray_det_lmxb"]),
            sed_unit_log10=sed_unit_log10,
        )

    def log_band_luminosities(
        self,
        params: Mapping[str, jnp.ndarray],
        *,
        sfr: jnp.ndarray,
        stellar_mass: jnp.ndarray,
        stellar_age_gyr: jnp.ndarray,
        metallicity_z: jnp.ndarray,
        l_2500: jnp.ndarray,
        cos_inc: jnp.ndarray,
        log_l_12um: jnp.ndarray,
    ) -> dict[str, jnp.ndarray]:
        r"""``log10`` band luminosities of the terms :meth:`emission_terms` emits.

        The registered X-ray properties are projections of the emitted terms, not
        independent relations: this takes the same inputs and parameters as
        :meth:`emission_terms` and returns what each emitted term integrates to,
        so the property and the SED cannot describe different galaxies.

        Parameters
        ----------
        params : mapping
            Full (un-sliced) parameter dict; reads the ``xray_*`` keys.
        sfr, stellar_mass, stellar_age_gyr, metallicity_z, l_2500, cos_inc, log_l_12um
            As in :meth:`emission_terms`.

        Returns
        -------
        dict of ndarray, scalar
            ``{"hmxb", "lmxb", "agn"}`` over 2-10 keV and ``"hotgas"`` over
            0.5-2 keV [dex re erg/s]; ``-inf`` for a term that is exactly zero.

        Notes
        -----
        **JIT/grad/vmap-safe** and float32-safe: every quantity is a ``log10``.
        """
        offsets = {
            "log_L_hmxb_offset": jnp.asarray(params["xray_det_hmxb"]),
            "log_L_lmxb_offset": jnp.asarray(params["xray_det_lmxb"]),
        }
        if self.config.model == "lopez24":
            return xray_total_lopez24_log_band_luminosities(
                sfr=sfr,
                stellar_mass=stellar_mass,
                stellar_age_gyr=stellar_age_gyr,
                metallicity_z=metallicity_z,
                log_l_12um_erg=log_l_12um,
                alpha_irx=jnp.asarray(params["xray_alpha_irx"]),
                gamma_agn=jnp.asarray(params["xray_gamma_agn"]),
                E_cut=jnp.asarray(params["xray_E_cut"]),
                log_nh=jnp.asarray(params["xray_log_nh"]),
                **offsets,
            )
        return xray_total_log_band_luminosities(
            sfr=sfr,
            stellar_mass=stellar_mass,
            stellar_age_gyr=stellar_age_gyr,
            metallicity_z=metallicity_z,
            l_2500_30deg=l_2500,
            gamma_agn=jnp.asarray(params["xray_gamma_agn"]),
            E_cut=jnp.asarray(params["xray_E_cut"]),
            delta_alpha_ox=self._delta_alpha_ox(params, l_2500),
            cos_inc=cos_inc,
            a1=jnp.asarray(params["xray_a1"]),
            a2=jnp.asarray(params["xray_a2"]),
            log_nh=jnp.asarray(params["xray_log_nh"]),
            **offsets,
        )

    def _delta_alpha_ox(self, params: Mapping[str, jnp.ndarray], l_2500: jnp.ndarray):
        r"""The α_ox offset from the Just+2007 relation the yang20 corona uses [dex].

        ``delta`` mode reads ``xray_delta_alpha_ox``. ``absolute`` mode reads
        ``xray_alpha_ox`` and forms ``alpha_ox - alpha_ox_from_l2500(L_2500)`` per draw,
        so the corona then sees ``alpha_ox`` exactly. The relation is clamped to its
        calibrated L_2500 range (#861), and the same clamp is applied inside the
        corona, so the two cannot disagree.

        Parameters
        ----------
        params : mapping
            Full parameter dict; reads ``xray_delta_alpha_ox`` or ``xray_alpha_ox``.
        l_2500 : array_like, scalar
            Disc L_nu at rest-frame 2500 A [erg/s/Hz]; 0 without an AGN.

        Returns
        -------
        ndarray, scalar
            Offset ``delta`` [dex] added to the Just+2007 alpha_ox.

        Notes
        -----
        **JIT/grad/vmap-safe**: the mode is a static config read; ``L_2500`` is a
        log-clamped scalar and never forms an erg/s linear intermediate.
        """
        if self.config.alpha_ox_mode == "absolute":
            return jnp.asarray(params["xray_alpha_ox"]) - alpha_ox_from_l2500(l_2500)
        return jnp.asarray(params["xray_delta_alpha_ox"])


# ─────────────────────────────────────────────────────────────────────
# Xray group property registration (Phase 1B)
# ─────────────────────────────────────────────────────────────────────


def _l_x_xrb_fn(state, params):
    """X-ray luminosity from X-ray binaries [Lsun].

    **Breaking, no alias (#1206 §B).** Returns Lsun, not erg/s: the HMXB
    coefficient alone is 2.6e39, past float32's 3.4e38 ceiling, so the erg/s
    form is ``inf`` at any star formation rate, including zero. Converts the
    float32-safe ``log_l_x_xrb`` companion with one ``pow10(log_x -
    LOG10_L_SUN)`` rather than forming the erg/s value first.
    """
    from tengri.utils.scale import pow10
    from tengri.utils.sed_quantities import LOG10_L_SUN

    return pow10(_log_l_x_xrb_fn(state, params) - LOG10_L_SUN)


def _l_x_agn_fn(state, params):
    """X-ray luminosity from AGN [Lsun]; 0.0 when no AGN is present.

    **Breaking, no alias (#1206 §B).** Returns Lsun, not erg/s (~1e40-1e45
    erg/s, ``inf`` in float32). Converts the float32-safe ``log_l_x_agn``
    companion, whose own ``-inf`` "no AGN" sentinel powers back to exactly
    0.0, matching the legacy inactive-AGN behavior.
    """
    from tengri.utils.scale import pow10
    from tengri.utils.sed_quantities import LOG10_L_SUN

    return pow10(_log_l_x_agn_fn(state, params) - LOG10_L_SUN)


def _l_x_total_fn(state, params):
    """Total X-ray luminosity (XRB + AGN) [Lsun].

    **Breaking, no alias (#1206 §B).** Returns Lsun, not erg/s. Converts the
    float32-safe ``log_l_x_total`` companion with one ``pow10``.
    """
    from tengri.utils.scale import pow10
    from tengri.utils.sed_quantities import LOG10_L_SUN

    return pow10(_log_l_x_total_fn(state, params) - LOG10_L_SUN)


def _log_l_x_xrb_fn(state, params):
    """log10 2-10 keV luminosity of the emitted HMXB + LMXB terms [dex re erg/s].

    Read from the X-ray component's own publication (``log_L_x_xrb_2_10``), the
    band integral of the terms :meth:`XRaySEDComponent.emission_terms` puts in
    the SED: the SFR timescale, metallicity, stellar age and XRB offsets are
    whatever the emitted spectrum used.
    """
    return jnp.asarray(state.derived["log_L_x_xrb_2_10"])


def _log_l_x_agn_fn(state, params):
    """log10 2-10 keV luminosity of the emitted AGN corona [dex re erg/s]; -inf without an AGN.

    Read from the X-ray component's own publication (``log_L_x_agn_2_10``), the
    band integral of the corona term in the SED: absorber, scattered fraction,
    anisotropy and the model's own anchor (L_2500 for ``yang20``, 12 um for
    ``lopez24``) are whatever the emitted spectrum used. The ``-inf`` sentinel
    is "no corona": it powers back to exactly 0.0 in the linear sibling.
    """
    return jnp.asarray(state.derived["log_L_x_agn_2_10"])


def _log_l_x_hmxb_fn(state, params):
    """log10 2-10 keV luminosity of the emitted HMXB term [dex re erg/s]."""
    return jnp.asarray(state.derived["log_L_x_hmxb_2_10"])


def _log_l_x_lmxb_fn(state, params):
    """log10 2-10 keV luminosity of the emitted LMXB term [dex re erg/s]."""
    return jnp.asarray(state.derived["log_L_x_lmxb_2_10"])


def _log_l_x_hotgas_fn(state, params):
    """log10 0.5-2 keV luminosity of the emitted hot-gas term [dex re erg/s]."""
    return jnp.asarray(state.derived["log_L_x_hotgas_0p5_2"])


def _log_l_x_agn_total_fn(state, params):
    """log10 luminosity of the emitted AGN corona over 0.25-1240 keV [dex re erg/s]."""
    return jnp.asarray(state.derived["log_L_x_agn_total"])


def _log_l_x_agn_14_150_fn(state, params):
    """log10 luminosity of the unabsorbed AGN corona over 14-150 keV [dex re erg/s]."""
    return jnp.asarray(state.derived["log_L_x_agn_14_150"])


def _log_lnu_2kev_30deg_fn(state, params):
    """log10 intrinsic L_nu(2 keV) at an inclination of 30 deg (cos i = 0.866) [dex re "
    "erg/s/Hz]."""
    return jnp.asarray(state.derived["log_Lnu_2keV_30deg"])


def _log_l_x_total_fn(state, params):
    """log10 total X-ray luminosity (XRB + AGN) [dex re erg/s]."""
    from jax.scipy.special import logsumexp

    from tengri.utils.scale import LN10

    log_xrb = _log_l_x_xrb_fn(state, params)
    log_agn = _log_l_x_agn_fn(state, params)
    # The sum of two luminosities is a logsumexp of their logs, and an inactive AGN
    # at -inf drops out of it exactly, which is why the branch above returns -inf
    # rather than 0.0.
    stacked = jnp.stack(jnp.broadcast_arrays(log_xrb, log_agn))
    return logsumexp(LN10 * stacked, axis=0) / LN10


from tengri.forward.properties import Property, register_properties

_XRAY_PROPERTIES = {
    "l_x_xrb": Property(
        units="Lsun",
        group="xray",
        doc="X-ray luminosity from X-ray binaries. `l_x_xrb = 10**(log_l_x_xrb - log10(L_sun))`",
        fn=_l_x_xrb_fn,
    ),
    "l_x_agn": Property(
        units="Lsun",
        group="xray",
        doc="X-ray luminosity from AGN. `l_x_agn = 10**(log_l_x_agn - log10(L_sun))`",
        fn=_l_x_agn_fn,
    ),
    "l_x_total": Property(
        units="Lsun",
        group="xray",
        doc="Total X-ray luminosity (XRB + AGN). `l_x_total = 10**(log_l_x_total - log10(L_sun))`",
        fn=_l_x_total_fn,
    ),
    # Float32-safe companions (#1534). The HMXB coefficient alone is 2.6e39, past
    # float32's 3.4e38 ceiling, so the linear forms above are `inf` there at ANY
    # star formation rate: including zero. These are computed in log throughout,
    # not by taking a log of the linear value, which would inherit the overflow.
    "log_l_x_xrb": Property(
        units="dex",
        group="xray",
        doc="log10 X-ray luminosity from X-ray binaries [dex re erg/s]; "
        "float32-safe form of `l_x_xrb`",
        fn=_log_l_x_xrb_fn,
    ),
    "log_l_x_agn": Property(
        units="dex",
        group="xray",
        doc="log10 X-ray luminosity from AGN [dex re erg/s]; float32-safe form of "
        "`l_x_agn`. -inf when no AGN is present, where the linear form is 0.0",
        fn=_log_l_x_agn_fn,
    ),
    "log_l_x_total": Property(
        units="dex",
        group="xray",
        doc="log10 total X-ray luminosity (XRB + AGN) [dex re erg/s]; "
        "float32-safe form of `l_x_total`",
        fn=_log_l_x_total_fn,
    ),
    # Per-term luminosities (#2661): the emitted terms, each integrated over its band.
    "log_l_x_hmxb_2_10": Property(
        units="dex",
        group="xray",
        doc="log10 2-10 keV luminosity of the HMXB term [dex re erg/s]",
        fn=_log_l_x_hmxb_fn,
    ),
    "log_l_x_lmxb_2_10": Property(
        units="dex",
        group="xray",
        doc="log10 2-10 keV luminosity of the LMXB term [dex re erg/s]",
        fn=_log_l_x_lmxb_fn,
    ),
    "log_l_x_hotgas_0p5_2": Property(
        units="dex",
        group="xray",
        doc="log10 0.5-2 keV luminosity of the hot-gas term [dex re erg/s]",
        fn=_log_l_x_hotgas_fn,
    ),
    "log_l_x_agn_total": Property(
        units="dex",
        group="xray",
        doc="log10 luminosity of the unabsorbed AGN corona integrated over 0.25-1240 keV, "
        "the pcigale yang20 grid [dex re erg/s]; -inf without an AGN",
        fn=_log_l_x_agn_total_fn,
    ),
    "log_l_x_agn_14_150": Property(
        units="dex",
        group="xray",
        doc="log10 luminosity of the unabsorbed AGN corona integrated over 14-150 keV "
        "[dex re erg/s]; -inf without an AGN",
        fn=_log_l_x_agn_14_150_fn,
    ),
    "log_lnu_2kev_30deg": Property(
        units="dex",
        group="xray",
        doc="log10 intrinsic 2 keV monochromatic L_nu at an inclination of 30 deg (cos i = "
        "0.866), the alpha_ox "
        "anchor [dex re erg/s/Hz]; -inf without an AGN and under lopez24",
        fn=_log_lnu_2kev_30deg_fn,
    ),
}

register_properties("xray", _XRAY_PROPERTIES)

del Property, register_properties, _XRAY_PROPERTIES


# Register in the unified component dispatch table so build_components resolves
# the X-ray component via _resolve_registry_component (single dispatch, #845)
# instead of importing the class directly.
from tengri.components.sed_model_component import _REGISTRY

_REGISTRY["xray"] = XRaySEDComponent

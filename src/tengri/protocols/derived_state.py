# SPDX-License-Identifier: BSD-3-Clause
"""Typed container for cross-component derived quantities on :attr:`ForwardState.derived`.

``DerivedState`` is a frozen dataclass with one field per documented
inter-component quantity (``L_ir``, ``lnu_age``, …). Writers go through
``state.derived.with_(L_ir=...)``; a typo (``L_ie``) becomes a
``TypeError`` at trace time instead of a silent missing key.

Read sites keep using mapping syntax (``state.derived.get("L_ir", 0.0)``,
``state.derived["lnu_age"]``, ``"L_ir" in state.derived``): DerivedState
implements ``__getitem__``, ``.get()``, ``__contains__``, ``keys()``,
``items()``, ``values()``, ``__iter__``, and ``__len__``. A field whose
value is ``None`` reads as "not present", so missing quantities behave
like a missing dict key.

Unknown-key errors include a Levenshtein-2 ``Did you mean: ...`` hint.

Adding a new derived key: add a field here, then add the same key to
``_CANONICAL_UNITS`` in :mod:`tengri.forward.orchestrator`. The field
set is hand-maintained on purpose; same friction model as the
inputs/outputs declaration on each component (ADR-0009), and a
deliberate guard against ``derived`` becoming a junk drawer.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field, fields
from typing import Any

import jax.numpy as jnp

__all__ = ["DerivedState"]


_MISSING = object()  # sentinel for .get(name) without default; match dict.get


@dataclass(frozen=True)
class DerivedState:
    r"""Typed container for cross-component derived data.

    Fields mirror the canonical derived keys one-for-one; every canonical
    derived key has a field with the same name. ``None`` means "not populated
    by any upstream component".

    Mutation via :meth:`with_` (the same pattern
    :class:`tengri.protocols.ForwardState` uses); never assign in place
    because the dataclass is frozen.

    Dict compatibility
    ------------------

    All of these work, returning ``True`` / the value / iterating
    non-None fields exactly as a plain ``dict`` would::

        "L_ir" in bundle
        bundle["L_ir"]
        bundle.get("L_ir", 0.0)
        bundle.keys()
        bundle.items()
        bundle.values()
        list(bundle)
        len(bundle)

    JAX pytree
    ----------

    Registered with :func:`jax.tree_util.register_dataclass` so the
    bundle can ride through ``jax.lax.scan`` / ``jax.tree_map`` along
    with the rest of :class:`ForwardState`. Every field is a *data*
    field: JAX traces each one. ``None`` defaults are static at trace time; switching which fields
    are populated invalidates the JIT cache, which is acceptable because a given
    :class:`tengri.SEDModel` pins its component list at construction.
    """

    # Stellar: formed/surviving mass + SFR variants
    #
    # ``log_mstar`` falls back to the formed mass when the SSP grid carries no
    # mass-remaining table, because downstream normalization needs *a* mass.
    # ``log_mstar_surviving`` does not: it is NaN when the grid cannot answer,
    # so the user-facing ``stellar_mass_surviving`` and ``ssfr`` properties never
    # silently report the formed mass as the surviving one (#1131).
    log_mstar: jnp.ndarray | None = None
    log_mstar_formed: jnp.ndarray | None = None
    log_mstar_surviving: jnp.ndarray | None = None
    sfr: jnp.ndarray | None = None
    sfr_10myr: jnp.ndarray | None = None
    sfr_100myr: jnp.ndarray | None = None

    # Stellar: age-resolved tensors and ionizing rate
    L_age: jnp.ndarray | None = None
    #: float32-safe companion to ``L_age`` (#1534). ``L_age`` is ~1e42-1e46
    #: erg/s and reads as ``inf`` in pure float32; ``-inf`` here means a bin
    #: genuinely emits nothing, ``+inf`` that the input was corrupt (#1527).
    #: Linear erg/s (or photons/s) value: ~1e42 to 1e49, above the float32
    #: maximum 3.4e38, so it reads inf when the model runs in float32 (JAX
    #: x64 off), exactly as before #1388. Read log_L_age in float32; it is finite.
    log_L_age: jnp.ndarray | None = None
    lnu_age: jnp.ndarray | None = None
    #: Per-age-interval L_nu [erg/s/Hz], shape (n_interval, n_wave):
    #: ``sum_a F_j(a) lnu_age(a)`` for the stellar component's
    #: ``age_boundaries_yr`` (``F_j`` from ``age_boundary_younger_fraction``).
    #: Published only when an attenuator asks for its grouped age mixture
    #: (``StellarSEDComponentConfig.publish_interval_spectra``).
    lnu_interval: jnp.ndarray | None = None
    # DSPS joint (metallicity, age) weights and the total_mass x L_sun scaling,
    # published so DustSEDComponent can evaluate L_ir from a precomputed
    # bolometric (tau_bc, tau_diff) LUT instead of the full stellar cube.
    joint_weights: jnp.ndarray | None = None
    #: Metallicity-read joint for the exact contractions (#3434, phase 2): (n_met, n_age)
    #: on a declared scatter, (1, n_age) age marginal when undeclared; with the galaxy's
    #: log Z (scalar or per age) and the SSP metallicity nodes it is read over.
    met_exact_joint: jnp.ndarray | None = None
    met_exact_z: jnp.ndarray | None = None
    met_exact_lgmet: jnp.ndarray | None = None
    #: log10(total_mass x L_sun) [dex]. The linear erg/s scale is ~1e43 for a
    #: 1e10 Msun galaxy and overflows float32 for any galaxy above ~9e4 Msun, so
    #: only the log form is published (#1206, #3149).
    log_stellar_mass_scale: jnp.ndarray | None = None
    #: Lower [alpha/Fe] node index ``ia`` and fraction ``fa`` of the model's
    #: ``met_alpha_fe`` on a 4D grid, shape () each, or (n_age,) each under
    #: ``alpha_fe_evolving`` (one bracket per SSP age): the bracket the stellar
    #: component collapses its own cube at. Published only on a grid with an
    #: [alpha/Fe] axis; the dust energy-balance LUT collapses its alpha axis at
    #: the same bracket. ``None`` on a 3D grid.
    stellar_alpha_bracket_index: jnp.ndarray | None = None
    stellar_alpha_bracket_fraction: jnp.ndarray | None = None
    ssp_ages_yr: jnp.ndarray | None = None
    age_weights: jnp.ndarray | None = None
    #: Surviving mass per SSP age bin [Msun], shape (n_age,): ``age_weights`` times
    #: each node's mass-remaining fraction, summed over metallicity. Sums to
    #: ``10**log_mstar``. Fragos+2013's LMXB age is the mass-weighted age of the
    #: population's current stars, so the X-ray component weights by this.
    age_weights_surviving: jnp.ndarray | None = None
    #: Linear erg/s (or photons/s) value: ~1e42 to 1e49, above the float32
    #: maximum 3.4e38, so it reads inf when the model runs in float32 (JAX
    #: x64 off), exactly as before #1388. Read log_nion in float32; it is finite.
    nion: jnp.ndarray | None = None
    log_nion: jnp.ndarray | None = None
    #: Per-age ionizing luminosity [erg/s], shape (n_age,). Computed from
    #: the ionizing-wavelength slice (λ < LYMAN_LIMIT_AA × 2) via the same
    #: Q_H pathway. Published for nebular and dust components to compute
    #: LyC credits without materializing the full stellar SED (FeaturePrecomp
    #: guards G1/G2). Combined via ``log10_age_sum_lyc`` to yield whole-
    #: population ``log_L_lyc`` and per-age variants.
    #:
    #: A per-age *weighted* credit (e.g. the young/birth-cloud-only share
    #: two_component's ``lyc_reprocessed_by='young'`` needs) should NOT reduce
    #: THIS array with ``log10_age_sum_lyc(log_L_lyc_age, weights=...)``:
    #: that pays for peak-factoring and the edge-aware quadrature once PER
    #: AGE, which a #1748/#1770-class FLOP guard (G1/G2) measured as the
    #: dominant cost of the WavePrecomp fit path (~5x the cost of the
    #: alternative below, bit-identical to float64 round-off, since
    #: :func:`~tengri.components.lyc.edge_trapezoid` is linear in its input
    #: for fixed wave/edge). Weight-and-sum ``lnu_age_ion`` FIRST (a cheap
    #: O(n_age x n_ion) linear combine) and call
    #: :func:`~tengri.components.lyc.log10_lyc_luminosity` ONCE on the
    #: resulting single slice instead; this field stays published, correct,
    #: and available for direct per-age inspection (e.g. diagnostics,
    #: tests), and is simply pruned as dead code by XLA when nothing reads
    #: it this way.
    log_L_lyc_age: jnp.ndarray | None = None
    #: Per-age, per-Msun ionizing-wavelength L_nu slice [erg/s/Hz/Msun],
    #: shape (n_age, n_ion_bins): the UNREDUCED cube ``log_L_lyc_age`` (and
    #: ``log_nion``) are peak-factored integrals of. Paired with
    #: ``ssp_wave_ion`` (the matching wavelength axis). Published so a
    #: weighted per-age LyC credit can be computed via the cheap
    #: combine-then-integrate identity in the ``log_L_lyc_age`` docstring
    #: above, instead of reducing ``log_L_lyc_age`` per age.
    lnu_age_ion: jnp.ndarray | None = None
    #: ``log10(lnu_age_ion)`` [dex], same shape, ``-inf`` where the cube is zero. Same
    #: numbers as the log of ``lnu_age_ion``, but its derivative never divides by a cube
    #: cell, which overflows in float32 (#1388). Read this one to differentiate a log.
    log_lnu_age_ion: jnp.ndarray | None = None
    #: Wavelength axis of ``lnu_age_ion`` [Angstrom], shape (n_ion_bins,):
    #: ``ssp.ssp_wave[:n_ion_bins]`` (the ionizing-side prefix of the
    #: ascending SSP grid, unprojected -- i.e. before any panchromatic
    #: extension of ``state.wave``).
    ssp_wave_ion: jnp.ndarray | None = None

    # Stellar: SFH grid + chemistry history (diagnostic)
    sfh_grid_lbt_yr: jnp.ndarray | None = None
    # Resolved SFH timings in Gyr, keyed by the public ``*_gyr`` name (#2748):
    # frac * age(z) when the fraction is sampled, the Fixed Gyr otherwise. Only
    # the active SFH's timings are present. Read by the ``sfh_*_gyr`` properties.
    sfh_timing_gyr: dict[str, Any] | None = None
    sfr_history: jnp.ndarray | None = None
    log_metallicity_history: jnp.ndarray | None = None

    # Stellar: photometry LUT (published only when
    # ``approx=WavePrecomp()`` is set on SEDModel).
    # Rest-frame F_nu through the configured filters, in erg/s/Hz at
    # the source (no redshift / luminosity distance applied).
    stellar_phot_lnu_precomp: jnp.ndarray | None = None
    # Stellar: Taylor moment for filter-level dust attenuation
    # (published alongside stellar_phot_lnu_precomp). First
    # spectral moment of the CSP within each filter:
    # Ψ_b = ∫ L_ν(λ) (λ - λ_eff_b) T_b(λ) λ dλ / ∫ T_b(λ) λ dλ.
    # Used by the filter-level dust integration via the expansion
    # f_b ≈ A(λ_eff)·Φ_b + A'(λ_eff)·Ψ_b (Zacharegkas+2025).
    # Units: erg/s/Hz × Å.
    stellar_phot_moment_precomp: jnp.ndarray | None = None
    # Stellar: age-resolved per-filter LUT. Shape
    # ``(n_age, n_filter)``, units erg/s/Hz. The age axis is NOT
    # marginalized. Sum over the age axis equals
    # ``stellar_phot_lnu_precomp``. Published only when
    # ``approx=WavePrecomp()`` is set. Consumed by the two-
    # component dust LUT path to apply per-age
    # attenuation ``T(a, λ) = T_diff(λ) × T_bc(λ)^y(a)``.
    stellar_phot_lnu_per_age_precomp: jnp.ndarray | None = None
    stellar_phot_moment_per_age_precomp: jnp.ndarray | None = None

    # Stellar: Lyman continuum photometry (rest λ < LYMAN_LIMIT_AA) LUT per filter,
    # and its per-age twin (R3d). Published only when ``approx=WavePrecomp()``
    # is set AND ``lyc_gate=True`` was resolved at build time (a photoionized
    # nebular component whose ``neb_fesc`` is not pinned at exactly ``1.0``;
    # #2439, #2427) -- a model without a live mask never computes or caches
    # either. NebularSEDComponent.apply uses them to apply the escape-fraction
    # mask the exact path applies to ``sed_intrinsic``:
    # ``stellar_phot_lnu_precomp_nolyc + neb_fesc * stellar_phot_lnu_precomp_lyc``
    # (the lambda >= 912 half, from the same cumulative integral, plus the escaped
    # lambda < 912 half: an addition, so a band wholly below the edge is exactly
    # zero at fesc = 0) and the per-age analog, so that ``sum(stellar_phot_lnu_per_age_precomp,
    # axis=age) == stellar_phot_lnu_precomp`` still holds after the
    # correction. Shape (n_filter,) / (n_age, n_filter), units erg/s/Hz.
    stellar_phot_lnu_precomp_lyc: jnp.ndarray | None = None
    stellar_phot_lnu_per_age_precomp_lyc: jnp.ndarray | None = None
    stellar_phot_lnu_precomp_nolyc: jnp.ndarray | None = None
    stellar_phot_lnu_per_age_precomp_nolyc: jnp.ndarray | None = None

    # Sub-band quadrature for the multiplicative dust screen (#1122), shape
    # ``(n_age, n_filter, n_subbands)``. ``..._subband_precomp`` is the filter
    # integral restricted to each sub-band (sums over k to the per-age LUT);
    # ``..._waves_rest_precomp`` is that sub-band's quadrature node: the
    # template's own flux-weighted centroid, rest frame [Angstrom]. Both are
    # build-time constants, so the dust screen is EVALUATED at K points per band
    # rather than Taylor-extrapolated from one (which diverges in the rest-UV).
    # ``n_subbands`` is ``n_subbands + 1`` wide, not ``n_subbands``, when this
    # model's ``lyc_gate`` was also True: a physical edge at LYMAN_LIMIT_AA(1+z) is then
    # forced into the partition (#2439, #2427, R1;
    # :func:`tengri.utils.grid_interp.subband_quadrature`), so every chunk lies
    # wholly on one side of the Lyman limit and the per-chunk mask below is
    # exact rather than approximate.
    stellar_phot_lnu_per_age_subband_precomp: jnp.ndarray | None = None
    stellar_subband_waves_rest_precomp: jnp.ndarray | None = None
    #: The same node for the IGM-folded tensor: the centroid of the light the
    #: IGM lets through [Angstrom], shape (n_age, n_filter, n_subbands). The dust
    #: screen on ``stellar_phot_lnu_per_age_subband_igm_precomp`` is evaluated
    #: here. Published only with the exact IGM fold.
    stellar_subband_waves_rest_igm_precomp: jnp.ndarray | None = None

    # Per-chunk Lyman-continuum multiplicative factor at the sub-band
    # quadrature nodes above, shape ``(n_age, n_filter, n_subbands)``,
    # dimensionless (#2439, #2427, R1/R2). Published by NebularSEDComponent,
    # flat across age (``where(node < LYMAN_LIMIT_AA, fesc, 1)``, matching this
    # component's own ``sed_intrinsic`` mask); overwritten by
    # ``DustSEDComponent`` (two_component), when it runs, with its own
    # birth-cloud-graded ``1 - y(a)(1-fesc)`` (same key -- the component that
    # runs last for a given model wins, so there is exactly one factor and no
    # double-count). ``observation.predict_via_precomp`` multiplies it into
    # every sub-band reconstruction it builds (dusty, single-component, and
    # dust-free-with-mean-IGM alike). ``None`` when this model has no live
    # nebular Lyman-continuum mask.
    stellar_subband_lyc_factor_precomp: jnp.ndarray | None = None

    #: The same sub-band tensor with the IGM transmission folded in at the
    #: quadrature nodes, shape ``(n_age, n_filter, n_subbands)`` [erg/s/Hz]
    #: (#1135). Published only when a mean-IGM model is precomputable: patchy
    #: reionization and DLAs read free parameters, so ``T`` is not a function of
    #: ``(λ, z)`` alone and those configs keep the live per-call path.
    #:
    #: ``igm_phot_factor`` band-averages ``T`` *alone*, unweighted by the
    #: spectrum, forming ``⟨S⟩·⟨T⟩`` where the flux needs ``⟨S·T⟩``. Across GALEX
    #: FUV at z≈0.8 the transmission runs from ~1 to ~0 *inside* the bandpass and
    #: that covariance term reaches −9.5 %. Folding ``T`` into the sub-band
    #: weights captures it in the same contraction as the dust screen.
    #:
    #: Folded at BUILD time, into the ``(n_met, n_age, n_filter, n_subbands)``
    #: SSP node tensor: where the nodes actually live. The node is a
    #: metallicity-weighted average whose weights move with the free
    #: ``met_logzsol``, so a table keyed on ``(z, age, filter, k)`` alone would be
    #: valid at one metallicity only (the node shifts by up to 68 % of a sub-band
    #: width across the SSP grid; ``T`` there by up to 1.3 % in GALEX FUV). Folding
    #: before the met contraction handles that exactly, and for free: the runtime
    #: einsum is the same shape and cost as the IGM-free one.
    #:
    #: The IGM-free twin above is retained, not replaced: ``phot_rest_fnu`` is
    #: projected at z=0 and carries no IGM by contract.
    stellar_phot_lnu_per_age_subband_igm_precomp: jnp.ndarray | None = None

    # ── The REST-frame band (#1148) ────────────────────────────────────────────
    # ``phot_rest_fnu`` (and ``Observables.mag_absolute``) is the SED reprojected at
    # z=0, d_L=10 pc: *the galaxy as it is*. The filter therefore sits in the REST
    # frame and samples the rest SED at its OWN pivot wavelength. That is a
    # different integral from the ``*_phot_lnu_precomp`` family above, which places
    # the filter in the observed frame and so samples rest λ_eff/(1+z).
    #
    # The LUT used to reuse the observed-band tensors for the rest-frame flux. It
    # therefore reported a *different physical quantity* from the exact path: 769 %
    # apart in des_g at z=0.5, orders of magnitude in the blue: so an object's
    # ABSOLUTE magnitude depended on its redshift, and on which `approx` you passed.
    #
    # Every emitter publishes ``<name>_restband_lnu_precomp``; the projector
    # auto-discovers them exactly as it does the observed family, so a new component
    # gets rest-frame photometry for free and cannot silently omit it.
    #
    # None of these carry a redshift axis: the rest band does not move with z, so
    # they are build-time constants and cost nothing at runtime.
    stellar_restband_lnu_precomp: jnp.ndarray | None = None
    nebular_restband_lnu_precomp: jnp.ndarray | None = None
    # Its own integral at redshift=0, not the observed-band value reused: the
    # rest band samples the SED at its own pivot (#1148, #1375).
    shock_restband_lnu_precomp: jnp.ndarray | None = None
    agn_restband_lnu_precomp: jnp.ndarray | None = None
    radio_restband_lnu_precomp: jnp.ndarray | None = None
    xray_restband_lnu_precomp: jnp.ndarray | None = None
    # Its own integral at redshift=0 (#2559): dust emission is not reddened, so it
    # lands in the unattenuated remainder of the rest-band projector.
    dust_emission_restband_lnu_precomp: jnp.ndarray | None = None
    #: Per-age sub-band quadrature over the rest band, shape (n_age, n_filter, K),
    #: and its nodes [Angstrom]: the #1122 machinery applied to the rest-frame
    #: projection, so the dust screen is EVALUATED across the band rather than
    #: extrapolated from its pivot.
    stellar_restband_lnu_per_age_subband_precomp: jnp.ndarray | None = None
    stellar_restband_subband_waves_precomp: jnp.ndarray | None = None
    #: The wavelength the rest band samples: the filter's own pivot, since the
    #: projection is at z=0 [Angstrom]. Contrast ``filter_eff_waves`` = pivot/(1+z),
    #: the rest wavelength the OBSERVED band samples.
    filter_restband_eff_waves: jnp.ndarray | None = None
    #: The dust screen evaluated on the rest band: at its pivot, and at its
    #: quadrature nodes. Separate from the observed-band screens because the two
    #: bands sample different rest wavelengths.
    dust_restband_attenuation_precomp: jnp.ndarray | None = None
    dust_bc_restband_attenuation_precomp: jnp.ndarray | None = None
    dust_diff_restband_attenuation_precomp: jnp.ndarray | None = None
    dust_restband_attenuation_subband_precomp: jnp.ndarray | None = None
    dust_bc_restband_attenuation_subband_precomp: jnp.ndarray | None = None
    dust_diff_restband_attenuation_subband_precomp: jnp.ndarray | None = None

    # Dust attenuation / emission
    #: Linear erg/s (or photons/s) value: ~1e42 to 1e49, above the float32
    #: maximum 3.4e38, so it reads inf when the model runs in float32 (JAX
    #: x64 off), exactly as before #1388. Read log_L_ir in float32; it is finite.
    L_ir: jnp.ndarray | None = None
    #: Linear erg/s (or photons/s) value: ~1e42 to 1e49, above the float32
    #: maximum 3.4e38, so it reads inf when the model runs in float32 (JAX
    #: x64 off), exactly as before #1388. Read log_L_absorbed in float32; it is finite.
    L_absorbed: jnp.ndarray | None = None
    #: log10(L_ir / (erg/s)) [dex]: the float32-safe form of ``L_ir``, which
    #: is ~1e43 and therefore outside the float32 range entirely (#1206).
    log_L_ir: jnp.ndarray | None = None
    #: log10(L_ir offset / (erg/s)) [dex]: scale offset used to restore
    #: unit-luminosity dust-IR arrays. It is ``log_L_absorbed`` under energy
    #: balance and the declared dust-IR budget under an override.
    log_L_ir_offset: jnp.ndarray | None = None
    #: Linear dimensionless factor on unit-luminosity dust-IR arrays.
    #: It is the energy-balance factor and 1.0 under an override.
    L_ir_factor: jnp.ndarray | None = None
    #: log10(L_absorbed / (erg/s)) [dex]: the ABSORBED stellar+nebular energy
    #: budget, independent of ``dust_eta_balance`` and of a declared
    #: ``dust_log_L_ir`` override -- unlike ``log_L_ir`` (the re-emitted
    #: budget), this key never moves. Split out of the ``log_L_ir`` publisher
    #: (#1837/#2187-series): three readers (AGN torus coupling,
    #: ``pred.l_dust_absorbed`` via ``component_factory.py`` and
    #: ``stellar/component.py``) want ABSORBED energy specifically and were
    #: reading ``log_L_ir`` as a stand-in, which is only correct when
    #: eta == 1 and no override is declared.
    log_L_absorbed: jnp.ndarray | None = None
    #: log10(L_LyC_dust / (erg/s)) [dex]: the Lyman-continuum energy absorbed
    #: by dust inside HII regions (the absolute f_dust share,
    #: ``lyc_shares(neb_fesc, neb_fdust_frac)[1]``, #2436), not credited to
    #: nebular emission but to dust heating. Added to ``log_L_absorbed`` by
    #: dust components (#2539). Published only when f_dust > 0.
    log_L_lyc_dust: jnp.ndarray | None = None
    #: log10(dust mass / Msun) [dex]: published by dust-emission components
    #: that carry a mass scale from their own source tables (astrodust here;
    #: other engines join as they carry one). A dust backend without a defined
    #: mass leaves this absent, and requesting the ``log_dust_mass`` property
    #: raises ConfigError naming the models that have it.
    log_dust_mass: jnp.ndarray | None = None
    #: log10(L_LyC / (erg/s)) [dex]: the RAW (pre-fesc, pre-fdust)
    #: Lyman-continuum luminosity of the whole stellar population (#2539 item
    #: 3). Published alongside ``lyc_fdust`` so a dust component can credit
    #: ``f_dust * L_LyC`` into ``log_L_absorbed`` via the smooth
    #: (``log1p``-based) combine in ``energy_balance.log10_add_fdust_credit``
    #: instead of ``log10_add``ing the already-``fdust``-multiplied
    #: ``log_L_lyc_dust`` (whose own gradient is deliberately clamped to zero
    #: at ``f_dust == 0``, which would zero the combined gradient too even
    #: though ``L_absorbed`` is linear in ``fdust``). Published only when a
    #: stellar SED is present.
    log_L_lyc: jnp.ndarray | None = None
    dust_attenuation_factor: jnp.ndarray | None = None
    #: Full-grid diffuse dust transmission (dimensionless): T(λ) on the full
    #: state.wave grid, evaluated by the dust attenuator. Published by all
    #: dust-attenuation models for use by dust-emission components when
    #: diffuse_screen=True.
    dust_diff_transmission: jnp.ndarray | None = None
    sed_dust_attenuated: jnp.ndarray | None = None
    sed_dust_ir: jnp.ndarray | None = None
    #: Bolometric IR luminosity from dust emission component [erg/s].
    #: Published by dust-emission components that close the energy balance.
    L_ir_emission: jnp.ndarray | None = None
    #: log10(L_ir_emergent / (erg/s)) [dex]: the IR luminosity escaping the diffuse
    #: dust screen after single-pass attenuation (diffuse_screen=True only).
    #: When diffuse_screen is off, this key is absent (not published).
    log_L_ir_emergent: jnp.ndarray | None = None
    #: Mean starlight intensity <U> of a Draine & Li dust model [dimensionless]:
    #: ``U_min [(1 - gamma) + gamma R]`` (CIGALE ``dust.umean``). Published by
    #: ``draine_li2007`` and ``draine_li2014``.
    dust_umean: jnp.ndarray | None = None
    # Molecular (H2) rotational line emission
    sed_molecular: jnp.ndarray | None = None
    log_line_lums_molecular: jnp.ndarray | None = None
    log_line_lums_molecular_attenuated: jnp.ndarray | None = None
    log_warm_h2_mass: jnp.ndarray | None = None
    h2_opr: jnp.ndarray | None = None
    L_H2: jnp.ndarray | None = None
    # Dust attenuation per filter. A(λ_eff) and its
    # wavelength derivative A'(λ_eff) at each filter pivot, used
    # to apply Taylor-expansion attenuation in
    # ``Observation.predict_via_precomp``:
    # f_b ≈ A(λ_eff)·Φ_b + A'(λ_eff)·Ψ_b
    # Shape ``(n_filters,)``. Published only when
    # ``approx=WavePrecomp()`` is set.
    dust_attenuation_precomp: jnp.ndarray | None = None
    dust_attenuation_slope_precomp: jnp.ndarray | None = None
    # Two-component dust. Birth-cloud and diffuse
    # attenuation factors per filter pivot, plus their wavelength
    # slopes. Two-component dust factorizes as
    # ``T(a, λ) = T_diff(λ) × T_bc(λ)^y(a)``: the per-age dependence
    # comes from the young indicator ``y(a)`` below. Used to apply
    # the per-age expansion in predict_via_precomp.
    dust_bc_attenuation_precomp: jnp.ndarray | None = None
    dust_bc_attenuation_slope_precomp: jnp.ndarray | None = None
    dust_diff_attenuation_precomp: jnp.ndarray | None = None
    dust_diff_attenuation_slope_precomp: jnp.ndarray | None = None
    #: #2529 hole geometry at the filter pivot: T_hole(λ_eff) (absent -> the
    #: pre-#2529 'screened' formula above is used unchanged) and the pivot's
    #: ionizing flag, shape ``(n_filter,)`` each. See
    #: ``observation.predict_via_precomp``'s combine and
    #: ``DustSEDComponent.apply``'s publish.
    dust_hole_attenuation_precomp: jnp.ndarray | None = None
    dust_ionizing_flag_precomp: jnp.ndarray | None = None
    # The same two transmissions, evaluated at the sub-band quadrature nodes
    # (#1122), shape ``(n_age, n_filter, n_subbands)``. The law is evaluated live
    # on the node grid rather than tabulated, so its shape parameters (``dust_slope``,
    # bump) stay FREE: no gate, unlike a tau-axis LUT.
    dust_bc_attenuation_subband_precomp: jnp.ndarray | None = None
    dust_diff_attenuation_subband_precomp: jnp.ndarray | None = None
    #: #2529 hole geometry, exact-node equivalent of the two fields above,
    #: shape ``(n_filter, n_subbands)`` each.
    dust_hole_attenuation_subband_precomp: jnp.ndarray | None = None
    dust_ionizing_flag_subband_precomp: jnp.ndarray | None = None
    #: Single-screen counterpart, shape ``(n_age, n_filter, n_subbands)``.
    dust_attenuation_subband_precomp: jnp.ndarray | None = None
    # The three screens above evaluated at ``stellar_subband_waves_rest_igm_precomp``
    # instead, for the IGM-folded stellar contraction. Published only when those
    # nodes are.
    dust_bc_attenuation_subband_igm_precomp: jnp.ndarray | None = None
    dust_diff_attenuation_subband_igm_precomp: jnp.ndarray | None = None
    dust_attenuation_subband_igm_precomp: jnp.ndarray | None = None
    # Log-attenuation slopes d(ln A)/dλ = −τ·k'(λ_eff), per filter. Published so
    # the two-component first-order Taylor projection (#617) can be written
    # T_a' = T_a·(logslope_diff + y·logslope_bc): NaN-safe where A → 0 (avoids
    # the A_bc^(y−1) pole at X-ray/UV bands far off the dust curve).
    dust_bc_log_attenuation_slope_precomp: jnp.ndarray | None = None
    dust_diff_log_attenuation_slope_precomp: jnp.ndarray | None = None
    # Young-star indicator on the SSP age grid,
    # shape ``(n_age,)``. Smooth sigmoid transition around
    # ``DustSEDComponent.config.t_birth_yr``. ``y(a)`` = 1 for fully
    # young, 0 for fully old, with a logistic transition controlled by
    # ``transition_width_dex``.
    dust_young_indicator: jnp.ndarray | None = None
    # Population gate of the YOUNG interval's Lyman continuum at the sub-band
    # quadrature nodes, shape ``(n_filter, K)``: ``where(lambda < 912, neb_fesc, 1)``
    # (only under ``lyc_reprocessed_by='young'``).
    dust_young_lyc_gate_subband_precomp: jnp.ndarray | None = None
    # Nebular-emission screen at the spectrum pixels, shape ``(n_pix,)``: the
    # interval mixture weighted by each interval's share of the ionizing luminosity.
    dust_spec_neb_transmission_precomp: jnp.ndarray | None = None
    # Exact per-SSP-node formed-mass fraction younger than each age boundary an
    # attenuator requested, shape ``(n_boundary, n_age)``; published by stellar
    # (components/stellar/age_boundary.py), read by every young/old consumer.
    age_boundary_younger_fraction: jnp.ndarray | None = None
    # Filter pivot wavelengths in the rest frame (published by stellar
    # when wave_precomp is on; shared by downstream filter-level
    # consumers like the dust attenuation LUT). Shape ``(n_filters,)``,
    # units Å.
    filter_eff_waves: jnp.ndarray | None = None
    # Zero-padded observed-frame filter curves, published alongside
    # ``filter_eff_waves`` so additive, unattenuated emitters (dust IR, radio,
    # X-ray, AGN) can project their dense rest-frame SED through the *true*
    # filter transmission via ``lnu_filter_integral_batch``: bit-exact vs the
    # exact path, instead of sampling at the effective wavelength. Shapes
    # ``(n_filters, max_len)``; ``phot_filter_waves_padded`` units Å.
    phot_filter_waves_padded: jnp.ndarray | None = None
    phot_filter_trans_padded: jnp.ndarray | None = None
    # The band spec those padded curves belong to: filter curves, convention and sub-band scheme,
    # published once by the observation's stellar block. The additive projections read the
    # convention from it. A ``BandSpec`` is a childless pytree, so it adds no traced leaves.
    phot_band_spec: Any | None = None
    # Spectrum pixel effective wavelengths in the rest frame (published
    # when approx=SpectrumPrecomp() is set). Per-pixel effective
    # wavelengths in the galaxy rest frame, computed as observed wavelengths
    # divided by (1 + z). Shape ``(n_spec_pixel,)``, units Å.
    spec_eff_waves: jnp.ndarray | None = None
    # Stellar velocity dispersion [km/s] of the draw, seeded by the model before the chain
    # runs when ``approx=SpectrumPrecomp()`` is active. The stellar component broadens its
    # spectrum LUT family with it on the model grid; scalar.
    spec_sigma_v_kms: jnp.ndarray | None = None

    # AGN (incl. GRAHSP alternates)
    # Linear erg/s (or photons/s) value: ~1e42 to 1e49, above the float32
    # maximum 3.4e38, so it reads inf when the model runs in float32 (JAX
    # x64 off), exactly as before #1388. Read log_L_agn_bol in float32; it is finite.
    L_agn_bol: jnp.ndarray | None = None
    # log10(L_agn_bol / (erg/s)): float32-safe companion to ``L_agn_bol``
    # (~1e46 erg/s overflows float32 max 3.4e38). Consumed by the radio jet
    # term (#1206) via ``apply_log10_scale`` so the AGN-driven radio emission
    # never materializes the out-of-range linear luminosity.
    log_L_agn_bol: jnp.ndarray | None = None
    # The torus fraction the composable AGN was evaluated at (``agn_torus_frac``, or the value
    # the ``agn_ir_frac`` coupling derives); its energy ledger, computed on request as
    # properties (#3076), re-evaluates the chain at it.
    agn_torus_frac_effective: jnp.ndarray | None = None
    # 1.0 when agn_norm='conserving' cannot reach the requested agn_ir_frac (its covering factor
    # sits at a bound), else 0.0. Published by the composable AGN only.
    agn_ir_frac_saturated: jnp.ndarray | None = None
    # log10 of the host light in the agn_ir_frac window (int L_nu / lambda^2 dlambda, or its
    # value at one wavelength); the realized window fraction is served from it on request.
    log_agn_ir_frac_window_host: jnp.ndarray | None = None
    # log10 of the line-of-sight isotropic-equivalent bolometric luminosity of
    # the AGN's direct emission [dex re erg/s]: int L_nu(i) dnu with
    # L_nu(i) = 2 cos i D_nu + H_nu, before the torus screen and the polar dust
    # (``log_L_agn_los`` until #3076). ``L_agn_bol`` is the accretion power integrated over
    # all directions. Published by the composable AGN only.
    log_L_agn_direct_los: jnp.ndarray | None = None
    # log10 of the AGN component luminosities published by the standalone AGN components
    # [dex re erg/s]; the erg/s values (~1e44) are ``inf`` in float32 (NAMING_CONTRACT 4c).
    # ``*_disc`` / ``*_torus`` / ``*_polar_dust`` are angle-integrated powers where the
    # emitter is anisotropic (SKIRTOR, Kubota & Done 2018) and the ``_los`` siblings are the
    # line-of-sight values of the emitted SED; ``log_L_agn_absorbed`` is the power the GRAHSP
    # bi-attenuation screen removes.
    log_L_agn_disc: jnp.ndarray | None = None
    log_L_agn_disc_los: jnp.ndarray | None = None
    log_L_agn_torus: jnp.ndarray | None = None
    log_L_agn_torus_los: jnp.ndarray | None = None
    log_L_agn_polar_dust: jnp.ndarray | None = None
    log_L_agn_polar_dust_los: jnp.ndarray | None = None
    log_L_agn_absorbed: jnp.ndarray | None = None
    # GRAHSP BBB-side power emitted below upstream's 91.1753 nm cut (the sub-912 A share); with
    # ``log_L_agn_bol`` it is the whole emitted BBB side [dex re erg/s].
    log_L_agn_bol_ionizing: jnp.ndarray | None = None
    # The ADAF's accretion side (Mahadevan 1997, Eq. 4), composable AGN with the 'adaf' disc
    # only: ``agn_adaf_mdot`` is mdot = Mdot / Mdot_Edd [dimensionless] derived from the
    # radiated ``agn_log_lbol``, and ``log_L_agn_adaf_accretion`` is log10(mdot L_Edd) =
    # log10(eta_eff Mdot c^2) [dex re erg/s] with eta_eff = 0.1, Mdot_Edd = L_Edd / (0.1 c^2).
    agn_adaf_mdot: jnp.ndarray | None = None
    log_L_agn_adaf_accretion: jnp.ndarray | None = None
    # The same AGN powers in solar luminosities [Lsun], ``L_agn_<piece>_lsun`` beside each
    # ``log_L_agn_<piece>``: 1e8 to 1e14 Lsun is representable in float32 where the erg/s value
    # is not (NAMING_CONTRACT 4c). Formed from the dex value as pow10(log - log10(L_sun)).
    L_agn_bol_lsun: jnp.ndarray | None = None
    L_agn_direct_los_lsun: jnp.ndarray | None = None
    L_agn_disc_lsun: jnp.ndarray | None = None
    L_agn_disc_los_lsun: jnp.ndarray | None = None
    L_agn_torus_lsun: jnp.ndarray | None = None
    L_agn_torus_los_lsun: jnp.ndarray | None = None
    L_agn_polar_dust_lsun: jnp.ndarray | None = None
    L_agn_polar_dust_los_lsun: jnp.ndarray | None = None
    L_agn_absorbed_lsun: jnp.ndarray | None = None
    L_agn_bol_ionizing_lsun: jnp.ndarray | None = None
    L_agn_adaf_accretion_lsun: jnp.ndarray | None = None
    # Intrinsic (un-reddened) disc monochromatic L_nu at 2500 A [erg/s/Hz];
    # drives X-ray alpha_ox (Just+2007). Published by the composable AGN (#722).
    L_2500_intrinsic: jnp.ndarray | None = None
    # Intrinsic (un-reddened) disc monochromatic L_nu at 4400 A [erg/s/Hz];
    # drives radio loudness normalization (B-band). Published by composable AGN.
    L_4400_intrinsic: jnp.ndarray | None = None
    # log10 nu L_nu at 12 and 6 um [dex re erg/s] of the AGN's own emission
    # (disc + torus + polar dust). The lopez24 X-ray corona is anchored to the
    # 12 um value; carried in log space because nu L_nu ~ 1e45 erg/s overflows
    # float32.
    log_L_12um: jnp.ndarray | None = None
    log_L_6um: jnp.ndarray | None = None
    # AGN cos(i) [dimensionless]. The X-ray corona tilts its Yang+2022
    # anisotropy to the same sightline as the disc/torus, exactly as
    # X-CIGALE forwards cos i from the AGN module into yang20 (#980).
    agn_cos_inc: jnp.ndarray | None = None
    sed_agn: jnp.ndarray | None = None
    # Per-sub-block rest-frame SEDs from the composable AGN runner (task13,
    # NAMING_CONTRACT §4b.5): disc-only, torus-only, NLR+BLR+FeII lines, and
    # polar-dust re-emission (CIGALE skirtor2016 convention, Yang et al.
    # 2020). Sum exactly to ``sed_agn`` (to floating-point reassociation).
    # Published only when the AGN model is "composable" (absent for
    # monolithic models, which have no separate sub-blocks); sed_agn_polar
    # is a zeros-shaped array (not absent) whenever the composable model's
    # agn_attenuation_block is not "polar_dust".
    sed_agn_disc: jnp.ndarray | None = None
    sed_agn_torus: jnp.ndarray | None = None
    sed_agn_lines: jnp.ndarray | None = None
    # The AGN line SED (NLR, BLR, Fe II, GRAHSP lines) after the AGN's own
    # attenuation block and, when the AGN runs before dust (agn_screen other
    # than "none"), after the host screen it was routed through; under the
    # default order it is unscreened by host dust. Carries its intrinsic
    # width and is broadened by the instrument only (#2565).
    sed_agn_lines_attenuated: jnp.ndarray | None = None
    sed_agn_polar: jnp.ndarray | None = None
    sed_grahsp: jnp.ndarray | None = None
    # AGN: filter-integrated LUT. Rest-frame Lν of
    # the AGN contribution per filter, shape ``(n_filters,)``. Published
    # only when ``approx=WavePrecomp()`` is set and AGN is
    # configured. Consumed by ``predict_via_precomp`` via the multi-
    # component sum of ``*_phot_lnu_precomp`` keys.
    agn_phot_lnu_precomp: jnp.ndarray | None = None

    # Nebular
    sed_nebular: jnp.ndarray | None = None
    #: Line share of ``sed_nebular``, ``lines / (continuum + lines)`` on the rest
    #: grid (0 where the nebular SED is 0), shape (n_wave,). Published by the Cue
    #: component when built with ``publish_line_fraction=True``; read by
    #: ``Spectroscopy(nebular_lines=False)`` to drop the lines from the spectrum.
    nebular_line_frac: jnp.ndarray | None = None
    #: Rendered rest-frame centers of the discrete lines, shape (n_lines,) [Angstrom]: the
    #: catalog's waves shifted by the kinematic offset, as the renderer placed them. With
    #: ``line_sigma_kms`` and the intrinsic ``log_line_band_lums`` they let the exact photometry
    #: take the lines off the node grid (#4255).
    line_band_waves: jnp.ndarray | None = None
    #: Velocity dispersion of each rendered line, shape (n_lines,) [km/s].
    line_sigma_kms: jnp.ndarray | None = None
    #: Intrinsic luminosities of the rendered lines, shape (n_lines,): ``line_band_amp *
    #: 10**log_line_band_lums`` [erg/s] (``observation.line_projection.split_amplitude``;
    #: a dark line has a finite ``log_line_band_lums`` and ``line_band_amp`` 0).
    log_line_band_lums: jnp.ndarray | None = None
    line_band_amp: jnp.ndarray | None = None
    #: The rendered line light on the rest grid, shape (n_wave,) [erg/s/Hz] (a per-age axis
    #: in build mode): the attenuated deposit is this times the node's screen transmission.
    line_band_deposit: jnp.ndarray | None = None
    #: Profile-averaged IGM transmission at each of ``line_band_waves``, shape (n_lines,)
    #: [dimensionless]: a line on the Lyman-alpha edge of the mean-IGM curve sits at a step,
    #: so the node-grid curve cannot give its factor. The shock lines have their own key.
    line_igm_transmission: jnp.ndarray | None = None
    #: The same for each of ``shock_line_band_waves``, shape (n_shock_lines,) [dimensionless].
    shock_line_igm_transmission: jnp.ndarray | None = None
    #: Profile-averaged IGM transmission at each of ``nebular_line_phot_band_waves``,
    #: shape (n_sed_lines,) [dimensionless]: the per-Q_H grid serves its line rows as
    #: sub-band chunks, and a line on the Lyman-alpha step of the coarse rest-grid curve
    #: reads the wrong ``T`` there; the profile average is the right factor.
    nebular_line_phot_igm_transmission: jnp.ndarray | None = None
    #: The lines a per-age grid carries as the trailing sub-band columns: rendered rest-frame
    #: centers (velocity offset applied) [Angstrom], widths [km/s] and their
    #: profile-averaged IGM transmission [dimensionless],
    #: shape (n_uv_lines,). The trailing ``n_uv_lines`` columns of
    #: ``nebular_phot_lnu_subband_precomp`` are these lines, one column each.
    nebular_uv_line_waves: jnp.ndarray | None = None
    nebular_uv_line_sigma_kms: jnp.ndarray | None = None
    nebular_uv_line_igm_transmission: jnp.ndarray | None = None
    #: ``sed_nebular`` as the nebular component published it, before any screen: the
    #: denominator of the transmission the exact band projection reads at each line (#4255).
    sed_nebular_intrinsic: jnp.ndarray | None = None
    #: Rendered centers [Angstrom], widths [km/s] and intrinsic luminosities of every
    #: MAPPINGS V shock line, shape (n_shock_lines,): the shock counterpart of
    #: ``line_band_waves`` / ``line_sigma_kms`` / ``log_line_band_lums`` / ``line_band_amp``.
    shock_line_band_waves: jnp.ndarray | None = None
    shock_line_sigma_kms: jnp.ndarray | None = None
    log_shock_line_lums_all: jnp.ndarray | None = None
    shock_line_band_amp: jnp.ndarray | None = None
    #: Transmission of the dust screen over the nebular and the shock light, shape (n_wave,)
    #: [dimensionless]: read where the unattenuated light is 0, so a dark line keeps its
    #: attenuated slope (#4255).
    sed_nebular_screen: jnp.ndarray | None = None
    sed_shock_screen: jnp.ndarray | None = None
    #: ``sed_shock`` after the dust screen, published by the dust component that ran; absent
    #: when no dust screens the shock (then ``sed_shock`` is the observed light).
    sed_shock_attenuated: jnp.ndarray | None = None
    sed_shock: jnp.ndarray | None = None
    line_waves: jnp.ndarray | None = None
    #: Linear erg/s (or photons/s) value: ~1e42 to 1e49, above the float32
    #: maximum 3.4e38, so it reads inf when the model runs in float32 (JAX
    #: x64 off), exactly as before #1388. Read log_line_lums in float32; it is finite.
    line_lums: jnp.ndarray | None = None
    #: float32-safe companion to ``line_lums`` (#1534); ~1e41 erg/s is ``inf``
    #: in pure float32. Same sentinel convention as ``log_L_age``.
    log_line_lums: jnp.ndarray | None = None
    #: Per-age log10 line luminosities, shape (n_age, n_line), published only in build
    #: mode (``keep_age_axis``): the per-age table reads the catalog per SSP age, and its
    #: linear erg/s form is ``inf`` in float32 (#3573). ``None`` everywhere else.
    log_line_lums_per_age: jnp.ndarray | None = None
    #: ``log_line_lums`` after the dust screen, published by whichever dust
    #: component ran, with the same law/params/clip it applies to the nebular
    #: continuum (#1867). ``None`` when no dust component ran, and
    #: consumers then fall back to the intrinsic ``log_line_lums``: the
    #: correct answer in that case.
    #:
    #: A typed field rather than an ``_extras`` entry deliberately: both public
    #: line surfaces (``pred.lines.*`` and ``predict_properties``) resolve
    #: through it, and #1867 was exactly a reddened catalog going somewhere
    #: nothing read. A typed field is greppable and checkable; an untyped extra
    #: would reproduce the failure mode.
    log_line_lums_attenuated: jnp.ndarray | None = None
    #: Shock (MAPPINGS V) part of ``log_line_lums``, aligned with ``line_waves``:
    #: log10 [dex, erg/s], ``-inf`` on catalog lines with no shock counterpart.
    #: Published by ``ShockNebular`` (#3924), which also adds it into
    #: ``log_line_lums``. A dust component that reddens shock and photoionized
    #: light through different screens reads it with ``log_line_lums_nebular``.
    log_shock_line_lums: jnp.ndarray | None = None
    #: Photoionized part of ``log_line_lums`` [dex, erg/s] when a shock is present
    #: (``log_line_lums`` is then the sum of this and ``log_shock_line_lums``).
    log_line_lums_nebular: jnp.ndarray | None = None
    # Stellar Lyman-continuum survival fraction where(λ<LYMAN_LIMIT_AA, neb_fesc, 1),
    # published by photoionized backends so two-component dust can honor the
    # fesc absorption on the per-age lnu_age path (#824).
    lyc_transmission: jnp.ndarray | None = None
    #: Absolute HII-region dust-absorption share (#2539 item 2),
    #: ``lyc_shares(neb_fesc, neb_fdust_frac)[1]`` (#2436), the
    #: ``lyc_transmission`` analog for the dust-absorption fraction: a dust
    #: component's ``parameter_prefix`` (``dust_``) means
    #: ``slice_params_for_component`` (ADR-0006) never hands it a
    #: ``neb_``-prefixed key, so ``two_component`` reads this cross-component
    #: value instead of ``params["neb_fdust_frac"]`` (which would silently
    #: see only the 0.0 default) to compute its own young-weighted HII-region
    #: dust credit.
    lyc_fdust: jnp.ndarray | None = None
    #: Raw ``neb_fesc`` value (#2539 item 1), the ``lyc_fdust`` analog for
    #: the escape fraction: published so ``two_component``'s WavePrecomp
    #: energy-balance LUT branch can pass the runtime fesc into
    #: ``lut_l_absorbed_stellar_log10``'s exact affine (A_0 + fesc*A_1)
    #: combine, the same cross-component reason ``lyc_fdust`` exists (a dust
    #: component's ``parameter_prefix`` never sees a ``neb_``-prefixed key).
    lyc_fesc: jnp.ndarray | None = None
    # Nebular: photometry LUT (published only when
    # ``approx=WavePrecomp()`` is set on SEDModel and the nebular
    # backend supports filter-level precomputation (Cue / CloudyGrid).
    # For BakedIn nebular this is None: the nebular emission is already
    # baked into the SSP grid and therefore included in stellar_phot_lnu_precomp.
    nebular_phot_lnu_precomp: jnp.ndarray | None = None
    # The fast nebular grid's split of ``nebular_phot_lnu_precomp`` at the evaluation
    # redshift, published only by the per-Q_H grid path (``FeaturePrecomp``):
    # ``nebular_phot_lnu_precomp == nebular_phot_lnu_lines_precomp.sum(0) +
    # nebular_phot_lnu_cont_precomp``. Rest-frame Lν, erg/s/Hz, intrinsic (no dust, no
    # cosmology, no IGM), exactly like the total. The lines are one row per SED line
    # (``nebular_line_phot_waves_rest`` [Angstrom] gives the rest wavelength each row
    # sits at, before the velocity offset); the continuum is one value per
    # filter.
    #
    # THE INFIX IS LOAD-BEARING. ``predict_via_precomp`` sums every key ending
    # ``_phot_lnu_precomp`` into the total: these two are DECOMPOSITIONS of the total,
    # not additive terms, so a name ending in that suffix would count the nebular
    # bucket three times. ``_lnu_lines_precomp`` / ``_lnu_cont_precomp`` stay out of
    # that sweep, as ``_attenuated_precomp`` does below.
    nebular_phot_lnu_lines_precomp: jnp.ndarray | None = None
    nebular_phot_lnu_cont_precomp: jnp.ndarray | None = None
    nebular_line_phot_waves_rest: jnp.ndarray | None = None
    #: The center each of those rows is drawn at [Angstrom]: the rest wavelength moved by the
    #: line's velocity offset. The IGM averages its transmission around it.
    nebular_line_phot_band_waves: jnp.ndarray | None = None
    #: Velocity width of each of those line rows [km/s]: the rendered Gaussian
    #: ``nebular_line_phot_igm_transmission`` is averaged over.
    nebular_line_phot_sigma_kms: jnp.ndarray | None = None
    # The same bucket with the young-limit dust screen already integrated THROUGH
    # each band, published by the dust component from the reddened continuum it
    # computes anyway (#1738). ``predict_via_precomp`` prefers this over reddening
    # ``nebular_phot_lnu_precomp`` at λ_eff, which is only correct where the screen
    # is flat across the filter: and nebular emission is line-dominated, so it is
    # not. Exact rather than the K-point form the stellar continuum uses (#1122),
    # because the reddened continuum is already on the full grid here. ``None`` when
    # no dust component runs, in which case there is no screen to integrate.
    #
    # THE SUFFIX IS LOAD-BEARING. ``predict_via_precomp`` sums every key ending
    # ``_phot_lnu_precomp`` into the total, and ``_restband_lnu_precomp`` likewise.
    # These two are REPLACEMENT terms, not additive contributions: renaming either to
    # end in the discovered suffix would sum the nebular bucket twice, once bare and
    # once reddened. The ``_attenuated_`` infix is what keeps them out of that sweep.
    nebular_phot_lnu_attenuated_precomp: jnp.ndarray | None = None
    # The rest-frame twin, integrated with the filter at z=0 where
    # ``phot_rest_fnu`` projects. Emitted with its observed-frame partner or not at
    # all: shipping only the observed one is #1665, which left every rest-frame
    # consumer on the λ_eff screen and moved 13/13 spectral indices silently.
    nebular_restband_lnu_attenuated_precomp: jnp.ndarray | None = None
    # Nebular sub-band channels from the per-Q_H grid, published by the nebular
    # component when the grid serves a dust screen (the continuum is then not
    # materialized). ``*_lnu_subband_precomp`` is the INTRINSIC band integral of each
    # of K sub-band chunks per filter, ``(n_filter, K)`` [erg/s/Hz]; the matching
    # ``*_waves_*`` arrays hold each chunk's rest wavelength [Angstrom]. The dust
    # component screens them at those nodes, ``sum_k Phi_k T(lambda_k)``, and
    # publishes the ``_attenuated_`` keys above. The ``_subband_precomp`` suffix keeps
    # them out of the ``*_phot_lnu_precomp`` / ``*_restband_lnu_precomp`` sweeps in
    # ``predict_via_precomp``, which would otherwise add the bucket unscreened.
    nebular_phot_lnu_subband_precomp: jnp.ndarray | None = None
    nebular_subband_waves_rest_precomp: jnp.ndarray | None = None
    #: Continuum-only twin of ``nebular_phot_lnu_subband_precomp``: its last K
    #: columns (the 5 columns per SED line that lead it are the line chunks),
    #: shape (n_filter, K) [erg/s/Hz]. Published separately because K is not
    #: available at the observation site; the dust-free grid branch screens
    #: these at their nodes and handles the line rows with their own
    #: profile-averaged IGM transmission.
    nebular_phot_lnu_cont_subband_precomp: jnp.ndarray | None = None
    #: Rest wavelength of each continuum chunk [Angstrom], shape (n_filter, K):
    #: the matching last K columns of ``nebular_subband_waves_rest_precomp``.
    nebular_cont_subband_waves_rest_precomp: jnp.ndarray | None = None
    #: Middle-grid-node continuum spectrum normalized by its own maximum, shape
    #: (n_shape,) [dimensionless], over the bands the Lyman-alpha step can fall in. Weights
    #: the IGM over continuum chunks; ``None`` for tables without a continuum shape.
    nebular_cont_shape_precomp: jnp.ndarray | None = None
    #: Its rest wavelengths, shape (n_shape,) [Angstrom].
    nebular_cont_shape_waves_rest_precomp: jnp.ndarray | None = None
    #: The same shape behind the dust screen, shape (n_shape,) [dimensionless].
    nebular_cont_shape_attenuated_precomp: jnp.ndarray | None = None
    # The same chunks after the dust screen, shape (n_filter, n_subbands)
    # [erg/s/Hz]: summed over chunks they are ``nebular_phot_lnu_attenuated_precomp``.
    # Kept per chunk so the IGM can be evaluated at each chunk's node (#2679).
    nebular_phot_lnu_subband_screened_precomp: jnp.ndarray | None = None
    nebular_restband_lnu_subband_precomp: jnp.ndarray | None = None
    nebular_restband_subband_waves_precomp: jnp.ndarray | None = None
    # Absorbed nebular power per unit Q_H on the stellar energy-balance LUT's
    # ``(tau_bc, tau_diff)`` grid, ``(n_tau_a, n_tau_b)`` [erg/s per (photon/s)],
    # through the nebular screen.
    nebular_eb_absorbed_per_qh_grid_precomp: jnp.ndarray | None = None
    # Shock (MAPPINGS V) per filter: rest-frame Lν, erg/s/Hz, intrinsic (no
    # dust, no cosmology), exactly like ``nebular_phot_lnu_precomp``. A separate
    # additive component from the photoionized backend (#851), so it carries its
    # own key. ``ShockNebular.apply`` publishes it by filter-integrating the
    # full-grid shock SED; the inherited effective-wavelength LUT cannot, because
    # shock emission is line-dominated and its norm="frac" anchor needs the
    # accumulated SED's bolometric (#1375). ``predict_via_precomp`` reddens this
    # with the young-limit screen alongside the nebular bucket.
    shock_phot_lnu_precomp: jnp.ndarray | None = None
    # Dust IR re-emission per filter (rest-frame Lν, erg/s/Hz). Additive and
    # unattenuated: summed by predict_via_precomp like the other families.
    # Published by the two-component dust component under WavePrecomp (#622).
    dust_emission_phot_lnu_precomp: jnp.ndarray | None = None
    # Radio (synchrotron + free-free) and X-ray per filter (rest-frame Lν,
    # erg/s/Hz). Additive, unattenuated power-law emitters summed by
    # predict_via_precomp under WavePrecomp (#624).
    radio_phot_lnu_precomp: jnp.ndarray | None = None
    xray_phot_lnu_precomp: jnp.ndarray | None = None
    # Shock is an additive emitter like radio/xray, and SEDModelComponent
    # publishes ``{name}_phot_lnu_precomp`` generically: but this field was
    # never added, so any model with a shock component raised ComponentIOError
    # ("_extras is non-empty") the moment the photometry LUT ran, i.e. on every
    # inference call. Typed here so the shock LUT rides the same contract.
    shock_phot_lnu_precomp: jnp.ndarray | None = None
    # Shock photometry attenuated by dust (#1434): rest-frame Lν per filter,
    # dust-reddened by the young-limit screen (tau_bc·k_bc + tau_diff·k_diff).
    # Published by the two-component dust component under WavePrecomp when shock
    # is present. Observed by predict_via_precomp in the dust-attenuable bucket.
    shock_phot_lnu_attenuated_precomp: jnp.ndarray | None = None
    # The rest-frame twin, integrated with the filter at z=0 where ``phot_rest_fnu``
    # projects. Emitted with its observed-frame partner, as for the nebular pair above.
    shock_restband_lnu_attenuated_precomp: jnp.ndarray | None = None
    # AGN photometry attenuated by dust (PR-D2): rest-frame Lν per filter,
    # dust-reddened by the appropriate dust screen when agn_screen != 'none'.
    # Published by the two-component dust component under WavePrecomp when AGN
    # is present and screened. Observed by predict_via_precomp.
    agn_phot_lnu_attenuated_precomp: jnp.ndarray | None = None
    # The rest-frame twin, as for shock.
    agn_restband_lnu_attenuated_precomp: jnp.ndarray | None = None
    # The dense rest-grid SEDs whose band integrals ARE the three attenuated keys
    # above, shape (n_wave,) [erg/s/Hz], published beside them by the
    # two-component dust component. The IGM needs the spectrum inside the band,
    # not just its integral: ``predict_via_precomp`` weights ``T`` by these to get
    # each component's own band transmission. Already live wherever the band keys
    # are (they are integrated from these very arrays), so publishing them gives
    # up no dead-code elimination. Not ``*_phot_lnu_precomp``: never summed.
    sed_nebular_attenuated_precomp: jnp.ndarray | None = None
    sed_shock_attenuated_precomp: jnp.ndarray | None = None
    sed_agn_attenuated_precomp: jnp.ndarray | None = None

    # Line contributors (components that own emission lines, #3997): one shared domain,
    # summed over the contributors in the chain. ``sed_line_contrib`` is the rest-frame
    # line SED after each contributor's own screen [erg/s/Hz]; the instrument alone
    # broadens it. The band tables are intrinsic to the contributor and unscreened by the
    # stellar dust: observed band, rest band and spectrum pixels, rest-frame L_nu [erg/s/Hz].
    sed_line_contrib: jnp.ndarray | None = None
    line_contrib_phot_lnu_precomp: jnp.ndarray | None = None
    line_contrib_restband_lnu_precomp: jnp.ndarray | None = None
    line_contrib_spec_lnu_precomp: jnp.ndarray | None = None

    # Spectrum LUT (published only when approx=SpectrumPrecomp()
    # is set). Per-pixel rest-frame Lν contributions from each component
    # at spectrum pixel centers (effective wavelengths).
    # Shape ``(n_spec_pixel,)``, units erg/s/Hz.
    stellar_spec_lnu_precomp: jnp.ndarray | None = None
    nebular_spec_lnu_precomp: jnp.ndarray | None = None
    dust_spec_lnu_precomp: jnp.ndarray | None = None
    # Dust IR re-emission per spectrum pixel (rest-frame Lν, erg/s/Hz);
    # additive/unattenuated, summed by predict_spectrum_via_precomp (#622).
    dust_emission_spec_lnu_precomp: jnp.ndarray | None = None
    # Radio / X-ray per spectrum pixel (rest-frame Lν, erg/s/Hz); additive,
    # unattenuated, summed by predict_spectrum_via_precomp (#624).
    radio_spec_lnu_precomp: jnp.ndarray | None = None
    xray_spec_lnu_precomp: jnp.ndarray | None = None
    agn_spec_lnu_precomp: jnp.ndarray | None = None
    # The same AGN light behind the galaxy dust, published by the two-component dust
    # component when ``agn_screen`` is not "none"; it replaces the key above.
    agn_spec_lnu_attenuated_precomp: jnp.ndarray | None = None
    igm_spec_transmission_precomp: jnp.ndarray | None = None
    # The part of stellar_spec_lnu_precomp younger than the birth-cloud lifetime,
    # shape ``(n_cells,)``, erg/s/Hz: the only age split two-component
    # (Charlot & Fall) dust needs on the spectrum LUT path.
    stellar_spec_lnu_young_precomp: jnp.ndarray | None = None
    # Dust transmission at spectrum pixel centers (dimensionless, in [0, 1]).
    # Unlike photometry, no Taylor moment is needed: a pixel is a single
    # wavelength, so A(λ_pix) is exact. ``dust_spec_transmission_precomp`` is
    # the single-component / diffuse transmission; the two-component split
    # publishes ``dust_spec_bc_transmission_precomp`` (birth cloud) and
    # ``dust_spec_diff_transmission_precomp`` (diffuse) applied with the
    # shared ``dust_young_indicator`` age weighting.
    dust_spec_transmission_precomp: jnp.ndarray | None = None
    dust_spec_bc_transmission_precomp: jnp.ndarray | None = None
    dust_spec_diff_transmission_precomp: jnp.ndarray | None = None

    # Radio / X-ray / IGM / shock
    sed_radio: jnp.ndarray | None = None
    # The L_IR the radio q relations were normalized on [Lsun] and its log10 [dex]:
    # the ``ir_window`` band luminosity, equal to ``L_ir`` under ``ir_window='total'``.
    radio_L_ir_input: jnp.ndarray | None = None
    radio_log_L_ir_input: jnp.ndarray | None = None
    sed_xray: jnp.ndarray | None = None
    # log10 2-10 keV luminosities [dex re erg/s] of the emitted HMXB + LMXB terms
    # and of the emitted AGN corona (-inf without an AGN): the band integrals of
    # the terms in ``sed_xray``, read by the ``log_l_x_xrb`` / ``log_l_x_agn``
    # properties.
    log_L_x_xrb_2_10: jnp.ndarray | None = None
    log_L_x_agn_2_10: jnp.ndarray | None = None
    # Per-term luminosities (#2661) [dex re erg/s], band integrals of the emitted terms:
    # HMXB and LMXB over 2-10 keV, hot gas over 0.5-2 keV, the corona over the
    # 0.25-1240 keV yang20 grid. ``log_Lnu_2keV_30deg`` [dex re erg/s/Hz] is the
    # intrinsic 2 keV anchor at 30 degrees.
    log_L_x_hmxb_2_10: jnp.ndarray | None = None
    log_L_x_lmxb_2_10: jnp.ndarray | None = None
    log_L_x_hotgas_0p5_2: jnp.ndarray | None = None
    log_L_x_agn_total: jnp.ndarray | None = None
    log_Lnu_2keV_30deg: jnp.ndarray | None = None
    igm_transmission: jnp.ndarray | None = None
    # The same transmission as node weights of a band integral, shape (n_wave,),
    # dimensionless. It differs at the two nodes around Ly-alpha, where the curve steps
    # inside one grid cell: photometry reads this one, a spectrum reads the curve.
    igm_band_transmission: jnp.ndarray | None = None
    # Milky Way foreground screen T(lambda) on the rest grid, shape (n_wave,), dimensionless:
    # the observed-frame transmission evaluated at wave_rest * (1 + z). Absent when no screen
    # is configured. Consumed by every projection, after the IGM factor.
    foreground_transmission: jnp.ndarray | None = None
    # Filter-averaged IGM transmission <T>_f, shape (n_filters,), dimensionless.
    # The WavePrecomp twin of ``igm_transmission``: the LUT projector needs one
    # number per band, and <T>_f depends only on (z, filter, convention): the
    # transmission is averaged alone, never weighted by the SED: so the IGM
    # component tabulates it against z at build time. Consuming the full-grid
    # curve here instead keeps the whole model grid live and defeats the
    # dead-code elimination that IS the WavePrecomp speedup (#932).
    igm_phot_factor: jnp.ndarray | None = None
    # Per-pixel IGM transmission, shape (n_pix,), dimensionless: the
    # SpectrumPrecomp twin of ``igm_phot_factor``. A pixel's rest effective
    # wavelength is wave_obs/(1+z) and the curve is T(wave_rest*(1+z), z), so
    # sampling one at the other collapses to T at the fixed observed instrument
    # grid: a function of (z, pixel) alone, tabulated at build time.
    igm_spec_factor: jnp.ndarray | None = None
    # IGM transmission on the model's REST grid at the runtime redshift, shape
    # (n_wave,), dimensionless: T(wave_rest * (1 + z), z). Tabulated at build time
    # over the absorbed (blue) end of the grid and interpolated in z, ones redward.
    # ``predict_via_precomp`` weights it by each non-stellar component's own
    # spectrum, where ``igm_phot_factor`` averages ``T`` alone. Published only for
    # a mean-IGM model that some band can meet (``igm_reach_filters_precomp``).
    igm_rest_transmission_precomp: jnp.ndarray | None = None
    # Indices of the filters whose support can reach an absorbed wavelength
    # anywhere in the model's redshift range, shape (n_reach,), int. Every other
    # band has T = 1 across it at every z, so its weighted and unweighted
    # transmissions are both exactly one and the projector skips it.
    igm_reach_filters_precomp: jnp.ndarray | None = None
    shock_log_lhalpha: jnp.ndarray | None = None
    # Absolute [N/O] (dex) the Cue backend is fed: gas_logno, or relation + offset (#2693).
    neb_log_no: jnp.ndarray | None = None
    # Q_H-weighted share of Cue groups whose ionizing shape the trained-box clamp moved (#3573).
    cue_clamped_qh_share: jnp.ndarray | None = None
    # DIG mass fraction whose query was held at the trained logU edge; 0 when in range (#3683).
    neb_dig_clamped_frac: jnp.ndarray | None = None
    # 1.0 when the HII neb_logU was held at Cue's trained edge, else 0.0 (#3683).
    neb_logU_clamped: jnp.ndarray | None = None

    # Spatial: 2D surface-brightness profile and the (x, y) kpc grid that
    # underlies it. Published by spatial components (Sersic, Exponential,
    # FlatSlab, …). Reserved B-path keys (``spatial_profile_per_age``,
    # ``spatial_profile_per_wave``) will be added when those components land.
    # See architecture spec §3.3.
    spatial_profile_2d: jnp.ndarray | None = None
    # ``spatial_grid_xy_kpc`` is a tuple of two 2D arrays ``(x_grid, y_grid)``
    # so it is intentionally not a jnp.ndarray field. The bundle still
    # accepts it via ``with_(spatial_grid_xy_kpc=...)``; the type annotation
    # is permissive.
    spatial_grid_xy_kpc: Any = None

    # Free-form spillover dict for keys not yet promoted to fields.
    # Empty in steady state; provides a graceful path when an
    # in-flight migration declares a new key in _CANONICAL_UNITS
    # before adding the matching field here. Always-non-None
    # (default empty dict) so JAX pytree registration sees a stable
    # structure across instances.
    _extras: dict[str, Any] = field(default_factory=dict)

    # ── helpers ────────────────────────────────────────────────

    @classmethod
    def field_names(cls) -> tuple[str, ...]:
        """Tuple of every typed-field name."""
        return tuple(f.name for f in fields(cls) if f.name != "_extras")

    def with_(self, **overrides: Any) -> DerivedState:
        """Return a copy with selected fields replaced.

        Unknown keys raise :class:`TypeError` with a ``Did you mean: ...``
        hint if the typo is within edit distance 2 of a known field.
        """
        from dataclasses import replace

        # Pre-check unknown keys to produce a friendly hint message.
        # ``_extras`` is the documented escape hatch for keys not yet
        # promoted to typed fields: explicitly allow it.
        known = set(self.field_names()) | {"_extras"}
        unknown = [k for k in overrides if k not in known]
        if unknown:
            offender = unknown[0]
            hint = _did_you_mean(offender, known)
            suffix = f" (Did you mean: {hint!r}?)" if hint else ""
            raise TypeError(
                f"DerivedState has no field {offender!r}.{suffix} "
                f"Use ``with_(_extras={{...}})`` to attach values that "
                f"haven't been promoted to typed fields yet."
            )
        return replace(self, **overrides)

    # ── dict compatibility ────────────────────────────────────

    def __getitem__(self, name: str) -> Any:
        if name in self.field_names():
            value = getattr(self, name)
            if value is None:
                raise KeyError(name)
            return value
        if name in self._extras:
            return self._extras[name]
        raise KeyError(name)

    def get(self, name: str, default: Any = _MISSING) -> Any:
        try:
            return self[name]
        except KeyError:
            if default is _MISSING:
                return None
            return default

    def __contains__(self, name: object) -> bool:
        if not isinstance(name, str):
            return False
        if name in self.field_names():
            return getattr(self, name) is not None
        return name in self._extras

    def keys(self) -> list[str]:
        """Names of fields with non-None values, plus any extra keys."""
        live = [n for n in self.field_names() if getattr(self, n) is not None]
        live.extend(self._extras.keys())
        return live

    def values(self) -> list[Any]:
        return [
            getattr(self, n) for n in self.field_names() if getattr(self, n) is not None
        ] + list(self._extras.values())

    def items(self) -> list[tuple[str, Any]]:
        out: list[tuple[str, Any]] = []
        for n in self.field_names():
            v = getattr(self, n)
            if v is not None:
                out.append((n, v))
        out.extend(self._extras.items())
        return out

    def __iter__(self) -> Iterator[str]:
        return iter(self.keys())

    def __len__(self) -> int:
        return len(self.keys())

    # ── migration helpers ─────────────────────────────────────

    @classmethod
    def from_dict(
        cls,
        d: dict[str, Any],
        *,
        allow_extras: bool = False,
    ) -> DerivedState:
        """Build a bundle from a plain dict.

        Strict by default: when ``allow_extras=False``, keys outside
        the typed set raise :class:`TypeError` with a ``Did you mean: ...``
        hint (edit distance 2).

        Pass ``allow_extras=True`` to keep unknown keys as extras (still
        readable via mapping syntax).
        """
        known = set(cls.field_names())
        typed = {k: v for k, v in d.items() if k in known}
        extras = {k: v for k, v in d.items() if k not in known}
        if extras and not allow_extras:
            # Pick the first offender so the error message is short
            # and stable. The hint pinpoints likely typos at distance
            # ≤ 2: same UX as ``with_(unknown=…)``.
            offender = next(iter(extras))
            hint = _did_you_mean(offender, known)
            suffix = f" (Did you mean: {hint!r}?)" if hint else ""
            raise TypeError(
                f"DerivedState.from_dict received {len(extras)} unknown "
                f"key(s): first is {offender!r}.{suffix} The dict-style "
                f"write path is closed as of ADR-0007 Phase 4; use "
                f"``state.derived.with_(...)`` to set typed fields, or "
                f"pass ``allow_extras=True`` to opt into the legacy "
                f"spillover-to-_extras shim for migration / debugging."
            )
        return cls(**typed, _extras=extras)

    def to_dict(self) -> dict[str, Any]:
        """Return a plain dict; the inverse of :meth:`from_dict`.

        Non-None typed fields are included; extras are merged in.
        Useful for serialization and debugging.
        """
        out: dict[str, Any] = {
            n: getattr(self, n) for n in self.field_names() if getattr(self, n) is not None
        }
        out.update(self._extras)
        return out


def _did_you_mean(target: str, options) -> str | None:
    """Return a case-only match before falling back to a Levenshtein-2 hint.

    A typo that differs only in case (e.g. ``L_IR`` vs ``L_ir``) should hint the
    correctly-cased field even if another field is Levenshtein-2 close (e.g.
    ``L_H2``).  We first look for an exact case-insensitive match among the
    options; if multiple match we pick the first in sorted order.  If none match
    we defer to the existing ``closest`` implementation which uses a Levenshtein
    distance of up to two.
    """
    # Prefer case-only mismatches: find options that match target case-insensitively.
    lower_target = target.lower()
    case_matches = [opt for opt in options if isinstance(opt, str) and opt.lower() == lower_target]
    if case_matches:
        # Deterministic choice - sorted alphabetical order.
        return sorted(case_matches)[0]

    # Fallback to the original Levenshtein-2 nearest-match logic.
    from tengri.utils.strings import closest

    return closest(target, options, max_distance=2)


# ── JAX pytree registration ──────────────────────────────────
#
# Each typed field is a data field. ``_extras`` is also a data field
# (a dict; JAX's default-dict-pytree handler will recurse into it).
# The frozen-dataclass + register_dataclass combo is identical to how
# ForwardState is registered in tengri.protocols.component.

from jax import tree_util as _tree_util

_DATA_FIELDS = tuple(f.name for f in fields(DerivedState))

_tree_util.register_dataclass(
    DerivedState,
    data_fields=_DATA_FIELDS,
    meta_fields=(),
)

del _tree_util

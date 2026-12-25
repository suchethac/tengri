# SPDX-License-Identifier: BSD-3-Clause
"""Free-parameter declarations owned by the dust component.

Three tuples, each the canonical source for one legacy bucket in
``tengri.parameters._builders``:

- :data:`PARAMS`: dust **emission** priors (Draine-Li / Dale / Casey /
  BOSA / THEMIS / PAHspec). Backs the legacy ``_DUST_EMISSION_PARAMS``
  bucket. Registered when ``dust_emission`` is set.
- :data:`ATTENUATION_PARAMS`: dust **attenuation** priors
  (Charlot-Fall ``dust_tau_bc`` / ``dust_tau_diff`` / ``dust_slope``
  plus the always-on shape modifiers ``dust_f_obscuration``,
  ``dust_bump_strength``, ``dust_delta``, ``dust_Rv``). Always registered, except the two
  Charlot-Fall optical depths are skipped under
  ``dust_model="single_component"``.
- :data:`SINGLE_COMPONENT_PARAMS`: ``dust_tau_v`` only. Backs
  ``_SINGLE_COMPONENT_DUST_PARAMS``. Registered when
  ``dust_model="single_component"``.

Why not also share with `declared_parameters`
---------------------------------------------
Each emission component's ``declared_parameters`` is **per-template**:
modified_blackbody returns ``dust_T`` + ``dust_beta_ir``,
draine2021_pah returns only ``dust_lgU``, astrodust uses a different
``dust_lgU`` bound, etc. The flat-builder bucket is the static superset
registered together when ``dust_emission`` is set. The priors agree
where they overlap for most names, but NOT for ``dust_T`` (or, before
#2265's correction, ``dust_beta_ir``): every analytic template's own
class-level declaration (30.0/35.0/25.0 K for ``dust_T``) disagrees with
this table's single ``dust_T`` entry (35.0 K) -- see the comment on that
entry below, and #2261, filed to resolve which value is correct. This
disagreement is measured to reach ``predict_photometry`` on the
``SEDModel.build`` grammar path too, not only the legacy flat builder: a
``dust_emission={'type': ..., 'all_params': Fixed(DEFAULT)}`` build
resolves shared names like ``dust_T``/``dust_beta_ir`` from THIS table,
not from the selected class's own attribute (#2265). This file remains
the source of truth for the static superset regardless; the ``dust_T``
disagreement is a live discrepancy, not a typo.
"""

from __future__ import annotations

from tengri.parameters._dust_keys import OVERRIDE_STEMS, SCREENS, short_to_full
from tengri.parameters.priors import Fixed, Gaussian, Uniform
from tengri.protocols.component import ParamDeclaration, declared_default

PARAMS: tuple[ParamDeclaration, ...] = (
    # The three Casey (2012) graybody + mid-IR power-law parameters. Their
    # defaults are that paper's central values (T=35 K mid-range, beta=1.60,
    # alpha=2.0), so the free ranges are anchored on the same measurements:
    # Casey 2012, "Far-infrared spectral energy distribution fitting for
    # galaxies near and far", MNRAS 425, 3094 (arXiv:1206.1595) reports
    # T ~ 25-45 K for local (U)LIRGs, beta = 1.60 +/- 0.38, alpha = 2.0 +/- 0.5.
    ParamDeclaration(
        "dust_T",
        # Analytic templates split on this value (#2265, #2261): graybody and
        # casey2012 declare Fixed(35.0); modified_blackbody
        # declares Fixed(30.0); Schreiber2018IRSEDComponent declares Fixed(25.0).
        # This table stays at 35.0, left unchanged pending #2261, and the
        # MBB closure reads its own constant (``MBB_T_K_DEFAULT``) instead of
        # the table; the tabulated schreiber2016 reads the table itself.
        # Schreiber2018IRSEDComponent reads its own ``SCHREIBER2018_T_K_DEFAULT
        # = 25.0``. Closures are free to disagree with the table while class
        # declarations internally match their corresponding closures.
        Fixed(35.0),
        "Dust temperature (K) for graybody/Casey emission",
        lambda lo, hi: lo > 0,
        "must be > 0",
        units="K",
        # Casey's 25-45 K is a local-(U)LIRG sample, not a bound on the model;
        # the same parameterization is routinely applied to warmer high-z dust,
        # so the range is widened to 20-80 K rather than pinned to that sample.
        # This is the single highest-impact entry in #887: sweeping dust_T across
        # this range moves the dust IR SED by ~94% (#1482).
        free_prior=Uniform(20.0, 80.0, "Dust temperature", units="K", default=35.0),
    ),
    ParamDeclaration(
        "dust_beta_ir",
        # Three analytic classes (ModifiedBlackbodyIRSEDComponent,
        # GraybodyIRSEDComponent, Casey2012IRSEDComponent) declare Fixed(1.8),
        # not the old table value 1.6 (#2265, #2261). Corrected to match those
        # three; ``ANALYTIC_BETA_IR_DEFAULT = 1.8`` below is shared across their
        # closures and components.
        Fixed(1.8),
        "IR emissivity index for graybody/Casey emission",
        lambda lo, hi: lo >= 0,
        "must be >= 0",
        # beta = 1.60 +/- 0.38 (Casey 2012). Floored at 1.0 -- where grain
        # models put the physical minimum, and below the widely presumed 1.5 --
        # and carried to +2.4 sigma above the mean. Relaxed to >= 0 to support
        # pure blackbody (beta=0, emissivity ~ 1 everywhere); all closures are
        # well-defined at beta=0. Empirical value 1.8 from the templates.
        free_prior=Uniform(1.0, 2.5, "IR emissivity index", default=1.8),
    ),
    ParamDeclaration(
        "dust_lambda_0_um",
        Fixed(200.0),
        "General-opacity pivot wavelength (um) where the graybody optical depth is unity "
        "(Casey 2012 Eq. 1: 200 um; Synthesizer's Greybody default is 100 um). "
        "Used by graybody and casey2012; not used by modified_blackbody.",
        lambda lo, hi: lo > 0,
        "must be > 0",
        units="um",
        free_prior=Uniform(
            50.0, 500.0, "Graybody opacity pivot wavelength", units="um", default=200.0
        ),
    ),
    ParamDeclaration(
        "dust_alpha_mir",
        Fixed(2.0),
        "Mid-IR power-law slope for Casey 2012 emission",
        # alpha = 2.0 +/- 0.5 (Casey 2012), taken to +/-2 sigma. This
        # declaration carries no validator, so the free range is the only
        # statement of its admissible domain.
        free_prior=Uniform(1.0, 3.0, "Mid-IR power-law slope", default=2.0),
    ),
    ParamDeclaration(
        "dust_alpha_dale",
        Fixed(2.0),
        "Dale et al. 2014 alpha parameter (0.0625-4.0)",
        lambda lo, hi: lo >= 0,
        "must be >= 0",
        # data/dale2014_templates.h5 ``alpha_grid``: 64 nodes spanning
        # [0.0625, 4.0] exactly, so the declared range is the whole grid and
        # only dale2014 consumes it -- no intersection needed.
        free_prior=Uniform(0.0625, 4.0, "Dale 2014 radiation-field slope", default=2.0),
    ),
    ParamDeclaration(
        "dust_umin",
        Fixed(1.0),
        # Bounds measured from the shipped grids, not quoted: data/dl07_templates.h5
        # ``umin_grid`` spans [0.1, 25] (22 nodes, published DL07 axis), dl14 [0.1, 50]
        # (36), themis [0.1, 80] (37). The 22-node DL07 ladder is the one in
        # Draine & Li (2007) Table 3 and FSPS's own ``uminarr``; CIGALE's dl2007
        # module instead lists a 23-node ladder that also contains U_min=10.0.
        "Draine & Li minimum radiation field (grid: 0.1-25 DL07, 0.1-50 DL14, 0.1-80 THEMIS)",
        lambda lo, hi: lo > 0,
        "must be > 0",
        # This bucket is the static superset registered for every IR backend, so
        # the free range is the grid *intersection*: a prior valid under DL14 but
        # not DL07 would be clipped to the DL07 edge. DL14 and THEMIS both support
        # higher values, so the DL07 ceiling (25.0) is the constraint.
        free_prior=Uniform(0.1, 25.0, "DL/THEMIS minimum radiation field", default=1.0),
    ),
    ParamDeclaration(
        "dust_gamma_dl",
        Fixed(0.01),
        "Draine & Li 2007 PDR fraction (0-1)",
        lambda lo, hi: lo >= 0 and hi <= 1,
        "must be in [0, 1]",
        free_prior=Uniform(0.0, 1.0, "DL07 PDR fraction", default=0.01),
    ),
    ParamDeclaration(
        "dust_qpah",
        Fixed(2.5),
        # Measured from the shipped grids: dl07 ``qpah_grid`` spans [0.47, 4.58]
        # (7 MW3.1 nodes; issue #2441 removed the LMC2/SMC compositions that had
        # been mixed onto this axis, which lowered the apparent floor to 0.10)
        # and dl14 [0.47, 7.32] (11).
        "Draine & Li PAH mass fraction (%, grid: 0.47-4.58 DL07, 0.47-7.32 DL14)",
        lambda lo, hi: lo >= 0,
        "must be >= 0",
        # Intersection of the two grids, for the same reason as ``dust_umin``.
        free_prior=Uniform(0.47, 4.58, "PAH mass fraction", units="%", default=2.5),
    ),
    ParamDeclaration(
        "dust_alpha_dl14",
        Fixed(2.0),
        "DL14 power-law slope of radiation field distribution (1.0-3.0)",
        lambda lo, hi: lo >= 1.0 and hi <= 3.0,
        "must be in [1.0, 3.0]",
        free_prior=Uniform(1.0, 3.0, "DL14 radiation-field slope", default=2.0),
    ),
    ParamDeclaration(
        "dust_eta_balance",
        Fixed(1.0),
        "Energy-balance relaxation factor: L_IR = eta * L_absorbed. "
        "eta=1.0 (default) = strict energy balance, as in CIGALE/MAGPHYS: the "
        "total dust IR luminosity equals the stellar+nebular energy absorbed by "
        "dust. eta>1 = extra IR from obscured sources (embedded AGN, "
        "Kokorev+2021/Stardust); eta<1 = geometric mismatch where some absorbed "
        "UV escapes without re-emission into the line of sight. Leave fixed for "
        "strict balance; free it to fit galaxies whose UV/optical and FIR are "
        "spatially decoupled and so violate energy balance (e.g. high-z "
        "sources), the way AGNfitter offers an *optional* energy-balance prior. "
        "Recommended relaxed prior: ``Gaussian(mu=1.0, sigma=0.2, lo=0.0)`` "
        "(mean eta=1, ~+/-20%, truncated at 0), keeping balance as the soft "
        "default while allowing controlled deviation.",
        lambda lo, hi: lo >= 0,
        "must be >= 0",
        # The relaxed prior this description has recommended all along, now
        # actually declared, stated in the linear quantity: eta itself is the
        # linear multiplicative factor (L_IR = eta * L_absorbed), so a Gaussian
        # on eta -- mean 1 (strict balance), sigma 0.2 (+/-20%) -- is the
        # natural prior, not a LogNormal on log(eta). Truncated at 0 because
        # eta < 0 is unphysical (lo=0.0 is required by the declaration's own
        # validator above, "must be >= 0"); hi is left unbounded -- 5.0 was a
        # 5-sigma guard for the log prior, which is 20 sigma away in the linear
        # one, so no finite upper edge is needed to keep the sampler physical.
        free_prior=Gaussian(
            1.0, 0.2, 0.0, float("inf"), "Energy-balance relaxation factor", default=1.0
        ),
    ),
    ParamDeclaration(
        "dust_T_warm",
        Fixed(45.0),
        "Warm birth-cloud grain temperature (K): used by two-temp emission model (30-60K)",
        lambda lo, hi: lo > 0,
        "must be > 0",
        units="K",
        free_prior=Uniform(
            30.0, 60.0, "Warm-component grain temperature", units="K", default=45.0
        ),
    ),
    ParamDeclaration(
        "dust_T_cold",
        Fixed(20.0),
        "Cold ISM grain temperature (K): used by the two-temperature emission model (15-25K)",
        lambda lo, hi: lo > 0,
        "must be > 0",
        units="K",
        free_prior=Uniform(
            15.0, 25.0, "Cold-component grain temperature", units="K", default=20.0
        ),
    ),
    ParamDeclaration(
        "dust_f_cold",
        Fixed(0.5),
        "Fraction of the IR luminosity in the cold (diffuse-ISM) component of "
        "the two-temperature ``energy_balance_split`` model (Kokorev+2021 / "
        "MAGPHYS-style warm+cold split, 0-1). The warm (SF-heated) component "
        "carries the remaining 1 - f_cold.",
        lambda lo, hi: lo >= 0.0 and hi <= 1.0,
        "must be in [0, 1]",
        free_prior=Uniform(0.0, 1.0, "Cold-component fraction of L_IR", default=0.5),
    ),
    ParamDeclaration(
        "dust_L_agn_ir",
        Fixed(0.0),
        "Additional AGN-heated IR luminosity added on top of the energy-balance "
        "budget by the ``energy_balance_split`` model (erg/s; >= 0). "
        "Non-zero values intentionally exceed strict stellar energy "
        "balance: the AGN supplies the extra IR.",
        lambda lo, hi: lo >= 0,
        "must be >= 0",
        units="erg/s",
        # Deliberately NO free_prior. Unlike every other entry here this is an
        # absolute luminosity in the same units as L_absorbed, not a shape or a
        # fraction, so its plausible range is set by the source being fitted and
        # there is no galaxy-independent interval to declare -- any fixed upper
        # bound would be wrong by orders of magnitude for some target. It is
        # also the one knob whose whole purpose is to break energy balance, so
        # freeing it under a blanket wildcard would silently un-anchor the IR
        # budget. Free it explicitly against your own luminosity scale.
    ),
    ParamDeclaration(
        "dust_beta_warm",
        Fixed(1.5),
        "Warm-component emissivity index β of the two-temperature "
        "``energy_balance_split`` model (dimensionless, typ. 1.5-2.0)",
        lambda lo, hi: lo > 0,
        "must be > 0",
        free_prior=Uniform(1.5, 2.0, "Warm-component emissivity index", default=1.5),
    ),
    ParamDeclaration(
        "dust_beta_cold",
        Fixed(2.0),
        "Cold-component emissivity index β of the two-temperature "
        "``energy_balance_split`` model (dimensionless, typ. 1.5-2.0)",
        lambda lo, hi: lo > 0,
        "must be > 0",
        free_prior=Uniform(1.5, 2.0, "Cold-component emissivity index", default=2.0),
    ),
    ParamDeclaration(
        "dust_qhac",
        Fixed(0.17),
        # CIGALE convention, which is what this parameter is in: qhac spans
        # [0.02, 0.40] with the THEMIS default 0.17. The shipped grid
        # (data/themis_templates.h5) stores the axis FSPS-scaled at
        # [0.909, 18.18] = CIGALE x 100/2.2 and is relabeled on load by
        # emission_templates._normalize_dl07_like_grid, so the grid extent read
        # off the file is NOT this parameter's range. The old prose "0-15%"
        # matched neither convention.
        "THEMIS a-C(:H) small hydrocarbon mass fraction (Jones+2017; CIGALE 0.02-0.40)",
        lambda lo, hi: lo >= 0,
        "must be >= 0",
        free_prior=Uniform(0.02, 0.40, "a-C(:H) mass fraction", default=0.17),
    ),
    ParamDeclaration(
        "dust_log_ssfr",
        Fixed(-10.0),
        "log10(sSFR/yr^-1) for BOSA template selection (Boquien & Salim 2021)",
        units="log10(1/yr)",
        # Measured from data/bosa_templates.h5: ``log_ssfr_grid`` has 14 nodes
        # spanning [-11, -8.4], and this default (-10) sits inside it. The grid
        # is the whole admissible domain -- BOSA selects a template by
        # interpolating this axis, so a draw outside it clips to an edge
        # template and stops responding (#1586).
        free_prior=Uniform(
            -11.0, -8.4, "sSFR for BOSA selection", units="log10(1/yr)", default=-10.0
        ),
    ),
    ParamDeclaration(
        "dust_lgU",
        # Found while widening this table's class/closure audit (#2265): both
        # classes declaring ``lgU`` (AstrodustIRSEDComponent,
        # Draine2021PAHIRSEDComponent) agree at ``default=1.0``, disagreeing
        # with this entry's ``Fixed(0.0)``. Correcting it would change every
        # wildcard-``Fixed(DEFAULT)`` astrodust/draine2021_pah build -- the
        # same table-wins-over-class path ``dust_beta_ir`` took for
        # ``casey2012`` above -- so it stays a tracked discrepancy (#2261).
        # ``test_dust_closure_defaults.py::test_dust_params_table_consistency``
        # carries this pair as an explicit, reasoned exception.
        Fixed(0.0),
        "log10(U) starlight intensity in mMMP units for Draine+2021 PAHspec (0..7)",
        lambda lo, hi: lo >= 0.0 and hi <= 7.0,
        "must be in [0, 7]",
        free_prior=Uniform(
            0.0, 7.0, "log10(U) starlight intensity", units="log10(mMMP)", default=0.0
        ),
    ),
    # ── CIGALE-parity emission knobs (2026-06) ────────────────────
    ParamDeclaration(
        "dust_alpha",
        Fixed(2.0),
        "THEMIS radiation-field power-law slope dU/dM ~ U^-alpha (Jones+2017 / "
        "CIGALE themis, 1.0-3.0). Default 2.0 reproduces the FSPS/DustEM "
        "template bit-for-bit (alpha=2 anchor).",
        lambda lo, hi: lo >= 1.0 and hi <= 3.0,
        "must be in [1.0, 3.0]",
        free_prior=Uniform(1.0, 3.0, "THEMIS radiation-field slope", default=2.0),
    ),
    ParamDeclaration(
        "dust_frac_agn",
        Fixed(0.0),
        "Dale 2014 AGN fraction: additive AGN-heated dust, "
        "L_AGN = L_dust*f/(1-f) (CIGALE dale2014, 0<=f<1)",
        lambda lo, hi: lo >= 0.0 and hi < 1.0,
        "must be in [0, 1)",
        free_prior=Uniform(0.0, 0.99, "AGN fraction", units=""),
        # Engine-scoped: declared with a free_prior, but only the plain-dale2014
        # engine class (plain Dale2014IRSEDComponent) omits a class-level frac_agn
        # declaration, so the wildcard scope excludes it there. The CIGALE variant
        # (Dale2014CigaleIRSEDComponent) declares frac_agn at class level, making
        # it wildcard-reachable on dale2014_cigale only (#2244). The exception is
        # grounded in data liveness, not group structure -- contrast
        # dust_eta_balance, which #2291 put in every engine's wildcard scope
        # because it is live everywhere. The disease it solves: the registry is flat (one
        # declaration shared by both Dale engines), but the AGN term the parameter
        # scales needs the pure-AGN QSO template, which only the CIGALE grid
        # data/dale2014_templates_cigale.h5 ships. On plain dale2014 with only
        # data/dale2014_templates.h5 ({alpha_grid, templates_sf, wavelength_aa},
        # no templates_qso), sweeping frac_agn leaves predict_photometry bit-identical
        # — a flat direction that would waste sampler steps (#1482). Scoping to
        # cigale via class-level declaration prevents that.
        # Caught by tests/contract/test_dust_emission_wildcard.py::
        # test_no_freed_parameter_is_inert[dale2014].
    ),
    # dust_tdust (#849): retired; the Schreiber tabulated components now share the
    # canonical ``dust_T`` (used by modified_blackbody / casey2012 / the
    # schreiber2016 closure). ``dust_tdust`` resolves to ``dust_T`` via
    # _LEGACY_PARAM_ALIASES.
    ParamDeclaration(
        "dust_f_pah",
        Fixed(0.05),
        "Schreiber 2016/2018 PAH mass fraction (CIGALE schreiber, 0-1). "
        "Canonical name (#849); the old spelling ``dust_fpah`` is an alias.",
        lambda lo, hi: lo >= 0.0 and hi <= 1.0,
        "must be in [0, 1]",
        free_prior=Uniform(0.0, 1.0, "PAH mass fraction", default=0.05),
    ),
    ParamDeclaration(
        "dust_epsilon_mbb",
        Fixed(1.0),
        "Fraction of L_dust carried by the modified blackbody "
        "(CIGALE mbb epsilon_mbb; 1.0 = full energy balance)",
        lambda lo, hi: lo >= 0.0 and hi <= 1.0,
        "must be in [0, 1]",
        free_prior=Uniform(0.0, 1.0, "MBB fraction of L_dust", default=1.0),
    ),
    ParamDeclaration(
        "dust_log_L_ir",
        Fixed(10.0),
        "Total dust IR budget log10(L_IR/Lsun) (API-level log-solar, the "
        "agn_log_lbol convention). DECLARING this parameter AT ALL -- Fixed "
        "or any free prior -- REPLACES the energy-balance IR budget "
        "(log_L_ir = log_L_absorbed + log10(dust_eta_balance)) with this "
        "value outright: it is not read unless the caller's build provenance "
        "shows it was requested. Leaving it undeclared keeps strict/relaxed "
        "energy balance exactly as before. Radio's FIR-radio-correlation "
        "amplitudes (radio_sfr_mode='bell2003'/'delvecchio2021'/'molnar2021') "
        "follow L_ir too, so declaring this is not a dust-only knob -- it also "
        "moves the radio SED.",
        lambda lo, hi: lo >= 0 and hi <= 16,
        "must be in [0, 16]",
        units="dex",
        # Deliberately NO free_prior, same reasoning as dust_L_agn_ir just
        # above: an absolute (log) luminosity has no galaxy-independent
        # interval, and declaring this parameter at all is itself the
        # energy-balance opt-out, so a blanket wildcard must never reach it
        # and silently decouple the IR budget from the absorbed energy. Free
        # it explicitly against your own luminosity scale.
    ),
)

# ── Derived defaults for direct import (#2241) ────────────────────────
# A bare numeral repeated as a function's signature default, or as the second
# argument of a ``.get(name, literal)`` call, is a second copy of a value this
# table already owns, and the two can drift silently -- equality with the
# declaration is not a safeguard here, because a pair that has already
# drifted is exactly what an equality check cannot see. The analytic dust
# emission closures (``emission/analytic/_closures.py``) and
# ``energy_balance_split``'s component read these constants instead of
# repeating the numbers; ``tools/check_literal_param_defaults.py`` guards the
# rest of the tree against a new literal copy appearing.
DEFAULT_DUST_LAMBDA_0_UM = declared_default(PARAMS, "dust_lambda_0_um")
DEFAULT_DUST_ALPHA_MIR = declared_default(PARAMS, "dust_alpha_mir")
DEFAULT_DUST_EPSILON_MBB = declared_default(PARAMS, "dust_epsilon_mbb")
DEFAULT_DUST_F_PAH = declared_default(PARAMS, "dust_f_pah")
DEFAULT_DUST_T_WARM = declared_default(PARAMS, "dust_T_warm")
DEFAULT_DUST_T_COLD = declared_default(PARAMS, "dust_T_cold")
DEFAULT_DUST_F_COLD = declared_default(PARAMS, "dust_f_cold")
DEFAULT_DUST_BETA_WARM = declared_default(PARAMS, "dust_beta_warm")
DEFAULT_DUST_BETA_COLD = declared_default(PARAMS, "dust_beta_cold")
DEFAULT_DUST_L_AGN_IR = declared_default(PARAMS, "dust_L_agn_ir")
DEFAULT_DUST_ETA_BALANCE = declared_default(PARAMS, "dust_eta_balance")
DEFAULT_DUST_UMIN = declared_default(PARAMS, "dust_umin")
DEFAULT_DUST_GAMMA_DL = declared_default(PARAMS, "dust_gamma_dl")
DEFAULT_DUST_QPAH = declared_default(PARAMS, "dust_qpah")
DEFAULT_DUST_ALPHA_DL14 = declared_default(PARAMS, "dust_alpha_dl14")
DEFAULT_DUST_ALPHA_DALE = declared_default(PARAMS, "dust_alpha_dale")
DEFAULT_DUST_FRAC_AGN = declared_default(PARAMS, "dust_frac_agn")
DEFAULT_DUST_LOG_SSFR = declared_default(PARAMS, "dust_log_ssfr")
DEFAULT_DUST_QHAC = declared_default(PARAMS, "dust_qhac")
DEFAULT_DUST_ALPHA = declared_default(PARAMS, "dust_alpha")

# ``dust_T`` is deliberately NOT a declared_default(PARAMS, ...) candidate
# (#2241, follow-up #2261): this table's own Fixed(35.0) disagrees with what
# some analytic templates' own class-level declaration actually defaults to
# (modified_blackbody uses T=30.0 K; schreiber2018 uses 25.0 K),
# so reading it off PARAMS would silently CHANGE those templates' defaults --
# a behavior change this fix must not make. These T constants are each
# analytic template's own value today, shared between its closure's signature default
# and its component's class-level declaration so the two cannot drift from
# EACH OTHER, even while some remain out of step with the table above until
# #2261 resolves which value is correct. ``dust_beta_ir`` now agrees with the
# table (both 1.8, #2265); ``ANALYTIC_BETA_IR_DEFAULT`` stays a named constant
# shared by the three classes that declare it (Casey2012IRSEDComponent,
# GraybodyIRSEDComponent, ModifiedBlackbodyIRSEDComponent) and their closures,
# for the same no-cross-drift reason as the T constants.
MBB_T_K_DEFAULT = 30.0
CASEY_T_K_DEFAULT = 35.0  # shared by casey2012 and graybody
# The tabulated schreiber2016 library has no value of its own: the build path
# resolves ``Fixed(DEFAULT)`` through this table's ``dust_T`` (35 K, inside the
# library's 15-99 K range and the typical main-sequence dust temperature of
# Schreiber et al. 2018), so the component and its closure read the table too
# and a direct call and a built model cannot disagree (#2597). CIGALE's own
# ``tdust = 20`` is the first option of its parameter list, not a physical prior.
SCHREIBER_T_K_DEFAULT = declared_default(PARAMS, "dust_T")
SCHREIBER2018_T_K_DEFAULT = 25.0  # Schreiber2018IRSEDComponent tabulated
ANALYTIC_BETA_IR_DEFAULT = 1.8  # modified_blackbody, graybody, casey2012

# ── Attenuation-law-own defaults (#2265) ──────────────────────────────
# ``kriek_conroy``/``tea`` are plain functions, not ``SEDModelComponent``
# subclasses, so their signature defaults are not interchangeable
# placeholders for ``ATTENUATION_PARAMS``'s shared ``dust_bump_strength``/
# ``dust_delta`` (both ``Fixed(0.0)``, correct as the "off" value for a
# law like ``calzetti`` that discards them structurally). Each constant
# here is instead the LAW's OWN citation-backed value:
# ``dust_bump_strength=1.0`` is Kriek & Conroy (2013)'s own E_b=0.85
# fiducial (``e_b = bump_strength * (0.85 - 1.9*delta)``, this module's
# Eq. 3 comment).
# ``resolve_bc_diff_law_params`` in ``_apply.py`` (the ``live_shape_params``
# gate, #1833) hands a caller that omits ``bump_strength``/``delta`` --
# including a blanket ``all_params: Fixed(DEFAULT)`` wildcard -- the LAW's
# own default, not the shared table's; pinned by
# ``TestKriekConroyMatchesFSPS::test_bump_excess_matches_fsps_at_delta_zero``.
KRIEK_CONROY_BUMP_STRENGTH_DEFAULT = 1.0  # Kriek & Conroy 2013 Eq. 3, E_b = 0.85 fiducial
CONROY2010_BUMP_STRENGTH_DEFAULT = 1.0  # Conroy, White & Gunn 2010, full CCM89 bump (f_bump=1)

ATTENUATION_PARAMS: tuple[ParamDeclaration, ...] = (
    ParamDeclaration(
        "dust_tau_bc",
        # Charlot & Fall (2000) fiducial: birth-cloud τ_BC ≈ 1.0 (model A).
        Uniform(0.0, 4.0, default=1.0),
        "Birth cloud optical depth",
        lambda lo, hi: lo >= 0,
        "must have lo >= 0",
        internal_name="tau_bc",
    ),
    ParamDeclaration(
        "dust_tau_diff",
        # Charlot & Fall (2000) fiducial: diffuse-ISM τ_ISM ≈ μ·τ_total ≈ 0.3.
        Uniform(0.0, 3.0, default=0.3),
        "Diffuse ISM optical depth",
        lambda lo, hi: lo >= 0,
        "must have lo >= 0",
        internal_name="tau_diff",
    ),
    ParamDeclaration(
        "dust_tau_neb",
        # Read only under nebular_screen='own' (#2625): the nebular continuum
        # and line catalog's own optical depth at 5500 A. Declared only for
        # that choice (see ``_build_param_registry``); Fixed at the birth-cloud
        # fiducial unless freed, with the birth-cloud prior as its free range.
        Fixed(1.0),
        "Nebular optical depth at 5500 A, own screen (nebular_screen='own')",
        lambda lo, hi: lo >= 0,
        "must have lo >= 0",
        free_prior=Uniform(0.0, 4.0, "Nebular optical depth at 5500 A", default=1.0),
    ),
    ParamDeclaration(
        "dust_slope",
        Fixed(-0.7),
        "Dust power-law index",
        # Brackets Charlot & Fall (2000)'s two canonical values: n = -0.7 for
        # the diffuse ISM (this default) and n = -1.3 for birth clouds.
        # Reached only by the laws that name it -- see the note on
        # ``dust_bump_strength`` for why that scoping is what makes it
        # declarable.
        free_prior=Uniform(-1.5, -0.3, "Dust power-law index", default=-0.7),
        internal_name="dust_slope",
    ),
    ParamDeclaration(
        "dust_f_obscuration",
        Fixed(0.0),
        "Fraction of unobscured sightlines (Lower 2022)",
        lambda lo, hi: lo >= 0 and hi <= 1,
        "must be in [0, 1]",
        internal_name="f_obscuration",
        # Deliberately NO free_prior. The reason is recorded once, in the REFUSED
        # ledger of tools/check_param_free_priors.py ("explicit-only"); do not
        # restate it here so the two cannot drift again. Explicit priors work.
    ),
    ParamDeclaration(
        "dust_bump_strength",
        Fixed(0.0),
        "UV bump strength at 2175A (Kriek & Conroy 2013)",
        lambda lo, hi: lo >= 0,
        "must be >= 0",
        # This note covers ``dust_slope``, ``dust_delta`` and ``dust_Rv`` too.
        # Each is read by only *some* attenuation laws, so all four were held
        # back while the ``dust`` group wildcard was unscoped: ``calzetti`` --
        # the default, and what all four recipes use -- is literally
        # ``def calzetti(wavelength, **_kwargs)``, discarding all four and
        # fixing R_V = 4.05 internally. Declaring them then widened
        # ``dust: all_params: FREE`` from the documented {tau_bc, tau_diff} to
        # six parameters, four of them bit-exactly inert under the default law
        # -- #1482's failure, one group over.
        #
        # ``parse_groups`` now narrows the group wildcard to the parameters the
        # selected ``law_bc``/``law_diff``/``law_neb`` actually name, read off
        # their signatures (``_law_shape_params``). Under calzetti these four
        # resolve to ``wildcard_fixed_inactive``; under cardelli ``dust_Rv``
        # frees and the other three do not. So the range below is reachable
        # exactly when some selected law reads it.
        #
        # A *multiplier* on the KC13 bump amplitude, not the amplitude:
        # attenuation.py:426 computes
        # ``e_b = dust_bump_strength * (0.85 - 1.9 * dust_delta)`` (KC13 Eq. 3),
        # so 0 is bump-free (this default) and 1 is KC13 as published.
        #
        # The ceiling is 4.0, not 1.0 or 2.0 (#2226): Narayanan, Conroy, Davé,
        # Johnson & Popping (2018, ApJ 869, 70, doi:10.3847/1538-4357/aaed25)
        # fit MUFASA-simulated galaxies with bump multipliers up to 3.634 (at
        # z=4, ``_NARAYANAN_BUMP_STRENGTH`` in ``attenuation.py``) -- a
        # ``kriek_conroy`` fit with ``dust_bump_strength: FREE`` needs to reach
        # what the paper finds, not only KC13's own value of 1. 4.0 sits ~10%
        # above the highest fitted node. ``narayanan_prior``'s explicit
        # ``Gaussian`` (``components/dust/priors.py``) bypasses this
        # ``free_prior`` entirely; only FREE/wildcard callers see the ceiling.
        free_prior=Uniform(0.0, 4.0, "UV bump strength at 2175A", default=0.0),
        internal_name="dust_bump_strength",
    ),
    ParamDeclaration(
        "dust_delta",
        Fixed(0.0),
        "Attenuation curve slope modification",
        # Reached only by the laws that name it -- see ``dust_bump_strength``.
        #
        # Kriek & Conroy (2013) measure a mean delta = -0.2 across 0.5 < z < 2
        # star-forming galaxies, 0 recovering Calzetti and more negative values
        # steepening toward SMC-like curves. The upper end is not taste: KC13
        # Eq. 3 gives e_b = 0.85 - 1.9*delta, which turns NEGATIVE above
        # delta = 0.447 -- an inverted bump -- so 0.4 is where the bump
        # amplitude stays positive across the whole range.
        free_prior=Uniform(-1.0, 0.4, "Attenuation curve slope modification", default=0.0),
        internal_name="dust_delta",
    ),
    ParamDeclaration(
        "dust_Rv",
        Fixed(3.1),
        "Total-to-selective extinction R_V (Cardelli)",
        lambda lo, hi: lo > 0,
        "must be > 0",
        # The clearest case of the four for why the wildcard must be law-scoped:
        # ``cardelli`` and ``conroy2010`` read it, while ``calzetti`` fixes
        # R_V = 4.05 in the curve itself -- so under the default law the value
        # is not merely ignored, it is contradicted. See ``dust_bump_strength``.
        #
        # R_V = 3.1 is the Milky Way diffuse-ISM mean (Cardelli, Clayton &
        # Mathis 1989) and sightline-to-sightline variation spans roughly 2-6,
        # dense clouds at the high end.
        free_prior=Uniform(2.0, 6.0, "Total-to-selective extinction R_V", default=3.1),
        internal_name="dust_Rv",
    ),
    # ── Per-screen dust law shape parameters (#2428) ──────────────────────────
    # The 12 per-screen variants (slope, delta, bump_strength, Rv) x (bc, diff, neb)
    # are declared as explicit-only free parameters. They become live parameters
    # (in spec.free_params) when explicitly set to a Distribution/FREE; a caller
    # must name the parameter itself to free it -- unlike the four SHARED shape
    # stems (dust_slope/delta/bump_strength/Rv), these 12 are wildcard-INERT:
    # per_screen_inert (parameters/groups.py::_dust_wildcard_scopes) excludes
    # every one of them from `all_params: FREE`'s scope unconditionally, whether
    # or not the given screen's law reads the stem -- a blanket `FREE` on the
    # group can never double-parametrize a screen behind its own explicit
    # setting. When given a plain number (not a Distribution), a per-screen
    # key still routes through dust_law_overrides as a static config value,
    # exactly as before this feature existed -- AND seeds the declared
    # parameter itself at that same value (provenance user_fixed), so a
    # Fixed(v) and the bare scalar v are indistinguishable from here on:
    # same predicted SED, same get_fixed_values()/summary() value. See #2428.
    ParamDeclaration(
        "dust_slope_bc",
        Fixed(-0.7),
        "Dust slope on birth cloud screen (explicit per-screen override)",
        free_prior=Uniform(-1.5, -0.3, "Dust slope (bc)", default=-0.7),
    ),
    ParamDeclaration(
        "dust_slope_diff",
        Fixed(-0.7),
        "Dust slope on diffuse ISM screen (explicit per-screen override)",
        free_prior=Uniform(-1.5, -0.3, "Dust slope (diff)", default=-0.7),
    ),
    ParamDeclaration(
        "dust_slope_neb",
        Fixed(-0.7),
        "Dust slope on nebular cloud screen (explicit per-screen override)",
        free_prior=Uniform(-1.5, -0.3, "Dust slope (neb)", default=-0.7),
    ),
    ParamDeclaration(
        "dust_bump_strength_bc",
        Fixed(0.0),
        "UV bump strength on birth cloud screen (explicit per-screen override)",
        lambda lo, hi: lo >= 0,
        "must be >= 0",
        free_prior=Uniform(0.0, 4.0, "UV bump strength (bc)", default=0.0),
    ),
    ParamDeclaration(
        "dust_bump_strength_diff",
        Fixed(0.0),
        "UV bump strength on diffuse ISM screen (explicit per-screen override)",
        lambda lo, hi: lo >= 0,
        "must be >= 0",
        free_prior=Uniform(0.0, 4.0, "UV bump strength (diff)", default=0.0),
    ),
    ParamDeclaration(
        "dust_bump_strength_neb",
        Fixed(0.0),
        "UV bump strength on nebular cloud screen (explicit per-screen override)",
        lambda lo, hi: lo >= 0,
        "must be >= 0",
        free_prior=Uniform(0.0, 4.0, "UV bump strength (neb)", default=0.0),
    ),
    ParamDeclaration(
        "dust_delta_bc",
        Fixed(0.0),
        "Attenuation slope modification on birth cloud (explicit per-screen override)",
        free_prior=Uniform(-1.0, 0.4, "Attenuation slope (bc)", default=0.0),
    ),
    ParamDeclaration(
        "dust_delta_diff",
        Fixed(0.0),
        "Attenuation slope modification on diffuse ISM (explicit per-screen override)",
        free_prior=Uniform(-1.0, 0.4, "Attenuation slope (diff)", default=0.0),
    ),
    ParamDeclaration(
        "dust_delta_neb",
        Fixed(0.0),
        "Attenuation slope modification on nebular cloud (explicit per-screen override)",
        free_prior=Uniform(-1.0, 0.4, "Attenuation slope (neb)", default=0.0),
    ),
    ParamDeclaration(
        "dust_Rv_bc",
        Fixed(3.1),
        "R_V on birth cloud screen (explicit per-screen override)",
        lambda lo, hi: lo > 0,
        "must be > 0",
        free_prior=Uniform(2.0, 6.0, "R_V (bc)", default=3.1),
    ),
    ParamDeclaration(
        "dust_Rv_diff",
        Fixed(3.1),
        "R_V on diffuse ISM screen (explicit per-screen override)",
        lambda lo, hi: lo > 0,
        "must be > 0",
        free_prior=Uniform(2.0, 6.0, "R_V (diff)", default=3.1),
    ),
    ParamDeclaration(
        "dust_Rv_neb",
        Fixed(3.1),
        "R_V on nebular cloud screen (explicit per-screen override)",
        lambda lo, hi: lo > 0,
        "must be > 0",
        free_prior=Uniform(2.0, 6.0, "R_V (neb)", default=3.1),
    ),
    # ── Li et al. (2008) dust law parameters (#2542) ──────────────────────────
    # Reached only by the li08 law; read from its signature. These are reached
    # through the grammar: a caller that omits these parameters gets the law's
    # own default. Four dimensionless shape parameters that partition the
    # Li et al. analytical curve into UV/optical continuum (c1-c3) and far-UV
    # bump (c4).
    #
    # c1 controls continuum amplitude; c2 the curvature (steepness of UV rise);
    # c3 an offset; c4 the bump amplitude. Defaults are the Li et al. (2008)
    # Table 1 Milky Way (R_V=3.1) values. Table 1 templates, verified against
    # the independent Synthesizer ``Li08`` implementation:
    # Calzetti (44.9, 7.56, 61.2, 0.0); SMC (38.7, 3.83, 6.34, 0.0);
    # MW R_V=3.1 (14.4, 6.52, 2.04, 0.0519); LMC (4.47, 2.39, -0.988, 0.0221).
    #
    # free_prior ranges span all four templates with margin, chosen so the
    # law's two internal denominators never cross zero over the full tengri
    # wavelength grid (0.0413 A - 3e11 A, which spans the SSP grid's 91 A -
    # 1e8 A and so reaches the term-1 pole at lam=0.08 um=800 A):
    # denom_1(lam) = (lam/0.08)^c2 + (0.08/lam)^c2 + c3 has global minimum
    # 2 + c3 at lam = 0.08 um for ANY c2 >= 0 (AM-GM: x + 1/x >= 2). The same
    # expression (at lam-independent reference points 6.88, 0.145) also gates
    # term 2's normalization constant. c3's declared lower bound must stay
    # strictly above -2 to keep both denominators positive; c3=-2 hits an
    # exact zero at lam=800 A (measured), c3=-1.5 keeps a comfortable
    # denom >= 0.5 margin while remaining well below the LMC template's
    # -0.988 (#2542 cross-code check against Synthesizer verified this).
    ParamDeclaration(
        "dust_c1",
        Fixed(14.4),
        "Li et al. (2008) continuum amplitude parameter",
        lambda lo, hi: lo >= 0,
        "must be >= 0",
        free_prior=Uniform(0.0, 60.0, "Li et al. c1 continuum amplitude", default=14.4),
    ),
    ParamDeclaration(
        "dust_c2",
        Fixed(6.52),
        "Li et al. (2008) continuum curvature parameter",
        lambda lo, hi: lo >= 0,
        "must be >= 0",
        free_prior=Uniform(0.0, 10.0, "Li et al. c2 continuum curvature", default=6.52),
    ),
    ParamDeclaration(
        "dust_c3",
        Fixed(2.04),
        "Li et al. (2008) continuum offset parameter",
        lambda lo, hi: lo > -2.0,
        "must be > -2.0 (both Eq. 1 denominators sharing this reference point "
        "cross zero at c3 = -2, at lam = 0.08 um = 800 A on the SSP grid)",
        free_prior=Uniform(-1.5, 70.0, "Li et al. c3 continuum offset", default=2.04),
    ),
    ParamDeclaration(
        "dust_c4",
        Fixed(0.0519),
        "Li et al. (2008) UV bump amplitude at 2175A",
        lambda lo, hi: lo >= -0.1,
        "must be >= -0.1",
        free_prior=Uniform(-0.005, 0.1, "Li et al. c4 UV bump amplitude", default=0.0519),
    ),
    # ── Sommovigo et al. (2026) dust law parameters (#1091) ──────────────────
    # Four shape parameters of the symbolic-regression attenuation law from
    # Sommovigo et al. (2026, ApJ, submitted; arXiv:2606.10027), Eq. 7.
    # Read only by the sommovigo2026 law: B0 bump amplitude, B1,s and B2,s
    # rescaled FUV slope and UV->optical curvature, B3 large-scale slope.
    # All defaults sit at the center of the paper's Fig. 5 parameter space
    # (B0 ~= 1.86, B1,s ~= -0.074, B2,s ~= 0.782, B3 ~= 3.28).
    #
    # B0 >= 0 and B3 >= 0 are hard constraints (paper Sec. 4.5). B1 and B2 are
    # "effectively unconstrained" in the paper's fits, so their free_prior
    # ranges are wide and symmetric-ish around zero. The user-facing names are
    # the rescaled B1,s = 1e-3*B1 and B2,s = 1e-3*B2, per the paper's own
    # recommendation (§4.5) so inferred parameters are O(1) and numerically
    # stable under gradient-based fitting.
    #
    # These resolve to wildcard_fixed_inactive under every other law, so they
    # can never free under li08/calzetti/etc. -- avoiding the #1488 silent-failure
    # class that li08's own c1-c4 hit (they were declared but never threaded).
    ParamDeclaration(
        "dust_B0",
        Fixed(1.86),
        "Sommovigo+2026 bump amplitude B0 (2217.9 A, >= 0)",
        lambda lo, hi: lo >= 0,
        "must be >= 0",
        # Free prior, not the paper's Fig. 5 central range (0.33 - 3.39): that
        # range is where the fitted curves cluster, it is not a defensible
        # prior. B0 = 0 gives the bump-free curve (paper Sec. 4.5), so the
        # lower bound is exactly 0.0. The ceiling is 10.0, well above the
        # Fig. 5 top rung, and Eq. 7 stays finite across the full 912 A -
        # 30000 A grid over this whole box.
        free_prior=Uniform(0.0, 10.0, "Sommovigo+2026 bump amplitude B0", default=1.86),
    ),
    ParamDeclaration(
        "dust_B1s",
        Fixed(-0.074),
        "Sommovigo+2026 rescaled FUV slope B1,s = 1e-3*B1",
        free_prior=Uniform(-0.5, 0.5, "Sommovigo+2026 FUV slope B1,s", default=-0.074),
    ),
    ParamDeclaration(
        "dust_B2s",
        Fixed(0.782),
        "Sommovigo+2026 rescaled UV->optical curvature B2,s = 1e-3*B2",
        free_prior=Uniform(-0.5, 2.5, "Sommovigo+2026 transition curvature B2,s", default=0.782),
    ),
    ParamDeclaration(
        "dust_B3",
        Fixed(3.28),
        "Sommovigo+2026 large-scale UV-to-optical slope B3 (>= 0)",
        lambda lo, hi: lo >= 0,
        "must be >= 0",
        # Free prior, not the paper's Fig. 5 central range (1.61 - 4.96).
        # Wider on both sides of it: 0.0 below the Fig. 5 floor and 10.0
        # above its ceiling, while staying in the domain where Eq. 7 is finite
        # (term3 = exp(B3 * (tanh(c4) - tanh(c4 * x))) is finite for B3 in
        # this range over the full 912 A - 30000 A grid).
        free_prior=Uniform(0.0, 10.0, "Sommovigo+2026 large-scale slope B3", default=3.28),
    ),
    # ── UV bump center and width: noll09 and salim_sbl18 (#2542) ─────────────
    # The two bump-profile parameters (wavelength center and FWHM) are read by
    # noll09 and salim_sbl18 when they apply a Drude profile UV bump to the
    # base attenuation. Defaults (0.2175 μm, 0.035 μm) match CIGALE's
    # dustatt_modified_starburst defaults (217.5 nm, 35 nm central wavelength
    # and width, Ciesla et al. 2015 Table 2). The free_prior ranges encompass
    # published measurements and variations (CIGALE v2.0+ range 0.10-0.30 μm
    # for center, 0.020-0.050 μm for width; Boquien et al. 2019 Table 4).
    ParamDeclaration(
        "dust_bump_x0",
        Fixed(0.2175),
        "UV bump center wavelength (Drude profile)",
        lambda lo, hi: lo > 0,
        "must be > 0",
        free_prior=Uniform(0.20, 0.25, "UV bump center wavelength [μm]", default=0.2175),
    ),
    ParamDeclaration(
        "dust_bump_gamma",
        Fixed(0.035),
        "UV bump FWHM (Drude profile)",
        lambda lo, hi: lo > 0,
        "must be > 0",
        free_prior=Uniform(0.020, 0.050, "UV bump FWHM [μm]", default=0.035),
    ),
    # ── TEA (Faucher & Blanton 2024, Eq. 3; owner ruling 2026-12-20) ────────
    # The two shape parameters of the THEMIS Effective Attenuation curve, with A_V
    # as the overall scale: the power-law slope p and the bump strength b_UV / A_V.
    # TEA has no default curve: a model that selects it must set both (a value, a
    # prior or FREE), which SEDModel.build checks. The Fixed(0.0) below is only the
    # inert value every other law's model carries; TEA refuses it.
    ParamDeclaration(
        "dust_tea_slope",
        Fixed(0.0),
        "TEA power-law slope p",
        free_prior=Uniform(-5.0, 0.0, "TEA power-law slope p", default=-1.0),
    ),
    ParamDeclaration(
        "dust_tea_bump",
        Fixed(0.0),
        "TEA UV-bump strength b_UV / A_V",
        lambda lo, hi: lo >= 0,
        "must have lo >= 0",
        free_prior=Uniform(0.0, 5.0, "TEA UV-bump strength b_UV / A_V", default=1.0),
    ),
)

# ── Derived defaults for direct import, attenuation table (#2265) ─────
# No component class declares any of these five names (checked by
# ``git grep -n "= Fixed(" -- src/tengri/components/dust/``): the attenuation
# curves in ``attenuation.py`` are plain functions, not
# ``SEDModelComponent`` subclasses, so ``ATTENUATION_PARAMS`` is the sole
# declaration and these constants are read by both the closures' signature
# defaults and the aggregation-point ``.get(...)`` fallbacks.
DEFAULT_DUST_SLOPE = declared_default(ATTENUATION_PARAMS, "dust_slope")
DEFAULT_DUST_F_OBSCURATION = declared_default(ATTENUATION_PARAMS, "dust_f_obscuration")
DEFAULT_DUST_BUMP_STRENGTH = declared_default(ATTENUATION_PARAMS, "dust_bump_strength")
DEFAULT_DUST_DELTA = declared_default(ATTENUATION_PARAMS, "dust_delta")
DEFAULT_DUST_RV = declared_default(ATTENUATION_PARAMS, "dust_Rv")
# li08 and noll09/salim_sbl18 signature defaults (#2542): read off the
# same declarations rather than repeated as bare literals (check_literal_
# param_defaults.py).
DEFAULT_DUST_C1 = declared_default(ATTENUATION_PARAMS, "dust_c1")
DEFAULT_DUST_C2 = declared_default(ATTENUATION_PARAMS, "dust_c2")
DEFAULT_DUST_C3 = declared_default(ATTENUATION_PARAMS, "dust_c3")
DEFAULT_DUST_C4 = declared_default(ATTENUATION_PARAMS, "dust_c4")
DEFAULT_DUST_B0 = declared_default(ATTENUATION_PARAMS, "dust_B0")
DEFAULT_DUST_B1S = declared_default(ATTENUATION_PARAMS, "dust_B1s")
DEFAULT_DUST_B2S = declared_default(ATTENUATION_PARAMS, "dust_B2s")
DEFAULT_DUST_B3 = declared_default(ATTENUATION_PARAMS, "dust_B3")
DEFAULT_DUST_BUMP_X0 = declared_default(ATTENUATION_PARAMS, "dust_bump_x0")
DEFAULT_DUST_BUMP_GAMMA = declared_default(ATTENUATION_PARAMS, "dust_bump_gamma")
# No per-screen counterparts of the five constants above: the 12 per-screen
# names (#2428) have no consumer that reads a bare Python float default off
# this module the way the shared stems' aggregation-point ``.get(...)``
# fallbacks do -- resolve_bc_diff_law_params/merge_neb_screen_live_overrides
# both read a per-screen live value straight out of ``params``, never a
# module-level constant. Twelve such constants were declared and exported
# here regardless and had zero consumers; removed rather than kept as an
# always-unread parallel copy of the registry.

# Names within ATTENUATION_PARAMS that are skipped when
# ``dust_model="single_component"`` (the single-screen geometry replaces
# both Charlot-Fall optical depths with ``dust_tau_v`` from
# SINGLE_COMPONENT_PARAMS). The 12 per-screen shape names (#2428) join them
# here for the same reason: a single screen has no ``bc``/``diff``/``neb``
# distinction to name, so ``dust_slope_bc`` etc. would be a declared
# parameter with nothing for the per-screen spelling to mean.
ATTENUATION_TWO_COMPONENT_ONLY: frozenset[str] = frozenset(
    {"dust_tau_bc", "dust_tau_diff", "dust_tau_neb"}
) | frozenset(short_to_full(f"{stem}_{screen}") for stem in OVERRIDE_STEMS for screen in SCREENS)

#: The native birth-cloud / diffuse depth pair. Not declared under
#: ``parameterization="tauv_mu"``, where :data:`TAUV_MU_PARAMS` and ``dust_tau_v``
#: take their place (#3176).
ATTENUATION_NATIVE_TAU_ONLY: frozenset[str] = frozenset({"dust_tau_bc", "dust_tau_diff"})

SINGLE_COMPONENT_PARAMS: tuple[ParamDeclaration, ...] = (
    ParamDeclaration(
        "dust_tau_v",
        # Bagpipes canonical "moderately dusty SF galaxy" V-band τ.
        Uniform(0.0, 4.0, default=1.0),
        "V-band optical depth (uniform screen)",
        lambda lo, hi: lo >= 0,
        "must have lo >= 0",
    ),
)

#: Two-component parameterizations the component accepts (#3176). ``tau_bc_diff``
#: is the native pair (``dust_tau_bc``, ``dust_tau_diff``); ``tauv_mu`` derives the
#: same pair from a total V-band depth and the diffuse-ISM fraction (Charlot &
#: Fall 2000): ``tau_BC = (1 - mu) tau_V``, ``tau_ISM = mu tau_V``.
DUST_PARAMETERIZATIONS: tuple[str, ...] = ("tau_bc_diff", "tauv_mu")

#: Declared only under ``parameterization="tauv_mu"`` (the conditional-declaration
#: precedent is ``dust_tau_neb``). ``dust_tau_v`` is reused from
#: :data:`SINGLE_COMPONENT_PARAMS`, not redeclared.
TAUV_MU_PARAMS: tuple[ParamDeclaration, ...] = (
    ParamDeclaration(
        "dust_mu",
        Fixed(0.3),
        "fraction of the total V-band attenuation optical depth arising in the "
        "diffuse ISM (Charlot & Fall 2000)",
        lambda lo, hi: lo >= 0 and hi <= 1,
        "must lie in [0, 1]",
        free_prior=Uniform(0.0, 1.0, "diffuse-ISM fraction of V-band depth", default=0.3),
    ),
)

# Read off SINGLE_COMPONENT_PARAMS (defined above); chevallard13 and other
# single-screen signatures import this rather than repeating 1.0 (#3178).
DEFAULT_DUST_TAU_V = declared_default(SINGLE_COMPONENT_PARAMS, "dust_tau_v")

__all__ = [
    "ANALYTIC_BETA_IR_DEFAULT",
    "ATTENUATION_NATIVE_TAU_ONLY",
    "ATTENUATION_PARAMS",
    "ATTENUATION_TWO_COMPONENT_ONLY",
    "CASEY_T_K_DEFAULT",
    "CONROY2010_BUMP_STRENGTH_DEFAULT",
    "DEFAULT_DUST_ALPHA",
    "DEFAULT_DUST_ALPHA_DALE",
    "DEFAULT_DUST_ALPHA_DL14",
    "DEFAULT_DUST_ALPHA_MIR",
    "DEFAULT_DUST_BETA_COLD",
    "DEFAULT_DUST_BETA_WARM",
    "DEFAULT_DUST_BUMP_STRENGTH",
    "DEFAULT_DUST_DELTA",
    "DEFAULT_DUST_EPSILON_MBB",
    "DEFAULT_DUST_ETA_BALANCE",
    "DEFAULT_DUST_FRAC_AGN",
    "DEFAULT_DUST_F_COLD",
    "DEFAULT_DUST_F_OBSCURATION",
    "DEFAULT_DUST_F_PAH",
    "DEFAULT_DUST_GAMMA_DL",
    "DEFAULT_DUST_LAMBDA_0_UM",
    "DEFAULT_DUST_LOG_SSFR",
    "DEFAULT_DUST_L_AGN_IR",
    "DEFAULT_DUST_QHAC",
    "DEFAULT_DUST_QPAH",
    "DEFAULT_DUST_RV",
    "DEFAULT_DUST_SLOPE",
    "DEFAULT_DUST_TAU_V",
    "DEFAULT_DUST_T_COLD",
    "DEFAULT_DUST_T_WARM",
    "DEFAULT_DUST_UMIN",
    "DUST_PARAMETERIZATIONS",
    "KRIEK_CONROY_BUMP_STRENGTH_DEFAULT",
    "MBB_T_K_DEFAULT",
    "PARAMS",
    "SCHREIBER2018_T_K_DEFAULT",
    "SCHREIBER_T_K_DEFAULT",
    "SINGLE_COMPONENT_PARAMS",
    "TAUV_MU_PARAMS",
]

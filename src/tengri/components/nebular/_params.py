# SPDX-License-Identifier: BSD-3-Clause
r"""Free-parameter declarations owned by the nebular component.

Each tuple in this module is the canonical source for one legacy
bucket in ``tengri.parameters._builders``:

- :data:`PARAMS` → ``_NEBULAR_PARAMS`` (standard CLOUDY / Cue / CB_19
  ionization knobs registered when ``nebular in {cloudy, cue, cb19}``).
- :data:`CB19_PARAMS` → ``_CB19_PARAMS`` (CB_19 grid-only continuous
  axes: density, C/O, ΔN/O, HbFrac).
- :data:`GUTKIN16_PARAMS` → ``_GUTKIN16_PARAMS`` (Gutkin+2016 grid-only
  axes: dust-to-metal ratio and linear (C/O)/(C/O)⊙; reuses the density
  declaration of :data:`CB19_PARAMS`).
- :data:`ELINE_PARAMS` → ``_ELINE_PARAMS`` (line velocity dispersion +
  offset, registered when ``eline_mode`` is active).
- :func:`eline_group_params` (per-group width and offset; replaces the broad-line
  component velocity dispersion).
- :data:`CUE_IONSPEC_PARAMS` → ``_CUE_IONSPEC_PARAMS`` (Cue's
  broken-power-law ionizing spectrum: 4 slopes + 3 ratios).
- :data:`CUE_GAS_EXTRA_PARAMS` → ``_CUE_GAS_EXTRA_PARAMS`` (Cue gas
  density + N/O + C/O knobs beyond logU/logZ).
- :data:`SHOCK_PARAMS` → ``_SHOCK_PARAMS`` (MAPPINGS shock-emission
  backend: velocity, density, B/√n, abundance, component).

Single source of truth (#887)
-----------------------------
:data:`CUE_IONSPEC_PARAMS` and :data:`CUE_GAS_EXTRA_PARAMS` are now the ONE
canonical declaration of the Cue ionizing-spectrum + gas-extra priors,
defaults, bounds, and descriptions. Both the flat-builder bucket (via
``_bucket_from_declarations``) and
:meth:`NebularSEDComponent.declared_parameters` (which returns these tuples
verbatim) consume them, so the two paths cannot drift. Previously the bucket
carried ``None`` priors while the component re-declared the same params inline
with ``Uniform`` priors + physical defaults: the divergence #887 removed.

The flat-builder still registers these Cue params only when the user provides
them explicitly (an opt-in policy on the ``Parameters`` path, unchanged); the
canonical prior/default is used when a param IS registered.

Diffuse ionized gas: one pair, not two knobs (#2195)
----------------------------------------------------
``neb_dig_frac`` and ``neb_dig_delta_logU`` describe a two-regime nebula, and
the offset is inert **by construction** whenever the fraction is zero:

.. math::

    L(\lambda) = (1 - f_{\mathrm{DIG}}) \, L_{\mathrm{HII}}(\lambda, \log U)
        + f_{\mathrm{DIG}} \, L_{\mathrm{DIG}}(\lambda, \log U + \Delta \log U)

where :math:`L` is the nebular luminosity [erg/s/Hz], :math:`f_{\mathrm{DIG}}`
is ``neb_dig_frac`` [dimensionless, in 0 to 1], :math:`\log U` is ``neb_logU``
[dex] and :math:`\Delta \log U` is ``neb_dig_delta_logU`` [dex, negative]. At
:math:`f_{\mathrm{DIG}} = 0`, which is ``neb_dig_frac``'s declared default, the
second term vanishes and no value of :math:`\Delta \log U` changes the
prediction. Freeing the offset alone therefore hands a fit a parameter the
likelihood cannot see; free ``neb_dig_frac`` alongside it, or pin the fraction
at a non-zero value.

That degenerate corner is why an inertness measurement on
``neb_dig_delta_logU`` has to say which ``neb_dig_frac`` it held. An exact 0.0
at the default is the identity above. A near-zero response at a **non-zero**
fraction is a defect, and was one: #2195 measured 1.46e-6 relative photometry
change at ``neb_dig_frac = 0.3`` against a 1.76e-2 in-model control, because
the DIG branch reached the Cue backend without the ionizing population.

The two-regime picture and the fractions it is calibrated against are from
Haffner et al. [1]_ and Tacchella et al. [2]_; the same references, with the
full physical description, are on
:func:`~tengri.components.nebular.dig.mix_dig_emission`.

References
----------
.. [1] L. M. Haffner et al., "The warm ionized medium in spiral galaxies,"
   Rev. Mod. Phys., 81, 969 (2009).
   https://doi.org/10.1103/RevModPhys.81.969
.. [2] S. Tacchella et al., "H-alpha emission in local galaxies: star
   formation, time variability, and the diffuse ionized gas," MNRAS, 513,
   2904 (2022). arXiv:2112.00027. https://doi.org/10.1093/mnras/stac818
"""

from __future__ import annotations

import math

from tengri.parameters.priors import Fixed, Uniform
from tengri.protocols.component import ParamDeclaration, declared_default
from tengri.utils.physics_constants import LOG10_ZSUN

#: Gas-metallicity hull of the Flury et al. (2025) shock grid, log10(Z/Zsun):
#: the 0.05 and 2.0 Zsun end nodes.
SHOCK_LOGZ_GAS_HULL = (math.log10(0.05), math.log10(2.0))

PARAMS: tuple[ParamDeclaration, ...] = (
    ParamDeclaration(
        "neb_logU",
        Fixed(-3.0),
        "Inner-face ionization parameter at R = 10^19 cm [log10(U)]",
        lambda lo, hi: lo >= -5 and hi <= 0,
        "must be in [-5, 0]",
        free_prior=Uniform(
            -5.0, 0.0, "Inner-face ionization parameter at R = 10^19 cm [log10(U)]", default=-3.0
        ),
    ),
    ParamDeclaration(
        "neb_logZ_gas",
        Fixed(-0.3),  # grammar always supplies this default (met inheritance is dead code)
        "Gas-phase metallicity log10(Z_gas/Zsun)",
        # The interval is the intersection of every shipped backend's measured
        # support in public log10(Z/Zsun) units: Cue's training design
        # back-solved from the NN normalization constants gives [-2.20, 0.50];
        # the shipped CloudyGrid files span [-1.98, 0.20] (mist/pdva/prsc) and
        # [-1.30, 0.30] (bpass), lines and continuum alike (#3368), so worst-case
        # [-1.30, 0.20] -- the binding constraint;
        # CB19's log_OH axis maps to [-1.99, 0.49]. Deliberately conservative:
        # Cue and CB19 have real headroom a single static prior forfeits, and
        # ``free_prior`` is strictly one static Distribution per name (a
        # variant-keyed range would be new mechanism). An explicit user prior
        # still overrides.
        #
        # Stellar and gas-phase metallicity are separate knobs: the
        # backend-level ``if neb_logZ_gas is None: ... = log_z`` inheritance
        # is dead code on the build path, because the grammar always supplies
        # this declared default. Freeing gas-phase Z simply adds an
        # independent dimension beside ``met_logzsol`` -- an ordinary
        # modeling choice, near-degenerate with it only to the extent the
        # data cannot separate lines from continuum.
        free_prior=Uniform(
            -1.30, 0.20, "Gas-phase metallicity", units="log10(Z/Zsun)", default=-0.3
        ),
        internal_name="neb_logZ_gas",
        offset=LOG10_ZSUN,
    ),
    ParamDeclaration(
        "neb_fesc",
        Fixed(0.0),
        "Ionizing photon escape fraction",
        lambda lo, hi: lo >= 0 and hi <= 1,
        "must be in [0, 1]",
        free_prior=Uniform(0.0, 1.0, "Ionizing photon escape fraction", default=0.0),
    ),
    ParamDeclaration(
        "neb_fesc_lya",
        Fixed(1.0),
        "Ly-alpha escape fraction (resonant scattering)",
        lambda lo, hi: lo >= 0 and hi <= 1,
        "must be in [0, 1]",
        free_prior=Uniform(0.0, 1.0, "Ly-alpha escape fraction", default=1.0),
    ),
    ParamDeclaration(
        "neb_fdust_frac",
        Fixed(0.0),
        # #2436 (owner ruling): retired the absolute `neb_fdust` in [0, 1],
        # which let `neb_fesc + neb_fdust` exceed 1 -- an impossible >100% of
        # the ionizing-photon budget, silently clamped away downstream by
        # `lyc_dust_escape_factor`. This declares the fraction of the
        # NON-escaping budget (`1 - neb_fesc`) dust absorbs instead, so the
        # additive shares (`lyc_shares` in `_recombination_coeffs.py`) sum to
        # exactly 1 for any (neb_fesc, neb_fdust_frac) in [0, 1]^2 -- the
        # whole prior box is physical.
        "Fraction of the non-escaping ionizing budget absorbed by HII-region dust",
        lambda lo, hi: lo >= 0 and hi <= 1,
        "must be in [0, 1]",
        free_prior=Uniform(
            0.0, 1.0, "Non-escaping ionizing budget dust-absorption fraction", default=0.0
        ),
    ),
    ParamDeclaration(
        "neb_dig_frac",
        Fixed(0.0),
        "DIG fraction of nebular emission (Tacchella+2022)",
        lambda lo, hi: lo >= 0 and hi <= 1,
        "must be in [0, 1]",
        free_prior=Uniform(0.0, 1.0, "DIG fraction of nebular emission", default=0.0),
    ),
    ParamDeclaration(
        "neb_dig_delta_logU",
        Fixed(-1.0),
        # Inert while neb_dig_frac is 0, its default: the module docstring above
        # carries the mixing formula and the #2195 measurement. This string is
        # the menu column rendered in docs/spine, so it stays as it is.
        "DIG ionization parameter offset (dex, negative)",
        lambda lo, hi: lo >= -4 and hi <= 0,
        "must be in [-4, 0]",
        free_prior=Uniform(-4.0, 0.0, "DIG log10(U) offset", units="dex", default=-1.0),
        units="dex",
    ),
)

# CB_19 extra continuous axes (nebular == "cb19").
# Unit convention: CB_19 stores L_line/L_Hβ; the CB19Backend converts to
# L_sun/Q_H using L_Hβ/Q_H = 4.78e-13 erg/photon (Case B, T_e=10^4 K;
# Osterbrock & Ferland 2006, Table 4.4).
CB19_PARAMS: tuple[ParamDeclaration, ...] = (
    # ``free_prior`` on the three grid axes below spans the **CB_19 grid**, not
    # the wider admissible bound. The bound is what the interpolator tolerates
    # (it extrapolates outside the grid); the grid is where the templates carry
    # information. Freeing over the bound would spend most of the prior mass on
    # extrapolated values, so FREE opens the grid and a caller who genuinely
    # wants to extrapolate passes an explicit wider prior.
    ParamDeclaration(
        "neb_log_nH",
        Fixed(2.0),  # n_H = 100 cm⁻³, typical HII region
        "Log hydrogen density log10(n_H / cm⁻³) for CB_19 grid [grid range: 1–4]",
        lambda lo, hi: lo >= 0 and hi <= 6,
        "must be in [0, 6] (CB_19 grid: 1–4; clipped to the grid edge outside)",
        free_prior=Uniform(1.0, 4.0, "Log hydrogen density", units="log10(cm^-3)", default=2.0),
        units="log10(cm^-3)",
    ),
    ParamDeclaration(
        "neb_co",
        Fixed(-0.36),  # near-solar C/O (CLOUDY c17 default)
        "Log C/O abundance ratio log10(C/O) for CB_19 grid [grid range: −1 to 0.15]",
        lambda lo, hi: lo >= -3 and hi <= 2,
        "must be in [−3, 2]",
        free_prior=Uniform(-1.0, 0.15, "Log C/O abundance ratio", default=-0.36),
        units="dex",
    ),
    ParamDeclaration(
        "neb_dno",
        Fixed(0.0),  # solar N/O scaling (Nicholls+2017)
        "ΔN/O offset (log10) from default N/O–O/H scaling [grid range: −0.25 to 0.25]",
        lambda lo, hi: lo >= -1 and hi <= 1,
        "must be in [−1, 1]",
        free_prior=Uniform(-0.25, 0.25, "Delta N/O offset", units="dex", default=0.0),
        units="dex",
    ),
    ParamDeclaration(
        "neb_hbfrac",
        Fixed(1.0),  # radiation-bounded (default)
        "HbFrac: L_Hβ(matter-bounded)/L_Hβ(radiation-bounded) for CB_19 [0–1]. "
        "HbFrac=1 = fully radiation-bounded; escape fraction ≈ 1 − HbFrac",
        lambda lo, hi: lo >= 0 and hi <= 1,
        "must be in [0, 1]",
        # #2213: HbFrac is now a genuine interpolation axis at runtime --
        # ``load_cb19_grid`` retains both grid nodes, ``predict_nebular_line_
        # luminosities`` / ``predict_nebular_sed`` interpolate it via the same
        # ``map_coordinates`` scheme as ``neb_log_nH`` / ``neb_co`` / ``neb_dno``,
        # and ``_BACKEND_OPTIONAL_PARAMS`` threads ``neb_hbfrac`` from ``params``
        # exactly like its three siblings. The interval below is the grid's
        # literal full support, matching how the neighboring CB19 axes declare
        # theirs. Like those siblings, the *shipped* grid (#2198, pending a
        # 3MdB erratum) carries no real variation along this axis --
        # ``check_cb19_free_params`` refuses freeing it against that file, the
        # same guard that already refuses ``neb_log_nH`` / ``neb_co`` /
        # ``neb_dno`` there -- so freeing it is a loud, explicit refusal today,
        # not the silent no-op it was before this fix.
        free_prior=Uniform(0.0, 1.0, "HbFrac", default=1.0),
    ),
)

# Gutkin+2016 extra continuous axes (nebular == "gutkin16").
# The density axis is the same declaration object as CB_19's (the registry is
# first-wins, so sharing the object keeps the two backends from declaring
# ``neb_log_nH`` twice with different text).
# ``neb_co_ratio`` is BEAGLE's ``nebular_CO``: linear (C/O)/(C/O)_sun with
# (C/O)_sun = 0.44. It is not ``neb_co``, which is CB_19's log10 C/O.
GUTKIN16_PARAMS: tuple[ParamDeclaration, ...] = (
    next(decl for decl in CB19_PARAMS if decl.name == "neb_log_nH"),
    ParamDeclaration(
        "neb_xi_d",
        Fixed(0.3),  # Gutkin+2016 fiducial dust-to-metal ratio
        "Dust-to-metal mass ratio xi_d of the nebular gas, linear [grid range: 0.1 to 0.5] "
        "(Gutkin+2016 eq. 4)",
        lambda lo, hi: lo >= 0 and hi <= 1,
        "must be in [0, 1] (Gutkin+2016 grid: 0.1 to 0.5; extrapolated outside)",
        free_prior=Uniform(0.1, 0.5, "Dust-to-metal mass ratio", default=0.3),
    ),
    ParamDeclaration(
        "neb_co_ratio",
        Fixed(1.0),  # solar C/O, BEAGLE's nebular_CO default
        "Linear C/O relative to solar, (C/O)/(C/O)_sun with (C/O)_sun = 0.44 "
        "[grid range: 0.1 to 1.4]",
        lambda lo, hi: lo > 0 and hi <= 10,
        "must be in (0, 10] (Gutkin+2016 grid: 0.1 to 1.4; extrapolated outside)",
        free_prior=Uniform(0.1, 1.4, "Linear C/O relative to solar", default=1.0),
    ),
)

# Emission line velocity parameters (eline_mode in {marginalized, fitted}).
ELINE_PARAMS: tuple[ParamDeclaration, ...] = (
    ParamDeclaration(
        "eline_sigma_kms",
        Fixed(100.0),
        "Intrinsic emission-line velocity dispersion in km/s: the width of every line of the "
        "default kinematic group, as rendered in the forward model and band tables and added "
        "in quadrature to the instrument resolution in a spectrum. Distinct from sigma_v_kms "
        "(stellar LOSVD).",
        lambda lo, hi: lo >= 0,
        "must have lo >= 0",
        units="km/s",
        # 0 is a genuine value (instrument resolution only, a delta line in a band table),
        # not a sentinel. Broad AGN components are named kinematic groups
        # (eline_group_params) with a wider ceiling.
        free_prior=Uniform(0.0, 2000.0, "Line velocity dispersion", units="km/s", default=100.0),
    ),
    ParamDeclaration(
        "eline_delta_v_kms",
        Fixed(0.0),  # Default: no velocity offset
        "Emission line velocity offset from systemic redshift in km/s. The composite nebular "
        "grid (ionizing_combine='composite') under WavePrecomp does not apply it to band fluxes",
        units="km/s",
        # Symmetric about zero because the offset is signed: blueshifted for
        # outflows, redshifted for inflows. +/-1000 km/s spans the velocity
        # offsets seen in starburst winds without letting the line wander into
        # a neighboring feature.
        free_prior=Uniform(-1000.0, 1000.0, "Line velocity offset", units="km/s", default=0.0),
    ),
    ParamDeclaration(
        "eline_aperture_frac",
        Fixed(1.0),  # Default: the fiber takes the same share of line light as of the model
        "Fiber share of the model's line light relative to its share of the stellar light "
        "(centers the model-based line amplitude prior, eline_prior_type='model')",
        lambda lo, hi: lo > 0,
        "must have lo > 0",
        # Strictly positive: a vanishing share erases the prior mean rather than
        # describing a fiber. H II regions are more concentrated than the stars, so
        # the line share can sit on either side of 1; the interval spans a factor of
        # 50 around it, the range over which the Gaussian prior still ties the lines
        # to the model within its own width (0.3 dex by default).
        free_prior=Uniform(0.1, 5.0, "Line aperture factor", default=1.0),
    ),
)

#: Upper edge of the width prior of a named kinematic group [km/s]. A named group
#: can be a broad component, so its range covers stellar-wind and AGN broad lines
#: (FWHM to about 12000 km/s), wider than the default group's 2000 km/s.
ELINE_GROUP_SIGMA_MAX_KMS = 5000.0


def eline_group_params(group: str) -> tuple[ParamDeclaration, ...]:
    """Return the width and offset declarations of one named kinematic group.

    Derived from the default group's ``eline_sigma_kms`` and ``eline_delta_v_kms``
    declarations in :data:`ELINE_PARAMS`: same default, bound check and units, the
    name suffixed with ``_<group>``. The one difference is the width prior's upper
    edge, :data:`ELINE_GROUP_SIGMA_MAX_KMS`, because a named group can be a broad
    component.

    Parameters
    ----------
    group : str
        Group name from the observation's line kinematic groups.

    Returns
    -------
    tuple of ParamDeclaration
        ``eline_sigma_kms_<group>`` and ``eline_delta_v_kms_<group>``.
    """
    base = {decl.name: decl for decl in ELINE_PARAMS}
    sigma = base["eline_sigma_kms"]
    offset = base["eline_delta_v_kms"]
    width = sigma.free_prior
    return (
        sigma._replace(
            name=f"eline_sigma_kms_{group}",
            description=f"{sigma.description} for kinematic group {group!r}",
            free_prior=Uniform(
                width.lo,
                ELINE_GROUP_SIGMA_MAX_KMS,
                width.description,
                units=width.units,
                default=width.default,
            ),
        ),
        offset._replace(
            name=f"eline_delta_v_kms_{group}",
            description=f"{offset.description} for kinematic group {group!r}",
        ),
    )


# Cue-specific optional params: only registered if the user provides
# them explicitly. The ``None`` prior is intentional: the registry
# treats absence-of-default as "must come from user kwargs".
# Canonical single source (#887) for the 7 Cue ionizing-spectrum shape
# parameters: consumed BOTH by the flat-builder bucket (via
# ``_bucket_from_declarations``) AND by
# ``NebularSEDComponent.declared_parameters`` (which returns these verbatim).
# Priors + physical defaults live here only; previously the component
# re-declared them inline with the same bounds but a separate default, and the
# bucket carried ``None``, so the two could drift (that was the #887 target).
# Defaults = a fiducial young-starburst ionizing spectrum: the 1-Myr solar-Z
# BPASS SSP fit with ``fit_ionizing_spectrum`` (#845), so ``'*': Fixed(DEFAULT)`` yields a
# physical ionizing SED instead of the prior midpoint (which, for these
# correlated slopes, would be unphysical: #477 / #478).
#
# NOTE: these prior BOUNDS are the user-settable range and are DISTINCT from
# ``ionizing_spectrum.py::_CLIP_RANGES``: the tighter Cue-emulator training
# grid used to clip the auto-derived (SSP-fit) coefficients against
# extrapolation. They are different quantities and are intentionally NOT
# unified.
CUE_IONSPEC_PARAMS: tuple[ParamDeclaration, ...] = (
    ParamDeclaration(
        "ionspec_index1",
        Uniform(0.0, 50.0, default=22.21),
        "Cue ionizing slope segment 1 (HeII, 1-228 Å) [dimensionless]",
        lambda lo, hi: lo >= 0 and hi <= 50,
        "must be in [0, 50]",
    ),
    ParamDeclaration(
        "ionspec_index2",
        Uniform(-1.0, 35.0, default=10.52),
        "Cue ionizing slope segment 2 (OII, 228-353 Å) [dimensionless]",
        lambda lo, hi: lo >= -1 and hi <= 35,
        "must be in [-1, 35]",
    ),
    ParamDeclaration(
        "ionspec_index3",
        Uniform(-2.0, 20.0, default=5.69),
        "Cue ionizing slope segment 3 (HeI, 353-504 Å) [dimensionless]",
        lambda lo, hi: lo >= -2 and hi <= 20,
        "must be in [-2, 20]",
    ),
    ParamDeclaration(
        "ionspec_index4",
        Uniform(-2.0, 10.0, default=2.15),
        "Cue ionizing slope segment 4 (HI, 504-912 Å) [dimensionless]",
        lambda lo, hi: lo >= -2 and hi <= 10,
        "must be in [-2, 10]",
    ),
    ParamDeclaration(
        "ionspec_logLratio1",
        Uniform(-1.0, 12.0, default=2.78),
        "Cue log luminosity ratio seg2/seg1 [dimensionless]",
        lambda lo, hi: lo >= -1 and hi <= 12,
        "must be in [-1, 12]",
    ),
    ParamDeclaration(
        "ionspec_logLratio2",
        Uniform(-1.0, 3.0, default=0.47),
        "Cue log luminosity ratio seg3/seg2 [dimensionless]",
        lambda lo, hi: lo >= -1 and hi <= 3,
        "must be in [-1, 3]",
    ),
    ParamDeclaration(
        "ionspec_logLratio3",
        Uniform(-1.0, 3.0, default=0.56),
        "Cue log luminosity ratio seg4/seg3 [dimensionless]",
        lambda lo, hi: lo >= -1 and hi <= 3,
        "must be in [-1, 3]",
    ),
)

# Canonical single source (#887) for the 3 Cue gas-property knobs beyond
# logU / logZ_gas. Defaults: n_H = 100 cm^-3 (typical HII region), solar [N/O]
# and [C/O] (log ratios = 0.0). See :data:`CUE_IONSPEC_PARAMS` for the
# consumed-by-both-paths rationale.
CUE_GAS_EXTRA_PARAMS: tuple[ParamDeclaration, ...] = (
    ParamDeclaration(
        "gas_logn",
        Uniform(0.0, 5.0, default=2.0),
        "Cue gas density log10(n_H/cm^-3) [dimensionless]",
        lambda lo, hi: lo >= 0 and hi <= 5,
        "must be in [0, 5]",
        units="log10(cm^-3)",
    ),
    ParamDeclaration(
        "gas_logno",
        Uniform(-2.0, 2.0, default=0.0),
        "Cue [N/O] abundance ratio [dex] (offset from the relation under neb nitrogen=<relation>)",
        lambda lo, hi: lo >= -2 and hi <= 2,
        "must be in [-2, 2]",
        units="dex",
    ),
    ParamDeclaration(
        "gas_logco",
        Uniform(-2.0, 2.0, default=0.0),
        "Cue [C/O] abundance ratio [dex]",
        lambda lo, hi: lo >= -2 and hi <= 2,
        "must be in [-2, 2]",
        units="dex",
    ),
)

# MAPPINGS shock-emission backend (shock=True).
# ``shock_abundance`` and ``shock_component`` carry string Fixed defaults
#: registered for completeness but configured on the backend instance,
# not as JAX-traced free parameters.
SHOCK_PARAMS: tuple[ParamDeclaration, ...] = (
    ParamDeclaration(
        "shock_frac",
        Fixed(0.0),
        "Shock share of the total Hbeta, Hb_shock / (Hb_shock + case-B Hb of the "
        "stellar ionizing photons), in [0, 1) (used when shock norm='frac')",
        lambda lo, hi: lo >= 0 and hi < 1,
        "must be in [0, 1): a share of 1 is an infinite shock",
        free_prior=Uniform(0.0, 0.95, "Shock share of the total Hbeta", default=0.0),
    ),
    ParamDeclaration(
        "shock_log_lhalpha",
        Fixed(41.0),
        "log10(shock Halpha luminosity / [erg/s]): absolute normalization "
        "(used when shock norm='lhalpha')",
        lambda lo, hi: lo >= 30 and hi <= 46,
        "must be in [30, 46]",
        free_prior=Uniform(
            30.0, 46.0, "log10 shock Halpha luminosity", units="log10(erg/s)", default=41.0
        ),
        units="log10(erg/s)",
    ),
    ParamDeclaration(
        "shock_velocity",
        Fixed(300.0),
        "Shock velocity in km/s (50-1000 for Flury+2025; 100-1000 for MAPPINGS III)",
        lambda lo, hi: lo >= 50 and hi <= 1000,
        "must be in [50, 1000]",
        # MAPPINGS III tabulation spans 100-1000 km/s; V starts at 200. Use the
        # union bound so the prior is valid for either backend.
        free_prior=Uniform(100.0, 1000.0, "Shock velocity", units="km/s", default=300.0),
        units="km/s",
    ),
    ParamDeclaration(
        # #2065: measured from the population mask in
        # data/mappings_templates.h5 (mappings5/shock_pop_mask, via
        # tengri.components.nebular.shock.population_envelope), not
        # transcribed. "Populated" means: this density node has at least one
        # populated B-field cell -- the outer envelope, not full 2-D coverage
        # (case (c), #2066, still applies inside it).
        #
        # Per-abundance envelope (log10 cm^-3), all 5 shipped abundances:
        #   Allen2008_Solar        [-2.0,  3.0]  (75/210 (density,B) cells)
        #   Allen2008_SMC          [ 0.0,  0.0]  (8/210 cells; single node)
        #   Allen2008_LMC          [ 0.0,  0.0]  (8/210 cells; single node)
        #   Allen2008_Dopita2005   [ 0.0,  0.0]  (8/210 cells; single node)
        #   Allen2008_TwiceSolar   [ 0.0,  0.0]  (8/210 cells; single node)
        #
        # The declared interval below is solar's (the default abundance) full
        # measured envelope, which happens to equal the grid's declared axis
        # extent (every density node has SOME populated B) -- it is also safe
        # for the other four abundances in the sense that it CONTAINS their
        # single populated point (0.0), so ``all_params: FREE`` never
        # unconditionally fails regardless of ``shock_abundance``; the #2065
        # build-time guard (``SEDModel._validate_shock_coverage``) catches the
        # per-abundance detail a static declaration cannot -- warning on the
        # sparse abundances' near-total dead fraction, raising if a caller
        # narrows the prior away from the one point that works.
        # No ``bound_check``, deliberately: unlike ``shock_velocity`` (whose
        # bound IS the grid's hard axis range), the honest per-abundance
        # coverage question here is not "is this inside the declared axis" --
        # it is "is this inside the POPULATED region", which depends on
        # ``shock_abundance`` and is answered at build time by
        # ``SEDModel._validate_shock_coverage`` (#2065), with a richer message
        # than a static bound could give (naming the abundance, the measured
        # range, and the dead fraction on partial overlap). A static
        # ``bound_check`` matching this free_prior would also make that
        # guard's "partial overlap -> warn" branch unreachable for every
        # shipped abundance (solar's own envelope already equals the full
        # declared axis; see the table above), silently narrowing the guard
        # to raise-or-pass only.
        "shock_log_density",
        Fixed(0.0),
        "Log10 pre-shock density in cm^-3; continuously interpolated "
        "(triweight kernel, #2066); measured populated envelope [-2, 3] at "
        "solar abundance (#2065)",
        free_prior=Uniform(
            -2.0, 3.0, "Log10 pre-shock density", units="log10(cm^-3)", default=0.0
        ),
        units="log10(cm^-3)",
    ),
    ParamDeclaration(
        # No free_prior: real gradient since the index-space interpolation fix
        # (#2066), but a ~18% autodiff-vs-FD smoothness mismatch on the 2-D
        # coupled sparse grid (case (c),
        # docs/internal/specs/2026-09-05-shock-family-interp-diagnosis.md) --
        # unlike shock_log_density, whose gradient is FD-exact at the measured
        # probe point. A family-aware interpolant (#2066) is the prerequisite
        # for a default free prior on this axis; explicit priors work today.
        "shock_b_over_sqrt_n",
        Fixed(1.0),
        "B/sqrt(n) in uG cm^(3/2) (MAPPINGS III) or absolute B in uG "
        "(MAPPINGS V); continuously interpolated (triweight kernel, #2066)",
    ),
    ParamDeclaration(
        "shock_logZ_gas",
        Fixed(0.0),
        "Gas metallicity log10(Z/Zsun); applies to the flury2025 shock model only",
        lambda lo, hi: lo >= SHOCK_LOGZ_GAS_HULL[0] and hi <= SHOCK_LOGZ_GAS_HULL[1],
        f"must be in [{SHOCK_LOGZ_GAS_HULL[0]:.5f}, {SHOCK_LOGZ_GAS_HULL[1]:.5f}]",
        free_prior=Uniform(
            *SHOCK_LOGZ_GAS_HULL, "Shock gas metallicity", units="dex", default=0.0
        ),
        units="dex",
    ),
    # NOTE: the categorical ``shock_abundance`` / ``shock_component`` knobs are
    # NOT free parameters: they are static structural config on Parameters
    # (``shock_abundance`` / ``shock_component``, like ``radio_sfr_mode``),
    # surfaced via the ``shock={...}`` grammar group (#851).
)

# Declared defaults, read off the declarations above (#2265). Signature defaults and
# ``.get`` fallbacks import these instead of repeating the number: a bare literal is a
# second copy that drifts silently from its declaration. ``tests/contract/
# test_nebular_backend_capabilities.py`` pins each one to its declaration.
DEFAULT_GAS_LOGCO = declared_default(CUE_GAS_EXTRA_PARAMS, "gas_logco")
DEFAULT_GAS_LOGN = declared_default(CUE_GAS_EXTRA_PARAMS, "gas_logn")
DEFAULT_GAS_LOGNO = declared_default(CUE_GAS_EXTRA_PARAMS, "gas_logno")
DEFAULT_NEB_CO = declared_default(CB19_PARAMS, "neb_co")
DEFAULT_NEB_DIG_DELTA_LOGU = declared_default(PARAMS, "neb_dig_delta_logU")
DEFAULT_NEB_DIG_FRAC = declared_default(PARAMS, "neb_dig_frac")
DEFAULT_NEB_DNO = declared_default(CB19_PARAMS, "neb_dno")
DEFAULT_NEB_FDUST_FRAC = declared_default(PARAMS, "neb_fdust_frac")
DEFAULT_NEB_FESC = declared_default(PARAMS, "neb_fesc")
DEFAULT_NEB_FESC_LYA = declared_default(PARAMS, "neb_fesc_lya")
DEFAULT_NEB_HBFRAC = declared_default(CB19_PARAMS, "neb_hbfrac")
DEFAULT_NEB_LOG_NH = declared_default(CB19_PARAMS, "neb_log_nH")
DEFAULT_NEB_LOGU = declared_default(PARAMS, "neb_logU")
DEFAULT_SHOCK_B_OVER_SQRT_N = declared_default(SHOCK_PARAMS, "shock_b_over_sqrt_n")
DEFAULT_SHOCK_LOG_DENSITY = declared_default(SHOCK_PARAMS, "shock_log_density")
DEFAULT_SHOCK_LOGZ_GAS = declared_default(SHOCK_PARAMS, "shock_logZ_gas")

__all__ = [
    "CB19_PARAMS",
    "CUE_GAS_EXTRA_PARAMS",
    "CUE_IONSPEC_PARAMS",
    "DEFAULT_GAS_LOGCO",
    "DEFAULT_GAS_LOGN",
    "DEFAULT_GAS_LOGNO",
    "DEFAULT_NEB_CO",
    "DEFAULT_NEB_DIG_DELTA_LOGU",
    "DEFAULT_NEB_DIG_FRAC",
    "DEFAULT_NEB_DNO",
    "DEFAULT_NEB_FDUST_FRAC",
    "DEFAULT_NEB_FESC",
    "DEFAULT_NEB_FESC_LYA",
    "DEFAULT_NEB_HBFRAC",
    "DEFAULT_NEB_LOGU",
    "DEFAULT_NEB_LOG_NH",
    "DEFAULT_SHOCK_B_OVER_SQRT_N",
    "DEFAULT_SHOCK_LOGZ_GAS",
    "DEFAULT_SHOCK_LOG_DENSITY",
    "ELINE_GROUP_SIGMA_MAX_KMS",
    "ELINE_PARAMS",
    "GUTKIN16_PARAMS",
    "PARAMS",
    "SHOCK_LOGZ_GAS_HULL",
    "SHOCK_PARAMS",
    "eline_group_params",
]

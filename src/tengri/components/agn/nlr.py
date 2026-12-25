# SPDX-License-Identifier: BSD-3-Clause
"""Narrow Line Region (NLR) emission model.

The NLR is photoionized gas illuminated by the AGN accretion disc.
It produces forbidden-line emission at key wavelengths.

The NLR emission is isotropic (not masked by the torus) because it
extends on kpc scales beyond the torus opening angle.

For computational efficiency this module uses analytic line profiles
rather than full CLOUDY grids. Each emission line is a Gaussian with
FWHM ~ 500 km/s (narrow lines) placed at the rest-frame wavelength.

Line ratios come from Richardson et al. (2014) Table 3, column 'a42':
*dereddened emission-line strengths for the AGN locus, relative to Hbeta*.
Richardson et al. selected SDSS galaxies whose spectra are not dominated by
star formation, then co-added them into fifteen high-S/N composite spectra
(``a00`` ... ``a42``) forming a sequence in **NLR ionization level**. The
column label is a position on that ionization sequence: it is not a
luminosity, an inclination, or a photoionization-model grid point. The
numbers are *measurements* off stacked observed spectra, which is what makes
them empirical rather than theoretical (see the doublet note below).

All functions are pure JAX and JIT-compilable.

NLR module map (#897): these are **distinct**, not duplicates
---------------------------------------------------------------

* ``nlr.py`` (this module), the single-source **analytic** NLR physics
  kernel (``compute_nlr_sed``, Richardson+2014 line ratios). Consumed by the
  composable block ``blocks/nlr_analytic.py`` (the canonical, grammar-reachable
  path via ``agn={'nlr': {'type': 'analytic'}}``).
* ``nlr_cloudy.py``: grid-backed (Feltre / Synthesizer CLOUDY) NLR **adapters**.
  A *different* physics source (photoionization grids, not analytic line
  ratios), consumed by ``blocks/nlr_synthesizer*.py``. Not a duplicate.
* (removed) ``nlr_model.py``, a one-file ``SEDModelComponent`` that
  wrapped this kernel but was a grammar-unreachable orphan with drifted param
  names (``agn_nlr_cov_frac`` vs the canonical ``agn_nlr_cf``); deleted in #897
  since ``blocks/nlr_analytic`` already delivers this physics bit-identically.

References
----------

- Richardson et al. 2014, MNRAS, 437, 2376 (NLR emission-line template)
- Feltre et al. 2016, MNRAS, 456, 3354 (NLR emission-line diagnostics)

"""

import jax.numpy as jnp
import numpy as np

from tengri.components.agn._phys import gaussian_line_profile as _gaussian_line_profile
from tengri.utils.host_array import device_table, host_array
from tengri.utils.scale import apply_log10_scale, log10_magnitude, representable_denominator

# ── Physical constants ────────────────────────────────────────────

# ── NLR emission-line template ────────────────────────────────────
# Forbidden doublet flux ratios (strong / weak).
# * [O III] 5007/4959 = 2.98 -- Storey & Zeippen (2000, MNRAS 312, 813).
# * [N II] 6584/6548 = 2.94 -- shortcut: no verified primary source (REPORT.md).
# * [O I] 6300/6363 = 3.00 -- shortcut: no verified primary source (REPORT.md).
_OIII_5007_4959_RATIO = 2.98
_NII_6584_6548_RATIO = 2.94
_OI_6300_6363_RATIO = 3.00

# Default NLR line FWHM [km/s]
_NLR_FWHM_KMS = 500.0

# Default fraction of intercepted luminosity converted to line emission.
# This is promoted to a free parameter `agn_nlr_line_efficiency`
# with Uniform(0.01, 0.30) prior in _params.py.
_NLR_LINE_EFFICIENCY_DEFAULT = 0.10


def compute_nlr_sed(
    wavelength: jnp.ndarray,
    log10_l_disc_bol_erg: float | jnp.ndarray,
    covering_fraction: float = 0.1,
    fwhm_kms: float = _NLR_FWHM_KMS,
    line_efficiency: float = _NLR_LINE_EFFICIENCY_DEFAULT,
    tie_doublets: bool = False,
    **_kwargs,
) -> jnp.ndarray:
    """NLR emission spectrum using Richardson+2014 AGN template.

    Thin wrapper delegating to :func:`compute_nlr_sed_richardson2014`.
    Kept for backward compatibility; new code should call
    `compute_nlr_sed_richardson2014` directly.

    The NLR receives ``covering_fraction * L_disc`` and re-emits
    a fraction as emission lines (line-only; no power-law continuum).

    Parameters
    ----------
    wavelength : array, shape (n_wave,)
        Rest-frame wavelength [Angstrom].
    log10_l_disc_bol_erg : float
        Bolometric disc luminosity [log10(erg s^-1)].
    covering_fraction : float
        NLR covering fraction (0 to 1). Default 0.1.
    fwhm_kms : float
        Line FWHM [km/s]. Default 500.
    line_efficiency : float
        Fraction of intercepted luminosity converted to line emission.
        Default 0.10.
    tie_doublets : bool, optional
        If True, replaces the empirical Richardson+2014 doublet ratios with
        theoretical atomic ratios (source per value in the module-level
        constants; [O III] is Storey & Zeippen 2000, MNRAS 312, 813).
        Default False.

    Returns
    -------
    array, shape (n_wave,)
        NLR L_nu [erg s^-1 Hz^-1].

    Notes
    -----
    **JIT-compatible**: yes, uses ``jnp`` primitives and ``jax.vmap``.
    """
    return compute_nlr_sed_richardson2014(
        wavelength=wavelength,
        log10_l_disc_bol_erg=log10_l_disc_bol_erg,
        covering_fraction=covering_fraction,
        fwhm_kms=fwhm_kms,
        line_efficiency=line_efficiency,
        tie_doublets=tie_doublets,
    )


# ── Richardson+2014 NLR template ──────────────────────────────────

# Emission line wavelengths and normalized fluxes from Richardson+2014 Table 3 'a42'.
# Lines sorted by wavelength [Angstrom], fluxes normalized to Hbeta=1.
# Lines listed in ``observation/eline_catalog.py`` carry the catalog vacuum
# wavelength (#2617); the others keep the FSPS ``emline_wavelengths`` value.
# FSPS emline_wavelengths indices of the 23 lines:
# [38, 40, 41, 43, 45, 50, 51, 52, 59, 61, 62, 64, 68, 69, 70, 72, 73, 74, 75, 76, 77, 78, 80]
_RICHARDSON_WAVES = host_array(
    [
        3727.09,  # [O II] 3726
        3799.0277,  # Ba-8 3798
        3836.5280,  # Ba-7 3835
        3869.9172,  # [Ne III] 3869
        3890.2127,  # Ba-6 3889
        4102.89,  # Ba-delta 4101.76A
        4341.68,  # Ba-gamma 4341
        4364.2938,  # [O III] 4363
        4862.68,  # Ba-beta 4861
        4960.30,  # [O III] 4959
        5008.24,  # [O III] 5007
        5201.7880,  # [N I] 5200
        5756.2941,  # [N II] 5755
        5877.3583,  # He I 5875.64A
        6302.05,  # [O I] 6300
        6365.6364,  # [O I] 6363
        6549.86,  # [N II] 6548
        6564.61,  # Ba-alpha 6563 (H-alpha)
        6585.28,  # [N II] 6584
        6680.0956,  # He I 6678.15A
        6718.29,  # [S II] 6716
        6732.67,  # [S II] 6731
        7137.8656,  # [Ar III] 7135
    ]
)

# Indices of the six doublet members in _RICHARDSON_WAVES, computed once at
# import time on the numpy table -- never at trace time -- so the tied-doublet
# branch in compute_nlr_sed_richardson2014 stays tracer-safe under jit/vmap.
_WAVES_NP = np.asarray(_RICHARDSON_WAVES)


def _doublet_index(target_aa: float) -> int:
    idx = int(np.argmin(np.abs(_WAVES_NP - target_aa)))
    matched = float(_WAVES_NP[idx])
    assert abs(matched - target_aa) < 0.1, (
        f"no NLR table line within 0.1 A of {target_aa} A (matched {matched} A)"
    )
    return idx


_IDX_OIII_5007 = _doublet_index(5008.24)
_IDX_OIII_4959 = _doublet_index(4960.30)
_IDX_NII_6584 = _doublet_index(6585.28)
_IDX_NII_6548 = _doublet_index(6549.86)
_IDX_OI_6300 = _doublet_index(6302.05)
_IDX_OI_6363 = _doublet_index(6365.6364)

#: DO NOT "correct" the forbidden doublets in this table to their atomic ratios.
#:
#: Both members of [O III] 4959/5007, [N II] 6548/6584 and [O I] 6300/6363 decay
#: from the same upper level, so in a *photoionization model* their intensity
#: ratio is fixed by the transition probabilities alone and carries no freedom.
#: That is a constraint on ``components/nebular/shock.py`` and on the Cloudy-grid
#: backends, and it is enforced there.
#:
#: It is **not** a constraint here for the default untied a42 template.
#: Richardson+2014 Table 3 is dereddened line strengths *measured* off stacked
#: SDSS composites, so each entry carries the deblending and S/N systematics
#: of the stack. As tabulated, a42 gives
#: 5007/4959 = 2.97 (atomic 2.98), 6584/6548 = 2.70 (atomic ~2.94) and
#: 6300/6363 = 3.67 (atomic ~3.00). The [N II] and [O I] deviations are real
#: properties of the measurement: [N II] 6548 is a weak line on the H-alpha
#: wing, and 6363 is quoted to one significant figure: not defects to repair.
#:
#: Moreover, setting ``tie_doublets=True`` (opt-in) fixes [O III], [N II] and [O I]
#: doublets to their atomic ratios.
#:
#: #1752 rewrote 6548 to 2.13/2.96 and 4959 to 8.53/2.98 on the atomic argument.
#: That was wrong twice over: it imposed model physics on a measurement, and it
#: broke the parity this table exists for, the values below are the published
#: a42 column, agreeing value-for-value with the same table as carried by
#: Prospector (``AGNSpecModel.init_aline_info``), which is the claim the
#: docstring makes. Reverted; the guard is now a parity test against the
#: published values, not an atomic-ratio assertion.
_RICHARDSON_FLUXES = host_array(
    [
        2.96,
        0.06,
        0.1,
        1.0,
        0.2,
        0.25,
        0.48,
        0.13,
        1.0,
        2.87,
        8.53,
        0.07,
        0.02,
        0.1,
        0.33,
        0.09,
        0.79,
        2.86,
        2.13,
        0.03,
        0.77,
        0.65,
        0.19,
    ]
)


def compute_nlr_sed_richardson2014(
    wavelength: jnp.ndarray,
    log10_l_disc_bol_erg: float | jnp.ndarray,
    covering_fraction: float = 0.1,
    fwhm_kms: float = _NLR_FWHM_KMS,
    line_efficiency: float = _NLR_LINE_EFFICIENCY_DEFAULT,
    tie_doublets: bool = False,
    **_kwargs,
) -> jnp.ndarray:
    """AGN NLR spectrum using Richardson+2014 Table 3 'a42' line template.

    The narrow-line region (NLR) is photoionized gas illuminated by the AGN
    accretion disc. This function synthesizes the NLR emission spectrum using
    the emission-line template from Richardson et al. (2014), which provides
    AGN-specific line ratios derived from the 'a42' column of Table 3: one
    of fifteen composite SDSS spectra forming a sequence in NLR ionization
    level.

    The NLR receives ``covering_fraction * L_disc`` and converts a fraction
    into line emission only (no power-law continuum). Each line is modeled
    as a Gaussian profile at the rest-frame wavelength.

    Parameters
    ----------
    wavelength : array_like, shape (n_wave,)
        Rest-frame wavelength [Angstrom].
    log10_l_disc_bol_erg : float
        Bolometric disc luminosity [log10(erg s^-1)].
    covering_fraction : float, optional
        NLR covering fraction (0 to 1). Default 0.1.
    fwhm_kms : float, optional
        Line FWHM [km/s]. Default 500.
    line_efficiency : float, optional
        Fraction of intercepted luminosity converted to line emission.
        Default 0.10.
    tie_doublets : bool, optional
        If True, replaces the empirical Richardson+2014 doublet ratios with
        theoretical atomic ratios (source per value in the module-level
        constants; [O III] is Storey & Zeippen 2000, MNRAS 312, 813).
        Default False.

    Returns
    -------
    l_nu : ndarray, shape (n_wave,)
        NLR L_nu [erg s^-1 Hz^-1].

    Notes
    -----
    **JIT-compatible**: yes, uses ``jnp`` primitives and ``jax.vmap``.

    The Richardson+2014 'a42' template uses 23 emission lines normalized to
    H-beta = 1. The strongest line is [O III] 5007 at 8.53× H-beta,
    consistent with typical Seyfert 2 AGN narrow-line ratios. Line profiles
    are Gaussian with fixed FWHM (narrow lines, ~500 km/s).

    **Empirical, not theoretical.** Table 3 lists dereddened strengths measured
    off stacked observed spectra, so the forbidden doublets do not reproduce
    their atomic branching ratios exactly ([N II] 6584/6548 = 2.70 against an
    atomic ~2.94). Those deviations are inherited from the measurement and are
    deliberately preserved for the default untied template. Setting ``tie_doublets=True``
    ties [O III], [N II] and [O I] doublets to their atomic ratios; however, a
    photoionization backend is still needed for physically modeled line ratios
    beyond the doublets.

    Implements the same AGN NLR line table as Prospector (Johnson et al. 2021
    [2]_); validated against its output.

    References
    ----------
    .. [1] C. T. Richardson, J. T. Allen, J. A. Baldwin, P. C. Hewett, and
       G. J. Ferland, "Interpreting the ionization sequence in AGN
       emission-line spectra," MNRAS, 2014, 437, 3, 2376-2403. Table 3,
       column 'a42'. https://doi.org/10.1093/mnras/stt2056
    .. [2] B. D. Johnson, et al., "Stellar Population Inference with
       Prospector,"
       ApJS, 254, 22, 2021. https://doi.org/10.3847/1538-4365/abef67
    """
    # --- Line emission ---
    # log10 of the line luminosity per unit template flux (normalized to Hbeta),
    # carried in log space: the linear erg/s value overflows float32.

    # Handle tied doublets tracer-safely: build the tied flux vector
    # unconditionally and select with jnp.where so a traced tie_doublets (e.g.
    # under jit/vmap of a fit) never requires concretizing a Python bool.
    fluxes = device_table(_RICHARDSON_FLUXES)
    tied = fluxes.at[_IDX_OIII_4959].set(fluxes[_IDX_OIII_5007] / _OIII_5007_4959_RATIO)
    tied = tied.at[_IDX_NII_6548].set(fluxes[_IDX_NII_6584] / _NII_6584_6548_RATIO)
    tied = tied.at[_IDX_OI_6363].set(fluxes[_IDX_OI_6300] / _OI_6300_6363_RATIO)
    fluxes = jnp.where(jnp.asarray(tie_doublets) > 0.5, tied, fluxes)

    flux_sum = jnp.sum(fluxes)
    log10_l_per_flux = (
        log10_magnitude(covering_fraction)
        + log10_magnitude(line_efficiency)
        + log10_l_disc_bol_erg
        - jnp.log10(jnp.maximum(flux_sum, representable_denominator(1e-30)))
    )

    # Sum Gaussian profiles for each line
    def _single_line(line_data):
        """Compute the flux-weighted Gaussian profile for one emission line."""
        wave_c = line_data[0]
        flux_ratio = line_data[1]
        return flux_ratio * _gaussian_line_profile(wavelength, wave_c, fwhm_kms)

    # vmap over lines
    from jax import vmap

    line_data = jnp.stack([device_table(_RICHARDSON_WAVES), fluxes], axis=1)
    line_spectra = vmap(_single_line)(line_data)
    return apply_log10_scale(jnp.sum(line_spectra, axis=0), log10_l_per_flux)

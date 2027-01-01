# SPDX-License-Identifier: BSD-3-Clause
r"""Narrow-line region (NLR) blocks for the composable AGN pipeline.

One file, every NLR option: pick one via ``agn={'nlr': {'type': ...}}``:

======================  ===========================================  ==========
``type``                model                                        physical?
======================  ===========================================  ==========
``analytic``            Richardson+2014 line ratios + Gaussians      empirical
``feltre``              Feltre+2016 CLOUDY photoionization (BEAGLE)   most
``synthesizer``         Synthesizer CLOUDY ``/lines`` grid           physical
``synthesizer_spectra`` Synthesizer UnifiedAGN ``/spectra/nebular``  physical
======================  ===========================================  ==========

All NLR blocks are **isotropic**, the NLR is spatially extended and
illuminated by the intrinsic bolometric ``10**agn_log_lbol * L_sun`` (ADR-0018
§3), so they return ``(0, L_lambda)`` and bypass the runner's Type-1/2 mask.
The ``none`` block lives in :mod:`._protocol`.

Consolidated 2026-07 from the former per-model files (``nlr_analytic``,
``nlr_feltre``, ``nlr_synthesizer``, ``nlr_synthesizer_spectra``, ``nlr_blocks``,
``_nlr_common``): registration is unchanged.
"""

from __future__ import annotations

import math as _math
import os
from pathlib import Path

import jax.numpy as jnp
from jax import Array

from tengri.components.agn._params import (
    DEFAULT_AGN_LOG_LEDD,
    DEFAULT_AGN_LOG_MBH,
    DEFAULT_AGN_NLR_ALPHA_PL,
    DEFAULT_AGN_NLR_CF,
    DEFAULT_AGN_NLR_FWHM_KMS,
    DEFAULT_AGN_NLR_LINE_EFFICIENCY,
    DEFAULT_AGN_NLR_LOGN,
    DEFAULT_AGN_NLR_LOGU,
    DEFAULT_AGN_NLR_LOGZ,
    DEFAULT_AGN_NLR_XI_D,
)
from tengri.components.agn.blocks._protocol import register_agn_block, register_line_energy
from tengri.components.agn.nlr import compute_nlr_sed
from tengri.components.agn.nlr_cloudy import (
    compute_nlr_sed_cue,
    compute_nlr_sed_feltre,
    compute_nlr_sed_synthesizer,
    compute_nlr_sed_synthesizer_spectra,
    load_cue_agn_weights,
    load_synthesizer_nebular_spectra,
)
from tengri.utils.physics_constants import L_SUN as _L_SUN_ERG

#: log10(L_sun) [dex re erg/s], precomputed in Python float64. Used only by
#: ``nlr_cue_block`` to carry ``agn_log_lbol -> log10(l_disc_bol_erg)`` as a
#: pure offset (#1206 §C), rather than materializing the linear
#: ``10**agn_log_lbol * L_sun`` (~1e44-1e46, past float32's 3.4e38 ceiling)
#: solely to feed a Q_H computation that only ever needed its log.
_LOG10_L_SUN_ERG: float = _math.log10(_L_SUN_ERG)

__all__ = [
    "nlr_analytic_block",
    "nlr_cue_block",
    "nlr_feltre_block",
    "nlr_synthesizer_block",
    "nlr_synthesizer_spectra_block",
]

from tengri.utils.physics_constants import C_AA as _C_AA_PER_S


def _resolve_synthesizer_grid(kind: str) -> str:
    """Resolve a Synthesizer AGN grid path for the grid-backed line blocks.

    Searches ``$TENGRI_SYNTHESIZER_AGN_GRID_DIR`` then the repo-default
    ``data/synthesizer_grids/``. ``kind`` is ``"nlr"`` or ``"blr"``. These grids
    are not packaged with tengri (they ship via ``synthesizer-download
    --agn-test-grids``), so a clear error is raised if neither location holds
    ``test_grid_agn-<kind>.hdf5``.
    """
    fname = f"test_grid_agn-{kind}.hdf5"
    candidates = []
    env = os.environ.get("TENGRI_SYNTHESIZER_AGN_GRID_DIR")
    if env:
        candidates.append(Path(env) / fname)
    candidates.append(Path("data/synthesizer_grids") / fname)
    for c in candidates:
        if c.exists():
            return str(c)
    from tengri.config.exceptions import TengriIOError

    raise TengriIOError(
        f"Synthesizer AGN {kind.upper()} grid '{fname}' not found.\n"
        "\n"
        "Fix (one of):\n"
        "  1. Download the Synthesizer test grids:\n"
        "     synthesizer-download --agn-test-grids\n"
        "     They will be placed in data/synthesizer_grids/\n"
        "  2. Set the grid directory via environment variable:\n"
        "     export TENGRI_SYNTHESIZER_AGN_GRID_DIR=/path/to/synthesizer_grids"
    )


@register_agn_block(
    "nlr",
    "analytic",
    citation="Richardson et al. 2014, MNRAS, 437, 2376",
    status="production",
    short_doc="Analytic NLR with Richardson+2014 line ratios and Gaussian broadening",
)
def nlr_analytic_block(
    wavelength: Array,
    agn_log_lbol: float,
    l5100_disc: Array,
    *,
    agn_nlr_cf: float = DEFAULT_AGN_NLR_CF,
    agn_nlr_fwhm_kms: float = DEFAULT_AGN_NLR_FWHM_KMS,
    agn_nlr_line_efficiency: float = DEFAULT_AGN_NLR_LINE_EFFICIENCY,
    agn_nlr_tie_doublets: bool = False,
    **_params,
) -> tuple[Array, Array]:
    r"""Analytic NLR (Richardson+2014 line ratios + Gaussian broadening).

    Illuminated by the **intrinsic** AGN bolometric (``10**agn_log_lbol *
    L_sun``), so inclination-independent: using the apparent ``l5100_disc``
    would leak the disc's ``cos_inc`` foreshortening into the (isotropic) narrow
    lines. Returns ``(maskable=0, isotropic=L_lambda)``.
    """
    del l5100_disc
    wave_aa = jnp.asarray(wavelength)
    L_nu = compute_nlr_sed(
        wave_aa,
        log10_l_disc_bol_erg=jnp.asarray(agn_log_lbol) + _LOG10_L_SUN_ERG,
        covering_fraction=agn_nlr_cf,
        fwhm_kms=agn_nlr_fwhm_kms,
        line_efficiency=agn_nlr_line_efficiency,
        tie_doublets=agn_nlr_tie_doublets,
    )
    L_lambda = L_nu * (_C_AA_PER_S / wave_aa**2)
    return jnp.zeros_like(L_lambda), L_lambda


@register_line_energy("nlr", "analytic")
def nlr_analytic_line_power(
    agn_log_lbol: float,
    l5100_disc: Array,
    *,
    agn_nlr_cf: float = DEFAULT_AGN_NLR_CF,
    agn_nlr_line_efficiency: float = DEFAULT_AGN_NLR_LINE_EFFICIENCY,
    **_params,
) -> Array:
    r"""Bolometric line power of :func:`nlr_analytic_block` [erg/s].

    The 23 Richardson et al. (2014) lines are Gaussians each normalized to unit
    integral, scaled so they sum to ``efficiency x covering x L_bol``; the integral of
    ``L_lambda`` over all wavelengths is therefore that product, exactly.

    Parameters
    ----------
    agn_log_lbol : float
        log10 of the intrinsic bolometric luminosity [Lsun], as the block receives it.
    l5100_disc : array_like
        Unused (the NLR is illuminated by the intrinsic bolometric luminosity).
    agn_nlr_cf : float, optional
        NLR covering fraction.
    agn_nlr_line_efficiency : float, optional
        Fraction of the intercepted luminosity radiated in lines.

    Returns
    -------
    ndarray
        ``int L_lambda d lambda`` [erg/s].

    Notes
    -----
    **JIT-compatible**: yes, pure ``jnp``; differentiable in all arguments.
    """
    del l5100_disc
    return agn_nlr_line_efficiency * agn_nlr_cf * 10.0**agn_log_lbol * _L_SUN_ERG


@register_agn_block(
    "nlr",
    "feltre",
    citation=(
        "Feltre, Charlot & Gutkin 2016, MNRAS 456, 3354 (arXiv:1511.08217), "
        "'Nuclear activity versus star formation: emission-line diagnostics at "
        "ultraviolet and optical wavelengths'; BEAGLE NLR parity "
        "(Vidal-García et al. 2022, arXiv:2211.13648)"
    ),
    status="experimental",
    short_doc="Feltre+2016 CLOUDY photoionization NLR (BEAGLE parity)",
)
def nlr_feltre_block(
    wavelength: Array,
    agn_log_lbol: float,
    l5100_disc: Array,
    *,
    agn_nlr_cf: float = DEFAULT_AGN_NLR_CF,
    agn_nlr_fwhm_kms: float = DEFAULT_AGN_NLR_FWHM_KMS,
    agn_nlr_alpha_pl: float = DEFAULT_AGN_NLR_ALPHA_PL,
    agn_nlr_logU: float = DEFAULT_AGN_NLR_LOGU,
    agn_nlr_logn: float = DEFAULT_AGN_NLR_LOGN,
    agn_nlr_logZ: float = DEFAULT_AGN_NLR_LOGZ,
    agn_nlr_xi_d: float = DEFAULT_AGN_NLR_XI_D,
    **_params,
) -> tuple[Array, Array]:
    r"""Physical NLR from the Feltre+2016 CLOUDY grid (BEAGLE parity).

    Self-consistent photoionization: the disc's ionizing continuum
    (:math:`f_\nu \propto \nu^{\alpha}`) sets :math:`Q_{\rm H} = \int (L_\nu/h\nu)
    d\nu` from :math:`L_{\rm acc}`, and the Feltre, Charlot & Gutkin (2016)
    CLOUDY c13.03 grid converts :math:`Q_{\rm H}` into emission lines over the
    five grid axes (:math:`\alpha_{\rm pl}, \log U, \log n_{\rm H}, \log Z,
    \xi_d`), the same grid BEAGLE interpolates. The most physical NLR model.
    Requires ``data/feltre_grid.h5`` (skips gracefully if absent).

    The grid axes are **AGN-specific** (``agn_nlr_logU/logn/logZ``, not the
    galaxy ``neb_*`` names) so they route through the AGN component's ``agn_*``
    parameter sweep: otherwise ``SEDModel.build`` would freeze them at their
    defaults (only ``agn_``-prefixed params reach the runner) and collide with
    the stellar nebular parameters.

    **Energy:** the NLR lines are reprocessed disc ionizing photons, so they
    *will* be debited from the disc under ``agn_norm="conserving"`` once emission
    lines join the Σf covering-fraction ledger (spec Phase 1.x). **Currently the
    lines are additive**, the ledger debits the torus only.
    """
    del l5100_disc
    wave_aa = jnp.asarray(wavelength)
    L_nu = compute_nlr_sed_feltre(
        wave_aa,
        log10_l_disc_bol_erg=jnp.asarray(agn_log_lbol) + _LOG10_L_SUN_ERG,
        covering_fraction=agn_nlr_cf,
        fwhm_kms=agn_nlr_fwhm_kms,
        alpha_pl=agn_nlr_alpha_pl,
        neb_logU=agn_nlr_logU,
        neb_logn=agn_nlr_logn,
        neb_logZ_gas=agn_nlr_logZ,
        xi_d=agn_nlr_xi_d,
    )
    L_lambda = L_nu * (_C_AA_PER_S / wave_aa**2)
    return jnp.zeros_like(L_lambda), L_lambda


@register_agn_block(
    "nlr",
    "cue",
    citation=(
        "Li, Y. et al. 2025, ApJ 986, 9 (arXiv:2405.04598), 'Cue: A Fast and "
        "Flexible Photoionization Emulator for Modeling Nebular Emission Powered By "
        "Almost Any Ionizing Source'; power-law continuum->Cue->NLR pipeline in the "
        "BEAGLE spirit (Feltre, Charlot & Gutkin 2016)"
    ),
    status="experimental",
    short_doc="Cue emulator AGN-ionized NLR (fast differentiable, BEAGLE-style)",
    template_loader=load_cue_agn_weights,
)
def nlr_cue_block(
    wavelength: Array,
    agn_log_lbol: float,
    l5100_disc: Array,
    *,
    agn_nlr_cf: float = DEFAULT_AGN_NLR_CF,
    agn_nlr_fwhm_kms: float = DEFAULT_AGN_NLR_FWHM_KMS,
    agn_nlr_alpha_pl: float = DEFAULT_AGN_NLR_ALPHA_PL,
    agn_nlr_logU: float = DEFAULT_AGN_NLR_LOGU,
    agn_nlr_logn: float = DEFAULT_AGN_NLR_LOGN,
    agn_nlr_logZ: float = DEFAULT_AGN_NLR_LOGZ,
    templates=None,
    **_params,
) -> tuple[Array, Array]:
    r"""AGN-ionized NLR from the Cue emulator (BEAGLE-style, differentiable).

    The ionizing continuum is a power law (:math:`f_\nu \propto \nu^{\alpha}`)
    with its own slope ``agn_nlr_alpha_pl``; ``agn_log_lbol`` sets its
    :math:`Q_{\rm H}`. It does not follow the chosen disc model: ``l5100_disc``
    is discarded, so changing the disc leaves these lines unchanged. The Cue
    neural-network emulator (Li+2025) predicts the AGN-ionized narrow lines in
    place of the tabulated CLOUDY grid of ``nlr='feltre'``. Requires
    ``data/cue_weights.npz`` (skips gracefully if absent).

    The grid axes are **AGN-specific** (``agn_nlr_logU/logn/logZ``, not the
    galaxy ``neb_*`` names) so they route through the AGN component's ``agn_*``
    parameter sweep: otherwise ``SEDModel.build`` would freeze them at their
    defaults (only ``agn_``-prefixed params reach the runner) and collide with
    the stellar nebular parameters. ``agn_nlr_logZ`` is **absolute**
    :math:`\log_{10} Z` (matching the Feltre block); the adapter converts to
    Cue's native :math:`\log_{10}(Z/Z_\odot)`.

    **Energy:** like the other NLR blocks the lines are reprocessed AGN
    ionizing photons: currently additive; they join the Σf covering-fraction
    ledger under ``agn_norm="conserving"`` once emission lines are debited.
    """
    del l5100_disc
    wave_aa = jnp.asarray(wavelength)
    L_nu = compute_nlr_sed_cue(
        wave_aa,
        _template=templates,
        covering_fraction=agn_nlr_cf,
        fwhm_kms=agn_nlr_fwhm_kms,
        alpha_pl=agn_nlr_alpha_pl,
        neb_logU=agn_nlr_logU,
        neb_logn=agn_nlr_logn,
        neb_logZ_gas=agn_nlr_logZ,
        log10_l_disc_bol_erg=jnp.asarray(agn_log_lbol) + _LOG10_L_SUN_ERG,
    )
    L_lambda = L_nu * (_C_AA_PER_S / wave_aa**2)
    return jnp.zeros_like(L_lambda), L_lambda


@register_agn_block(
    "nlr",
    "synthesizer",
    citation="Lovell et al. 2025 (Open J. Astrophys.); Roper et al. 2026 (JOSS): Synthesizer",
    status="production",
    short_doc="Synthesizer Cloudy grid narrow-line region",
)
def nlr_synthesizer_block(
    wavelength: Array,
    agn_log_lbol: float,
    l5100_disc: Array,
    *,
    agn_nlr_cf: float = DEFAULT_AGN_NLR_CF,
    agn_nlr_fwhm_kms: float = DEFAULT_AGN_NLR_FWHM_KMS,
    agn_nlr_logU: float = DEFAULT_AGN_NLR_LOGU,
    agn_nlr_logZ: float = DEFAULT_AGN_NLR_LOGZ,
    agn_log_mbh: float = DEFAULT_AGN_LOG_MBH,
    agn_log_ledd: float = DEFAULT_AGN_LOG_LEDD,
    **_params,
) -> tuple[Array, Array]:
    r"""NLR lines from the Synthesizer Cloudy ``/lines`` grid.

    Illuminated by the intrinsic bolometric (``10**agn_log_lbol * L_sun``), so
    isotropic. Grid path resolves from ``$TENGRI_SYNTHESIZER_AGN_GRID_DIR`` /
    ``data/synthesizer_grids/``. Backend init reads HDF5 (Python-level): call
    once eagerly before any ``jax.jit`` over the forward model.

    The photoionization axes are named ``agn_nlr_logU/logZ`` (not the galaxy
    ``neb_*`` names) so they survive the AGN component's ``agn_``-prefix filter
    and are drivable through ``SEDModel.build``: otherwise they were frozen at
    their defaults (a silent no-op, #931). They translate to the grid's
    ``neb_*`` axes internally.

    Parameters
    ----------
    agn_log_mbh : float
        Black hole mass [log10(M_sun)]. Drives the grid's mass axis.
    agn_log_ledd : float
        Eddington ratio [dimensionless, log10(L/L_Edd)]. Drives the grid's
        mdot_Edd axis (do not set L_bol: ``agn_log_lbol`` does).
    """
    del l5100_disc
    wave_aa = jnp.asarray(wavelength)
    L_nu = compute_nlr_sed_synthesizer(
        wave_aa,
        log10_l_disc_bol_erg=jnp.asarray(agn_log_lbol) + _LOG10_L_SUN_ERG,
        covering_fraction=agn_nlr_cf,
        fwhm_kms=agn_nlr_fwhm_kms,
        grid_path=_resolve_synthesizer_grid("nlr"),
        log_bh_mass=agn_log_mbh,
        log_eddington=agn_log_ledd,
        neb_logU=agn_nlr_logU,
        neb_logZ_gas=agn_nlr_logZ,
    )
    L_lambda = L_nu * (_C_AA_PER_S / wave_aa**2)
    return jnp.zeros_like(L_lambda), L_lambda


#: Synthesizer UnifiedAGN NLR density (log10 n_H). Differs from the declared
#: ``agn_nlr_logn`` (3.0, the Feltre+2016 grid center) on purpose: 4.0 is that code's
#: own convention, kept as-is and NOT verified against upstream Synthesizer.
NLR_SYNTHESIZER_LOGN = 4.0


def _load_nlr_spectra():
    """Spectra table of the installed NLR grid, threaded as the block's ``templates``."""
    return load_synthesizer_nebular_spectra(_resolve_synthesizer_grid("nlr"), "nlr")


@register_agn_block(
    "nlr",
    "synthesizer_spectra",
    citation="Lovell et al. 2025 (Open J. Astrophys.); Roper et al. 2026 (JOSS): Synthesizer",
    status="production",
    short_doc="Synthesizer UnifiedAGN NLR reprocessed nebular spectrum",
    template_loader=_load_nlr_spectra,
)
def nlr_synthesizer_spectra_block(
    wavelength: Array,
    agn_log_lbol: float,
    l5100_disc: Array,
    *,
    agn_nlr_cf: float = DEFAULT_AGN_NLR_CF,
    agn_nlr_logU: float = DEFAULT_AGN_NLR_LOGU,
    # Differs from the declared agn_nlr_logn default (3.0, the Feltre+2016 grid
    # center): this block reproduces Synthesizer's UnifiedAGN, and 4.0 sits at
    # the grid edge, which reads as that code's own NLR-density convention.
    # Left as-is rather than unified; NOT verified against upstream Synthesizer.
    agn_nlr_logn: float = NLR_SYNTHESIZER_LOGN,
    agn_nlr_logZ: float = DEFAULT_AGN_NLR_LOGZ,
    agn_log_mbh: float = DEFAULT_AGN_LOG_MBH,
    agn_log_ledd: float = DEFAULT_AGN_LOG_LEDD,
    templates=None,
    **_params,
) -> tuple[Array, Array]:
    r"""NLR reprocessed nebular spectrum reproducing Synthesizer's UnifiedAGN.

    Reads the grid's ``/spectra/nebular`` array (continuum + lines), the exact
    product Synthesizer's ``UnifiedAGN`` extracts: instead of re-broadening the
    discrete ``/lines`` table (#694). Isotropic: illuminated by the intrinsic
    bolometric with the grid inclination held at its isotropic node.

    The photoionization axes are named ``agn_nlr_logU/logn/logZ`` (not the galaxy
    ``neb_*`` names) so they survive the AGN component's ``agn_``-prefix filter
    and are drivable through ``SEDModel.build`` (#931); they translate to the
    grid's ``neb_*`` axes internally.

    Parameters
    ----------
    agn_log_mbh : float
        Black hole mass [log10(M_sun)]. Drives the grid's mass axis.
    agn_log_ledd : float
        Eddington ratio [dimensionless, log10(L/L_Edd)]. Drives the grid's
        mdot_Edd axis (do not set L_bol — ``agn_log_lbol`` does).
    """
    del l5100_disc
    wave_aa = jnp.asarray(wavelength)
    L_nu = compute_nlr_sed_synthesizer_spectra(
        wave_aa,
        log10_l_disc_bol_erg=jnp.asarray(agn_log_lbol) + _LOG10_L_SUN_ERG,
        covering_fraction=agn_nlr_cf,
        grid_path=_resolve_synthesizer_grid("nlr"),
        log_bh_mass=agn_log_mbh,
        log_eddington=agn_log_ledd,
        neb_logU=agn_nlr_logU,
        neb_logn=agn_nlr_logn,
        neb_logZ_gas=agn_nlr_logZ,
        region="nlr",
        _template=templates,
    )
    L_lambda = L_nu * (_C_AA_PER_S / wave_aa**2)
    return jnp.zeros_like(L_lambda), L_lambda

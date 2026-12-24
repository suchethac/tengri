# SPDX-License-Identifier: BSD-3-Clause
"""Composable AGN runner: picks one block per pipeline stage and runs them.

Canonical execution order (paper §2.1.6 / upstream GRAHSP module ordering)::

    [disc] → [nlr] → [blr] → [feii] → [torus] → [attenuation]

Each stage is owned by a registered block from
``tengri.components.agn.blocks._protocol``.

The runner is registered as ``AGN_MODELS["composable"]`` so users can opt in
via the standard ``Parameters(agn_model="composable", ...)`` flow without
replacing the existing monolithic models.

Example
-------
GRAHSP-pure recipe (every stage uses the GRAHSP impl)::

    from tengri import Parameters

    p = Parameters(
        agn_model="composable",
        agn_disc_block="grahsp_sbpl",
        agn_nlr_block="grahsp",
        agn_blr_block="grahsp",
        agn_feii_block="grahsp",
        agn_torus_block="grahsp",
        agn_attenuation_block="grahsp_biatten",
        # ... GRAHSP params ...
    )

Cross-model mix (GRAHSP BBB + simple two-temperature torus + Prevot SMC
attenuation)::

    p = Parameters(
        agn_model="composable",
        agn_disc_block="grahsp_sbpl",
        agn_nlr_block="none",
        agn_blr_block="none",
        agn_feii_block="none",
        agn_torus_block="two_temperature",
        agn_attenuation_block="smc_prevot",
        agn_grahsp_log_l5100=...,
        agn_T_hot=...,  # belongs to two_temperature torus block
        agn_ebv=...,
    )
"""

from __future__ import annotations

import inspect
import warnings

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from tengri.components.agn._lbol_reference import (
    reference_evaluation,
    rescale,
)
from tengri.components.agn._params import (
    DEFAULT_AGN_A_SPIN,
    DEFAULT_AGN_EBV_DISC,
    DEFAULT_AGN_IR_FRAC,
    DEFAULT_AGN_P_SKIRTOR,
    DEFAULT_AGN_POLAR_OA,
    DEFAULT_AGN_Q_SKIRTOR,
    DEFAULT_AGN_RADIUS_RATIO,
    DEFAULT_AGN_TORUS_FRAC,
    POLAR_EBV_OFF,
)
from tengri.components.agn._phys import COS_INC_ISOTROPIC_REFERENCE
from tengri.components.agn._publication import log10_emitted_bolometric
from tengri.components.agn._skirtor_agnfitter_sightline import resolve_retired_incl_skirtor
from tengri.components.agn.blocks._consumes import EDDINGTON_DERIVING_DISCS
from tengri.components.agn.blocks._grahsp_recipe import (
    GRAHSP_DISC_BLOCKS,
    grahsp_disc_share,
    grahsp_recipe_log_l5100,
    grahsp_selection_closes,
    grahsp_unbudgeted_lines,
)
from tengri.components.agn.blocks._grid_support import (
    block_grid_support,
    describe_clipping,
)
from tengri.components.agn.blocks._ledger import (
    LEDGER_CLOSED_KEY,
    ledger_from_evaluations,
    ledger_policy_closes,
    ledger_sightlines,
    ledger_wave,
    log10_signed_sphere_mean,
    non_conserving_reason,
)
from tengri.components.agn.blocks._protocol import (
    AGN_BLOCKS,
    DISC_POWER_BLOCKS,
    DISC_SPLIT_BLOCKS,
    DISC_STATE_BLOCKS,
    LINE_ENERGY_BLOCKS,
    TORUS_ANISOTROPY_BLOCKS,
    resolve_agn_block,
)
from tengri.components.agn.blocks._unread_keys import refuse_unread_keys
from tengri.components.agn.blocks.atten import polar_dust_reemission_lnu
from tengri.components.agn.blocks.masking import (
    split_lines_result,
)
from tengri.components.agn.blocks.spectral_edges import block_edges
from tengri.components.agn.blocks.torus_anisotropy import library_cos_nodes
from tengri.components.agn.blocks.torus_library_transmission import (
    BelowLibraryIndex,
    library_torus_sightline,
    tied_incl_with_library_edge,
)
from tengri.components.agn.blocks.torus_screen import (
    TORUS_SCREEN_BLOCKS,
    polar_follow_opening_angle,
    torus_screen_geometry,
    torus_screen_transmission,
)
from tengri.components.agn.disc import (
    derived_log_eddington_ratio,
    kubota_done_unemitted_fraction,
)
from tengri.components.agn.fritz import (
    FritzGrid,
    fritz_disc_dust_ratio,
    fritz_disc_dust_wave,
    fritz_psy_from_cos_inc,
)
from tengri.components.agn.grahsp.bolometric import BBB_BOL_CUT_NM
from tengri.components.agn.polar_dust import resolve_polar_opening_angle, type1_weight
from tengri.components.agn.reddening import redden_disc
from tengri.components.agn.skirtor import (
    SKIRTORBundle,
    skirtor_disc_dust_ratio,
    skirtor_disc_dust_wave,
)
from tengri.config.exceptions import AdvisoryWarning
from tengri.utils.grid_interp import loglog_integral, resample_template
from tengri.utils.scale import (
    log10_add,
    log10_magnitude,
    log10_weighted_sum,
    representable_denominator,
    representable_floor,
)

#: Torus selectors that do NOT receive the gray Type-1/2 visibility mask:
#: ``none`` (no torus) and the self-contained empirical quasar templates
#: (``qsogen``, ``grahsp``, ``grahsp_mn12``), which already encode an
#: inclination-averaged SED; masking them would be double-counting. The
#: dusty-screen tori (skirtor/fritz) are handled by their own
#: wavelength-dependent screen above.
_SELF_CONTAINED_TORI: frozenset[str] = frozenset({"none", "qsogen", "grahsp", "grahsp_mn12"})

#: Fixed wavelength grids [A] on which the runner measures the bolometric integrals
#: that tie and debit its components (the conserving line debit, the polar-dust
#: budget; the energy ledger integrates on its own grid, ``_ledger.ledger_wave``).
#: They never depend on the caller's wavelength array, so the budgets do not move with
#: where that grid starts or how it is sampled. ``_BUDGET_WAVE``
#: spans every disc/torus/graybody support (1000 points per decade of log
#: spacing is the resolution the budgets are defined at); ``_LINE_BUDGET_WAVE``
#: resolves the emission lines (about 2e-4 in ln lambda, finer than a 300 km/s
#: Gaussian sigma) over the range they occupy, for a line block that registers no
#: closed-form power (``LINE_ENERGY_BLOCKS``).
_BUDGET_WAVE = np.geomspace(1.0e-3, 1.0e10, 13001)
#: Key of the ``components`` dict that carries :math:`\log_{10}` of the line-of-sight
#: isotropic-equivalent bolometric luminosity [erg/s] of the DIRECT emission (the disc block's own
#: spectrum at the viewing angle at the tied power when active, before screens and energy
#: debits): a scalar, not an SED; scaled by ``agn_lum_ratio`` in :func:`composable_agn_l_nu`
#: like every AGN channel (#3622). Until #3076 it was published as ``log_L_agn_los``.
DIRECT_LOS_LOG_LUMINOSITY_KEY = "log_L_agn_direct_los"
#: Key of the ledger's emitted line-of-sight sum, the integral of ``sed_agn`` (#3076).
LOS_LOG_LUMINOSITY_KEY = "log_L_agn_los"
#: Key of the torus fraction the runner applied [dimensionless]: ``agn_torus_frac`` clipped to
#: ``[0, 1]`` and, under ``agn_norm='conserving'`` with a line block, bounded by
#: ``1 - E_lines/E_disc``. A scalar, not an SED; not scaled by ``agn_lum_ratio``.
TORUS_FRAC_APPLIED_KEY = "agn_torus_frac_applied"
#: Key of the ``components`` dict that carries ``log10(L_acc / L_bol)`` [dex]: the tie's accretion
#: power over ``10**agn_log_lbol L_sun`` under ``agn_norm='cigale_joint'`` with a library torus
#: and ``agn_ir_frac > 0``, 0 elsewhere (see :func:`compose_l_nu`, Notes). A scalar, not an SED;
#: not scaled by ``agn_lum_ratio``.
TIE_LOG_LBOL_OFFSET_KEY = "agn_tie_log_lbol_offset"
_LINE_BUDGET_WAVE = np.geomspace(9.0e2, 3.0e5, 30001)


def _closed_templates(fn, templates) -> dict:
    """``{"templates": ...}`` when a closed form takes a template bundle, else ``{}``.

    Only the GRAHSP closed forms read a bundle; the others have fixed keyword signatures.
    """
    if templates is None or "templates" not in inspect.signature(fn).parameters:
        return {}
    return {"templates": templates}


#: The Kubota & Done disc is evaluated 4e3 FLOP per node (gradient), so its budget grid
#: carries the 1000 points per decade only over 1e-2 - 1e6 A, where the trapezoid error of
#: the whole 13 001-node budget grid comes from, and 100 per decade in the tails: those hold
#: <= 9e-7 of the disc energy (measured over log M 6 - 10, L_bol, spin and f_hard), so
#: their coarser sampling changes the integral by ~1e-10. 8501 nodes reproduce the
#: 13 001-node integrals to 8.9e-7 against a 4e5-node reference, the same error.
_KUBOTA_BUDGET_WAVE = np.unique(
    np.concatenate(
        [
            np.geomspace(1.0e-3, 1.0e-2, 101),
            np.geomspace(1.0e-2, 1.0e6, 8001),
            np.geomspace(1.0e6, 1.0e10, 401),
        ]
    )
)

#: Trapezoid nodes the CIGALE tie integrates the disc on over the SKIRTOR library's range.
_TIE_FINE_NODES = 8001

#: Tori whose library carries the disc, and so tie it to ``agn_power`` (CIGALE ``skirtor2016``
#: and ``fritz2006``).
_TIE_TORI: tuple[str, ...] = ("skirtor", "fritz")

#: Disc blocks whose spectrum carries the ``2 cos i`` inclination law (``agn_log_lbol`` is the
#: accretion power, #2678). Behind a library torus they take the library's combined factor
#: ``2 cos i R_n/eta`` in place of (their own law x the transmission); every other disc is
#: isotropic and takes the transmission. A contract test pins the set to the blocks' response
#: to ``agn_cos_inc``.
_COS_LAW_DISC_BLOCKS: frozenset[str] = frozenset({"multicolor", "relagn", "kubota_done"})

#: The Fritz library coordinates the tie reads off the model, as the torus block does; the
#: viewing elevation ``psy`` is not one of them, it is derived from ``agn_cos_inc``.
_FRITZ_LIBRARY_PARAMS: tuple[str, ...] = (
    "agn_fritz_r_ratio",
    "agn_fritz_tau",
    "agn_fritz_beta",
    "agn_fritz_gamma",
    "agn_fritz_oa",
)

#: Mean of the library disc's anisotropy over the viewing hemisphere, in units of its face-on
#: power: ``int_0^1 eta(cos i) d cos i = 7/18`` for SKIRTOR (``eta = cos i (1 + 2 cos i)/3``,
#: ``skirtor2016.py``), 1 for the isotropic Fritz disc.
_TIE_HEMISPHERE_MEAN: dict[str, float] = {"skirtor": 7.0 / 18.0, "fritz": 1.0}

#: Anisotropy of the library disc at the 30 degree reference of ``intrin_Lnu_2500A_30deg``:
#: ``eta(i) = cos i (1 + 2 cos i) / 3`` for SKIRTOR (``skirtor2016.py``), none for Fritz
#: (``fritz2006.py`` reads the face-on record).
_TIE_ANCHOR_ANISOTROPY: dict[str, float] = {
    "skirtor": 0.86602540378443864 * (2.0 * 0.86602540378443864 + 1.0) / 3.0,
    "fritz": 1.0,
}

__all__ = [
    "BLOCK_SELECTOR_KEYS",
    "C_AA_PER_S",
    "DEFAULT_BLOCK_SELECTORS",
    "DIRECT_LOS_LOG_LUMINOSITY_KEY",
    "LOS_LOG_LUMINOSITY_KEY",
    "RecipeWarning",
    "composable_agn_l_nu",
    "compose_l_nu",
    "validate_block_recipe",
]


class RecipeWarning(AdvisoryWarning):
    """Emitted by :func:`validate_block_recipe` for suspicious block combos.

    Callers can still ``warnings.simplefilter("error", RecipeWarning)`` to turn
    recipe issues into hard errors during development without affecting other
    warnings: :class:`~tengri.config.exceptions.AdvisoryWarning` derives from
    :class:`UserWarning`, so existing filters keep matching.

    It subclasses ``AdvisoryWarning`` because it is exactly that: a statement
    about a model the caller is *building*. The paths that construct a
    throwaway ``Parameters``: recipe introspection, and the structural spec
    that only enumerates declared names: silence that category wholesale, so
    these no longer fire on ``import tengri`` or describe a pre-narrowing range
    that has already been superseded (#1586).
    """


# Suspicious-combination rule table. Each entry is a structured rule the
# validator runs at composition time. Adding a new rule = one line here.
#
# Disc impls known to produce a sensible UV/optical continuum at 5100Å
# (i.e. compatible with GRAHSP-style downstream blocks that normalize to
# λL_λ(5100Å)). Block impls outside this set may emit zero or NaN at
# 5100Å, breaking the downstream normalization silently.
_DISCS_WITH_5100A_CONTINUUM: frozenset[str] = frozenset(
    {
        "grahsp_sbpl",
        "powerlaw",
        "multicolor",
        "kubota_done_3zone",
    }
)

# Downstream blocks that *require* a sensible disc 5100Å luminosity.
# Includes BLR/NLR (their λL_λ → L_disc_bol conversion uses the Krawczyk+2013
# bolometric correction, which assumes a UV/optical continuum at 5100Å).
_DOWNSTREAM_NEEDS_L5100: dict[str, frozenset[str]] = {
    # ``nlr='analytic'`` is deliberately absent. ``nlr_analytic_block`` is
    # illuminated by the intrinsic bolometric ``10**agn_log_lbol`` and its body
    # opens with ``del l5100_disc``, so it is not disc-anchored and Rule 4
    # naming it was a false advisory -- R48's own rule, that a block which does
    # not normalize off the disc's 5100 A luminosity must not be listed here.
    # Measured with every other slot off, marginal ``sum|sed_agn|`` over
    # 500 A - 1 mm at ``agn_log_lbol=12``:
    #
    #   block               disc='none'     disc='multicolor'
    #   nlr='analytic'      2.022386e+31    2.022386e+31   <- bit-identical
    #   nlr='grahsp'        0.000000e+00    1.642265e+31
    #   blr='analytic'      0.000000e+00    4.686986e+30
    #   blr='grahsp'        0.000000e+00    7.246841e+31
    #   feii='grahsp'       0.000000e+00    5.363636e+30
    #   torus='grahsp'      0.000000e+00    2.493180e+34
    #
    # Every listed entry goes to exactly zero without a disc; ``analytic`` is
    # the one that does not move at all.
    "nlr": frozenset({"grahsp"}),
    "blr": frozenset({"analytic", "grahsp", "synthesizer"}),
    "feii": frozenset({"grahsp", "grahsp_veroncetty", "boroson_green"}),
    "torus": frozenset({"grahsp", "grahsp_mn12"}),
}

# Disc impls covered by the multicolor / Kubota-Done set are added to the
# 5100Å-OK list. ADAF deliberately is NOT (its inner flow is X-ray dominated;
# any 5100Å contribution is from the truncated outer disc only).
_DISCS_WITH_5100A_CONTINUUM = _DISCS_WITH_5100A_CONTINUUM | frozenset(
    {
        "multicolor",
        "kubota_done",
        "qsogen",
        "relagn",
        "richards2006",
    }
)

# Grid-tabulated discs: node-exact template libraries whose crossval tests
# (test_slone_netzer_vs_agnfitter.py / test_kd18_grid_vs_agnfitter.py) confirm
# the standard UV/optical accretion-disc peak (< 1 um in L_nu), so 5100A is a
# meaningful continuum for all three, not an edge case like ADAF's inner flow.
# grahsp_netzer is similarly template-normalized to 1 at 510 nm (5100 A).
_DISCS_WITH_5100A_CONTINUUM = _DISCS_WITH_5100A_CONTINUUM | frozenset(
    {
        "slone_netzer",
        "kd18_agnfitter",
        "kd18_agnfitter_warmindex",
        "grahsp_netzer",
    }
)

#: Speed of light in Å × Hz, used for L_λ → L_ν conversion.
from tengri.components.agn._params import (
    DEFAULT_AGN_COS_INC,
    DEFAULT_AGN_LOG_LBOL,
    DEFAULT_AGN_LOG_MBH,
    DEFAULT_AGN_LUM_RATIO,
    DEFAULT_AGN_OA_SKIRTOR,
    DEFAULT_AGN_TAU_SKIRTOR,
    DEFAULT_AGN_THETA_TORUS,
)
from tengri.utils.physics_constants import C_AA as C_AA_PER_S, L_SUN as L_SUN_ERG

#: Selector keys recognized by the runner. Match the canonical pipeline order.
BLOCK_SELECTOR_KEYS: tuple[str, ...] = (
    "agn_disc_block",
    "agn_nlr_block",
    "agn_blr_block",
    "agn_feii_block",
    "agn_torus_block",
    "agn_attenuation_block",
)

#: Default to a no-op pipeline so a bare ``agn_model="composable"`` doesn't
#: silently emit garbage: users must opt in to each block by name.
DEFAULT_BLOCK_SELECTORS: dict[str, str] = {
    "agn_disc_block": "none",
    "agn_nlr_block": "none",
    "agn_blr_block": "none",
    "agn_feii_block": "none",
    "agn_torus_block": "none",
    "agn_attenuation_block": "none",
}


def validate_block_recipe(
    *,
    agn_disc_block: str,
    agn_nlr_block: str,
    agn_blr_block: str,
    agn_feii_block: str,
    agn_torus_block: str,
    agn_attenuation_block: str,
    agn_norm: str | None = None,
    params: dict | None = None,
    param_support: dict[str, tuple[float, float]] | None = None,
) -> list[str]:
    r"""Check a block recipe for suspicious / unphysical combinations.

    Emits a :class:`RecipeWarning` per issue found and returns the list of
    issue strings (so tests can introspect them deterministically).

    Validation runs at composition time (Python-side, not under JIT), so
    cost is paid once per recipe construction: there is no inner-loop
    overhead.

    Rules implemented
    -----------------
    1. **Unknown block name**, the selector points at a block that is not
       registered; raise ``ValueError`` rather than warn (typo == hard
       error so users notice immediately).
    2. **All-none recipe**: every selector is ``"none"``; output will be
       identically zero. Almost certainly a misuse.
    3. **No disc, active anchored downstream**: disc is ``"none"`` but an
       nlr / blr / feii / torus block that actually *reads* the disc's
       :math:`\lambda L_\lambda(5100\,\mathrm{\AA})` for its normalization
       (:data:`_DOWNSTREAM_NEEDS_L5100`) is selected. That block scales by
       the disc's 5100Å luminosity (zero), so it emits zero too. Either the
       user forgot to pick a disc impl, or the recipe is genuinely
       degenerate. **Not every torus/nlr/blr/feii block anchors this way**:
       most torus impls (``cat3d_wind``, ``skirtor``, ``simple``,
       ``qsogen``, ...) normalize off ``agn_log_lbol``/``agn_torus_frac``
       directly and emit non-zero flux with ``agn_disc_block='none'``
       (measured: ``cat3d_wind`` under both ``agn_norm='independent'`` and
       ``agn_norm='cigale_joint'`` sums ``sed_agn_torus`` to 3.849e34, never
       zero) -- naming them here would be a false advisory (R48). The one
       torus exception is ``"grahsp"``, whose block body reads
       ``l5100_disc`` directly (measured: it correctly goes to zero with
       ``agn_disc_block='none'``). ``agn_norm`` is accepted so this check
       can become policy-aware if a future norm policy changes which blocks
       anchor to the disc; measured at this HEAD, no registered policy does
       -- every block's anchoring is intrinsic to its own implementation,
       not to ``agn_norm`` (``cigale_joint``'s disc/torus tie only changes
       how the *disc* is normalized when ``agn_torus_block='skirtor'``, not
       whether a downstream block reads ``l5100_disc``).
    4. **GRAHSP downstream + non-5100Å disc**; GRAHSP nlr / blr / feii / torus
       expect the disc to deliver a meaningful UV/optical continuum at
       5100Å. Pairing them with an exotic disc (e.g. pure ADAF) likely
       produces an unintended SED.
    5. **GRAHSP biatten with no GRAHSP body**, the SMC-Prevot curve is
       generic, so this is technically valid; warn that the user might
       prefer the more clearly named ``"smc_prevot"`` block (when wrapped
       in a future PR).
    6. **NLR / BLR without UV/optical disc**: these lines blocks convert
       :math:`\lambda L_\lambda(5100\,\mathrm{\AA})` to a bolometric disc
       luminosity via the Krawczyk+ 2013 correction. A non-5100Å disc
       triggers the same warning as rule 4.
    7. **Polar-dust block with E(B-V)=0**, the ``polar_dust`` attenuation
       block is a no-op when ``agn_polar_ebv = 0``; warn to surface unset
       params before the user wonders why the SED is unattenuated.
    9. **Support wider than the block's template grid**, a template-backed
       block interpolates over fixed axes and *clips* outside them, so the
       excess is bit-identical to the edge node and its gradient is exactly
       zero. A prior wider than the grid therefore contains parameter space
       a fit can never move through, silently. Warn with the live fraction
       and the grid extent. See
       ``tengri.components.agn.blocks._grid_support`` for why this cannot
       be expressed on the parameter declaration itself (#1586).
    10. **Energy ledger not closed**: a self-contained quasar template torus
        (``grahsp``, ``grahsp_mn12``, ``qsogen``), a disc normalized off
        ``agn_log_lbol`` (``grahsp_sbpl``, ``grahsp_netzer``, ``qsogen``,
        ``schartmann2005_skirtor_atten``) or ``agn_norm='independent'``. The
        published ``agn_ledger_closed`` is 0 for these (#3076); the note says why.

    Parameters
    ----------
    agn_disc_block, agn_nlr_block, agn_blr_block, agn_feii_block, \
agn_torus_block, agn_attenuation_block : str
        Selectors for each pipeline stage.
    agn_norm : str, optional
        Cross-block normalization policy (``"cigale_joint"``, ``"conserving"``
        or ``"independent"``, see :attr:`AGNSEDComponentConfig.agn_norm`).
        Read by Rule 10 (``"independent"`` does not close the energy ledger);
        ``None`` (default) leaves that half of Rule 10 out.
    params : dict, optional
        Concrete parameter values, used by Rule 7 to surface a no-op
        ``agn_polar_ebv``. Values may legitimately be absent or traced.
    param_support : dict[str, tuple[float, float]], optional
        ``{param_name: (lo, hi)}``, the range each parameter can actually
        take, i.e. a prior's bounds or ``(v, v)`` for a fixed value. Consumed
        by Rule 9; when omitted, that rule is skipped.

    Returns
    -------
    issues : list[str]
        Human-readable strings describing each warning emitted (empty if
        the recipe is clean).

    Raises
    ------
    ValueError
        If any selector points at a name not in :data:`AGN_BLOCKS`.
    """
    selectors = {
        "disc": agn_disc_block,
        "nlr": agn_nlr_block,
        "blr": agn_blr_block,
        "feii": agn_feii_block,
        "torus": agn_torus_block,
        "attenuation": agn_attenuation_block,
    }

    # Rule 1: hard error on unknown block names.
    for category, name in selectors.items():
        if name not in AGN_BLOCKS[category]:
            available = sorted(AGN_BLOCKS[category])
            raise ValueError(f"Unknown {category} block {name!r}. Available: {available}.")

    issues: list[str] = []

    def _emit(msg: str) -> None:
        issues.append(msg)
        warnings.warn(msg, RecipeWarning, stacklevel=3)

    # Rule 2: all-none.
    if all(name == "none" for name in selectors.values()):
        _emit(
            "Composable AGN: every block selector is 'none', the AGN SED "
            "will be identically zero. Pick at least a disc block to "
            "produce non-trivial output."
        )

    # Rule 3: no disc, active ANCHORED downstream. Only the (category, name)
    # pairs in _DOWNSTREAM_NEEDS_L5100 actually read l5100_disc for their
    # normalization (measured per-block, see the module docstring's Rule 3
    # entry): most torus/nlr/blr/feii impls normalize off agn_log_lbol
    # directly and emit non-zero flux even with disc='none', so naming them
    # here would be a false advisory (R48 -- the prior version named every
    # active torus block regardless). ``agn_norm`` is accepted for a future
    # policy-aware check but does not change any block's anchoring today.
    anchored_active = [
        f"{cat}={selectors[cat]!r}"
        for cat in ("nlr", "blr", "feii", "torus")
        if selectors[cat] != "none"
        and selectors[cat] in _DOWNSTREAM_NEEDS_L5100.get(cat, frozenset())
    ]
    if selectors["disc"] == "none" and anchored_active:
        _emit(
            f"Composable AGN: agn_disc_block='none' but downstream "
            f"blocks are active ({', '.join(anchored_active)}). These blocks "
            f"normalize to lambda*L_lambda(5100A) of the disc, which "
            f"is zero, the active blocks will emit zero. Pick a disc "
            f"impl (e.g. 'grahsp_sbpl' or 'powerlaw')."
        )

    # Rule 4: downstream blocks that need an UV/optical disc.
    for category, requiring_blocks in _DOWNSTREAM_NEEDS_L5100.items():
        if (
            selectors[category] in requiring_blocks
            and selectors["disc"] not in _DISCS_WITH_5100A_CONTINUUM
            and selectors["disc"] != "none"  # rule 3 already covers this
        ):
            _emit(
                f"Composable AGN: {category}_block={selectors[category]!r} "
                f"normalizes to the disc's lambda*L_lambda(5100A), but "
                f"disc_block={selectors['disc']!r} is not in the set of "
                f"impls known to produce a meaningful UV/optical continuum "
                f"at 5100A: {sorted(_DISCS_WITH_5100A_CONTINUUM)}. "
                f"Verify your disc impl emits sensible flux at 5100A."
            )

    # Rule 7: polar dust selected but E(B-V) is 0 (no-op). The value is only
    # inspectable when concrete (build-time / a Fixed param); a traced (fitted)
    # agn_polar_ebv raises on float(): ConcretizationTypeError is a TypeError
    # subclass, and needs no no-op warning, since the user is explicitly
    # fitting it. The concreteness guard keeps this public validator safe for
    # any caller even though the forward pass no longer invokes it.
    if selectors["attenuation"] == "polar_dust" and params is not None:
        try:
            ebv_is_zero = float(params.get("agn_polar_ebv", POLAR_EBV_OFF)) == 0.0
        except (TypeError, ValueError):
            ebv_is_zero = False
        if ebv_is_zero:
            _emit(
                "Composable AGN: agn_attenuation_block='polar_dust' but "
                "agn_polar_ebv=0 (no extinction applied). Either set "
                "agn_polar_ebv > 0 or pick agn_attenuation_block='none'."
            )

    # Rule 10: a recipe documented as non-conserving (decision 3 of the 2026-10-13 rulings).
    # Its published ``agn_ledger_closed`` is 0 and the sphere-mean pieces do not add up to the
    # accretion power; say so once, at build, rather than leave the flag to be found.
    reason = non_conserving_reason(
        agn_disc_block=selectors["disc"], agn_torus_block=selectors["torus"], agn_norm=agn_norm
    )
    if agn_norm == "independent" and selectors["disc"] in GRAHSP_DISC_BLOCKS:
        omitted = grahsp_unbudgeted_lines(selectors["nlr"], selectors["blr"], selectors["feii"])
        if omitted:
            labels = ", ".join(f"{stage}={block!r}" for stage, block in omitted)
            reason = f"agn_norm='independent' adds {labels} outside the GRAHSP recipe budget"
    if reason is not None:
        _emit(
            f"Composable AGN: the energy ledger does not close on the accretion power: "
            f"{reason}. The published log_L_agn_* pieces are each this recipe's own emission, "
            "and agn_ledger_closed is 0 (NAMING_CONTRACT 4c, 'Composable runner'). Choose "
            "agn_norm='conserving' with a disc and torus that are debited from agn_log_lbol "
            "for a closed ledger."
        )

    # (Rule 8, the adaf-deprecation steer, was removed once the faithful
    # Mahadevan 1997 ADAF rewrite landed in #898, the block is now production.)

    # Rule 9: a template-backed block's grid axes are a SECOND support that no
    # parameter declaration records. Outside them jnp.clip is flat, so the SED
    # is bit-identical and the gradient is exactly 0.0, a fit gets no signal
    # and cannot move the parameter, with nothing raised or warned (#1586).
    # Checked per (block, param) because the same parameters are shared with
    # grid-free analytic discs that legitimately want the wider support.
    if param_support:
        for category, name in selectors.items():
            for pname, (g_lo, g_hi) in block_grid_support(category, name).items():
                active = param_support.get(pname)
                if active is None:
                    continue
                # One definition of the overhang wording, shared with every
                # other template-backed component (tengri.components.grid_support).
                detail = describe_clipping(active, (g_lo, g_hi))
                if detail is None:
                    continue  # no reachable value can be clipped
                extent = f"[{g_lo:g}, {g_hi:g}]"
                _emit(
                    f"Composable AGN: {pname} with the {name!r} {category} "
                    f"block: {detail}. The SED there is bit-identical to the "
                    "edge node and the gradient is exactly zero, so a fit "
                    f"cannot move it. Narrow {pname} to {extent}, or select a "
                    f"{category} block with no template grid."
                )

    return issues


def _agn_sed_components(
    *,
    L_lambda_disc: Array,
    L_lambda_torus: Array,
    L_lambda_lines_aniso: Array,
    L_lambda_feii: Array,
    L_lambda_lines_iso: Array,
    disc_mask: Array | float,
    lines_mask: Array | float,
    atten_factor: Array,
    torus_factor: Array | float,
    l_nu_conv: Array,
    L_nu_polar: Array,
) -> dict[str, Array]:
    r"""Per-sub-block rest-frame :math:`L_\nu` SEDs (NAMING_CONTRACT §4b.5).

    Pure decomposition of the SAME additive pieces :func:`compose_l_nu`
    folds into its un-decomposed ``L_nu_result``: distributes
    ``disc_mask``, ``lines_mask`` and ``atten_factor`` over the
    ``(disc + aniso-lines)`` sum individually instead of multiplying the
    combined bundle, so the
    four returned arrays sum EXACTLY (to floating-point reassociation) back
    to that same total (guarded by the 1e-12-relative sum contract test).
    Extracted as its own function purely for readability -- no behavior
    change from inlining it at the call site.

    Parameters
    ----------
    L_lambda_disc, L_lambda_torus : array_like, shape (n_wave,)
        Post-Stage-4 disc and torus :math:`L_\lambda` [erg/s/Å].
    L_lambda_lines_aniso, L_lambda_feii : array_like, shape (n_wave,)
        Anisotropic (Stage-4.5-masked) NLR+BLR and FeII :math:`L_\lambda`
        [erg/s/Å].
    L_lambda_lines_iso : array_like, shape (n_wave,)
        Isotropic (unmasked) NLR :math:`L_\lambda` [erg/s/Å].
    disc_mask : array_like or float
        Stage-4.5 Type-1/2 obscuration factor applied to the disc: the torus
        screen, or 1 where the disc is tied to the SKIRTOR template and the
        library ratio disk(i)/disk(0) already carries the torus extinction.
    lines_mask : array_like or float
        Stage-4.5 Type-1/2 obscuration factor applied to the anisotropic
        lines (broad lines and FeII): always the torus screen (or the gray
        visibility mask for the other tori).
    atten_factor : array_like, shape (n_wave,)
        Stage-5 attenuation-block multiplicative factor, applied to the
        central engine (disc + lines).
    torus_factor : array_like or float
        What multiplies the torus. Equal to ``atten_factor`` for a genuine
        foreground screen; for the ``polar_dust`` block it is instead the
        scalar budget share ``1 - share`` under the joint/conserving
        policies, or ``1.0`` under ``'independent'`` -- the polar screen
        reddens the disc, not the torus IR (R61), and the torus is rescaled
        only because the two share one dust budget (R59).
    l_nu_conv : array_like, shape (n_wave,)
        :math:`\lambda^2/c` conversion factor, L_lambda -> L_nu [Hz/Å].
    L_nu_polar : array_like, shape (n_wave,)
        Stage-6 polar-dust re-emission :math:`L_\nu` [erg/s/Hz] (zeros
        when inactive).

    Returns
    -------
    dict
        ``{"disc", "torus", "lines", "polar"}`` -> ndarray, shape
        ``(n_wave,)``, each in :math:`L_\nu` [erg/s/Hz]. ``"lines"`` is
        NLR + BLR + FeII combined.

    Notes
    -----
    **JIT-compatible**: yes, pure JAX arithmetic.
    """
    L_lambda_lines_total = (L_lambda_lines_aniso + L_lambda_feii) * lines_mask + L_lambda_lines_iso
    return {
        "disc": L_lambda_disc * disc_mask * atten_factor * l_nu_conv,
        "torus": L_lambda_torus * torus_factor * l_nu_conv,
        "lines": L_lambda_lines_total * atten_factor * l_nu_conv,
        "polar": L_nu_polar,
    }


def _los_budget_wave(compact: bool, dtype) -> Array:
    """The disc's fixed budget grid [A], built in the trace from scalar end points.

    Reproduces ``_KUBOTA_BUDGET_WAVE`` (``compact``: three geometric pieces, the shared end
    points kept once) or ``_BUDGET_WAVE`` without an array literal entering the graph.
    """

    def piece(lo: float, hi: float, n: int) -> Array:
        return jnp.exp(jnp.linspace(jnp.log(lo), jnp.log(hi), n, dtype=dtype))

    if compact:
        return jnp.concatenate(
            [
                piece(1.0e-3, 1.0e-2, 101),
                piece(1.0e-2, 1.0e6, 8001)[1:],
                piece(1.0e6, 1.0e10, 401)[1:],
            ]
        )
    return piece(float(_BUDGET_WAVE[0]), float(_BUDGET_WAVE[-1]), _BUDGET_WAVE.size)


def compose_l_nu(
    wavelength: Array,
    agn_log_lbol: float,
    *,
    agn_disc_block: str,
    agn_nlr_block: str,
    agn_blr_block: str,
    agn_feii_block: str,
    agn_torus_block: str,
    agn_attenuation_block: str,
    template_state: dict | None = None,
    return_l2500: bool = False,
    return_components: bool = False,
    torus_below_index: BelowLibraryIndex | None = None,
    return_ledger: bool = False,
    strict_keys: bool = True,
    _ledger_row: bool = False,
    _l5100_disc: Array | None = None,
    _tie_log_offset: Array | None = None,
    **params,
) -> Array | tuple[Array, float]:
    r"""Compose AGN-side :math:`L_\nu` from per-stage block implementations.

    Pipeline (paper §2.1.6 / upstream module order)::

        L_λ_total = L_disc + L_nlr + L_blr + L_feii + L_torus
        L_λ_atten = L_λ_total × attenuation_factor
        L_ν       = L_λ_atten × λ²/c

    The disc stage runs first so its 5100Å luminosity can scale the NLR /
    BLR / FeII / torus normalizations (matching upstream GRAHSP convention).

    Parameters
    ----------
    wavelength : array_like, shape (n_wave,)
        Rest-frame wavelength grid [Å].
    agn_log_lbol : float
        :math:`\log_{10}(L_{\rm bol}/L_\odot)`.
    agn_disc_block, agn_nlr_block, agn_blr_block, agn_feii_block, \
agn_torus_block, agn_attenuation_block : str
        Names of the registered block implementations to use. **Static**
        under JIT (Python strings; the runner resolves them at trace time).
    template_state : dict, optional
        Pre-loaded template bundles keyed by family name (e.g.
        ``{"grahsp": GRAHSPTemplates}``). When supplied, each block reads
        templates from this dict instead of calling its own
        ``load_*_templates()`` helper at trace time: keeps HDF5 / file
        I/O out of the JIT trace boundary. ``None`` (default) falls back
        to the in-block lru_cache load.
    return_l2500 : bool, optional
        When True, return ``(L_nu, L_2500_intrinsic, L_4400_intrinsic)``
        tuple. When False (default), return only ``L_nu`` for backward
        compatibility with existing single-return callers. Default: False.
    return_components : bool, optional
        When True, additionally return a ``components`` dict with keys
        ``"disc"``, ``"torus"``, ``"lines"`` (nlr + blr + feii), ``"polar"``
        -- the public per-sub-block rest-frame SEDs (NAMING_CONTRACT §4b.5,
        published as ``sed_agn_disc``/``sed_agn_torus``/``sed_agn_lines``/
        ``sed_agn_polar`` by :class:`~tengri.components.agn.component.AGNSEDComponent`).
        The four arrays sum to ``L_nu`` (to floating-point reassociation).
        Combines orthogonally with ``return_l2500``: the ``components`` dict
        is always the LAST element of the returned tuple. It also carries the
        scalar ``log_L_agn_direct_los`` (see Notes). Default: False.
    torus_below_index : BelowLibraryIndex, optional
        Build-time index of the library torus's below-grid absorption on this ``wavelength``;
        ``None`` takes the dense traced path.
    return_ledger : bool, optional
        With ``return_components``, add the energy ledger to the ``components`` dict
        (``_ledger.ledger_from_evaluations``): ``log_L_agn_los``, the angle-integrated
        ``log_L_agn_<piece>`` and line-of-sight ``log_L_agn_<piece>_los`` of the disc, torus,
        lines and polar dust, the ``log_L_agn_<piece>_unemitted`` powers, their
        ``L_agn_*_lsun`` siblings and ``agn_ledger_closed`` (NAMING_CONTRACT 4c, "Composable
        runner"). It re-evaluates the chain on a fixed grid at the sightline and at the
        quadrature sightlines, so only the component's final evaluation asks for it.
        Default: False.
    strict_keys : bool, optional
        Refuse a keyword no selected block and not the runner reads
        (``_unread_keys.refuse_unread_keys``). The AGN component and the presets call through
        :func:`composable_agn_l_nu`, which passes the full declared ``agn_*`` superset (already
        checked by the grammar, #2994) and turns this off. Default: True.
    **params
        Per-impl free parameters. Each block consumes the keys it
        recognizes; a key none of them reads is refused (``strict_keys``).

    Returns
    -------
    L_nu : ndarray, shape (n_wave,)
        Total AGN-side :math:`L_\nu` [erg/s/Hz].
    L_2500_intrinsic : float, optional
        When ``return_l2500=True``, the un-reddened intrinsic disc
        monochromatic luminosity at 2500 Å [erg/s/Hz], capturing the
        disc shape at the ``agn_log_lbol`` normalization. Returned as
        second element of tuple. Otherwise not returned.
    L_4400_intrinsic : float, optional
        When ``return_l2500=True``, the un-reddened intrinsic disc
        monochromatic luminosity at 4400 Å [erg/s/Hz], capturing the
        disc shape at the ``agn_log_lbol`` normalization. Returned as
        third element of tuple. Otherwise not returned.
    components : dict, optional
        When ``return_components=True``, ``{"disc", "torus", "lines",
        "polar"}`` -> ndarray, shape ``(n_wave,)``, each in :math:`L_\nu`
        [erg/s/Hz]. Returned as the last element of the tuple. Otherwise
        not returned.

    Notes
    -----
    JIT-compatible (selectors are static). The order of operations matches
    the upstream GRAHSP ``ActivateGTorus``/``ActivateNarrowLines``/
    ``ActivateBroadLines``/``ActivatePL``/``BiAttenuationLaw`` chain so
    an all-grahsp selection is numerically equivalent to
    :func:`tengri.components.agn.grahsp.compute_grahsp_sed`.

    **Disc shape propagation**: ``L_2500_intrinsic`` differs between disc
    implementations (e.g. ``multicolor`` vs ``richards2006``) at the same
    ``agn_log_lbol``, enabling disc-shape-dependent downstream physics
    (e.g. α_ox in X-ray corona).

    ``log_L_agn_direct_los`` (``components``) is :math:`\log_{10}` of the line-of-sight
    isotropic-equivalent power of the direct emission, the disc block's own spectrum at the
    viewing angle at the tied power when active, before screens and energy debits
    [dex re erg/s]; ``log_L_agn_los`` (ledger) is the integral of the emitted SED.

    **Accretion power under the tie.** With ``agn_norm='cigale_joint'``, a library torus
    (``skirtor``, ``fritz``) and ``agn_ir_frac > 0``, the disc is tied to the dust power and the
    accretion power is the tie's, not :math:`10^{\rm agn\_log\_lbol} L_\odot`:

    .. math::

        L_{\rm acc} = \left(\bar\eta\,P\,R_0 + L_H\right)
            \frac{P_{\rm dust}}{P_{\rm dust} + P_{\rm polar}},

    where :math:`P` [erg/s] is the torus power (CIGALE ``agn_power``), :math:`R_0` the library's
    face-on disc/dust ratio [dimensionless], :math:`\bar\eta` the library disc's mean anisotropy
    over the hemisphere (7/18 for SKIRTOR, 1 for Fritz), :math:`L_H` [erg/s] the corona of a disc
    that has one at its tied power, and :math:`P_{\rm dust}`, :math:`P_{\rm polar}` [erg/s] the
    torus and polar-dust budgets (no polar term without ``polar_dust``). It is the ledger's
    intrinsic tied disc and CIGALE ``skirtor2016``'s ``agn.accretion_power`` (Boquien et al.
    2019). For a disc without a corona it equals the sum of the emitted and unemitted disc
    powers in linear units. For ``kubota_done`` the emitted disc is measured above it
    (0.035 dex); its disc shape depends on the power the tie solves for, which is left to a
    separate issue (#3906, review item 5). The NLR, BLR and FeII blocks are illuminated
    by it: their ``agn_log_lbol`` is offset by :math:`\log_{10}(L_{\rm acc}/L_{\rm bol})` and
    their ``l5100_disc`` scaled by the same factor. ``log_L_agn_direct_los`` is taken at it, and
    ``components`` returns the offset [dex] under ``TIE_LOG_LBOL_OFFSET_KEY`` (0 outside the
    tie). The disc and torus shapes stay at ``agn_log_lbol``; the tie sets their amplitudes.

    Raises
    ------
    ParameterError
        With ``strict_keys``, for a keyword the recipe does not read.
    """
    wave = jnp.asarray(wavelength)
    _selectors = {
        "agn_disc_block": agn_disc_block,
        "agn_nlr_block": agn_nlr_block,
        "agn_blr_block": agn_blr_block,
        "agn_feii_block": agn_feii_block,
        "agn_torus_block": agn_torus_block,
        "agn_attenuation_block": agn_attenuation_block,
    }
    # One inclination for every block (#2605): a retired SKIRTOR-AGNfitter angle becomes
    # agn_cos_inc here, before the disc mask and the torus read it (#3085).
    params = resolve_retired_incl_skirtor(params, caller="compose_l_nu()")
    if strict_keys:
        refuse_unread_keys(_selectors, params)
    # The model's own parameters, before the runner adds its internal hand-offs; the ledger
    # re-evaluates the chain from these.
    _params_in = params

    # Apply float32 reference evaluation guard (#1206, #2321): when operating
    # in pure float32, pass a reference luminosity to blocks to avoid overflow,
    # then rescale in log space afterward. The factoring lives in
    # components/agn/_lbol_reference.py and is shared with the AGNSEDComponent's
    # monolithic branch.
    agn_log_lbol_eval, _use_ref, _log_scale_offset = reference_evaluation(agn_log_lbol, wave)

    # When evaluating at reference luminosity, hand the disc its TRUE L_bol for
    # shape (temperature) calculation so shapes are correct. Shape-invariant
    # blocks (power-law, template-based tori) ignore the kwarg.
    if _use_ref:
        params = {**params, "agn_log_lbol_shape": agn_log_lbol}

    # One Eddington ratio per model (#3750): a disc that derives its ratio from the luminosity
    # and the mass hands the same value to every line block. agn_log_ledd is not a parameter
    # of these configurations (Parameters refuses it), so this replaces the declared default
    # the line grids would otherwise read. The TRUE luminosity, not the float32 reference one.
    if agn_disc_block in EDDINGTON_DERIVING_DISCS:
        params = {
            **params,
            "agn_log_ledd": derived_log_eddington_ratio(
                agn_log_lbol, params.get("agn_log_mbh", DEFAULT_AGN_LOG_MBH)
            ),
        }

    # Pre-loaded template libraries are forwarded to each stage under a stable
    # kwarg name blocks recognize (``templates``). The lookup is PER STAGE:
    # every block family has its own library, so handing the same bundle to
    # all six stages (as this did until the threading fix) can only ever feed
    # one family and silently leaves the rest to load their own grid at trace
    # time, which bakes it into the graph as constants.
    #
    # Keys are ``"<category>/<name>"``, matching ``collect_block_templates``.
    # ``"grahsp"`` is still honored so callers holding the old flat bundle
    # keep working. When a stage has no entry, the block falls back to its own
    # cached load.
    _legacy_grahsp = template_state.get("grahsp") if template_state is not None else None

    def _templates_for(category: str, name: str):
        """Resolve the pre-loaded library for one stage, if any."""
        if template_state is None:
            return _legacy_grahsp
        found = template_state.get(f"{category}/{name}")
        return _legacy_grahsp if found is None else found

    _sightline_cache: dict = {}

    def _library_sightline():
        """The library torus's line of sight on ``wave``, built once (``None``: no disc column)."""
        if "sight" not in _sightline_cache:
            _sightline_cache["sight"] = library_torus_sightline(
                agn_torus_block,
                wave,
                cos_inc=params.get("agn_cos_inc", DEFAULT_AGN_COS_INC),
                params=params,
                library=_templates_for("torus", agn_torus_block),
                below_index=torus_below_index,
            )
        return _sightline_cache["sight"]

    disc_templates = _templates_for("disc", agn_disc_block)

    _agn_norm = params.get("agn_norm", "cigale_joint")
    line_selection = (agn_nlr_block, agn_blr_block, agn_feii_block)
    line_blocks = tuple(zip(("nlr", "blr", "feii"), line_selection, strict=True))
    mixed_lines = (
        grahsp_unbudgeted_lines(*line_selection)
        if _agn_norm == "conserving"
        and agn_disc_block in GRAHSP_DISC_BLOCKS
        and params.get("agn_grahsp_log_l5100") is None
        and (agn_torus_block == "none" or agn_torus_block not in _SELF_CONTAINED_TORI)
        else ()
    )

    def _line_power(stage, block, l5100, budget_wave=None):
        """Power [erg/s] of one unobscured line block on the given budget domain."""
        templates = _templates_for(stage, block)
        closed = LINE_ENERGY_BLOCKS.get((stage, block))
        if budget_wave is None and closed is not None:
            return closed(
                agn_log_lbol_eval, l5100, **_closed_templates(closed, templates), **params
            )
        if budget_wave is None:
            budget_wave = jnp.asarray(_LINE_BUDGET_WAVE, dtype=wave.dtype)
        spectrum = resolve_agn_block(stage, block)(
            budget_wave,
            agn_log_lbol=agn_log_lbol_eval,
            l5100_disc=l5100,
            templates=templates,
            **params,
        )
        if stage != "feii":
            spectrum = sum(split_lines_result(spectrum))
        return jnp.trapezoid(spectrum, budget_wave)

    # Start a mixed budget from the disc-only anchor so we can measure each selected
    # line block at that anchor with its own parameters and templates.
    nlr_norm, blr_norm, feii_norm = ("none", "none", "none") if mixed_lines else line_selection
    if params.get("agn_grahsp_log_l5100") is None:
        _recipe_log_l5100 = grahsp_recipe_log_l5100(
            agn_log_lbol,
            params,
            disc_block=agn_disc_block,
            nlr_block=nlr_norm,
            blr_block=blr_norm,
            feii_block=feii_norm,
            templates=disc_templates,
        )
        if _recipe_log_l5100 is not None:
            params = {**params, "agn_grahsp_log_l5100": _recipe_log_l5100}

    # Stage 1: disc continuum (L_lambda [erg/s/Å]).
    disc_fn = resolve_agn_block("disc", agn_disc_block)
    # A disc whose scalar solve does not depend on the wavelength (the ADAF's electron
    # temperature) is solved once here; the grid, the anchors, the 5100 A reference and the
    # budget grids below all read the same state.
    _disc_state_fn = DISC_STATE_BLOCKS.get(agn_disc_block)
    if _disc_state_fn is not None:
        _disc_state = _disc_state_fn(agn_log_lbol_eval, dtype=wave.dtype, **params)
        _disc_raw = disc_fn

        def disc_fn(wavelength, **kwargs):
            return _disc_raw(wavelength, disc_state=_disc_state, **kwargs)

    _wave_5100 = jnp.asarray([5100.0], dtype=wave.dtype)

    def _disc_l5100():
        """Downstream line anchor [erg/s] at the reference inclination, before debits."""
        return (
            redden_disc(
                _wave_5100,
                disc_fn(
                    _wave_5100,
                    agn_log_lbol=agn_log_lbol_eval,
                    templates=disc_templates,
                    **{**params, "agn_cos_inc": COS_INC_ISOTROPIC_REFERENCE},
                ),
                jnp.asarray(params.get("agn_ebv_disc", DEFAULT_AGN_EBV_DISC)),
            )[0]
            * 5100.0
        )

    if mixed_lines:
        # Keep line-resolving spacing into the far IR, where Cue still has narrow lines.
        cut = 10.0 * BBB_BOL_CUT_NM
        bbb_wave = jnp.geomspace(cut, float(_BUDGET_WAVE[-1]), 150_001, dtype=wave.dtype)
        bbb_wave = bbb_wave.at[0].set(cut)
        l5100 = _disc_l5100()
        budget = 10.0**agn_log_lbol_eval * L_SUN_ERG
        fixed = tied = 0.0
        for stage, block in line_blocks:
            if block == "none":
                continue
            grid = bbb_wave if (stage, block) in mixed_lines else None
            share = _line_power(stage, block, l5100, grid) / budget
            if block in _DOWNSTREAM_NEEDS_L5100[stage]:
                tied = tied + share
            else:
                fixed = fixed + share
        # Reserve power for bolometric-anchored lines. The disc (unit share at this
        # anchor) and every l5100-anchored line share the remainder at one scale.
        scale = jnp.maximum(1.0 - fixed, 0.0) / (1.0 + tied)
        params = {
            **params,
            "agn_grahsp_log_l5100": params["agn_grahsp_log_l5100"] + log10_magnitude(scale),
        }

    L_lambda_disc = disc_fn(
        wave,
        agn_log_lbol=agn_log_lbol_eval,
        templates=disc_templates,
        **params,
    )
    # The disc block's own spectrum along the sightline, before any reddening, screen or debit:
    # a ledger row publishes it, and its mean over the sightlines is the intrinsic disc.
    _disc_block_lambda = L_lambda_disc
    # Disc dust obscuration (agn_ebv_disc, Prévot SMC). Applied on the composable
    # path so every disc block respects it: previously only the monolithic
    # forward models reddened, so composable-routed presets (adaf, kubota_done_full)
    # silently ignored agn_ebv_disc (#916). No-op at the default agn_ebv_disc=0.
    # The intrinsic L_2500/L_4400 below recompute from the un-reddened disc block,
    # so the X-ray/radio anchors stay obscuration-independent.
    L_lambda_disc = redden_disc(
        wave, L_lambda_disc, jnp.asarray(params.get("agn_ebv_disc", DEFAULT_AGN_EBV_DISC))
    )

    # Capture L_2500_intrinsic and L_4400_intrinsic: the un-reddened,
    # agn_log_lbol-normalized disc monochromatic luminosities [erg/s/Hz] that
    # drive X-ray alpha_ox and radio loudness. These follow CIGALE's
    # ``intrin_Lnu_2500A_30deg`` convention: they are evaluated at a fixed 30 deg
    # reference inclination, NOT the (free) viewing angle ``agn_cos_inc``. The
    # disc viewing inclination stays free and shapes the observed SED
    # (foreshortening, Type-1/2 mask), but the *intrinsic* accretion luminosity
    # that anchors alpha_ox / radio-loudness must be inclination-INDEPENDENT, or a
    # fit would let the viewing angle spuriously drive the X-ray/radio normalization.
    # Re-evaluate the disc block at cos(30 deg) (block-agnostic: each disc models
    # its own inclination law). Cheap relative to the full pipeline.
    #
    # Convention note (composable-AGN physics audit): each disc block applies
    # its OWN inclination law here, NOT CIGALE's SKIRTOR-template anisotropy
    # factor eta(i) = cos i (1 + 2 cos i)/3 (skirtor2016.py:405-406). CIGALE's
    # eta(30 deg) = 0.789 is specific to the SKIRTOR intrinsic-disc TEMPLATE
    # (``AGN1.disk``); it is NOT a universal correction for the analytic /
    # physical disc models used here (multicolor, kubota_done, relagn), which
    # carry ``2 cos i`` on the disc part (``agn_log_lbol`` is the angle-integrated
    # accretion power; the observed spectrum is ``2 cos i D_nu + H_nu``). The anchors are
    # therefore the line-of-sight values at 30 deg: the disc part is ``2 cos 30 = 1.732``
    # times its angle-integrated ``D_nu``, the corona is unchanged. Comparing this
    # L_2500_intrinsic to CIGALE's ``intrin_Lnu_2500A_30deg`` shows an ~eta(30 deg)
    # (~27%) offset for a non-SKIRTOR disc; that is a convention difference between disc
    # models, not a bug. Do NOT multiply by eta(30 deg) here (it would double-count
    # inclination for discs that model their own, and be wrong for isotropic ones).
    _COS_30DEG = 0.86602540378443864
    # Evaluate at the REFERENCE luminosity like every other block call in this
    # function: under the float32 factoring the true agn_log_lbol here would
    # form erg/s-scale linear intermediates inside the disc and overflow to
    # NaN (the shape still sees the true L_bol via agn_log_lbol_shape in
    # ``params``); the anchors are rescaled to the true magnitude with the
    # rest of the outputs at the end. In float64 the two values are equal.
    # The anchors are the disc evaluated AT 2500 and 4400 A, not interpolated
    # from the caller's grid, whose node spacing would then enter the value.
    _anchor_wave = jnp.asarray([2500.0, 4400.0], dtype=wave.dtype)
    # A ledger row (``_ledger_row``) reads no anchor, so it does not evaluate them.
    _anchor_lambda = (
        jnp.zeros_like(_anchor_wave)
        if _ledger_row
        else disc_fn(
            _anchor_wave,
            agn_log_lbol=agn_log_lbol_eval,
            templates=disc_templates,
            **{**params, "agn_cos_inc": _COS_30DEG},
        )
    )

    # R22 (ONE polar-dust mechanism): before this fix, polar-dust LOS
    # reddening of the disc applied HERE unconditionally whenever
    # ``agn_polar_ebv > 0`` -- regardless of the selected
    # ``agn_attenuation_block`` (even ``"none"``) and regardless of
    # ``agn_norm`` -- with no re-emission credit, while a SEPARATE bundled
    # graybody term inside the SKIRTOR torus block AND the standalone
    # ``polar_dust`` attenuation block (Stage 5/6 below) could also apply.
    # Measured: at ``atten="none"``, ``norm="independent"``, this stage alone
    # removed 76% of the AGN SED when ``agn_polar_ebv`` went 0 -> 0.3, with
    # torus="skirtor" + atten="polar_dust" double-screening the disc on top.
    # Now there is exactly ONE mechanism: the ``polar_dust`` attenuation
    # block owns LOS reddening (Type-1 sightlines only, via the smooth
    # Type-1/2 mask) AND isotropic re-emission end to end (Stage 5/6 below).
    # Polar dust therefore applies ONLY when ``agn_attenuation_block ==
    # "polar_dust"`` is explicitly selected -- a deliberate behavior change:
    # the ``agn_polar_ebv`` default (0.03) no longer silently reddens every
    # AGN. See task13 fix-round-1 report for the before/after measurements.

    # CIGALE single-reference disc normalization (#556). In fracAGN-coupled
    # mode with the SKIRTOR torus, CIGALE ties the disc to the SAME
    # ``agn_power`` as the dust via the fixed template ratio
    # ``R = lumin_disk/lumin_dust`` (skirtor2016.py ``norm = 1/∫dust``), so
    # disc and torus scale together. The anisotropy
    # ``η(i) = cos(i)(1+2cos(i))/3`` is in the library ratio disk(i)/disk(0)
    # (∫disk(i)/∫disk(0) = η(i) to 0.6 % for i <= 40 deg), so ``R`` carries it
    # once and no explicit factor enters. Captured from the UN-reddened disc
    # shape: R22 removed the ONLY LOS-reddening path that used to reach this
    # far (the polar screen now lives exclusively in the standalone
    # ``polar_dust`` attenuation block, downstream of this R-tie), so the
    # reddening factor ``skirtor_disc_dust_ratio`` takes is always the
    # identity now.
    _agn_fracAGN = jnp.asarray(params.get("agn_ir_frac", DEFAULT_AGN_IR_FRAC))
    _cos_inc = jnp.asarray(params.get("agn_cos_inc", DEFAULT_AGN_COS_INC))
    _disc_R = None
    _disc_incl = None
    _disc_R_faceon = None
    _disc_shape_faceon = None
    _disc_wave_native = None
    # ``agn_norm`` policy: "cigale_joint" (current default) ties disc/torus to
    # the single agn_power reference (only meaningful for the SKIRTOR torus,
    # whose template ratios define R, #556); "conserving" debits the disc
    # by the reprocessed fraction so disc(1-f)+torus(f) conserves L_bol for ALL
    # tori (the energy-ledger debit below): opt-in for now; it becomes the
    # default once the CIGALE reproduction + recipes pin cigale_joint explicitly
    # (Phase 2), so flipping it here would silently change the CIGALE §9 parity;
    # "independent" keeps the legacy per-component scaling. Static string
    # (JIT-safe Python branch).
    # agn_torus_frac clipped to [0, 1] once and reused by both the conserving
    # disc debit and the cigale_joint SKIRTOR R-tie fallback, so the default
    # (0.5) can never drift between the sites that debit the disc.
    _torus_frac = jnp.clip(
        jnp.asarray(params.get("agn_torus_frac", DEFAULT_AGN_TORUS_FRAC)), 0.0, 1.0
    )
    _tie_wave = None
    _tie_disc = None
    # The tie disc before any reddening: the anchors' unit-area shape is normalized on it (#3407).
    _tie_disc_intrinsic = None
    _tie_incl_native = None
    _tie_active = _agn_norm == "cigale_joint" and agn_torus_block in _TIE_TORI
    # The Fritz torus's library anisotropy stays on the untied path; where the tie is on the
    # torus + polar dust carry ``agn_power`` at every inclination, as CIGALE's ``fritz2006``.
    _fritz_tied_flat = _tie_active and agn_torus_block == "fritz"
    # A disc with a corona registers its disc/corona split; the tie normalizes the disc part
    # and carries the corona on top (see ``_disc_parts``). A corona-less disc takes the
    # whole spectrum as its disc part, exactly as before.
    _split_fn = DISC_SPLIT_BLOCKS.get(agn_disc_block) if _tie_active else None
    _corona_fraction = None

    def _disc_parts_raw(w):
        """Disc part, corona and the corona's power share on ``w``, before any reddening."""
        return _split_fn(w, agn_log_lbol=agn_log_lbol_eval, templates=disc_templates, **params)

    def _disc_parts(w):
        """Disc part, corona and the corona's power share on ``w``, reddened like the disc."""
        _d, _h, _f = _disc_parts_raw(w)
        _ebv = jnp.asarray(params.get("agn_ebv_disc", DEFAULT_AGN_EBV_DISC))
        return redden_disc(w, _d, _ebv), redden_disc(w, _h, _ebv), _f

    if _tie_active:
        _bundle = _templates_for("torus", agn_torus_block)
        if agn_torus_block == "skirtor":
            _library = _bundle.disc_dust if isinstance(_bundle, SKIRTORBundle) else None
            _library_wave = skirtor_disc_dust_wave(_library)
        else:
            _library = _bundle if isinstance(_bundle, FritzGrid) else None
            _library_wave = fritz_disc_dust_wave(_library)
        # The tie (R and the face-on reference) is a ratio of integrals over the
        # library's own axis. The disc it integrates is therefore evaluated ON that
        # axis, not resampled from the caller's grid, whose start would otherwise cut
        # the corona and move R. Without a library the tie degenerates onto the caller's
        # grid.
        _ebv_disc = jnp.asarray(params.get("agn_ebv_disc", DEFAULT_AGN_EBV_DISC))
        if _library_wave is None:
            _tie_wave = wave
            if _split_fn is None:
                _tie_disc_intrinsic = _disc_block_lambda
                _tie_disc = L_lambda_disc
            else:
                _d_raw, _, _corona_fraction = _disc_parts_raw(wave)
                _tie_disc_intrinsic = _d_raw
                _tie_disc = redden_disc(wave, _d_raw, _ebv_disc)
        else:
            _tie_wave = jnp.asarray(_library_wave, dtype=wave.dtype)
            if _split_fn is None:
                _d_raw = disc_fn(
                    _tie_wave,
                    agn_log_lbol=agn_log_lbol_eval,
                    templates=disc_templates,
                    **params,
                )
                _tie_disc_intrinsic = _d_raw
                _tie_disc = redden_disc(_tie_wave, _d_raw, _ebv_disc)
            else:
                _d_raw, _, _corona_fraction = _disc_parts_raw(_tie_wave)
                _tie_disc_intrinsic = _d_raw
                _tie_disc = redden_disc(_tie_wave, _d_raw, _ebv_disc)
        if agn_torus_block == "skirtor":
            _disc_tie = skirtor_disc_dust_ratio(
                _tie_wave,
                _tie_disc,
                jnp.ones_like(_tie_wave),
                incl_wave=wave,
                _template=_library,
                agn_tau_skirtor=params.get("agn_tau_skirtor", DEFAULT_AGN_TAU_SKIRTOR),
                agn_p_skirtor=params.get("agn_p_skirtor", DEFAULT_AGN_P_SKIRTOR),
                agn_q_skirtor=params.get("agn_q_skirtor", DEFAULT_AGN_Q_SKIRTOR),
                agn_oa_skirtor=params.get("agn_oa_skirtor", DEFAULT_AGN_OA_SKIRTOR),
                # R70: the grid's third geometry axis. Left out, the tie
                # interpolated the SKIRTOR templates at the signature default
                # R = 20 while the torus block honored the model's value, so
                # int(polar)/int(torus) came out bit-identical (2.605153276 at
                # i=80) across R = 10, 20 and 30. Since R64 put norm(0)/norm(i)
                # into R_faceon that also picked the wrong normalization: the
                # factor is R-dependent (2.896205 / 3.172626 / 3.338009 at i=80
                # for R = 10 / 20 / 30, a 15% spread).
                agn_radius_ratio=params.get("agn_radius_ratio", DEFAULT_AGN_RADIUS_RATIO),
                agn_cos_inc=_cos_inc,
            )
        else:
            _disc_tie = fritz_disc_dust_ratio(
                _tie_wave,
                _tie_disc,
                jnp.ones_like(_tie_wave),
                incl_wave=wave,
                _template=_library,
                **{k: params[k] for k in _FRITZ_LIBRARY_PARAMS if k in params},
                agn_fritz_psy=fritz_psy_from_cos_inc(_cos_inc),
            )
        _disc_R = _disc_tie.R
        _disc_incl = _disc_tie.incl_ratio
        _disc_R_faceon = _disc_tie.R_faceon
        # The face-on reference travels with the grid it was normalized on --
        # see the Stage-6 polar block and :class:`SkirtorDiscTie`.
        _disc_shape_faceon = _disc_tie.faceon_shape_native
        _disc_wave_native = _disc_tie.wave_native
        _tie_incl_native = _disc_tie.incl_native

    # Compute lambda*L_lambda(5100Å) for downstream block (line/FeII/torus)
    # normalizations. Convention: this is the intrinsic (un-reddened) disc,
    # before the conserving debit below -- R22 removed the only LOS-reddening
    # path that used to reach this point, so l5100_disc no longer carries any
    # polar-dust extinction (LOS reddening now lives exclusively downstream,
    # in the standalone ``polar_dust`` attenuation block).
    # Evaluated at 5100 A itself (like the anchors above), so the line, FeII and
    # torus normalizations that read it do not depend on the caller's node spacing.
    # The lines, FeII and torus are powered by the engine, not by the viewing angle, so
    # the disc is read at the reference inclination where a ``2 cos i`` disc radiates its
    # angle-integrated power (``cos i = 0.5``): taking the line-of-sight value would carry
    # the disc's own ``2 cos i`` into them, a second inclination factor on isotropic emission.
    # A ledger row takes the composition's own value: it does not depend on the sightline or on
    # the wavelength grid.
    l5100_disc = _l5100_disc if _l5100_disc is not None else _disc_l5100()

    # ── Energy ledger (energy-conserving policies) ───────────────────────
    # The disc carries the intrinsic L_bol; the torus reprocesses a fraction of
    # it. Debit the observed disc by (1 - agn_torus_frac) so that
    # disc(1-f) + torus(f) conserves L_bol for every torus: reproducing the
    # monolithic models (e.g. silva04_agn passes agn_lum_ratio=1-agn_torus_frac to
    # the disc). The torus block already normalizes its output to
    # agn_torus_frac * L_bol, so only the disc side changes.
    #
    # CONSERVATION DOMAIN: exact only when agn_polar_ebv=0. With Type-1 polar
    # reddening, ``_disc_ext`` (above) removes disc UV that nothing re-credits
    # under this policy (the polar-graybody re-credit currently lives in the
    # cigale_joint branch). So "conserving" guarantees Sigma=L_bol iff
    # agn_polar_ebv=0; the reddening unification (Phase 3) wires the re-credit
    # here so the guarantee becomes unconditional.
    #
    # Self-contained tori (``none``, ``qsogen``, ``grahsp``) bundle disc+torus
    # in one self-normalized template and bypass the ledger: no debit. This
    # also covers the disc-only (``torus="none"``) case: with no reprocessor,
    # the disc keeps its full L_bol.
    #
    # Which policies debit: "conserving" always; "cigale_joint" too EXCEPT for
    # the SKIRTOR torus, which instead uses the agn_power×R template tie (Stage
    # 4 below), the CIGALE-faithful path. So cigale_joint is energy-conserving
    # for *every* torus (R-tie for skirtor, agn_torus_frac split otherwise),
    # never the silent additive leak it used to be for non-skirtor tori.
    # "independent" never debits (each component on its own luminosity scale).
    # Static Python branch on the policy string + torus name (JIT-safe).
    _conserve_via_debit = agn_torus_block not in _SELF_CONTAINED_TORI and (
        _agn_norm == "conserving"
        or (_agn_norm == "cigale_joint" and agn_torus_block not in _TIE_TORI)
    )
    # Intrinsic (pre-reprocessor) disc shape, captured before any debit so the
    # line-energy debit below (#929) can subtract exactly the integrated line
    # energy additively with the torus debit.
    _disc_intrinsic = L_lambda_disc
    # The disc the SED carries is ``_disc_intrinsic`` times this scalar on every
    # path except the CIGALE R-tie (which rebuilds it from the library); it lets
    # the polar-dust ledger below reference the disc on a fixed grid.
    _disc_scalar = 1.0
    # A GRAHSP disc with its selected GRAHSP lines (the recipe's own l5100 normalization) is
    # already at its share ``s`` of L_bol above the cut, with the lines at ``1 - s``. ``s`` is
    # the share of the stages that are selected, from the same sum the normalization used.
    # With no line stage selected the disc keeps the plain ``(1 - t)`` debit (s = 1).
    _grahsp_recipe_closes = bool(mixed_lines) or (
        agn_disc_block in GRAHSP_DISC_BLOCKS and grahsp_selection_closes(*line_selection)
    )
    if _conserve_via_debit and _grahsp_recipe_closes:
        # Debit the torus from the disc's share: disc = (s - t) L, so the scalar on the
        # normalized disc is 1 - t/s. A torus above the share is clipped to it (the disc
        # cannot go negative), as the line bound does for ordinary discs below.
        _disc_share = jnp.maximum(
            grahsp_disc_share(
                agn_disc_block,
                nlr_norm,
                blr_norm,
                feii_norm,
                agn_log_lbol_eval,
                params,
                disc_templates,
            ),
            representable_denominator(1e-30),
        )
        _torus_frac = jnp.minimum(_torus_frac, _disc_share)
        params = {**params, "agn_torus_frac": _torus_frac}
        _disc_scalar = 1.0 - _torus_frac / _disc_share
        L_lambda_disc = _disc_intrinsic * _disc_scalar
    elif _conserve_via_debit:
        L_lambda_disc = L_lambda_disc * (1.0 - _torus_frac)
        _disc_scalar = 1.0 - _torus_frac
    # The torus debit alone: the unemitted K&D remainder takes no line-energy debit (#3015).
    _disc_torus_share = _disc_scalar

    _budget_cache: dict = {}

    def _budget_wave():
        """The fixed budget grid, built once so the graph carries one constant."""
        if "wave" not in _budget_cache:
            _budget_cache["wave"] = _los_budget_wave(False, wave.dtype)
        return _budget_cache["wave"]

    def _disc_budget_wave():
        """The fixed budget grid of the disc: compact for the Kubota & Done disc."""
        if agn_disc_block == "kubota_done":
            return jnp.asarray(_KUBOTA_BUDGET_WAVE, dtype=wave.dtype)
        return _budget_wave()

    def _disc_on_budget():
        """The intrinsic (pre-debit) disc on its fixed budget grid, built once.

        Taken at the reference inclination where a ``2 cos i`` disc radiates its angle-integrated
        power (``agn_log_lbol``): the budgets it feeds (the polar dust's absorbed power, the line
        debit) do not depend on where the observer stands.
        """
        if "disc" not in _budget_cache:
            _w = _disc_budget_wave()
            _budget_cache["disc"] = redden_disc(
                _w,
                disc_fn(
                    _w,
                    agn_log_lbol=agn_log_lbol_eval,
                    templates=disc_templates,
                    **{**params, "agn_cos_inc": COS_INC_ISOTROPIC_REFERENCE},
                ),
                jnp.asarray(params.get("agn_ebv_disc", DEFAULT_AGN_EBV_DISC)),
            )
        return _budget_cache["disc"]

    def _disc_power_on_budget():
        """Bolometric power of the intrinsic disc [erg/s] on its fixed budget grid."""
        return jnp.trapezoid(_disc_on_budget(), _disc_budget_wave())

    def _torus_on_budget():
        """The torus block on the fixed budget grid, built once."""
        if "torus" not in _budget_cache:
            _budget_cache["torus"] = torus_fn(
                _budget_wave(),
                agn_log_lbol=agn_log_lbol_eval,
                l5100_disc=l5100_disc,
                templates=_templates_for("torus", agn_torus_block),
                **params,
            )
        return _budget_cache["torus"]

    def _torus_native_wave():
        """The torus template's own wavelength axis [A], or ``None`` without a library."""
        if agn_torus_block != "skirtor":
            return None
        _bundle = _templates_for("torus", agn_torus_block)
        if _bundle is None:
            # Unthreaded call: the block loads its own cached library, and so does this.
            from tengri.components.agn.blocks.torus import load_skirtor_bundle

            _bundle = load_skirtor_bundle()
        _grid = _bundle.torus if isinstance(_bundle, SKIRTORBundle) else _bundle
        _axis = getattr(_grid, "wave_grid", None)
        return None if _axis is None else jnp.asarray(_axis, dtype=wave.dtype)

    def _torus_power_on_budget():
        """Torus bolometric power [erg/s], independent of the caller's grid.

        With a template library the torus is a piecewise power law between the
        library's nodes, so its integral is exact on those nodes
        (``loglog_integral``); other tori are integrated on the fixed budget grid.
        """
        if "torus_power" not in _budget_cache:
            _axis = _torus_native_wave()
            if _axis is None:
                _power = jnp.abs(jnp.trapezoid(_torus_on_budget(), _budget_wave()))
            else:
                _on_axis = torus_fn(
                    _axis,
                    agn_log_lbol=agn_log_lbol_eval,
                    l5100_disc=l5100_disc,
                    templates=_templates_for("torus", agn_torus_block),
                    **params,
                )
                _power = jnp.abs(loglog_integral(_axis, _on_axis))
            _budget_cache["torus_power"] = _power
        return _budget_cache["torus_power"]

    def _tied_log_anisotropy():
        """``log10(a(mu)/a_bar)`` of the Fritz library at ``agn_cos_inc``, 0 where untied [dex].

        pCIGALE's ``fritz2006`` divides the dust (torus + polar blackbody) by its own integral
        at every ``psy`` and scales it by ``agn_power``, so under the ``agn_ir_frac`` tie the
        total dust power does not depend on the viewing angle (Fritz et al. 2006's per-record
        ``norm`` only sets the disc). The library's ``a/a_bar`` is therefore held out of the
        tied torus; the untied (``agn_ir_frac = 0``) path keeps it (#2851).
        """
        _aniso = TORUS_ANISOTROPY_BLOCKS[agn_torus_block]
        _log = _aniso(_templates_for("torus", agn_torus_block), wave.dtype, **params)
        return jnp.where(_agn_fracAGN > 0.0, _log, 0.0)

    def _angle_integrated_torus_budget(sightline_power):
        """The torus power the polar-dust split budgets on, over every direction [erg/s].

        A library torus that keeps its anisotropy ``a(mu)`` (``TORUS_ANISOTROPY_BLOCKS``) emits
        ``f L_bol a(mu)/a_bar`` along the sightline, so its angle-integrated power is the sightline
        power divided by ``a(mu)/a_bar`` at ``agn_cos_inc``. Any other torus carries the same power
        along every sightline and passes through unchanged. The polar re-emission is isotropic and
        observer-independent, so only the angle-integrated budget closes the energy (#3100).
        """
        _aniso = TORUS_ANISOTROPY_BLOCKS.get(agn_torus_block)
        if _aniso is None:
            return sightline_power
        _log_ratio = _aniso(_templates_for("torus", agn_torus_block), wave.dtype, **params)
        _angle_integrated = sightline_power / jnp.power(10.0, _log_ratio)
        if not _fritz_tied_flat:
            return _angle_integrated
        # A tied Fritz torus carries ``agn_power`` along every sightline (owner 2026-11-13);
        # untied (``agn_ir_frac = 0``) it keeps the library's anisotropy, so the budget divides.
        return jnp.where(_agn_fracAGN > 0.0, sightline_power, _angle_integrated)

    # Stage 4's torus block, resolved before the lines: the tie below integrates it.
    _torus_block_fn = resolve_agn_block("torus", agn_torus_block)

    def torus_fn(*args, **kwargs):
        """The torus block; a tied Fritz torus has its library anisotropy removed (2026-11-13)."""
        _out = _torus_block_fn(*args, **kwargs)
        if _fritz_tied_flat:
            _out = _out / jnp.power(10.0, _tied_log_anisotropy())
        return _out

    def _resolved_atten_params(p):
        """The attenuation block's parameters: the polar cone follows the torus's opening angle.

        The cone takes the selected torus's own angle unless ``agn_polar_oa`` is given (declared
        default 0 = follow), so its Type-1/2 boundary and cone share read the torus screen's angle.
        """
        if agn_attenuation_block != "polar_dust":
            return p
        return {
            **p,
            "agn_polar_oa": resolve_polar_opening_angle(
                p.get("agn_polar_oa", DEFAULT_AGN_POLAR_OA),
                polar_follow_opening_angle(agn_torus_block, p),
            ),
            "agn_polar_geometry": "fritz" if agn_torus_block == "fritz" else "skirtor",
        }

    def _dust_budget():
        """The angle-integrated torus power the polar-dust split budgets on [erg/s], built once.

        A fixed integral, never the caller's grid: the torus power (exact on its library axis when
        it has one, else on the budget grid, integrated over frequency like the graybody), divided
        by the library anisotropy at the sightline (#3100).
        """
        if "dust_budget" not in _budget_cache:
            if _torus_native_wave() is None:
                _w_budget = _budget_wave()
                _nu_budget = C_AA_PER_S / _w_budget
                _power = jnp.abs(
                    jnp.trapezoid(_torus_on_budget() * _w_budget**2 / C_AA_PER_S, _nu_budget)
                )
            else:
                _power = _torus_power_on_budget()
            _budget_cache["dust_budget"] = _angle_integrated_torus_budget(_power)
        return _budget_cache["dust_budget"]

    def _polar_share(dust_budget, polar_power):
        """The polar dust's share of the AGN dust budget, ``polar / (budget + polar)``.

        Degenerate case: BOTH budgets are zero -- no torus emission and no polar re-emission on
        this grid (agn_polar_ebv = 0 with a torus block that contributes nothing here) -- so there
        is no budget to split. Documented value: share 0, i.e. the torus keeps the whole (zero)
        budget and the split is a no-op.

        The denominator is SELECTED before the divide rather than floored. An outer jnp.where
        does not protect the reverse pass: both branches are differentiated, and division's VJP
        carries -num/den**2, so a floored denominator squares to exactly 0.0 in float32 and feeds
        0 * inf = NaN back into the surviving branch.

        A NaN budget (e.g. agn_polar_ebv itself NaN) also lands in the not-live branch, because
        NaN > 0.0 is False -- so without a further check the documented "share 0" answer would
        silently narrow the NaN budget to a finite share, and the torus sub-component would come
        back clean while the SED and the polar component still carry the NaN. The extra
        jnp.isnan selection keeps that view honest: it is a boolean select on a
        non-differentiable predicate (isnan, like the `> 0.0` above, carries no gradient), so it
        changes only the forward value at a NaN input and leaves the true (finite) zero/zero
        degenerate case, and its selected-denominator gradient, untouched.
        """
        _dust_total = dust_budget + polar_power
        _dust_total_live = _dust_total > 0.0
        _dust_total_is_nan = jnp.isnan(_dust_total)
        return jnp.where(
            _dust_total_live,
            polar_power / jnp.where(_dust_total_live, _dust_total, 1.0),
            jnp.where(_dust_total_is_nan, jnp.nan, 0.0),
        )

    def _polar_face_on():
        """The polar dust's re-emission on ``wave`` and absorbed power on the tied face-on disc."""
        if "polar_face_on" in _budget_cache:
            return _budget_cache["polar_face_on"]
        # ``R_faceon = int_disk0/int_dust`` was derived on the SKIRTOR
        # templates' NATIVE grid, with ``skirtor_disc_dust_ratio``'s own
        # note that resampling those templates onto a caller grid moves
        # the integrals ~10%. So the shape it multiplies must be
        # unit-normalized on that SAME grid, and the absorbed-power
        # integral taken there too -- which is also what CIGALE does
        # (``l_ext = g(oa) * trapezoid(AGN1.disk * (1 - ext_fac),
        # x=AGN1.wl)``, the template grid). ``skirtor_disc_dust_ratio``
        # hands both out (``faceon_shape_native``, ``wave_native``), so
        # the pairing cannot drift apart. Unit-normalizing the same shape
        # on ``wave`` instead made the polar share depend on the caller's
        # wavelength extent -- 11.0% for the ``skirtor`` disc block
        # between an 8-1e8 A and a 500-1e8 A grid, neither of which
        # truncates the SKIRTOR templates at all.
        _polar_disc_face_on = _disc_shape_faceon * (_agn_power * _disc_R_faceon)
        # The Fritz disc is isotropic (hemisphere mean 1, ``_TIE_HEMISPHERE_MEAN``), so
        # its face-on power IS its bolometric power and the cone share is CIGALE
        # ``fritz2006``'s ``1 - cos(half)`` of it; only the SKIRTOR disc needs the
        # face-on frame (``g`` referenced to ``int L(theta=0)``, 18/7 off bolometric).
        _polar_params = {
            k: v for k, v in _resolved_atten_params(params).items() if k != "agn_polar_reference"
        }
        _budget_cache["polar_face_on"] = polar_dust_reemission_lnu(
            wave,
            _polar_disc_face_on,
            l_in_wavelength=_disc_wave_native,
            agn_polar_reference="bolometric" if agn_torus_block == "fritz" else "face_on",
            return_absorbed=True,
            **_polar_params,
        )
        return _budget_cache["polar_face_on"]

    # The tie's accretion power (Notes): the line blocks are illuminated by it, not by
    # ``agn_log_lbol``, which the tie does not set. A ledger row takes the composition's offset.
    _tie_accretion = None
    _lines_log_lbol, _lines_l5100, _lines_params = agn_log_lbol_eval, l5100_disc, params
    if _tie_active:
        _agn_power = _torus_power_on_budget()
        # The tied disc before the torus hides any of it, integrated over all directions: the
        # face-on library power ``agn_power x R_faceon`` times the library disc's hemisphere mean
        # (7/18 for SKIRTOR's eta(i), 1 for the isotropic Fritz disc).
        _tie_accretion = _TIE_HEMISPHERE_MEAN[agn_torus_block] * _agn_power * _disc_R_faceon
        if _split_fn is not None:
            # The tie fixes the DISC power to what the library was computed for; the corona
            # is not reprocessed by that library disc, so it keeps the model's own ratio to
            # the disc in ANGLE-INTEGRATED powers (the corona is isotropic, the disc is not):
            # ``P_H = (H/D) P_D,tied`` with ``H/D = f/(1-f)`` the closed-form power ratio of
            # the untied model at the declared M_BH and Eddington ratio and ``P_D,tied`` the
            # tied disc's 4 pi power, the face-on library power ``agn_power x R_faceon`` times
            # the library disc's hemisphere mean. The corona then scales by
            # ``P_D,tied / P_D,model`` with ``P_D,model = (1 - f) L_acc``.
            # The model's disc and warm zones carry their own dissipation, ``(1 - f - R_unem/L)``
            # of the accretion power: the K&D disc does not emit what it dissipates beyond
            # ``R_out`` (#3015).
            _r_unem_tie = kubota_done_unemitted_fraction(
                params.get("agn_log_mbh", DEFAULT_AGN_LOG_MBH),
                agn_log_lbol,
                params.get("agn_a_spin", DEFAULT_AGN_A_SPIN),
            )
            _l_acc_eval = 10.0**agn_log_lbol_eval * L_SUN_ERG
            _p_disc_model = (1.0 - _corona_fraction - _r_unem_tie) * _l_acc_eval
            # Where the hot flow fills the disc (``R_hot = R_out``) the model has no disc or warm
            # zone, ``P_D,model`` is 0 and the ratio of the tied disc power to it has no meaning:
            # the corona then keeps its own scale (RELQSO, #3015).
            _has_disc = _p_disc_model > 1e-9 * _l_acc_eval
            _corona_scale = jnp.where(
                _has_disc,
                (_TIE_HEMISPHERE_MEAN[agn_torus_block] * _agn_power * _disc_R_faceon)
                / jnp.where(_has_disc, _p_disc_model, _l_acc_eval),
                1.0,
            )
            # The corona at its tied power (isotropic) is accretion power too.
            _tie_accretion = _tie_accretion + _corona_fraction * _l_acc_eval * _corona_scale
        if agn_attenuation_block == "polar_dust" and (
            isinstance(_agn_fracAGN, jax.core.Tracer) or float(_agn_fracAGN) > 0.0
        ):
            # CIGALE scales the disc by the same ``norm = 1/int(dust + polar)`` as the dust, so the
            # disc gives up the polar share of the budget (Stage 6).
            _tie_accretion = _tie_accretion * (
                1.0 - _polar_share(_dust_budget(), jnp.abs(_polar_face_on()[1]))
            )
        if _tie_log_offset is None:
            _tie_log_offset = jnp.where(
                _agn_fracAGN > 0.0,
                jnp.log10(jnp.maximum(_tie_accretion, representable_floor(1e-100)))
                - (agn_log_lbol_eval + np.log10(L_SUN_ERG)),
                0.0,
            )
        _lines_log_lbol = agn_log_lbol_eval + _tie_log_offset
        _lines_l5100 = l5100_disc * jnp.power(10.0, _tie_log_offset)
        if "agn_log_lbol_shape" in params:
            # The float32 factoring hands the blocks their true luminosity for shape.
            _lines_params = {
                **params,
                "agn_log_lbol_shape": params["agn_log_lbol_shape"] + _tie_log_offset,
            }

    # Stage 2a: narrow-line region.
    nlr_fn = resolve_agn_block("nlr", agn_nlr_block)
    nlr_aniso, nlr_iso = split_lines_result(
        nlr_fn(
            wave,
            agn_log_lbol=_lines_log_lbol,
            l5100_disc=_lines_l5100,
            templates=_templates_for("nlr", agn_nlr_block),
            **_lines_params,
        )
    )
    # Stage 2b: broad-line region.
    blr_fn = resolve_agn_block("blr", agn_blr_block)
    blr_aniso, blr_iso = split_lines_result(
        blr_fn(
            wave,
            agn_log_lbol=_lines_log_lbol,
            l5100_disc=_lines_l5100,
            templates=_templates_for("blr", agn_blr_block),
            **_lines_params,
        )
    )
    L_lambda_lines_aniso = nlr_aniso + blr_aniso
    L_lambda_lines_iso = nlr_iso + blr_iso

    # Stage 3: FeII forest.
    feii_fn = resolve_agn_block("feii", agn_feii_block)
    L_lambda_feii = feii_fn(
        wave,
        agn_log_lbol=_lines_log_lbol,
        l5100_disc=_lines_l5100,
        templates=_templates_for("feii", agn_feii_block),
        **_lines_params,
    )

    # Line-energy debit (#929, the Sigma-f ledger). The NLR/BLR/FeII lines are
    # reprocessed disc photons, so under the *conserving* ledger they must be
    # debited from the disc, not stacked on a full-luminosity disc (which
    # inflates the total above L_bol). Subtract exactly the integrated line
    # energy, shaped as the intrinsic disc: additive with the torus debit
    # (disc -> 1 - f_torus - f_lines), matching Synthesizer's covering-fraction
    # dimming. Scoped to "conserving": cigale_joint follows CIGALE (nebular added
    # separately, allocation-conserving) and independent keeps each component on
    # its own luminosity scale. Excludes only the self-normalized bundled
    # templates (grahsp/qsogen carry disc+torus+lines in one template) and GRAHSP
    # recipes whose normalization already budgets the selected lines
    # (``_grahsp_recipe_closes``); NOT ``torus="none"``, whose disc and lines
    # are still real ledger emission.
    # E_disc guards a zero/near-zero disc (e.g. agn_disc_block="none") so the
    # ratio never blows up.
    # With no line block selected the debit is exactly zero, so the disc energy is not
    # measured at all.
    _has_lines = any(b != "none" for b in line_selection)

    if (
        _agn_norm == "conserving"
        and agn_torus_block not in ("grahsp", "grahsp_mn12", "qsogen")
        and _has_lines
        and not _grahsp_recipe_closes  # the recipe normalization already removed the lines
    ):
        # The disc energy is measured on the fixed budget grid. The debit is a ratio of
        # bolometric integrals and must not move with where the caller's grid starts.
        _e_lines = sum(
            (
                _line_power(stage, block, l5100_disc)
                for stage, block in line_blocks
                if block != "none"
            ),
            0.0,
        )
        # The disc's bolometric power is the accretion power for a disc that registers it in
        # closed form (``DISC_POWER_BLOCKS``); any other disc is integrated on the fixed
        # budget grid.
        _closed_disc = DISC_POWER_BLOCKS.get(agn_disc_block)
        _e_disc = jnp.maximum(
            _disc_power_on_budget()
            if _closed_disc is None
            else _closed_disc(
                agn_log_lbol_eval,
                **_closed_templates(_closed_disc, disc_templates),
                **params,
            )
            * (10.0**agn_log_lbol_eval * L_SUN_ERG),
            1e-30,
        )
        _line_fraction = _e_lines / _e_disc
        if _conserve_via_debit:
            # The torus and the lines both take their power from the disc, so their shares
            # cannot add up to more than the disc has: ``t <= 1 - E_lines/E_disc``. Without
            # this bound the disc share ``1 - t - E_lines/E_disc`` went negative as t -> 1 and
            # the ledger counted the negative disc as emitted power (C2 = +1.3e-2 at t = 1
            # with the analytic NLR). The torus block and every stage below see the bounded
            # fraction, which the runner publishes (``TORUS_FRAC_APPLIED_KEY``).
            _torus_frac = jnp.minimum(_torus_frac, jnp.maximum(1.0 - _line_fraction, 0.0))
            params = {**params, "agn_torus_frac": _torus_frac}
            # Lines brighter than the disc (E_lines > E_disc, reachable with an NLR and a BLR
            # near their prior maxima) leave the disc nothing: its share stops at 0, the pieces
            # exceed the accretion power, and the ledger publishes agn_ledger_closed = 0.
            _disc_scalar = jnp.maximum(1.0 - _torus_frac - _line_fraction, 0.0)
            L_lambda_disc = _disc_intrinsic * _disc_scalar
        else:
            L_lambda_disc = L_lambda_disc - _line_fraction * _disc_intrinsic
            _disc_scalar = _disc_scalar - _line_fraction

    # Stage 4: IR torus (``torus_fn`` is resolved above, where the tie integrates it).
    L_lambda_torus = torus_fn(
        wave,
        agn_log_lbol=agn_log_lbol_eval,
        l5100_disc=l5100_disc,
        templates=_templates_for("torus", agn_torus_block),
        **params,
    )

    # CIGALE single-reference disc normalization (#556), part 2. The SKIRTOR
    # torus block fixes ``agn_power = ∫L_lambda_torus`` (disc+torus+polar share
    # this budget). Two regimes, selected branchlessly by the *traced*
    # ``agn_ir_frac`` (so this cannot join the static _conserve_via_debit gate):
    #   * fracAGN > 0 (CIGALE-coupled): tie the disc to ``agn_power × R`` so
    #     disc/torus/polar share one reference: *allocation*-conserving (the
    #     components can't drift apart), CIGALE-faithful, inclination-correct via
    #     the library ratio disk(i)/disk(0) in R. This is NOT *ledger* conservation: ∫total scales
    #     with ``agn_power = agn_torus_frac·L_bol``, so agn_torus_frac→0 drives
    #     the whole AGN to zero: outside CIGALE's reachable domain, but a free
    #     agn_torus_frac sampler can reach that degenerate zero-AGN plateau.
    #   * fracAGN = 0 (default): no CIGALE coupling, so debit the disc by
    #     (1 − agn_torus_frac) exactly like the ``conserving`` policy: *ledger*
    #     conservation (∫total = L_bol). This closes the leak that used to hit
    #     the DEFAULT skirtor config, where neither the R-tie nor the
    #     _conserve_via_debit gate (which excludes skirtor) fired.
    if _disc_R is not None:
        # Every integral that defines the tie is taken on the SKIRTOR library's own
        # axis (``_tie_wave``), the grid CIGALE integrates on, and none on the
        # caller's:
        #   * ``agn_power`` is the torus power, integrated on the fixed budget grid
        #     (the template's own integral, as CIGALE's ``lumin_dust``; for SKIRTOR it
        #     is 0.9963 of ``agn_torus_frac x L_bol``, so no closed form is assumed);
        #   * the disc's reweighted bolometric is ``int disc x disk(i)/disk(0)`` over the
        #     library's range, the disc evaluated there on a fixed fine grid.
        # ``_agn_power`` and ``_corona_scale`` were set with the tie's accretion power, above.
        # Apply the wavelength-dependent ``disk(i)/disk(0)`` inclination
        # attenuation to the disc *shape* (CIGALE ``SKIRTOR.disk(i)/AGN1.disk(0)``)
        # so the disc spectrum is inclination-correct, then renormalize the
        # reweighted shape to the agn_power-tied bolometric ``agn_power x R``.
        if _split_fn is None:
            _disc_part, _corona_part = L_lambda_disc, None
        else:
            _disc_part, _corona_part, _ = _disc_parts(wave)
        # Below the library's first node the tabulated ratio is zero, which would silence the
        # tied disc in the X-rays; there it takes the library sightline's Morrison & McCammon
        # column: the held library ratio times T_X for every tied library torus (#3062,
        # extended to SKIRTOR).
        _tie_sight = _library_sightline()
        _disc_incl_tied = (
            _disc_incl
            if _tie_sight is None
            else tied_incl_with_library_edge(_disc_incl, wave, _tie_sight, agn_torus_block)
        )
        _disc_reweighted = _disc_part * _disc_incl_tied
        if _library_wave is None:
            _disc_integral = jnp.trapezoid(_tie_disc * _tie_incl_native, _tie_wave)
        else:
            # ``R`` is a ratio of trapezoids over the 136-node library axis, but the disc
            # output is continuous, so its reweighted bolometric is the continuous
            # integral over the library's range: the disc re-evaluated on a fixed fine grid
            # spanning it (8001 points, 2e-3 in ln lambda per node), integrated log-log:
            # the trapezoid on 4001 nodes sat 3e-6 high on the Kubota disc, the log-log on
            # 8001 nodes 4e-7 off the 400000-node value.
            # jnp.geomspace misses its endpoints by an ulp on some jax versions; a node outside
            # the template range would take the zero fill below, so the ends are set exactly.
            _fine = jnp.geomspace(_tie_wave[0], _tie_wave[-1], _TIE_FINE_NODES)
            _fine = _fine.at[0].set(_tie_wave[0]).at[-1].set(_tie_wave[-1])
            if _split_fn is None:
                _disc_fine = redden_disc(
                    _fine,
                    disc_fn(
                        _fine, agn_log_lbol=agn_log_lbol_eval, templates=disc_templates, **params
                    ),
                    jnp.asarray(params.get("agn_ebv_disc", DEFAULT_AGN_EBV_DISC)),
                )
            else:
                _disc_fine = _disc_parts(_fine)[0]
            _incl_fine = resample_template(_fine, _tie_wave, _tie_incl_native, left=0.0, right=0.0)
            _disc_integral = loglog_integral(_fine, _disc_fine * _incl_fine)
        _disc_int = jnp.maximum(_disc_integral, 1e-30)
        _disc_scaled = _disc_reweighted * (_agn_power * _disc_R) / _disc_int
        if _corona_part is not None:
            # The corona at its tied power (``_corona_scale``, above); on the line of sight it
            # carries only the torus screen: the library's line of sight (``T = R_n/eta``, with
            # the X-rays photoelectrically absorbed below its grid), the same transmission any
            # source behind the torus takes, unity face-on. The analytic screen remains only for
            # a torus without a disc column.
            _corona_sight = _library_sightline()
            if _corona_sight is None:
                _corona_oa, _corona_tau_v, _ = torus_screen_geometry(agn_torus_block, params)
                _corona_screen = torus_screen_transmission(
                    wave,
                    cos_inc=params.get("agn_cos_inc", DEFAULT_AGN_COS_INC),
                    oa_deg=_corona_oa,
                    tau_v=_corona_tau_v,
                )
            else:
                _corona_screen = _corona_sight.transmission
            _disc_scaled = _disc_scaled + _corona_part * _corona_screen * _corona_scale
        _disc_debited = L_lambda_disc * (1.0 - _torus_frac)
        L_lambda_disc = jnp.where(_agn_fracAGN > 0.0, _disc_scaled, _disc_debited)
        # Where the tie is inactive (fracAGN = 0) the disc is the debited one.
        _disc_scalar = 1.0 - _torus_frac
        _disc_torus_share = _disc_scalar

        # The anchors are those of the disc as normalized in the model. Under the tie the
        # disc's own angular law is replaced by the library's, so the 30 degree reference is
        # the library's anisotropy at that angle (CIGALE ``intrin_Lnu_2500A_30deg``): the unit
        # area disc shape (its value at the anchor over its integral on the library axis, the
        # normalization the tie and the polar-dust reference share) times the face-on library
        # power ``agn_power x R_faceon``. The corona, when the disc has one, is scaled as in
        # the model. They follow ``agn_power``, hence fracAGN, and do not follow the viewing
        # angle or the screen.
        if _ledger_row:
            _a_disc, _a_corona = jnp.zeros_like(_anchor_wave), None
        elif _split_fn is None:
            _a_disc = disc_fn(
                _anchor_wave, agn_log_lbol=agn_log_lbol_eval, templates=disc_templates, **params
            )
            _a_corona = None
        else:
            _a_disc, _a_corona, _ = _split_fn(
                _anchor_wave, agn_log_lbol=agn_log_lbol_eval, templates=disc_templates, **params
            )
        # The unit-area shape is normalized on the un-reddened tie disc: a reddened integral would
        # carry 1/T(agn_ebv_disc) into the anchors (#3407).
        _tie_native_integral = jnp.maximum(
            jnp.trapezoid(_tie_disc_intrinsic, _tie_wave), representable_denominator(1e-30)
        )
        _anchor_tied = (
            _a_disc
            / _tie_native_integral
            * (_agn_power * _disc_R_faceon * _TIE_ANCHOR_ANISOTROPY[agn_torus_block])
        )
        if _a_corona is not None:
            _anchor_tied = _anchor_tied + _a_corona * _corona_scale
        _anchor_lambda = jnp.where(_agn_fracAGN > 0.0, _anchor_tied, _anchor_lambda)

    L_2500_intrinsic = _anchor_lambda[0] * (2500.0**2 / C_AA_PER_S)
    L_4400_intrinsic = _anchor_lambda[1] * (4400.0**2 / C_AA_PER_S)

    # Stage 4.5: Type-1/2 obscuration of the *anisotropic* central engine (disc +
    # broad lines + FeII). The isotropic NLR is added back afterwards, so it stays
    # visible at all inclinations. Each torus carries ONE obscuration model (no
    # double-counting): dusty-screen tori (fritz/skirtor, #294) apply the library's
    # own line-of-sight disc as a wavelength-dependent transmission; every other
    # non-"none" torus applies the gray geometric visibility mask, the same one
    # the monolithic ``unified_nlr_blr`` uses: so a composable disc+torus+NLR+BLR
    # reproduces its Type-1/2 geometry.
    # Defaults (i=30, theta_torus=30 -> inc_crit=60 > i) give mask ~ 1, so
    # default-inclination models are unchanged. Static dispatch on the torus name
    # is JIT-safe.
    # The obscuration factors out of the (disc + aniso-lines) sum instead of
    # multiplying ``L_lambda_central`` in place, so the per-sub-block
    # decomposition below (``sed_agn_disc`` / ``sed_agn_torus`` /
    # ``sed_agn_lines`` / ``sed_agn_polar``, NAMING_CONTRACT §4b.5) applies the
    # IDENTICAL factors to each term: multiplication distributes over the sum,
    # so the two formulations agree to floating-point reassociation.
    #
    # The broad lines and FeII carry the torus transmission. The disc carries it
    # unless it is tied to the library template (fracAGN > 0 on the R-tie path):
    # there the disc is ``agn_power x disk(i)/disk(0) x analytic shape`` and the
    # library ratio disk(i)/disk(0) already is the torus extinction (about 3e-3 of
    # the face-on disc at i = 70 deg), so a second screen would remove the same
    # photons twice. At fracAGN = 0 the disc is the unreweighted analytic shape
    # and the screen is its only obscuration.
    _lines_mask = 1.0
    _disc_mask = 1.0
    if agn_torus_block in TORUS_SCREEN_BLOCKS:
        # One inclination, one opening angle: the same agn_cos_inc and the torus's
        # own angle feed this transmission, the Fritz library's viewing elevation and
        # the polar-dust mask below. The library's own line-of-sight disc is the
        # transmission wherever the library carries a disc column; the analytic
        # screen is the fallback for a grid without one.
        _screen_oa, _screen_tau_v, _ = torus_screen_geometry(agn_torus_block, params)
        _cos_inc_screen = params.get("agn_cos_inc", DEFAULT_AGN_COS_INC)
        _sight = _library_sightline()
        if _sight is None:
            # A torus without a disc column (SKIRTOR v2) has no library sightline: the
            # analytic screen is its only obscuration.
            _screen = torus_screen_transmission(
                wave,
                cos_inc=_cos_inc_screen,
                oa_deg=_screen_oa,
                tau_v=_screen_tau_v,
            )
            _lines_mask = _screen
            _disc_mask = (
                _screen if _disc_R is None else jnp.where(_agn_fracAGN > 0.0, 1.0, _screen)
            )
        else:
            _lines_mask = _sight.transmission
            if agn_disc_block in _COS_LAW_DISC_BLOCKS:
                # The library's T = R_n/eta diverges as eta -> 0 at i = 90 deg, while the disc
                # carries its own 2 cos i: the product 2 cos i R_n/eta is finite. So the disc
                # is read at the angle-integrated reference (2 cos i = 1) and takes the
                # combined factor in place of (its own law x T); a corona stays isotropic and
                # takes T.
                _ref = {**params, "agn_cos_inc": COS_INC_ISOTROPIC_REFERENCE}
                _ebv = jnp.asarray(params.get("agn_ebv_disc", DEFAULT_AGN_EBV_DISC))
                _split_ref = DISC_SPLIT_BLOCKS.get(agn_disc_block)
                if _split_ref is None:
                    _d_ref = disc_fn(
                        wave, agn_log_lbol=agn_log_lbol_eval, templates=disc_templates, **_ref
                    )
                    _h_ref = 0.0
                else:
                    _d_ref, _h_ref, _ = _split_ref(
                        wave, agn_log_lbol=agn_log_lbol_eval, templates=disc_templates, **_ref
                    )
                _disc_lib = (
                    redden_disc(wave, _d_ref, _ebv) * _sight.disc_factor
                    + redden_disc(wave, _h_ref, _ebv) * _sight.transmission
                ) * _disc_scalar
                L_lambda_disc = (
                    _disc_lib
                    if _disc_R is None
                    else jnp.where(_agn_fracAGN > 0.0, L_lambda_disc, _disc_lib)
                )
                _disc_mask = 1.0
            else:
                _disc_mask = (
                    _sight.transmission
                    if _disc_R is None
                    else jnp.where(_agn_fracAGN > 0.0, 1.0, _sight.transmission)
                )
    elif agn_torus_block not in _SELF_CONTAINED_TORI:
        # The generic tori read the same Type-1/2 weight, one width in cos i, as the dusty-
        # screen tori and the polar mask: Type 1 iff i < 90 - agn_theta_torus.
        _lines_mask = type1_weight(
            params.get("agn_cos_inc", DEFAULT_AGN_COS_INC),
            params.get("agn_theta_torus", DEFAULT_AGN_THETA_TORUS),
        )
        _disc_mask = _lines_mask
    L_lambda_central = (
        L_lambda_disc * _disc_mask + (L_lambda_lines_aniso + L_lambda_feii) * _lines_mask
    )
    # Isotropic NLR: visible at every inclination, so added after the mask.
    L_lambda_central = L_lambda_central + L_lambda_lines_iso

    # Stage 5: attenuation factor (multiplicative; host/foreground screen).
    # The polar cone follows the selected torus's own opening angle unless
    # ``agn_polar_oa`` is given (declared default 0 = follow); its Type-1/2
    # boundary and cone share then read the same angle as the torus screen above.
    _atten_params = _resolved_atten_params(params)
    atten_fn = resolve_agn_block("attenuation", agn_attenuation_block)
    factor = atten_fn(wave, **_atten_params)

    # Convert to L_nu [erg/s/Hz] using L_nu = L_lambda * lambda^2 / c.
    _conv = wave**2 / C_AA_PER_S

    # Stage 6 (conditional): polar-dust reemission (CIGALE skirtor2016 polar
    # dust convention; Yang et al. 2020, MNRAS, 491, 740, section 2.2.2).
    # Static dispatch on agn_attenuation_block (a Python string) is JIT-safe.
    if agn_attenuation_block == "polar_dust":
        # R61: the polar screen reddens the DISC, never the torus IR. The polar
        # dust sits in the cone between the observer and the central engine;
        # the torus IR neither passes through it nor feeds its re-emission
        # budget, which is disc light. CIGALE reddens only ``disk``
        # (skirtor2016.py: ``self.SKIRTOR2016.disk *= ext_fac``) and integrates
        # ``AGN1.disk (1 - ext_fac)`` alone for the absorbed power. Feeding the
        # torus in as well was an inconsistency with no physics behind it;
        # measured, it inflated the absorbed integral by 1.7% (SMC extinction
        # is nearly transparent in the IR, which is why it stayed small and
        # unnoticed) while making the torus carry a screen it should not see.
        #
        # R63: the integrand is the UNMASKED disc. The cone dust re-emits what
        # it absorbed isotropically -- the absorbed power does not depend on
        # where the observer stands -- so ``sed_agn_polar`` is present at full
        # strength at Type-2 sightlines and the Stage-4.5 obscuration
        # must not reach this term. Only the LOS reddening is Type-1 only, and
        # ``polar_dust_extinction`` already gates that half itself. CIGALE
        # agrees (verified against a live skirtor2016 run: its polar blackbody
        # is added unconditionally, only ``disk *= ext_fac`` is gated on
        # ``i <= 90 - oa``); see ``polar_dust_reemission_lnu``'s docstring for
        # the measured per-inclination numbers. Re-applying the mask here
        # divides the Type-2 (i=80) ``sed_agn_polar`` by 98.7x under
        # ``independent`` and 67.7x under ``conserving`` at the fiducial with
        # ``agn_polar_ebv=0.3``.
        #
        # R60: which cone factor applies depends on what the disc the polar
        # dust reprocesses represents -- the two frames are exactly 18/7
        # apart, so this is stated, never inherited. And it is decided by the
        # SAME predicate that decided the disc's frame at Stage 4: the
        # *traced* ``agn_ir_frac > 0``.
        #   * fracAGN > 0: Stage 4's R-tie normalized the disc to CIGALE's
        #     inclination-specific ``disk`` (``agn_power x R``), so the
        #     reference is CIGALE's face-on ``disk`` and the factor is ``g``.
        #     ``g`` is referenced to ``int L(theta=0) dlambda`` -- NOT the
        #     observer-inclination, R-tied ``L_lambda_disc`` Stage 4 just
        #     built (which carries both the ``disk(i)/disk(0)`` reweighting
        #     and the anisotropy-scaled ``_disc_R``), so the face-on array is
        #     rebuilt from the PRE-Stage-4 disc shape (``_disc_intrinsic``)
        #     renormalized and rescaled by ``agn_power * _disc_R_faceon``
        #     (``skirtor_disc_dust_ratio``'s ``int_disk0 / int_dust``,
        #     "the ratio the polar l_ext proxy needs"), mirroring exactly how
        #     Stage 4 built ``_disc_scaled`` via ``agn_power * _disc_R``.
        #   * fracAGN = 0 (the registry default): there is no R-tie, the disc
        #     in the SED is the bolometric-frame disc debited by
        #     ``(1 - agn_torus_frac)``, and the factor is ``f_cone`` on that
        #     very array.
        # A STATIC branch here (on ``agn_norm``/``agn_torus_block`` alone)
        # applied ``g`` to a rebuilt face-on array in BOTH regimes, so at the
        # default ``agn_ir_frac = 0`` ``sed_agn_polar`` came out 1.58x high
        # and bit-identical across a 2.84x change in the disc it reprocesses.
        # The face-on branch exists only on the CIGALE-tied path, and which branch
        # applies is decided by the traced ``agn_ir_frac > 0``. A concrete value picks
        # one in Python; a traced one selects with ``lax.cond``, so a gradient evaluates
        # only the taken branch (under ``vmap`` both run and the result is selected).
        _polar_params = {k: v for k, v in _atten_params.items() if k != "agn_polar_reference"}

        def _polar_bolometric():
            return polar_dust_reemission_lnu(
                wave,
                _disc_on_budget() * _disc_scalar,
                l_in_wavelength=_disc_budget_wave(),
                agn_polar_reference="bolometric",
                return_absorbed=True,
                **_polar_params,
            )

        if _disc_R_faceon is None:
            L_nu_reemit, _l_absorbed = _polar_bolometric()
        elif isinstance(_agn_fracAGN, jax.core.Tracer):
            L_nu_reemit, _l_absorbed = jax.lax.cond(
                _agn_fracAGN > 0.0, _polar_face_on, _polar_bolometric
            )
        elif float(_agn_fracAGN) > 0.0:
            L_nu_reemit, _l_absorbed = _polar_face_on()
        else:
            L_nu_reemit, _l_absorbed = _polar_bolometric()

        # R59: under the joint and conserving policies the AGN dust budget
        # INCLUDES the polar re-emission -- torus + polar = the budget -- so
        # the AGN dust total is invariant in E(B-V), exactly as CIGALE's is
        # (skirtor2016.py adds the polar blackbody to ``dust`` BEFORE
        # ``norm = 1/int dust``, then splits: ``lumin_dust = agn_power``,
        # ``lumin_torus = agn_power - lumin_polar_dust``). The torus block has
        # already normalized itself to the budget, so the share comes out of
        # it rather than being added on top. ``share`` is < 1 by construction,
        # so no E(B-V) can drive the torus negative.
        #
        # Under 'independent' each component stays on its own luminosity scale
        # -- that is the policy's contract -- so the re-emission is additive
        # and the total grows by the absorbed polar power.
        # Both budgets in the SAME measure. The torus is an L_lambda density
        # and the graybody an L_nu one, and on a finite grid the two
        # quadratures of one spectrum differ by ~1e-6 relative -- enough to
        # leave the "invariant total" drifting at that level. Converting the
        # torus to L_nu first and integrating both over nu makes the split
        # exact by construction.
        if _agn_norm in ("cigale_joint", "conserving"):
            # Both budgets are fixed integrals, never the caller's grid: the torus power
            # (exact on its library axis when it has one, else on the budget grid) and
            # the polar power, the absorbed power the graybody is normalized to.
            _agn_dust_budget = _dust_budget()
            _polar_power = jnp.abs(_l_absorbed)
            _share = _polar_share(_agn_dust_budget, _polar_power)
            _torus_factor = 1.0 - _share
            # Renormalize the graybody from its own absorbed power to the
            # budget share, so torus + polar integrates to _agn_dust_budget.
            # Degenerate case: no polar power at all -- then ``L_nu_reemit``
            # is identically zero and ``_share`` is zero with it, so the
            # rescale is 0/0. Documented value: factor 1.0, which leaves the
            # zero re-emission exactly zero.
            _polar_live = _polar_power > 0.0
            # With an empty torus budget (``torus='none'``) the polar share of the budget is
            # zero at every E(B-V), so the factor is 0 there as well: 1.0 would hand the
            # graybody's own derivative to a component sum that is identically zero.
            L_nu_reemit = L_nu_reemit * jnp.where(
                _polar_live,
                _agn_dust_budget * _share / jnp.where(_polar_live, _polar_power, 1.0),
                jnp.where(_agn_dust_budget > 0.0, 1.0, 0.0),
            )
            # CIGALE adds the polar graybody to the AGN dust BEFORE the unit-integral
            # normalization (skirtor2016.py ``norm = 1/int dust``) and the disc is
            # scaled by that same ``norm``, so on the R-tied path the disc is divided
            # by ``1 + l_ext`` just as the torus is: the torus share ``1 - share`` IS
            # that factor (``budget / (budget + polar)``). Without it the disc kept the
            # whole ``agn_power x R`` while the dust gave up the polar share, and the
            # AGN total grew with E(B-V) instead of staying at ``agn_power``.
            if _disc_R is not None:
                _disc_polar_norm = jnp.where(_agn_fracAGN > 0.0, _torus_factor, 1.0)
                L_lambda_central = L_lambda_central + (_disc_polar_norm - 1.0) * (
                    L_lambda_disc * _disc_mask
                )
                L_lambda_disc = L_lambda_disc * _disc_polar_norm
        else:
            _torus_factor = 1.0
        L_lambda_total = L_lambda_central * factor + L_lambda_torus * _torus_factor
        # The torus before any screen: the polar dust does not screen it.
        _torus_pre_screen = L_lambda_torus * _torus_factor
    else:
        L_nu_reemit = jnp.zeros_like(wave)
        _torus_factor = factor
        _torus_pre_screen = L_lambda_torus
        L_lambda_total = (L_lambda_central + L_lambda_torus) * factor

    L_nu_atten = L_lambda_total * _conv
    L_nu_result = L_nu_atten + L_nu_reemit

    # Public per-sub-block rest-frame SEDs (NAMING_CONTRACT §4b.5):
    # ``sed_agn_disc``, ``sed_agn_torus``, ``sed_agn_polar``, ``sed_agn_lines``
    # (nlr + blr + feii). See :func:`_agn_sed_components`.
    components = (
        _agn_sed_components(
            L_lambda_disc=L_lambda_disc,
            L_lambda_torus=L_lambda_torus,
            L_lambda_lines_aniso=L_lambda_lines_aniso,
            L_lambda_feii=L_lambda_feii,
            L_lambda_lines_iso=L_lambda_lines_iso,
            disc_mask=_disc_mask,
            lines_mask=_lines_mask,
            atten_factor=factor,
            torus_factor=_torus_factor,
            l_nu_conv=_conv,
            L_nu_polar=L_nu_reemit,
        )
        if return_components
        else None
    )
    if _ledger_row:
        # What each piece carries before any mask, screen or attenuation, along this row's
        # sightline (the ledger's intrinsic powers are their row means), and what of it the
        # emitted piece lacks, node by node: the unemitted powers integrate this difference
        # rather than differencing two integrals, which in float32 cancels.
        _disc_raw = _disc_block_lambda * _conv
        _lines_raw = (L_lambda_lines_aniso + L_lambda_feii + L_lambda_lines_iso) * _conv
        components = {
            **components,
            "_disc_block": _disc_raw,
            "_disc_hidden": _disc_raw * _disc_scalar - components["disc"],
            "_lines_raw": _lines_raw,
            "_lines_hidden": _lines_raw - components["lines"],
            "_torus_raw": _torus_pre_screen * _conv,
        }

    # Apply float32 rescaling in log space if reference evaluation was active.
    # Blocks were evaluated at ``_AGN_LBOL_REF``; we rescale the magnitude now
    # in log10 space so the true ``agn_log_lbol`` luminosity is recovered
    # without overflow.
    if _use_ref:
        L_nu_final = rescale(L_nu_result, _log_scale_offset)
        L_2500_final = rescale(L_2500_intrinsic, _log_scale_offset)
        L_4400_final = rescale(L_4400_intrinsic, _log_scale_offset)
        components_final = (
            rescale(components, _log_scale_offset) if components is not None else None
        )
    else:
        L_nu_final = L_nu_result
        L_2500_final = L_2500_intrinsic
        L_4400_final = L_4400_intrinsic
        components_final = components

    # Line-of-sight isotropic-equivalent bolometric luminosity of the direct emission
    # (``log_L_agn_direct_los``): the disc block's own spectrum at the viewing angle, integrated
    # over the budget grid before the screens and energy debits. The offset below
    # restores the tied amplitude. ``composable_agn_l_nu`` then scales it by ``agn_lum_ratio``,
    # like every AGN channel (#3622).
    if return_components:
        components_final = {
            **components_final,
            TORUS_FRAC_APPLIED_KEY: _torus_frac,
            TIE_LOG_LBOL_OFFSET_KEY: (
                _tie_log_offset if _tie_active else jnp.zeros((), dtype=wave.dtype)
            ),
        }

    if return_components and not _ledger_row:
        _los_wave = _los_budget_wave(agn_disc_block == "kubota_done", wave.dtype)
        _direct_lambda = disc_fn(
            _los_wave,
            agn_log_lbol=agn_log_lbol_eval,
            templates=disc_templates,
            **params,
        )
        _direct_power = jnp.abs(jnp.trapezoid(_direct_lambda, _los_wave))
        _log_direct = jnp.log10(jnp.maximum(_direct_power, representable_floor(1e-100)))
        components_final = {
            **components_final,
            DIRECT_LOS_LOG_LUMINOSITY_KEY: _log_direct
            + (_log_scale_offset if _use_ref else 0.0)
            + (_tie_log_offset if _tie_active else 0.0),
        }

    if return_components and return_ledger:
        _w_l = ledger_wave(wave.dtype, block_edges(_selectors))

        def _ledger_eval(mu):
            return compose_l_nu(
                _w_l,
                agn_log_lbol,
                **_selectors,
                template_state=template_state,
                return_components=True,
                strict_keys=False,
                _ledger_row=True,
                _l5100_disc=l5100_disc,
                _tie_log_offset=_tie_log_offset,
                **{**_params_in, "agn_cos_inc": mu},
            )[1]

        # The Type-1/2 sigmoids the sightline quadrature lays panels about: the torus's own
        # (gray mask or screen) and the polar dust's.
        _sigmoids = []
        if agn_torus_block in TORUS_SCREEN_BLOCKS:
            _sigmoids.append(
                jnp.sin(jnp.radians(torus_screen_geometry(agn_torus_block, params)[0]))
            )
        elif agn_torus_block not in _SELF_CONTAINED_TORI:
            _sigmoids.append(
                jnp.sin(jnp.radians(params.get("agn_theta_torus", DEFAULT_AGN_THETA_TORUS)))
            )
        if agn_attenuation_block == "polar_dust":
            _sigmoids.append(jnp.sin(jnp.radians(_atten_params["agn_polar_oa"])))
        _mu_q, _w_q = ledger_sightlines(library_cos_nodes(agn_torus_block), _sigmoids, wave.dtype)
        _cos_obs = jnp.asarray(
            _params_in.get("agn_cos_inc", DEFAULT_AGN_COS_INC), dtype=wave.dtype
        )
        # One row at a time (``lax.map``), not ``vmap``: in pure float32 the batched multicolor
        # disc behind ``smc_prevot`` differs from the unbatched one at 30-173 A by up to 1e8
        # (#3105), a 0.15 dex error in its power; mapped rows match the unbatched evaluation to
        # 5e-7 per node and 2e-8 in power.
        _evals = jax.lax.map(_ledger_eval, jnp.concatenate([_cos_obs[None], _mu_q]))

        def _row_mean(key):
            """log10 of the sphere mean of a row piece's power [dex re erg/s]."""
            return log10_weighted_sum(
                jax.vmap(log10_emitted_bolometric, in_axes=(0, None))(_evals[key][1:], _w_l), _w_q
            )

        # The disc before any obscuration, integrated over all directions: the sphere mean of
        # the disc block's own spectrum (un-reddened, before every screen) over the sightlines,
        # times the runner's debit. Its angular law is linear in cos i (``2 cos i D + H``, or
        # isotropic), so the quadrature is exact for it. A recipe without a disc carries its
        # (debited) share of the accretion power unemitted, as a torus-only template does
        # (NAMING_CONTRACT 4c, "Template tori").
        # The unemitted disc and lines: the sphere mean of the hidden spectra, the same
        # quadrature as the emitted ones, so emitted + unemitted is the intrinsic power.
        _log_disc_unem = None
        if agn_disc_block == "none":
            _log_disc_intr = (
                jnp.asarray(agn_log_lbol) + np.log10(L_SUN_ERG) + log10_magnitude(_disc_scalar)
            )
        else:
            _log_disc_intr = _row_mean("_disc_block") + log10_magnitude(_disc_scalar)
            _log_disc_unem = log10_signed_sphere_mean(_evals["_disc_hidden"][1:], _w_l, _w_q)
            if agn_disc_block == "kubota_done":
                # The K&D disc stops at R_out and does not emit the dissipation beyond it (#3015).
                # That share of the disc's budget is unemitted, and joins the screened light.
                _r_unem = kubota_done_unemitted_fraction(
                    params.get("agn_log_mbh", DEFAULT_AGN_LOG_MBH),
                    agn_log_lbol,
                    params.get("agn_a_spin", DEFAULT_AGN_A_SPIN),
                )
                _log_disc_unem = log10_add(
                    _log_disc_unem,
                    jnp.log10(jnp.maximum(_r_unem, representable_floor(1e-100)))
                    + jnp.asarray(agn_log_lbol)
                    + np.log10(L_SUN_ERG)
                    + log10_magnitude(_disc_torus_share),
                )
        if _tie_accretion is not None:
            # Under the active tie the disc is rebuilt from the library: its unemitted share is
            # the difference from the tie's accretion power.
            _offset = _log_scale_offset if _use_ref else 0.0
            _log_tie_intr = log10_magnitude(_tie_accretion) + _offset
            _log_disc_intr = jnp.where(_agn_fracAGN > 0.0, _log_tie_intr, _log_disc_intr)
            # Active tie: the unemitted share is the tie's intrinsic disc less its emitted disc,
            # the ledger's own difference (the K&D remainder is left out, as ruled). Inactive tie
            # (fracAGN = 0): the disc is the plain one, with its screened and remainder share.
            _tie_emitted = _row_mean("disc")
            _tie_gap = log10_add(_log_tie_intr, _tie_emitted, sign_b=-1.0)
            _log_tie_unem = jnp.where(
                _log_tie_intr > _tie_emitted, _tie_gap, jnp.asarray(-jnp.inf)
            )
            if _log_disc_unem is not None:
                _log_disc_unem = jnp.where(_agn_fracAGN > 0.0, _log_tie_unem, _log_disc_unem)
        _log_lines_intr = _row_mean("_lines_raw") if _has_lines else jnp.asarray(-jnp.inf)
        _log_lines_unem = (
            log10_signed_sphere_mean(_evals["_lines_hidden"][1:], _w_l, _w_q)
            if _has_lines
            else None
        )
        _aniso_fn = TORUS_ANISOTROPY_BLOCKS.get(agn_torus_block)
        _log_aniso = (
            None
            if _aniso_fn is None
            else _aniso_fn(_templates_for("torus", agn_torus_block), wave.dtype, **params)
        )
        if _fritz_tied_flat:
            # Where the tie is on the torus is flat: nothing to divide out (owner 2026-11-13).
            _log_aniso = jnp.where(_agn_fracAGN > 0.0, 0.0, _log_aniso)
        # A foreground attenuation block screens the torus as well; its power before the screen
        # is the torus block's own emission (``polar_dust`` leaves the torus unscreened).
        _log_torus_intr = None
        if agn_attenuation_block not in ("none", "polar_dust") and agn_torus_block != "none":
            _log_torus_intr = log10_emitted_bolometric(_evals["_torus_raw"][0], _w_l) - (
                0.0 if _log_aniso is None else _log_aniso
            )
        _log_power = None
        if agn_torus_block != "none":
            # CIGALE's ``agn_power``: the torus block's power along the sightline, on the fixed
            # budget grid (exact on the library's own axis), before the polar split.
            _log_power = log10_magnitude(_torus_power_on_budget()) + (
                _log_scale_offset if _use_ref else 0.0
            )
        _closed = ledger_policy_closes(**_selectors, agn_norm=_agn_norm)
        _flag = (
            jnp.where(_agn_fracAGN > 0.0, 0.0, 1.0)
            if _closed and _tie_active
            else jnp.asarray(1.0 if _closed else 0.0)
        )
        components_final = {
            **components_final,
            **ledger_from_evaluations(
                _evals,
                _w_l,
                _w_q,
                log_disc_intrinsic=_log_disc_intr,
                log_lines_intrinsic=_log_lines_intr,
                log_disc_unemitted=_log_disc_unem,
                log_lines_unemitted=_log_lines_unem,
                log_torus_intrinsic=_log_torus_intr,
                log_torus_anisotropy=_log_aniso,
                log_power=_log_power,
                closed=_flag,
                # The flag is 1 only where the pieces add up to the accretion power, not only
                # where the recipe's policy says they should.
                log_budget=jnp.asarray(agn_log_lbol) + np.log10(L_SUN_ERG),
            ),
        }

    # Return with optional L_2500_intrinsic/L_4400_intrinsic and per-sub-block
    # components tuples.
    if return_l2500 and return_components:
        return (L_nu_final, L_2500_final, L_4400_final, components_final)
    elif return_l2500:
        return (L_nu_final, L_2500_final, L_4400_final)
    elif return_components:
        return (L_nu_final, components_final)
    else:
        return L_nu_final


def _scale_components(components: dict, agn_lum_ratio: Array | float) -> dict:
    """Scale every SED sub-block and ledger power by ``agn_lum_ratio``.

    The ledger's ``log_L_agn_*`` powers are shifted by ``log10(agn_lum_ratio)`` and their
    ``L_agn_*_lsun`` siblings multiplied by it, so they stay the integrals of the scaled SED.
    ``log_L_agn_direct_los`` is shifted too, since the ratio scales every AGN channel (#3622).
    The ``agn_ledger_closed`` flag, the applied torus fraction and the tie's ``agn_log_lbol``
    offset are not scaled.
    """
    log_ratio = log10_magnitude(jnp.asarray(agn_lum_ratio))
    scaled = {}
    for k, v in components.items():
        if k in (
            LEDGER_CLOSED_KEY,
            TORUS_FRAC_APPLIED_KEY,
            TIE_LOG_LBOL_OFFSET_KEY,
        ):
            scaled[k] = v
        elif k.startswith("log_L_agn_"):
            scaled[k] = v + log_ratio
        else:
            scaled[k] = agn_lum_ratio * v
    return scaled


def composable_agn_l_nu(
    wavelength: Array,
    agn_log_lbol: float = DEFAULT_AGN_LOG_LBOL,
    agn_lum_ratio: float = DEFAULT_AGN_LUM_RATIO,
    agn_disc_block: str = "none",
    agn_nlr_block: str = "none",
    agn_blr_block: str = "none",
    agn_feii_block: str = "none",
    agn_torus_block: str = "none",
    agn_attenuation_block: str = "none",
    template_state: dict | None = None,
    return_l2500: bool = False,
    return_components: bool = False,
    torus_below_index: BelowLibraryIndex | None = None,
    return_ledger: bool = False,
    strict_keys: bool = True,
    **params,
) -> Array | tuple[Array, float]:
    r"""AGN_MODELS["composable"] entry point: ``L_ν`` in erg/s/Hz.

    Thin wrapper around :func:`compose_l_nu` matching the AGN_MODELS
    registry signature::

        fn(wavelength, agn_log_lbol, agn_lum_ratio, **kwargs) -> L_nu

    Parameters
    ----------
    wavelength : array_like, shape (n_wave,)
        Rest-frame wavelength [Å].
    agn_log_lbol : float, optional
        :math:`\log_{10}(L_{\rm bol}/L_\odot)`. Defaults to the declared
        ``agn_log_lbol`` default.
    agn_lum_ratio : float, optional
        Overall AGN fraction scaling [dimensionless]. Default ``1.0``.
    agn_disc_block, agn_nlr_block, agn_blr_block, agn_feii_block, \
agn_torus_block, agn_attenuation_block : str, optional
        Per-stage block selectors. Default ``"none"`` for every stage
        (a no-op pipeline; users **must** opt in by name).
    return_l2500 : bool, optional
        When True, return ``(L_nu, L_2500_intrinsic, L_4400_intrinsic)``
        tuple. When False (default), return only ``L_nu`` for backward
        compatibility. Default: False.
    return_components : bool, optional
        When True, additionally return a ``components`` dict (see
        :func:`compose_l_nu`) as the last element of the returned tuple,
        with every entry scaled by ``agn_lum_ratio`` (matching ``L_nu``), the scalar
        ``log_L_agn_direct_los`` included; the torus fraction applied and the tie's
        ``agn_log_lbol`` offset are not scaled. Default: False.
    torus_below_index : BelowLibraryIndex, optional
        See :func:`compose_l_nu`.
    return_ledger : bool, optional
        With ``return_components``, add the energy ledger to it (see :func:`compose_l_nu`);
        its powers are scaled by ``agn_lum_ratio`` like the SEDs. Default: False.
    strict_keys : bool, optional
        Refuse a keyword no selected block reads (see :func:`compose_l_nu`). Default True. The
        AGN component, the registry entry and the presets pass the full declared ``agn_*``
        superset and so pass ``False``; the grammar refuses an unread key there (#2994).
    **params
        Per-impl free parameters forwarded to every block.

    Returns
    -------
    L_nu : ndarray, shape (n_wave,)
        Total AGN :math:`L_\nu` [erg/s/Hz], scaled by ``agn_lum_ratio``.
    L_2500_intrinsic : float, optional
        When ``return_l2500=True``, the un-reddened intrinsic disc
        monochromatic luminosity at 2500 Å [erg/s/Hz]. NOT scaled by
        ``agn_lum_ratio`` here; the AGN component applies the ratio before it
        publishes the anchor (#3622). Returned as second element of tuple when enabled.
    L_4400_intrinsic : float, optional
        When ``return_l2500=True``, the un-reddened intrinsic disc
        monochromatic luminosity at 4400 Å [erg/s/Hz]. NOT scaled by
        ``agn_lum_ratio`` here; the AGN component applies the ratio before it
        publishes the anchor (#3622). Returned as third element of tuple when enabled.
    components : dict, optional
        When ``return_components=True``, ``{"disc", "torus", "lines",
        "polar"}`` -> ndarray, each scaled by ``agn_lum_ratio``. Returned as
        the last element of the tuple.

    Notes
    -----
    JIT-compatible (block selectors are static). Validation runs once at
    Python entry, so the JIT cache picks up changes only on selector
    changes (which trigger a recompile anyway).

    The returned ``L_2500_intrinsic`` and ``L_4400_intrinsic`` (when
    ``return_l2500=True``) are NOT scaled by ``agn_lum_ratio`` here. The AGN
    component multiplies them by the ratio before X-ray and radio read them,
    so one ratio scales every channel (#3622).
    """
    # Recipe validation runs at *construction* time (Parameters.__init__ and
    # Recipe.__post_init__), where selectors and params are concrete Python
    # values. It must NOT run here: composable_agn_l_nu is called inside the
    # jitted forward pass, so any param-value inspection (Rule 7 reads
    # agn_polar_ebv) would hit a JAX tracer and raise ConcretizationTypeError.
    # See validate_block_recipe's docstring ("runs at composition time, not
    # under JIT").
    result = compose_l_nu(
        wavelength,
        agn_log_lbol=agn_log_lbol,
        agn_disc_block=agn_disc_block,
        agn_nlr_block=agn_nlr_block,
        agn_blr_block=agn_blr_block,
        agn_feii_block=agn_feii_block,
        agn_torus_block=agn_torus_block,
        agn_attenuation_block=agn_attenuation_block,
        template_state=template_state,
        return_l2500=return_l2500,
        return_components=return_components,
        torus_below_index=torus_below_index,
        return_ledger=return_ledger,
        strict_keys=strict_keys,
        **params,
    )
    if return_l2500 and return_components:
        L_nu, L_2500_intrinsic, L_4400_intrinsic, components = result
        components = _scale_components(components, agn_lum_ratio)
        return (agn_lum_ratio * L_nu, L_2500_intrinsic, L_4400_intrinsic, components)
    elif return_l2500:
        L_nu, L_2500_intrinsic, L_4400_intrinsic = result
        return (agn_lum_ratio * L_nu, L_2500_intrinsic, L_4400_intrinsic)
    elif return_components:
        L_nu, components = result
        components = _scale_components(components, agn_lum_ratio)
        return (agn_lum_ratio * L_nu, components)
    else:
        return agn_lum_ratio * result

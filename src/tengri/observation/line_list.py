# SPDX-License-Identifier: BSD-3-Clause
"""Emission line catalog for spectroscopic fitting.

Provides a comprehensive registry of emission lines with wavelengths, species
identifiers, doublet relationships, and line classifications. The catalog
determines the static array shapes for the design matrix and amplitude vectors
used in emission line marginalization.

The default catalog includes ~50 optical/NIR lines (the FastSpecFit DESI set plus the
high-order Balmer lines, He I 3889 and [Ne III] 3968),
with the option to load all ~166 lines from CLOUDY grids for comprehensive
UV-to-IR coverage.

References
----------

- Moustakas+2023: FastSpecFit line list (DESI standard)
- Byler+2017: CLOUDY-FSPS nebular emission line predictions
- Storey & Zeippen 2000: [OIII] transition probabilities
- NIST Atomic Spectra Database: doublet ratios

"""

from __future__ import annotations

import dataclasses
import numbers
import re
from collections.abc import Mapping, Sequence

import jax.numpy as jnp
import numpy as np

from tengri._cache_keys import KeyPolicy, content, derive_key
from tengri.utils.physics_constants import C_AA
from tengri.utils.strings import closest

# ── Doublet ratio constants (primary / secondary) ─────────────────
# key: (primary_name, secondary_name), value: flux ratio primary/secondary

_DOUBLET_RATIOS: dict[tuple[str, str], float] = {
    ("OIII_5007", "OIII_4959"): 2.98,  # [OIII], fixed by transition probabilities
    ("NII_6584", "NII_6548"): 2.94,  # [NII], fixed by transition probabilities
    ("NeV_3426", "NeV_3346"): 1.3,  # [NeV], from transition probabilities
    ("MgII_2803", "MgII_2796"): 1.0,  # MgII, optically thick limit
    ("SIII_9532", "SIII_9069"): 2.47,  # [SIII], fixed by transition probabilities
    # [OII] 3726/3729 and [OII] 7320/7330 are electron-density diagnostics;
    # their ratios are NOT fixed by atomic physics and must never be constrained.
    # [SII] 6717/6731 is similarly density-sensitive and is also left unconstrained.
}

# ── Default ~50 line catalog (rest-frame vacuum wavelengths in Angstrom)
# Tuple layout: (name, wavelength_angstrom, species, is_balmer, is_broad_candidate,
#                is_strong, plot_group)
# is_strong and plot_group match FastSpecFit emlines.ecsv (Moustakas+2023).

_CATALOG_LINES: list[tuple[str, float, str, bool, bool, bool, str]] = [
    # UV lines (1200-3000 Å)
    ("Lya", 1215.67, "H1", False, False, True, "lya_nv"),
    ("NV_1240", 1240.81, "N5", False, False, True, "lya_nv"),
    ("OI_1304", 1304.35, "O1", False, False, False, "oi_1304"),
    ("SiIV_1396", 1396.76, "Si4", False, False, False, "siliv_1396"),
    ("CIV_1549", 1549.48, "C4", False, True, True, "civ_1549_heii_1640"),
    ("HeII_1640", 1640.42, "He2", False, False, False, "civ_1549_heii_1640"),
    ("AlIII_1857", 1857.40, "Al3", False, False, False, "aliii_1857_siliii_1892_ciii_1908"),
    ("SiIII_1892", 1892.03, "Si3", False, False, True, "aliii_1857_siliii_1892_ciii_1908"),
    ("CIII_1908", 1908.73, "C3", False, True, True, "aliii_1857_siliii_1892_ciii_1908"),
    # constrained secondary of MgII_2803
    ("MgII_2796", 2796.35, "Mg2", False, False, True, "mgii_2796_2803"),
    ("MgII_2803", 2803.53, "Mg2", False, False, True, "mgii_2796_2803"),
    ("NeV_3346", 3346.79, "Ne5", False, False, False, "nev_3346"),
    ("NeV_3426", 3426.85, "Ne5", False, False, False, "nev_3426"),
    # Resolved UV components (rows in _RESOLVED_UV below). The C IV, O III], Si III] and
    # C III] wavelengths are the Cue line catalog's (Cloudy labels, vacuum); N V, Si IV,
    # N IV] and N III] are NIST ASD 5.12 vacuum wavelengths rounded to 0.01 A (observed
    # for N V and Si IV, Ritz for the intercombination multiplets, which have no observed
    # entry). Lya, HeII_1640, SiIII_1892 and CIII_1908 (the 1908.73 A component) above
    # serve both views.
    ("NV_1239", 1238.80, "N5", False, False, True, "lya_nv"),
    ("NV_1243", 1242.80, "N5", False, False, True, "lya_nv"),
    ("SiIV_1394", 1393.76, "Si4", False, False, False, "siliv_1396"),
    ("SiIV_1403", 1402.77, "Si4", False, False, False, "siliv_1396"),
    ("NIV_1483", 1483.32, "N4", False, False, False, "niv_1486"),
    ("NIV_1486", 1486.50, "N4", False, False, True, "niv_1486"),
    ("CIV_1548", 1548.19, "C4", False, True, True, "civ_1549_heii_1640"),
    ("CIV_1551", 1550.77, "C4", False, True, True, "civ_1549_heii_1640"),
    ("OIII_1661", 1660.81, "O3", False, False, False, "oiii_1663"),
    ("OIII_1666", 1666.15, "O3", False, False, True, "oiii_1663"),
    ("NIII_1747", 1746.82, "N3", False, False, False, "niii_1750"),
    ("NIII_1749", 1748.65, "N3", False, False, False, "niii_1750"),
    ("NIII_1750", 1749.67, "N3", False, False, True, "niii_1750"),
    ("NIII_1752", 1752.16, "N3", False, False, False, "niii_1750"),
    ("NIII_1754", 1754.00, "N3", False, False, False, "niii_1750"),
    ("SiIII_1883", 1882.71, "Si3", False, False, False, "aliii_1857_siliii_1892_ciii_1908"),
    ("CIII_1907", 1906.68, "C3", False, True, True, "aliii_1857_siliii_1892_ciii_1908"),
    # Optical lines (3700-6800 Å)
    ("H14", 3723.00, "H1", True, False, False, "balmer_high_order"),
    ("OII_3726", 3727.09, "O2", False, False, True, "oii_3726_29"),
    ("OII_3729", 3729.88, "O2", False, False, True, "oii_3726_29"),
    # High-order Balmer lines. Hydrogen: vacuum Ritz wavelengths 1e8 / (E_n - E_2) from the
    # NIST ASD H I energy levels (fetched 2026-10-31), tabulated in
    # components/nebular/_balmer_series.py; they agree with Cue's catalog to 0.004 A for
    # H8-H10. Plot group 'balmer_high_order' holds H9-H14.
    ("H13", 3735.43, "H1", True, False, False, "balmer_high_order"),
    ("H12", 3751.22, "H1", True, False, False, "balmer_high_order"),
    ("H11", 3771.70, "H1", True, False, False, "balmer_high_order"),
    ("H10", 3798.98, "H1", True, False, False, "balmer_high_order"),
    ("H9", 3836.47, "H1", True, False, False, "balmer_high_order"),
    ("NeIII_3869", 3869.86, "Ne3", False, False, False, "neiii_3869_h6"),
    # HeI_3889 (3889.74 A, Cue catalog line, Cloudy label in vacuum) and H8 (3890.15 A, NIST
    # Ritz) lie 0.41 A apart: a blend candidate at DESI resolution, left unconstrained.
    ("HeI_3889", 3889.74, "He1", False, False, False, "hei_3889_h8"),
    ("H8", 3890.15, "H1", True, False, False, "hei_3889_h8"),
    # [Ne III] 3968.59 A: Cue catalog line (Cloudy label, vacuum); 2.6 A blueward of Hepsilon.
    ("NeIII_3968", 3968.59, "Ne3", False, False, False, "hepsilon"),
    ("Hepsilon", 3971.20, "H1", True, True, False, "hepsilon"),
    ("Hdelta", 4102.89, "H1", True, True, False, "hdelta"),
    ("Hgamma", 4341.68, "H1", True, True, True, "hgamma_oiii_4363"),
    ("OIII_4363", 4364.44, "O3", False, False, False, "hgamma_oiii_4363"),
    ("HeI_4471", 4472.74, "He1", False, False, False, "hei_4471"),
    ("HeII_4686", 4687.02, "He2", False, False, False, "heii_4686"),
    ("Hbeta", 4862.68, "H1", True, True, True, "hbeta"),
    ("OIII_4959", 4960.30, "O3", False, False, True, "oiii_doublet"),
    ("OIII_5007", 5008.24, "O3", False, False, True, "oiii_doublet"),
    ("NII_5755", 5756.19, "N2", False, False, False, "nii_5755"),
    ("HeI_5876", 5877.25, "He1", False, False, False, "hei_5876"),
    ("OI_6300", 6302.05, "O1", False, False, False, "oi_6300_siii_6312"),
    ("SIII_6312", 6313.81, "S3", False, False, False, "oi_6300_siii_6312"),
    ("NII_6548", 6549.86, "N2", False, False, True, "halpha_nii_6548_48"),
    ("Halpha", 6564.61, "H1", True, True, True, "halpha_nii_6548_48"),
    ("NII_6584", 6585.28, "N2", False, False, True, "halpha_nii_6548_48"),
    # SII 6717/6731 intentionally unconstrained: ratio is density-sensitive
    ("SII_6717", 6718.29, "S2", False, False, True, "sii_6716_31"),
    ("SII_6731", 6732.67, "S2", False, False, True, "sii_6716_31"),
    # Near-IR lines (7000-10000 Å)
    ("ArIII_7135", 7137.80, "Ar3", False, False, False, "ariii_7135_oii_7320_30"),
    ("OII_7320", 7321.47, "O2", False, False, False, "ariii_7135_oii_7320_30"),
    ("OII_7330", 7332.21, "O2", False, False, False, "ariii_7135_oii_7320_30"),
    ("SIII_9069", 9071.10, "S3", False, False, False, "siii_9069"),
    ("SIII_9532", 9533.23, "S3", False, False, False, "siii_9532"),
]

# ── Infrared lines (rest-frame vacuum wavelengths in Angstrom)
# Same tuple layout as _CATALOG_LINES. The wavelength is derived from the published
# source: H2 is tabulated in um, CO and the fine-structure lines as frequencies, and
# lambda = c / nu with the exact c. NIST ASD prints [N II] 205 and 122 um as 2053000 and
# 1218000 A (180 and 240 km/s off the LAMDA frequencies) and [O I] 63 um as 631852 A
# (7 km/s off), so it is not used for these lines.

#: H2 pure-rotational S(J) lines [um]: Roueff et al. 2019, A&A 630, A58, Table 2.
_H2_UM: dict[str, float] = {
    "H2_S0": 28.218843793,
    "H2_S1": 17.034845756,
    "H2_S2": 12.278611991,
    "H2_S3": 9.664910918,
    "H2_S4": 8.025041036,
    "H2_S5": 6.909508549,
    "H2_S6": 6.108563840,
    "H2_S7": 5.511183259,
}

#: Rest frequencies [GHz] with species code and plot group. CO: CDMS entry 28503. Atoms:
#: Leiden LAMDA files catom, oatom, c+, n+ and o++.
_FREQ_GHZ: dict[str, tuple[float, str, str]] = {
    "CO_1_0": (115.2712018, "CO", "co_ladder"),
    "CO_2_1": (230.5380000, "CO", "co_ladder"),
    "CO_3_2": (345.7959899, "CO", "co_ladder"),
    "CO_4_3": (461.0407682, "CO", "co_ladder"),
    "CO_5_4": (576.2679305, "CO", "co_ladder"),
    "CO_6_5": (691.4730763, "CO", "co_ladder"),
    "CO_7_6": (806.6518060, "CO", "co_ladder"),
    "CO_8_7": (921.7997000, "CO", "co_ladder"),
    "CO_9_8": (1036.9123930, "CO", "co_ladder"),
    "CO_10_9": (1151.9854520, "CO", "co_ladder"),
    "CO_11_10": (1267.0144860, "CO", "co_ladder"),
    "CO_12_11": (1381.9951050, "CO", "co_ladder"),
    "CO_13_12": (1496.9229090, "CO", "co_ladder"),
    "CI_609": (492.160651, "C1", "fir_fine_structure"),
    "CI_370": (809.34197, "C1", "fir_fine_structure"),
    "CII_158": (1900.5369, "C2", "fir_fine_structure"),
    "OI_145": (2060.06909, "O1", "fir_fine_structure"),
    "OI_63": (4744.77749, "O1", "fir_fine_structure"),
    "NII_205": (1461.1338, "N2", "fir_fine_structure"),
    "NII_122": (2459.374, "N2", "fir_fine_structure"),
    "OIII_88": (3393.01, "O3", "fir_fine_structure"),
    "OIII_52": (5785.88, "O3", "fir_fine_structure"),
}

_IR_LINES: list[tuple[str, float, str, bool, bool, bool, str]] = [
    *(
        (name, um * 1.0e4, "H2", False, False, False, "h2_rotational")
        for name, um in _H2_UM.items()
    ),
    *(
        (name, C_AA / (ghz * 1.0e9), species, False, False, False, group)
        for name, (ghz, species, group) in _FREQ_GHZ.items()
    ),
]

#: Rest-frame vacuum wavelength [Angstrom] of every named line, optical and infrared.
#: The one lookup behind ``LineFluxData``, ``LineRatioData`` and ``LineList.from_names``.
_NAME_TO_WAVELENGTH: dict[str, float] = {t[0]: t[1] for t in (*_CATALOG_LINES, *_IR_LINES)}


def _line_wavelength(name: str) -> float:
    """Rest-frame vacuum wavelength [Angstrom] of a named line; ``ValueError`` if unknown."""
    try:
        return _NAME_TO_WAVELENGTH[name]
    except KeyError:
        close = closest(name, _NAME_TO_WAVELENGTH)
        hint = (
            f"Did you mean {close!r}?"
            if close is not None
            else f"Available: {sorted(_NAME_TO_WAVELENGTH)}"
        )
        raise ValueError(f"Unknown line name {name!r}. {hint}") from None


#: Rows of the resolved ultraviolet view (``LineList.default_uv``), the components of
#: N V, Si IV, N IV], C IV, O III], N III], Si III] and C III] with the single lines
#: between them. Rows named here and absent from the blended view are left out of
#: ``LineList.default_optical``, which keeps one entry per blend.
_RESOLVED_UV: frozenset[str] = frozenset(
    {
        "Lya",
        "NV_1239",
        "NV_1243",
        "SiIV_1394",
        "SiIV_1403",
        "NIV_1483",
        "NIV_1486",
        "CIV_1548",
        "CIV_1551",
        "HeII_1640",
        "OIII_1661",
        "OIII_1666",
        "NIII_1747",
        "NIII_1749",
        "NIII_1750",
        "NIII_1752",
        "NIII_1754",
        "SiIII_1883",
        "SiIII_1892",
        "CIII_1907",
        "CIII_1908",
    }
)

#: Blended UV rows of the default view, at the doublet centroid, whose components are in
#: ``_RESOLVED_UV``. The default view's C III] row is the 1908.73 A component itself.
_BLENDED_UV: frozenset[str] = frozenset({"NV_1240", "SiIV_1396", "CIV_1549"})

#: Far-infrared fine-structure lines that photodissociation regions (PDRs) emit as well as
#: ionized gas, with vacuum wavelengths [Angstrom]. The first five are from measured rest
#: frequencies (Leiden LAMDA atomic files); [Si II] 35 um is from NIST ASD.
PDR_SENSITIVE_LINES: dict[str, float] = {
    "CII_158": 1577409.30,
    "OI_63": 631836.71,
    "OI_145": 1455254.55,
    "CI_370": 3704150.64,
    "CI_609": 6091353.67,
    "SiII_35": 348140.0,
}


def blend_span(name: str) -> tuple[float, float] | None:
    """Wavelength span [Angstrom] of the resolved components of a blended catalog row.

    Returns ``None`` for a row that is not a blend. The catalog marks a blend by name
    (``_BLENDED_UV``); its components are the resolved rows of the same species.
    """
    if name not in _BLENDED_UV:
        return None
    species = next(t[2] for t in _CATALOG_LINES if t[0] == name)
    waves = [t[1] for t in _CATALOG_LINES if t[2] == species and t[0] in _RESOLVED_ONLY]
    return min(waves), max(waves)


#: Components that exist only in the resolved view.
_RESOLVED_ONLY: frozenset[str] = _RESOLVED_UV - {"Lya", "HeII_1640", "SiIII_1892", "CIII_1908"}

# ── 13-line catalog matching eline_marginalization.py
# Same wavelengths and insertion order as DEFAULT_LINE_WAVELENGTHS there.

_DEFAULT_13_LINES: list[tuple[str, float, str, bool, bool, bool, str]] = [
    ("Lya", 1215.67, "H1", False, False, True, "lya_nv"),
    ("Hdelta", 4102.89, "H1", True, True, False, "hdelta"),
    ("Hgamma", 4341.68, "H1", True, True, True, "hgamma_oiii_4363"),
    ("Hbeta", 4862.68, "H1", True, True, True, "hbeta"),
    ("OIII_4959", 4960.30, "O3", False, False, True, "oiii_doublet"),
    ("OIII_5007", 5008.24, "O3", False, False, True, "oiii_doublet"),
    ("Halpha", 6564.61, "H1", True, True, True, "halpha_nii_6548_48"),
    ("NII_6548", 6549.86, "N2", False, False, True, "halpha_nii_6548_48"),
    ("NII_6584", 6585.28, "N2", False, False, True, "halpha_nii_6548_48"),
    ("OII_3726", 3727.09, "O2", False, False, True, "oii_3726_29"),
    ("OII_3729", 3729.88, "O2", False, False, True, "oii_3726_29"),
    ("SII_6717", 6718.29, "S2", False, False, True, "sii_6716_31"),
    ("SII_6731", 6732.67, "S2", False, False, True, "sii_6716_31"),
]


# ── Data structures ───────────────────────────────────────────────


@dataclasses.dataclass(frozen=True)
class DoubletConstraint:
    """Constraint linking a secondary line's flux to a primary line.

    Parameters
    ----------
    primary_idx : int
        Index of the primary (brighter) line in the catalog.
    secondary_idx : int
        Index of the secondary (fainter) line in the catalog.
    ratio : float
        Flux ratio primary/secondary, so flux_secondary = flux_primary / ratio.

    """

    primary_idx: int
    secondary_idx: int
    ratio: float

    def cache_key(self) -> tuple:
        """Return a hashable cache key for this doublet constraint.

        Returns
        -------
        tuple
            Cache key derived from primary/secondary indices and flux ratio.

        Notes
        -----
        All fields are included by content as they define the amplitude relationship.
        """
        return derive_key(self, _DOUBLET_CONSTRAINT_CACHE_KEY_POLICY)


@dataclasses.dataclass(frozen=True)
class LineList:
    """Immutable registry of emission lines for spectroscopic fitting.

    Parameters
    ----------
    names : tuple[str, ...]
        Line identifiers (e.g. ``"Halpha"``, ``"OIII_5007"``).
    wavelengths : jnp.ndarray
        Rest-frame vacuum wavelengths in Angstrom, shape ``(n_lines,)``.
    species : tuple[str, ...]
        Chemical species codes matching CLOUDY convention (e.g. ``"H1"``,
        ``"O3"``, ``"N2"``).
    doublets : tuple[DoubletConstraint, ...]
        Doublet flux-ratio constraints between paired lines.
    is_balmer : tuple[bool, ...]
        True for hydrogen Balmer/Lyman series lines.
    is_broad_candidate : tuple[bool, ...]
        True for lines that can carry a broad AGN component.
    is_strong : tuple[bool, ...]
        True for lines reliably detected in DESI spectra. Matches the
        ``isstrong`` column in FastSpecFit ``emlines.ecsv`` [1]_.
    plot_group : tuple[str, ...]
        QA plot group label. Lines sharing a group are displayed together in
        diagnostic panels. Matches the ``plotgroup`` column in FastSpecFit
        ``emlines.ecsv`` [1]_ (e.g. ``"halpha_nii_6548_48"``,
        ``"oiii_doublet"``).

    Returns
    -------
    LineList
        Immutable line catalog instance.

    Attributes
    ----------
    names : tuple[str, ...]
        Line identifiers.
    wavelengths : ndarray, shape (n_lines,)
        Rest-frame vacuum wavelengths [Angstrom].
    species : tuple[str, ...]
        CLOUDY species codes.
    doublets : tuple[DoubletConstraint, ...]
        Doublet constraints.
    is_balmer : tuple[bool, ...]
        Balmer/Lyman series flags.
    is_broad_candidate : tuple[bool, ...]
        Broad component candidate flags.
    is_strong : tuple[bool, ...]
        Strong line detection flags (DESI context).
    plot_group : tuple[str, ...]
        QA plot group labels.

    Notes
    -----
    **Immutable container**: A frozen dataclass. All fields are read-only.

    **Wavelength convention**: All wavelengths are vacuum (not air) and
    rest-frame (not observed-frame).

    References
    ----------
    .. [1] Moustakas, J., Scholte, D., Dey, B., Khederlarian, A., 2023,
           "FastSpecFit: Fast spectral synthesis and emission-line fitting
           of DESI spectra", Astrophysics Source Code Library,
           record ascl:2308.005.
           https://ui.adsabs.harvard.edu/abs/2023ascl.soft08005M

    Examples
    --------
    Build the default DESI-like catalog and select BPT lines::

        cat = LineList.default_optical()
        bpt = cat.select(names=["Halpha", "Hbeta", "OIII_5007", "NII_6584"])
        C = bpt.build_constraint_matrix()  # (n_lines, n_independent)

    Inspect strong-line detections::

        strong_names = [n for n, s in zip(cat.names, cat.is_strong) if s]
        # ['Lya', 'NV_1240', 'CIV_1549', ...]

    Find lines in the Halpha+NII panel::

        panel = [n for n, g in zip(cat.names, cat.plot_group) if g == "halpha_nii_6548_48"]
        # ['NII_6548', 'Halpha', 'NII_6584']

    Use a custom wavelength subset from a line-finding step::

        detected = cat.select(wavelengths=[6564.61, 4862.68, 5008.24])

    """

    names: tuple[str, ...]
    wavelengths: jnp.ndarray = dataclasses.field(hash=False)
    species: tuple[str, ...]
    doublets: tuple[DoubletConstraint, ...]
    is_balmer: tuple[bool, ...]
    is_broad_candidate: tuple[bool, ...]
    is_strong: tuple[bool, ...]
    plot_group: tuple[str, ...]
    #: Kinematic group of each line; ``()`` puts every line in the default group ``""``.
    kinematic_group: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.kinematic_group and len(self.kinematic_group) != len(self.names):
            raise ValueError(
                f"kinematic_group has {len(self.kinematic_group)} entries for "
                f"{len(self.names)} lines; give one group name per line or leave it empty."
            )

    def cache_key(self) -> tuple:
        """Return a hashable cache key for this line catalog.

        Returns
        -------
        tuple
            Cache key derived from all catalog fields.
        """
        return derive_key(self, _LINE_LIST_CACHE_KEY_POLICY)

    # ── Properties ────────────────────────────────────────────────

    @property
    def n_lines(self) -> int:
        r"""Total number of lines in the catalog.

        Returns
        -------
        int
            Number of emission lines.

        Notes
        -----
        Computed from the length of the ``names`` tuple. Constant for
        the lifetime of the object (immutable).

        """
        return len(self.names)

    @property
    def line_groups(self) -> tuple[str, ...]:
        """Kinematic group name of each line; ``""`` is the default group."""
        return self.kinematic_group if self.kinematic_group else ("",) * self.n_lines

    @property
    def kinematic_groups(self) -> tuple[str, ...]:
        """Distinct kinematic group names, in order of first appearance."""
        return tuple(dict.fromkeys(self.line_groups))

    @property
    def group_index(self) -> np.ndarray:
        """Index into :attr:`kinematic_groups` of each line, shape ``(n_lines,)``."""
        order = {name: i for i, name in enumerate(self.kinematic_groups)}
        return np.array([order[g] for g in self.line_groups], dtype=int)

    @property
    def n_independent(self) -> int:
        r"""Number of independent amplitude parameters after doublet constraints.

        Returns
        -------
        int
            Number of independent parameters (total lines minus doublet secondaries).

        Notes
        -----
        Computed as ``n_lines - len(doublets)``, since each doublet constraint
        removes one degree of freedom.

        """
        return self.n_lines - len(self.doublets)

    @property
    def independent_wavelengths(self) -> jnp.ndarray:
        r"""Wavelengths of the independent (non-constrained) amplitude parameters.

        After applying doublet constraints, the design matrix has
        ``n_independent`` columns, one per independent amplitude. This property
        returns the wavelength of each independent parameter's primary line,
        in column order matching ``build_constraint_matrix()``.

        Returns
        -------
        ndarray, shape (n_independent,)
            Rest-frame vacuum wavelengths in Angstrom for independent amplitude columns.

        Notes
        -----
        The returned wavelengths correspond to the columns of the constraint matrix
        returned by :func:`build_constraint_matrix`. Column order is the same as
        the order of non-constrained lines in the original catalog.

        """
        secondary_indices = {dc.secondary_idx for dc in self.doublets}
        kept = [i for i in range(self.n_lines) if i not in secondary_indices]
        return self.wavelengths[jnp.array(kept)]

    # ── Factory methods ───────────────────────────────────────────

    @classmethod
    def default_optical(cls) -> LineList:
        r"""FastSpecFit-equivalent ~50-line catalog for optical/NIR spectroscopy.

        Returns
        -------
        LineList
            Catalog of ~50 lines sorted by wavelength [Angstrom] with
            doublet constraints auto-detected.

        Notes
        -----
        Not JIT-compatible.

        Includes UV lines (1200–3000 Å), optical (3700–6800 Å), and
        near-infrared lines (7000–10000 Å). Line properties and doublet
        constraints follow the FastSpecFit standard (Moustakas et al. 2023).

        """
        lines = sorted(
            (t for t in _CATALOG_LINES if t[0] not in _RESOLVED_ONLY), key=lambda t: t[1]
        )
        return cls._from_line_tuples(lines)

    @classmethod
    def default_13(cls) -> LineList:
        r"""13-line emission-line catalog.

        Insertion order is preserved for index-based lookups.

        Returns
        -------
        LineList
            13-line catalog with doublet constraints where applicable.

        Notes
        -----
        Not JIT-compatible.

        Includes Lyman alpha, Balmer series, key optical lines, and commonly
        detected forbidden lines. Suitable for quick analyses where a compact
        line set is preferred over the full optical catalog.

        """
        return cls._from_line_tuples(_DEFAULT_13_LINES)

    @classmethod
    def from_cloudy_grid(cls, filepath: str) -> LineList:
        r"""Load all lines from a CLOUDY HDF5 grid file.

        Reads ``lines/names`` and ``lines/wavelength`` datasets, parses
        species from CLOUDY naming conventions, and auto-detects doublets
        by species + wavelength proximity (< 20 Angstrom).

        Parameters
        ----------
        filepath : str
            Path to the CLOUDY HDF5 grid file containing ``lines/names`` and
            ``lines/wavelength`` datasets.

        Returns
        -------
        LineList
            Catalog populated from the CLOUDY grid, sorted by wavelength
            [Angstrom]. Doublet constraints are auto-detected by species
            and proximity.

        Raises
        ------
        ImportError
            If ``h5py`` is not installed.
        OSError
            If the file cannot be opened or read.
        KeyError
            If required datasets (``lines/names``, ``lines/wavelength``) are missing.

        Notes
        -----
        Not JIT-compatible.

        Parses CLOUDY species names (e.g., ``"H  1"``, ``"O  3"``) into
        compact codes (``"H1"``, ``"O3"``). Doublet detection requires
        same species and wavelength separation < 20 Å.

        """
        try:
            import h5py
        except ImportError as exc:
            raise ImportError(
                "h5py is required to load CLOUDY grid files. Install with: pip install h5py"
            ) from exc

        with h5py.File(filepath, "r") as f:
            raw_names = [n.decode() if isinstance(n, bytes) else n for n in f["lines/names"][:]]
            raw_waves = f["lines/wavelength"][:]

        # Sort by wavelength
        order = sorted(range(len(raw_names)), key=lambda i: raw_waves[i])
        sorted_names = [raw_names[i] for i in order]
        sorted_waves = [raw_waves[i] for i in order]

        parsed_species = [_parse_cloudy_species(n) for n in sorted_names]

        names_tuple = tuple(sorted_names)
        species_tuple = tuple(parsed_species)
        waves_arr = jnp.array(sorted_waves)

        # Detect doublets by species + wavelength proximity (< 20 Å apart)
        doublets = _detect_doublets_by_proximity(
            names_tuple, sorted_waves, species_tuple, proximity_angstrom=20.0
        )

        is_balmer = tuple(_is_balmer_line(nm, sp) for nm, sp in zip(names_tuple, species_tuple))
        is_broad = tuple(_is_broad_candidate(nm, sp) for nm, sp in zip(names_tuple, species_tuple))

        return cls(
            names=names_tuple,
            wavelengths=waves_arr,
            species=species_tuple,
            doublets=doublets,
            is_balmer=is_balmer,
            is_broad_candidate=is_broad,
            is_strong=tuple(False for _ in names_tuple),
            plot_group=tuple("" for _ in names_tuple),
        )

    @classmethod
    def from_names(cls, names: Sequence[str]) -> LineList:
        r"""Construct a LineList from a list of line names.

        Selects the requested names from the optical and infrared catalogs.
        Raises ``ValueError`` if any name is unknown.

        Parameters
        ----------
        names : sequence of str
            Line identifiers to select (e.g., ``["Halpha", "OIII_5007"]``). The
            infrared names are listed in :meth:`default_infrared`.

        Returns
        -------
        LineList
            A new LineList containing only the requested lines, in wavelength order.

        Raises
        ------
        ValueError
            If any name in ``names`` is not a catalog line. The message suggests the
            closest name.

        Notes
        -----
        Not JIT-compatible.

        This is the recommended way to construct a LineList from line names
        for schema declarations::

            obs = Observation(photometry=..., lines=LineList.from_names(["Halpha", "OIII_5007"]))

        Examples
        --------
        Select a few lines for a BPT diagram::

            ll = LineList.from_names(["Halpha", "Hbeta", "OIII_5007", "NII_6584"])
            assert ll.n_lines == 4

        """
        for name in names:
            _line_wavelength(name)
        lines = sorted((*_CATALOG_LINES, *_IR_LINES), key=lambda t: t[1])
        return cls._from_line_tuples(lines).select(names=names)

    @classmethod
    def default_infrared(cls) -> LineList:
        """Rest-frame infrared and submillimeter catalog: H2, CO and fine-structure lines.

        Returns
        -------
        LineList
            Thirty lines sorted by wavelength [Angstrom], 5.5 um to 2.6 mm.

        Notes
        -----
        Wavelengths are vacuum, derived as c / nu from the published frequency (CO,
        fine-structure lines) or taken from the published wavelength (H2). Names:

        - H2 pure rotational, Roueff et al. 2019: ``H2_S0`` to ``H2_S7``.
        - CO ladder (CDMS), ``CO_<upper>_<lower>``: ``CO_1_0`` to ``CO_13_12``.
        - Fine-structure lines (Leiden LAMDA): ``CI_609``, ``CI_370``, ``CII_158``,
          ``OI_145``, ``OI_63``, ``NII_205``, ``NII_122``, ``OIII_88``, ``OIII_52``,
          each named by its rest wavelength in um.

        ``LineFluxData.from_dict``, ``LineRatioData.from_dict`` and :meth:`from_names`
        accept these names. For fluxes quoted in Jy km/s or luminosities in K km/s pc^2,
        use :meth:`LineFluxData.from_jy_km_s` and :meth:`LineFluxData.from_k_km_s_pc2`.
        """
        return cls._from_line_tuples(sorted(_IR_LINES, key=lambda t: t[1]))

    @classmethod
    def default_uv(cls) -> LineList:
        """Rest-frame ultraviolet catalog with doublets and multiplets resolved.

        Returns
        -------
        LineList
            Lines between 1215 and 1910 Angstrom, each component a separate entry.

        Notes
        -----
        For spectra with R of about 1000 or more (JWST/NIRSpec gratings at z > 5,
        HST/COS and STIS locally), where N V, Si IV, N IV], C IV, O III], the N III]
        multiplet, Si III] and C III] are resolved. No ratio is tied: the C III],
        N IV], N III] and Si III] ratios are electron-density diagnostics, and the
        resonant doublets depart from 2:1 when optically thick. The default optical
        catalog keeps the blended entries (``CIV_1549``, ``CIII_1908``).
        """
        lines = sorted((t for t in _CATALOG_LINES if t[0] in _RESOLVED_UV), key=lambda t: t[1])
        return cls._from_line_tuples(lines)

    # ── Filtering ─────────────────────────────────────────────────

    def select(
        self,
        wave_min: float = 0.0,
        wave_max: float = float("inf"),
        species: Sequence[str] | None = None,
        names: Sequence[str] | None = None,
        wavelengths: Sequence[float] | None = None,
    ) -> LineList:
        """Return a filtered copy of the catalog.

        Parameters
        ----------
        wave_min : float, optional
            Minimum rest-frame wavelength [Angstrom] (inclusive). Default: 0.
        wave_max : float, optional
            Maximum rest-frame wavelength [Angstrom] (inclusive).
            Default: infinity.
        species : sequence of str, optional
            If given, retain only lines whose species code is in this list.
            Default: ``None`` (no filtering).
        names : sequence of str, optional
            If given, retain only lines whose name exactly matches one in this list.
            Default: ``None`` (no filtering).
        wavelengths : sequence of float, optional
            If given, match each wavelength to the nearest line in the catalog
            within 5 Angstrom tolerance. Default: ``None`` (no filtering).

        Returns
        -------
        LineList
            New catalog containing only lines satisfying all given criteria (AND logic).
            Doublet constraints are rebuilt with updated indices; constraints
            where either member is filtered out are dropped.

        Raises
        ------
        ValueError
            If any name in ``names`` is not found in the catalog, or if any
            wavelength in ``wavelengths`` cannot be matched within 5 Angstrom.

        Notes
        -----
        Not JIT-compatible.

        All filtering criteria are combined via AND logic. If all criteria
        filter out all lines, returns an empty LineList.

        Examples
        --------
        Select BPT diagram lines by name::

            cat = LineList.default_optical()
            bpt = cat.select(names=["Halpha", "Hbeta", "OIII_5007", "NII_6584"])

        Select by observed wavelengths (e.g. from a line-finding algorithm)::

            bpt = cat.select(wavelengths=[6564.61, 4862.68, 5008.24, 6585.28])

        Select only optical window::

            optical = cat.select(wave_min=3700.0, wave_max=7000.0)

        Select hydrogen lines only::

            hydrogen = cat.select(species=["H1"])

        """
        # Guard the positional numeric args. The primary discovery use of this
        # method (pick lines by name) sits behind two positional wavelength
        # bounds, so ``select(["Halpha", "Hbeta"])`` (the natural analogy to
        # ``Photometry.from_names([...])``) silently binds the list to
        # ``wave_min`` and later crashes deep in ``wave_min <= w`` with an
        # opaque ``'>' not supported between 'list' and 'float'``. Name the fix.
        for _arg, _val in (("wave_min", wave_min), ("wave_max", wave_max)):
            if not isinstance(_val, numbers.Real):
                raise TypeError(
                    f"LineList.select() {_arg} must be a wavelength [Angstrom], got "
                    f"{type(_val).__name__}. To keep specific lines, pass them by "
                    f"keyword: select(names=[...]) or select(species=[...]); to keep "
                    f"a wavelength window, use select(wave_min=..., wave_max=...)."
                )

        waves_np = [float(w) for w in self.wavelengths]

        # Start with all indices
        kept_indices: set[int] = set(range(self.n_lines))

        # Filter by wavelength range
        if wave_min > 0.0 or wave_max < float("inf"):
            kept_indices &= {i for i, w in enumerate(waves_np) if wave_min <= w <= wave_max}

        # Filter by species
        if species is not None:
            species_set = set(species)
            kept_indices &= {i for i, sp in enumerate(self.species) if sp in species_set}

        # Filter by exact line names
        if names is not None:
            names_set = set(names)
            # Verify all requested names exist
            catalog_names = set(self.names)
            missing_names = names_set - catalog_names
            if missing_names:
                raise ValueError(
                    f"Names not found in catalog: {sorted(missing_names)}. "
                    f"Available names: {sorted(catalog_names)}"
                )
            kept_indices &= {i for i, nm in enumerate(self.names) if nm in names_set}

        # Filter by wavelength matching (nearest within 5 Å)
        if wavelengths is not None:
            matched_indices: set[int] = set()
            for target_wave in wavelengths:
                # Find nearest line within 5 Angstrom tolerance
                distances = [abs(w - target_wave) for w in waves_np]
                nearest_idx = min(range(len(distances)), key=lambda i: distances[i])
                nearest_dist = distances[nearest_idx]

                if nearest_dist > 5.0:
                    raise ValueError(
                        f"No line within 5 Angstrom of {target_wave} Å. "
                        f"Nearest line: {self.names[nearest_idx]} at "
                        f"{waves_np[nearest_idx]} Å ({nearest_dist:.2f} Å away)."
                    )
                matched_indices.add(nearest_idx)
            kept_indices &= matched_indices

        if not kept_indices:
            return LineList(
                names=(),
                wavelengths=jnp.array([]),
                species=(),
                doublets=(),
                is_balmer=(),
                is_broad_candidate=(),
                is_strong=(),
                plot_group=(),
            )

        # Sort kept indices for consistent ordering
        kept_indices_list = sorted(kept_indices)

        # Build old -> new index mapping
        old_to_new: dict[int, int] = {old: new for new, old in enumerate(kept_indices_list)}

        new_names = tuple(self.names[i] for i in kept_indices_list)
        new_waves = jnp.array([waves_np[i] for i in kept_indices_list])
        new_species = tuple(self.species[i] for i in kept_indices_list)
        new_is_balmer = tuple(self.is_balmer[i] for i in kept_indices_list)
        new_is_broad = tuple(self.is_broad_candidate[i] for i in kept_indices_list)
        new_is_strong = tuple(self.is_strong[i] for i in kept_indices_list)
        new_plot_group = tuple(self.plot_group[i] for i in kept_indices_list)
        new_group = (
            tuple(self.kinematic_group[i] for i in kept_indices_list)
            if self.kinematic_group
            else ()
        )

        # Rebuild doublets, keep only if both members survived the filter
        new_doublets: list[DoubletConstraint] = []
        for dc in self.doublets:
            if dc.primary_idx in old_to_new and dc.secondary_idx in old_to_new:
                new_doublets.append(
                    DoubletConstraint(
                        primary_idx=old_to_new[dc.primary_idx],
                        secondary_idx=old_to_new[dc.secondary_idx],
                        ratio=dc.ratio,
                    )
                )

        return LineList(
            names=new_names,
            wavelengths=new_waves,
            species=new_species,
            doublets=tuple(new_doublets),
            is_balmer=new_is_balmer,
            is_broad_candidate=new_is_broad,
            is_strong=new_is_strong,
            plot_group=new_plot_group,
            kinematic_group=new_group,
        )

    # ── Kinematic groups ──────────────────────────────────────────

    def with_kinematics(self, groups: Mapping[str, Mapping]) -> LineList:
        r"""Return a copy with lines assigned to named kinematic groups.

        Every line of one group shares a velocity offset and an intrinsic width
        (the parameters ``eline_delta_v_kms_<group>`` and ``eline_sigma_kms_<group>``).
        Lines named in no group stay in the default group, whose parameters are
        ``eline_delta_v_kms`` and ``eline_sigma_kms``.

        Parameters
        ----------
        groups : mapping of str to mapping
            ``{group: {"lines": [names], "add": bool}}``. With ``"add": False``
            (the default) the named lines move to the group. With ``"add": True``
            each named line gains a second component, a new catalog entry
            ``<line>__<group>`` at the same wavelength with its own amplitude,
            which is how a broad component under a narrow line is written.

        Returns
        -------
        LineList
            New catalog. Added components follow the original lines.

        Raises
        ------
        ValueError
            On a group name that is not lowercase letters, digits and underscores,
            an unknown line, a line moved to two groups, or a fixed-ratio doublet
            split across two groups.

        Notes
        -----
        Not JIT-compatible (build-time Python). A fixed-ratio doublet stays tied
        inside its group, and an added component of both members is tied by the
        same ratio. The group owns the kinematics and the line owns the amplitude,
        the tying scheme of pPXF's kinematic components, FastSpecFit and PyQSOFit.

        Examples
        --------
        ::

            cat = LineList.default_uv().with_kinematics(
                {
                    "lya": {"lines": ["Lya"]},
                    "niv_broad": {"lines": ["NIV_1486"], "add": True},
                }
            )
        """
        index = {name: i for i, name in enumerate(self.names)}
        line_group = list(self.line_groups)
        moved: dict[str, str] = {}
        added: list[tuple[int, str]] = []
        for group, spec in groups.items():
            if not re.fullmatch(r"[a-z][a-z0-9_]*", group):
                raise ValueError(
                    f"kinematic group name {group!r} must be lowercase letters, digits "
                    "and underscores, starting with a letter"
                )
            unknown_keys = set(spec) - {"lines", "add"}
            if unknown_keys:
                raise ValueError(
                    f"kinematic group {group!r} has unknown keys {sorted(unknown_keys)}; "
                    "the keys are 'lines' and 'add'"
                )
            lines = list(spec.get("lines", ()))
            if not lines:
                raise ValueError(f"kinematic group {group!r} names no lines")
            missing = [nm for nm in lines if nm not in index]
            if missing:
                raise ValueError(
                    f"kinematic group {group!r} names lines not in the catalog: {missing}. "
                    f"Catalog lines: {list(self.names)}"
                )
            for nm in lines:
                if spec.get("add", False):
                    added.append((index[nm], group))
                elif nm in moved:
                    raise ValueError(
                        f"line {nm!r} is in kinematic groups {moved[nm]!r} and {group!r}; "
                        "a line belongs to one group (use 'add': True for a second component)"
                    )
                else:
                    moved[nm] = group
                    line_group[index[nm]] = group

        for dc in self.doublets:
            if line_group[dc.primary_idx] != line_group[dc.secondary_idx]:
                raise ValueError(
                    f"doublet {self.names[dc.primary_idx]}/{self.names[dc.secondary_idx]} has "
                    "a fixed flux ratio and must stay in one kinematic group; got "
                    f"{line_group[dc.primary_idx]!r} and {line_group[dc.secondary_idx]!r}"
                )

        new_index = {key: self.n_lines + k for k, key in enumerate(added)}
        doublets = list(self.doublets)
        for dc in self.doublets:
            for group in dict.fromkeys(g for _, g in added):
                primary, secondary = (dc.primary_idx, group), (dc.secondary_idx, group)
                if primary in new_index and secondary in new_index:
                    doublets.append(
                        DoubletConstraint(
                            primary_idx=new_index[primary],
                            secondary_idx=new_index[secondary],
                            ratio=dc.ratio,
                        )
                    )

        src = [i for i, _ in added]
        waves = np.asarray(self.wavelengths, dtype=np.float64)
        return LineList(
            names=self.names + tuple(f"{self.names[i]}__{g}" for i, g in added),
            wavelengths=jnp.array(np.concatenate([waves, waves[src]])),
            species=self.species + tuple(self.species[i] for i in src),
            doublets=tuple(doublets),
            is_balmer=self.is_balmer + tuple(self.is_balmer[i] for i in src),
            is_broad_candidate=self.is_broad_candidate
            + tuple(self.is_broad_candidate[i] for i in src),
            is_strong=self.is_strong + tuple(self.is_strong[i] for i in src),
            plot_group=self.plot_group + tuple(self.plot_group[i] for i in src),
            kinematic_group=tuple(line_group) + tuple(g for _, g in added),
        )

    # ── Constraint matrix ─────────────────────────────────────────

    def build_constraint_matrix(self) -> jnp.ndarray:
        r"""Build the (n_lines, n_independent) constraint matrix C.

        The constraint matrix maps from independent amplitudes to all line
        amplitudes: ``flux = C @ a_independent``.

        Returns
        -------
        ndarray, shape (n_lines, n_independent)
            Linear constraint matrix. Each row represents one emission line;
            each column represents one independent amplitude parameter.
            For constrained secondary lines, the row encodes the constraint
            relationship; for primary lines, the row has a unit entry.

        Notes
        -----
        Not JIT-compatible.

        For each doublet constraint with ``flux_secondary = flux_primary / ratio``,
        the corresponding column is removed and the secondary line's row encodes
        the constraint via an off-diagonal entry ``1 / ratio`` in the primary
        column. This ensures that fitting ``n_independent`` amplitudes
        automatically enforces all doublet ratio constraints via matrix
        multiplication: ``a_full = C @ a_independent``.

        """
        n = self.n_lines
        # Build as a regular numpy array for mutation, then convert
        mat = np.eye(n, dtype=float)

        constrained_cols: set[int] = set()
        for dc in self.doublets:
            j = dc.secondary_idx
            i = dc.primary_idx
            # Zero out column j (secondary)
            mat[:, j] = 0.0
            # Set secondary flux = primary flux / ratio
            mat[j, i] = 1.0 / dc.ratio
            constrained_cols.add(j)

        # Keep only independent columns (non-constrained secondaries)
        independent_cols = [c for c in range(n) if c not in constrained_cols]
        result = mat[:, independent_cols]
        return jnp.array(result)

    # ── Internal helpers ──────────────────────────────────────────

    @classmethod
    def _from_line_tuples(
        cls,
        lines: list[tuple[str, float, str, bool, bool, bool, str]],
    ) -> LineList:
        """Construct a LineList from a list of line property tuples.

        Doublet constraints are auto-detected from ``_DOUBLET_RATIOS`` by
        matching line names in the list.

        Parameters
        ----------
        lines : list[tuple]
            Each tuple: ``(name, wavelength [Angstrom], species, is_balmer,
            is_broad_candidate, is_strong, plot_group)``.

        Returns
        -------
        LineList
            Catalog with doublet constraints auto-detected from the global
            ``_DOUBLET_RATIOS`` dictionary.

        Notes
        -----
        Private helper. Not JIT-compatible (uses Python list operations).

        Constraints are only added if both the primary and secondary lines
        from ``_DOUBLET_RATIOS`` are present in the input list.

        """
        names_list = [t[0] for t in lines]
        name_to_idx: dict[str, int] = {n: i for i, n in enumerate(names_list)}

        doublets: list[DoubletConstraint] = []
        for (primary_name, secondary_name), ratio in _DOUBLET_RATIOS.items():
            if primary_name in name_to_idx and secondary_name in name_to_idx:
                doublets.append(
                    DoubletConstraint(
                        primary_idx=name_to_idx[primary_name],
                        secondary_idx=name_to_idx[secondary_name],
                        ratio=ratio,
                    )
                )

        return cls(
            names=tuple(names_list),
            wavelengths=jnp.array([t[1] for t in lines]),
            species=tuple(t[2] for t in lines),
            doublets=tuple(doublets),
            is_balmer=tuple(t[3] for t in lines),
            is_broad_candidate=tuple(t[4] for t in lines),
            is_strong=tuple(t[5] for t in lines),
            plot_group=tuple(t[6] for t in lines),
        )


_DOUBLET_CONSTRAINT_CACHE_KEY_POLICY: KeyPolicy = {
    "primary_idx": content("primary line index determines the constraint"),
    "secondary_idx": content("secondary line index determines the constraint"),
    "ratio": content("flux ratio defines the amplitude relationship"),
}

_LINE_LIST_CACHE_KEY_POLICY: KeyPolicy = {
    "names": content("line names identify the catalog"),
    "wavelengths": content("wavelengths determine line identity and ordering"),
    "species": content("species codes identify the atomic species"),
    "doublets": content("doublet constraints define amplitude relationships"),
    "is_balmer": content("Balmer flags determine line classification"),
    "is_broad_candidate": content("broad candidate flags determine line classification"),
    "is_strong": content("strong detection flags determine line classification"),
    "plot_group": content("plot group labels determine visualization grouping"),
    "kinematic_group": content("kinematic groups set which width and offset each line takes"),
}


# ── Private helpers for CLOUDY parsing ────────────────────────────


def _parse_cloudy_species(name: str) -> str:
    """Extract species code from a CLOUDY line name.

    CLOUDY names follow conventions like ``"H  1 1215.67A"``,
    ``"O  3 5006.84A"``, or simple names like ``"Halpha"``.
    Returns a compact species code such as ``"H1"``, ``"O3"``.

    Parameters
    ----------
    name : str
        CLOUDY line name string.

    Returns
    -------
    str
        Compact species code.

    """
    parts = name.strip().split()
    if len(parts) >= 2:
        element = parts[0].strip()
        ionization = parts[1].strip()
        if ionization.isdigit():
            return f"{element}{ionization}"
    # Fall back to the raw name if no standard pattern found
    return name.split()[0] if name.strip() else name


def _is_balmer_line(name: str, species: str) -> bool:
    """Heuristic: True if the line is a hydrogen Balmer/Lyman series member.

    For H1 species, checks both keyword matching (e.g. "Halpha", "Lya") and
    wavelength range for CLOUDY-style names (e.g. "H  1 4101.67A").
    Balmer series: 3646–6563 Å. Lyman series: 912–1216 Å.
    """
    if species != "H1":
        return False

    # Try simple keyword match first
    balmer_keywords = ("alpha", "beta", "gamma", "delta", "epsilon", "ha", "hb")
    name_lower = name.lower()
    if any(kw in name_lower for kw in balmer_keywords):
        return True

    # For CLOUDY-style names, extract wavelength and check range
    parts = name.strip().split()
    if len(parts) >= 3:
        try:
            # CLOUDY format: "H  1 1215.67A" -> parts[2] = "1215.67A"
            wave_str = parts[2].rstrip("A").rstrip("a")
            wave = float(wave_str)
            # Balmer series (3646–6563 Å) or Lyman series (912–1216 Å)
            return (3646 <= wave <= 6563) or (912 <= wave <= 1216)
        except (ValueError, IndexError):
            pass

    return False


def _is_broad_candidate(name: str, species: str) -> bool:
    """Heuristic: True if this line can carry an AGN broad component."""
    broad_species = {"H1", "C4", "Mg2", "C3"}
    if species in broad_species:
        return True
    broad_keywords = ("lya", "civ", "mgii", "ciii", "halpha", "hbeta", "hgamma", "hdelta")
    name_lower = name.lower()
    return any(kw in name_lower for kw in broad_keywords)


def _get_doublet_ratio_by_wavelength(primary_wave: float, secondary_wave: float) -> float:
    """Look up doublet ratio by wavelength proximity to known pairs (within 5 Å)."""
    for (pname, sname), ratio in _DOUBLET_RATIOS.items():
        pwave = next((t[1] for t in _CATALOG_LINES if t[0] == pname), None)
        swave = next((t[1] for t in _CATALOG_LINES if t[0] == sname), None)
        if (
            pwave is not None
            and swave is not None
            and abs(primary_wave - pwave) < 5.0
            and abs(secondary_wave - swave) < 5.0
        ):
            return ratio
    return 1.0


def _detect_doublets_by_proximity(
    names: tuple[str, ...],
    wavelengths: list[float],
    species: tuple[str, ...],
    proximity_angstrom: float = 20.0,
) -> tuple[DoubletConstraint, ...]:
    """Detect doublet pairs from CLOUDY grids by species + wavelength proximity.

    Pairs lines of the same species that are closer than ``proximity_angstrom``
    Angstrom apart. The brighter line (longer wavelength, heuristic) is the
    primary. Ratio is set to 1.0 (unknown) unless overridden by ``_DOUBLET_RATIOS``.

    Parameters
    ----------
    names : tuple of str
    wavelengths : list of float
    species : tuple of str
    proximity_angstrom : float, optional

    Returns
    -------
    tuple of DoubletConstraint

    """
    doublets: list[DoubletConstraint] = []
    used: set[int] = set()

    for i in range(len(names)):
        if i in used:
            continue
        for j in range(i + 1, len(names)):
            if j in used:
                continue
            if species[i] != species[j]:
                continue
            if abs(wavelengths[i] - wavelengths[j]) > proximity_angstrom:
                continue
            # Primary is the one with the longer wavelength (heuristic)
            primary_idx, secondary_idx = (i, j) if wavelengths[i] > wavelengths[j] else (j, i)
            # Check if there is a known ratio
            ratio = _get_doublet_ratio_by_wavelength(
                wavelengths[primary_idx], wavelengths[secondary_idx]
            )
            doublets.append(
                DoubletConstraint(
                    primary_idx=primary_idx,
                    secondary_idx=secondary_idx,
                    ratio=ratio,
                )
            )
            used.add(i)
            used.add(j)
            break

    return tuple(doublets)


# ── Deprecated alias, removed in tengri v1.0 ─────────────────────

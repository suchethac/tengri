# SPDX-License-Identifier: BSD-3-Clause
"""MAPPINGS III + V shock emission line model.

Loads Allen+2008 (ApJS 178 20) MAPPINGS III and Alarie & Morisset 2019
(3MdBs, RMxAA 55 377) MAPPINGS V grids from ``data/mappings_templates.h5``
and interpolates line ratios across the full 4-D grid:

    (v_shock, B/√n or B, log_density, abundance)

If the HDF5 file is missing, loading raises ``FileNotFoundError`` (#3626).
Build the grid with::

    python scripts/download_mappings_templates.py

``shock={'type': 'flury2025'}`` selects the Flury et al. (2025, MNRAS, 543, 3367)
MAPPINGS V grid from ``data/flury2025_shock_grids.h5`` instead, a complete 4-D grid
over ``(log10 Z/Zsun, v_shock, log10 B, log_density)``; build it with
``scripts/build_flury2025_shock_grids.py``.

The Allen+2008 Table 5 hardcoded arrays (solar, n=1 cm⁻³, 8 velocity points,
10 lines) are used only on request, with ``shock={'abundance': 'allen2008'}``.

Interpolation strategy
----------------------

- velocity, B-field, log_density : ``library_lookup``, node-exact monotone
  cubic (PCHIP) over the populated cells of the MAPPINGS V grid (#2861). The
  population mask (#2575) restricts each read to populated nodes; the masked
  axes hold at their populated hull.
- Flury+2025 : the same node-exact PCHIP over all four axes, with no population
  mask (the grid is complete); B enters as log10 B
- abundance, component, version : Python string → integer index (static)

References
----------

- Allen et al. 2008, ApJS, 178, 20         (MAPPINGS III)
- Sutherland & Dopita 2017, ApJS, 229, 34  (MAPPINGS V)
- Alarie & Morisset 2019, RMxAA, 55, 377  (3MdBs online shock model database)

"""

from __future__ import annotations

import functools
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from tengri.components.nebular._line_ingest import rounded_labels_to_vacuum
from tengri.components.nebular._params import (
    DEFAULT_SHOCK_B_OVER_SQRT_N,
    DEFAULT_SHOCK_LOG_DENSITY,
    DEFAULT_SHOCK_LOGZ_GAS,
)
from tengri.components.nebular._shared import (
    render_nebular_lines as _render_lines,
)

# Physical constants
from tengri.utils.grid_interp import library_lookup as _library_lookup
from tengri.utils.host_array import device_table, host_array

#: The 3MdB template labels are integer names, some set by hand up to 1.4 Angstrom
#: from the air wavelength (Hg 4341, [Ar III] 7135, [S III] 9532); its 7320 and
#: 7330 labels name the whole [O II] blend.
_HAND_SET_LABEL_HALF_WIDTH_AA = 1.5

# ── Hardcoded Allen+2008 Table 5 (solar, n=1 cm⁻³), used only on request

#: ``shock_abundance`` value that selects the hardcoded Allen+2008 Table 5
#: instead of the MAPPINGS grid (#3626).
ALLEN_TABLE_ABUNDANCE = "allen2008"

# 8-point velocity grid [km/s]
_FALLBACK_V = host_array([100.0, 150.0, 200.0, 300.0, 400.0, 500.0, 750.0, 1000.0])

# Line ratios relative to Hβ (Table 5)
_FALLBACK_R_OII = host_array([3.5, 5.2, 4.8, 3.1, 2.4, 1.9, 1.2, 0.8])
_FALLBACK_R_OIII = host_array([0.3, 1.5, 4.2, 5.8, 6.1, 5.5, 3.8, 2.5])
_FALLBACK_R_OI = host_array([0.8, 1.2, 0.9, 0.5, 0.3, 0.2, 0.15, 0.1])
_FALLBACK_R_NII = host_array([2.5, 3.8, 3.2, 2.1, 1.6, 1.3, 0.9, 0.6])
_FALLBACK_R_SII = host_array([2.8, 4.5, 3.5, 2.0, 1.4, 1.0, 0.6, 0.4])
_FALLBACK_R_HA = host_array([3.0, 3.1, 3.2, 3.3, 3.4, 3.5, 3.6, 3.7])

# Doublet splitting (atomic physics, independent of shock model)
_OIII_DOUBLET_RATIO = 2.98  # 5007 / 4959
_NII_DOUBLET_RATIO = 2.94  # 6583 / 6548

# PyNeb-format line names and vacuum wavelengths for the fallback lines
_FALLBACK_LINE_NAMES = [
    "OII_3726A",
    "OII_3729A",
    "Hb_4861A",
    "O3_4959A",
    "O3_5007A",
    "OI_6300A",
    "HA_6563A",
    "NII_6548A",
    "NII_6583A",
    "SII_6716A",
    "SII_6731A",
]
_FALLBACK_LINE_WAVES = host_array(
    [
        3727.09,
        3729.88,
        4862.68,
        4960.30,
        5008.24,
        6302.05,
        6564.61,
        6549.86,
        6585.28,
        6718.29,
        6732.67,
    ]
)

# ── Abundance short-name aliases (param_spec uses short names; DB uses full names)

_ABUNDANCE_ALIASES: dict[str, str] = {
    "solar": "Allen2008_Solar",
    "2xsolar": "Allen2008_TwiceSolar",
    "twice_solar": "Allen2008_TwiceSolar",
    "dopita2005": "Allen2008_Dopita2005",
    "lmc": "Allen2008_LMC",
    "smc": "Allen2008_SMC",
}


def _resolve_abundance(name: str, available: list[str]) -> int:
    """Return axis index for *name*, resolving short aliases.

    Raises
    ------
    ValueError
        If *name* (or its alias) is not found in *available*.

    """
    resolved = _ABUNDANCE_ALIASES.get(name, name)
    if resolved in available:
        return available.index(resolved)
    if name in available:
        return available.index(name)
    short_keys = sorted(_ABUNDANCE_ALIASES)
    raise ValueError(
        f"shock_abundance={name!r} is not available. "
        f"Valid short names: {short_keys}. "
        f"Full DB names: {available}."
    )


_VALID_COMPONENTS = frozenset({"shock", "precursor", "combined"})

#: ``shock_component`` -> population-mask field name. The single mapping shared
#: by :func:`shock_line_ratios` (which applies the mask) and
#: :func:`population_envelope` (the build-time #2065 coverage guard), so the
#: two cannot drift.
_COMPONENT_MASK_FIELD: dict[str, str] = {
    "shock": "shock_pop_mask",
    "precursor": "precursor_pop_mask",
    "combined": "combined_pop_mask",
}


def _validate_shock_params(
    shock_velocity: float,
    shock_log_density: float,
    shock_b_over_sqrt_n: float,
    shock_abundance: str,
    shock_component: str,
    g: dict,
    shock_logZ_gas: float | None = None,
) -> None:
    """Raise ``ValueError`` for any shock parameter that is out of range.

    Discrete parameters (density, B-field, abundance, component) are always
    validated because they must be concrete values (they are never JAX-traced
    in normal use: they are Fixed in Parameters).

    ``shock_logZ_gas`` is checked against ``g["logZ_axis"]`` when it is not ``None``
    (the Flury grid only).

    Velocity is validated only when it is a concrete Python number; when called
    inside ``jax.jit`` with a traced velocity, the check is skipped so that JIT
    compilation succeeds.
    """
    # Component is always a string (Fixed enum, never traced).
    if shock_component not in _VALID_COMPONENTS:
        raise ValueError(
            f"shock_component={shock_component!r} is invalid. "
            f"Choose from {sorted(_VALID_COMPONENTS)}."
        )

    # Each continuous param is checked independently: when traced under jax.jit
    # the float() cast raises and we defer that one param to build-time spec
    # validation. We must NOT bundle them in a single try block: otherwise a
    # traced first param would also skip the bounds check on concrete later
    # params (e.g. user passes traced velocity but a concrete out-of-range
    # density).
    log_den_grid = np.asarray(g["log_density_cm3"])
    try:
        ld = float(shock_log_density)
    except (TypeError, AttributeError):
        pass
    else:
        if not (log_den_grid[0] <= ld <= log_den_grid[-1]):
            raise ValueError(
                f"shock_log_density={ld:.2f} is outside the grid "
                f"[{log_den_grid[0]:.2f}, {log_den_grid[-1]:.2f}] log10(cm⁻³). "
                "Use a value within this range."
            )

    b_arr = np.asarray(g["b_axis"])
    try:
        b = float(shock_b_over_sqrt_n)
    except (TypeError, AttributeError):
        pass
    else:
        if not (b_arr[0] <= b <= b_arr[-1]):
            raise ValueError(
                f"shock_b_over_sqrt_n={b:.4g} μG is outside the "
                f"grid [{b_arr[0]:.4g}, {b_arr[-1]:.4g}] μG. "
                "Use a value within this range."
            )

    if shock_logZ_gas is not None:
        z_arr = np.asarray(g["logZ_axis"])
        try:
            z = float(shock_logZ_gas)
        except (TypeError, AttributeError):
            pass
        else:
            if not (z_arr[0] <= z <= z_arr[-1]):
                raise ValueError(
                    f"shock_logZ_gas={z:.3f} is outside the grid "
                    f"[{z_arr[0]:.3f}, {z_arr[-1]:.3f}] log10(Z/Zsun)."
                )

    v_arr = np.asarray(g["velocities_kms"])
    try:
        v = float(shock_velocity)
    except (TypeError, AttributeError):
        pass
    else:
        if not (v_arr[0] <= v <= v_arr[-1]):
            raise ValueError(
                f"shock_velocity={v:.1f} km/s is outside the grid "
                f"[{v_arr[0]:.1f}, {v_arr[-1]:.1f}] km/s."
            )


# ── HDF5 grid cache ───────────────────────────────────────────────


def _shock_grid(shock_model: str, shock_abundance: str = "solar") -> dict | None:
    """The grid dict of the selected shock library.

    ``None`` only for ``shock_model="mappings"`` with the Allen+2008 table, which has no
    grid. Both models return the same keys: ``velocities_kms``, ``b_axis`` [uG],
    ``log_density_cm3``, ``line_names``, ``line_wavelengths_aa``, the three ratio
    cubes and ``hbeta_log_lum_erg_s``.

    Raises
    ------
    ValueError
        If *shock_model* is not ``"mappings"`` or ``"flury2025"``.
    """
    if shock_model == "flury2025":
        return _load_flury2025_shock_grid()
    if shock_model == "mappings":
        grids = _grids_for(shock_abundance)
        return None if grids is None else grids["mappings5"]
    raise ValueError(f"Unknown shock_model={shock_model!r}; choose 'mappings' or 'flury2025'.")


def _grids_for(shock_abundance: str) -> dict | None:
    """The MAPPINGS grids, or ``None`` when *shock_abundance* names the Allen table."""
    if shock_abundance == ALLEN_TABLE_ABUNDANCE:
        return None
    grids = _load_mappings_grids()
    if grids is None or "mappings5" not in grids:
        raise FileNotFoundError(_NOT_FOUND_MSG)
    return grids


@functools.cache
def _load_flury2025_shock_grid() -> dict:
    """Load the Flury et al. (2025) shock grid from ``data/flury2025_shock_grids.h5``.

    Returns the keys of the MAPPINGS V grid dict that apply, plus ``logZ_axis``
    [log10(Z/Zsun)]. ``b_axis`` is the absolute field in uG, as for MAPPINGS V.
    The Halpha and Hbeta columns are renamed ``HA_6563A`` and ``Hb_4861A``, the
    names the kernel anchors on.

    Raises
    ------
    FileNotFoundError
        If the HDF5 file is absent; build it with
        ``scripts/build_flury2025_shock_grids.py``.
    """
    with jax.ensure_compile_time_eval():
        from tengri._data_setup import find_data

        path = find_data("flury2025_shock_grids.h5") or Path("flury2025_shock_grids.h5")
        if not path.exists():
            raise FileNotFoundError(
                "Flury 2025 shock grid (flury2025_shock_grids.h5) not found; build it with "
                "scripts/build_flury2025_shock_grids.py (Zenodo refuses scripted downloads)."
            )
        import h5py

        from tengri.components.nebular._flury_infrared_wavelengths import (
            FLURY_INFRARED_VACUUM_AA,
        )

        rename = {"H1r_6563A": "HA_6563A", "H1r_4861A": "Hb_4861A"}
        with h5py.File(path, "r") as f:
            raw_names = [
                x.decode() if isinstance(x, bytes) else str(x) for x in f["line_names"][:]
            ]
            names = [rename.get(n, n) for n in raw_names]
            waves = rounded_labels_to_vacuum(
                f["line_wavelengths_aa"][:], half_width_aa=0.5, blends=False
            )
            # Replace infrared line wavelengths (those with 'um' suffix before rename)
            # with their exact vacuum values from the generated table.
            waves = np.asarray(waves, dtype=np.float32)
            for i, raw_name in enumerate(raw_names):
                if raw_name in FLURY_INFRARED_VACUUM_AA:
                    waves[i] = np.float32(FLURY_INFRARED_VACUUM_AA[raw_name])
            return {
                "velocities_kms": jnp.asarray(f["velocities_kms"][:]),
                "b_axis": jnp.asarray(10.0 ** f["log_b_uG"][:]),
                "log_density_cm3": jnp.asarray(f["log_density_cm3"][:]),
                "logZ_axis": jnp.asarray(np.log10(f["z_zsun_axis"][:])),
                "line_names": names,
                "line_wavelengths_aa": jnp.asarray(waves, dtype=jnp.float32),
                "shock_ratios": jnp.asarray(f["shock_ratios"][:]),
                "precursor_ratios": jnp.asarray(f["precursor_ratios"][:]),
                "combined_ratios": jnp.asarray(f["combined_ratios"][:]),
                # log10 Hbeta flux in the model's own units (not erg/s). It fills the
                # ShockTemplateGrid field of this name; the kernel never reads it.
                "hbeta_log_lum_erg_s": jnp.asarray(f["combined_hbeta_log_flux"][:]),
            }


_NOT_FOUND_MSG = (
    "MAPPINGS shock grid not found (mappings_templates.h5).\n"
    "Fetch it with:\n"
    "    python scripts/download_mappings_templates.py\n"
    "or select the hardcoded Allen+2008 Table 5 explicitly with "
    "shock={'abundance': 'allen2008'}."
)


@functools.cache
def _load_mappings_grids() -> dict | None:
    """Load MAPPINGS III + V grids from ``data/mappings_templates.h5``.

    Returns the cached grid dict on subsequent calls, or ``None`` when the
    file carries no ``mappings5`` group.

    Raises
    ------
    FileNotFoundError
        If ``data/mappings_templates.h5`` is absent (#3626).
    """
    # Built under ensure_compile_time_eval: this cache outlives any trace, so
    # every jnp array it keeps must be concrete (same guard as fritz/skirtor).
    with jax.ensure_compile_time_eval():
        from tengri._data_setup import find_data

        # Honors $TENGRI_DATA_DIR as well as the package root (#1431). The sentinel
        # below wants a path to test, so fall back to a non-existent one.
        h5_path = find_data("mappings_templates.h5") or Path("mappings_templates.h5")

        if not h5_path.exists():
            raise FileNotFoundError(_NOT_FOUND_MSG)

        import h5py  # optional dependency: only needed when HDF5 exists

        def _decode(arr: object) -> list[str]:
            """Decode bytes array to string list, handling both bytes and str types."""
            return [n.decode() if isinstance(n, bytes) else str(n) for n in arr]

        grids: dict = {}
        with h5py.File(h5_path, "r") as f:
            if "mappings5" not in f:
                return None
            g = f["mappings5"]

            def _load_ratios(arr: np.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
                """Load ratio array and compute population mask.

                The MAPPINGS V grid is sparse: not all (abundance, density, B-field)
                combinations have MAPPINGS V model outputs. Positions without models
                are stored as NaN in the rectangular HDF5 array.

                Returns: (zero-filled ratios, population mask)
                where population mask is 1.0 for populated cells, 0.0 for unpopulated.
                The mask is computed from raw data (before zero-filling) to distinguish
                true zeros from unpopulated cells.
                """
                raw = np.asarray(arr[:], dtype=np.float32)
                is_finite = np.isfinite(raw)
                # Reduce over all dimensions except abundance, density, B to get population mask
                # For 5D arrays (N_abund, N_n, N_v, N_B, N_lines): reduce over (2, 4)
                # For 4D arrays (N_abund, N_n, N_v, N_B): reduce over (2,)
                if raw.ndim == 5:
                    all_finite = np.all(is_finite, axis=(2, 4))  # (N_abund, N_n, N_B)
                elif raw.ndim == 4:
                    all_finite = np.all(is_finite, axis=2)  # (N_abund, N_n, N_B)
                else:
                    raise ValueError(f"Unexpected ratio array shape: {raw.shape}")
                population_mask = np.where(all_finite, 1.0, 0.0).astype(np.float32)

                # Zero-fill the ratios
                filled = np.where(np.isnan(raw), 0.0, raw)
                return (
                    jnp.array(filled, dtype=jnp.float32),
                    jnp.array(population_mask, dtype=jnp.float32),
                )

            shock_ratios, shock_pop_mask = _load_ratios(g["shock_ratios"])
            precursor_ratios, precursor_pop_mask = _load_ratios(g["precursor_ratios"])
            combined_ratios, combined_pop_mask = _load_ratios(g["combined_ratios"])
            hbeta_ratios, hbeta_pop_mask = _load_ratios(g["hbeta_log_lum_erg_s"])

            grids["mappings5"] = {
                "velocities_kms": jnp.array(g["velocities_kms"][:], dtype=jnp.float32),
                "b_axis": jnp.array(g["b_field_uG"][:], dtype=jnp.float32),
                "log_density_cm3": jnp.array(g["log_density_cm3"][:], dtype=jnp.float32),
                "abundance_names": _decode(g["abundance_names"][:]),
                "line_names": _decode(g["line_names"][:]),
                # 3MdB/MAPPINGS V line labels are PyNeb-style air labels (6563,
                # 5007, ...); ingested once here, so every consumer sees vacuum.
                "line_wavelengths_aa": jnp.array(
                    rounded_labels_to_vacuum(
                        g["line_wavelengths_aa"][:],
                        half_width_aa=_HAND_SET_LABEL_HALF_WIDTH_AA,
                        blends=True,
                    ),
                    dtype=jnp.float32,
                ),
                # Shape (N_abund, N_n, N_v, N_B, N_lines): NaN-filled cells → 0.0
                "shock_ratios": shock_ratios,
                "precursor_ratios": precursor_ratios,
                "combined_ratios": combined_ratios,
                "hbeta_log_lum_erg_s": hbeta_ratios,
                # Population masks: shape (N_abund, N_n, N_B), 1.0 populated, 0.0 not
                "shock_pop_mask": shock_pop_mask,
                "precursor_pop_mask": precursor_pop_mask,
                "combined_pop_mask": combined_pop_mask,
                "hbeta_pop_mask": hbeta_pop_mask,
            }

        return grids


class ShockTemplateGrid(NamedTuple):
    """The four MAPPINGS V ratio cubes, in a form that threads through ``jax.jit``.

    Read from the module-level cache inside a trace, the *selected* ratio cube
    freezes into the graph as an XLA ``Constant``: 3.73 MB for the
    ``(5, 6, 37, 35, 24)`` float32 array, on every compile, against a 0.05 MB
    bare-stellar floor (#1694). Passed as an argument instead, it is a
    ``Parameter``.

    Only the cubes are carried here. The grid *axes* (velocity, B-field,
    density), their triweight edges, the line wavelengths, and the two name
    lists stay concrete, read from :func:`_load_mappings_grids` as before:
    together they are ~730 bytes, so baking them is free, and keeping them
    concrete is what lets :func:`_validate_shock_params` compare a user's
    velocity against ``float(v_arr[0])`` and lets the abundance string resolve
    to a static integer index. Threading those too would turn every one of
    those Python-level guards into a ``TracerArrayConversionError``.

    Being a :class:`~typing.NamedTuple` of plain arrays, this is already a JAX
    pytree: no custom registration, and no exposure to the "arrays cannot be
    passed as metadata fields" failure that a hand-rolled ``aux_data`` split
    invites (see :class:`~tengri.components.nebular.cue.CueWeights`, #464).

    Attributes
    ----------
    shock_ratios, precursor_ratios, combined_ratios : ndarray
        Line ratios relative to Hbeta, shape
        ``(n_abund, n_n, n_v, n_b, n_lines)`` [dimensionless]. Sparse grid
        cells are NaN in the file and stored as 0.0 here. For the Flury grid the
        first axis is metallicity and the grid is complete.
    hbeta_log_lum_erg_s : ndarray
        Hbeta normalization. MAPPINGS V: log10 luminosity [log10(erg/s)]. Flury:
        log10 Hbeta flux in the model's own units. The kernel never reads it.

    Notes
    -----
    **JIT-compatible**: yes, that is the point of the type. Pass an instance
    as an argument rather than closing over it.
    """

    shock_ratios: jnp.ndarray
    precursor_ratios: jnp.ndarray
    combined_ratios: jnp.ndarray
    hbeta_log_lum_erg_s: jnp.ndarray


def load_shock_template_grid(
    shock_abundance: str = "solar", *, shock_model: str = "mappings"
) -> ShockTemplateGrid | None:
    """Load the shock ratio cubes in threadable form.

    Parameters
    ----------
    shock_abundance : str
        Abundance set; ``"allen2008"`` selects the hardcoded Allen+2008
        table, which has no cubes to thread. Ignored for ``"flury2025"``.
    shock_model : str
        ``"mappings"`` (MAPPINGS V, 3MdBs) or ``"flury2025"``.

    Returns
    -------
    ShockTemplateGrid or None
        ``None`` for ``shock_abundance="allen2008"``.

    Raises
    ------
    FileNotFoundError
        If the shock grid is absent (#3626).
    ValueError
        If *shock_model* is unknown.

    Notes
    -----
    **JIT-compatible**: no, call at build time. The returned value is what
    threads.
    """
    g = _shock_grid(shock_model, shock_abundance)
    if g is None:
        return None
    return ShockTemplateGrid(
        shock_ratios=g["shock_ratios"],
        precursor_ratios=g["precursor_ratios"],
        combined_ratios=g["combined_ratios"],
        hbeta_log_lum_erg_s=g["hbeta_log_lum_erg_s"],
    )


def population_envelope(
    shock_abundance: str, shock_component: str = "combined", *, shock_model: str = "mappings"
) -> tuple[float, float, float, float] | None:
    """Populated (density, B-field) envelope for one (abundance, component) grid.

    A cheap, numpy-only, build-time summary of the sparse MAPPINGS V grid's
    coverage (#2065): the outer bounding interval, on each axis
    *independently*, of grid nodes that have at least one populated companion
    on the other axis (``mask.any(axis=...)``). Backs
    ``SEDModel._validate_shock_coverage`` (private), the build-time guard
    that refuses a ``shock_log_density`` / ``shock_b_over_sqrt_n`` value with
    no grid support before it can silently predict an exactly-zero shock
    spectrum.

    This is deliberately coarse, not the true 2-D-coupled population: a value
    inside the envelope on one axis can still land in a locally-unpopulated
    pocket paired with the other axis's value (the solar grid has **no**
    fully-populated 3x3 neighborhood anywhere -- see the case (c) diagnosis
    at ``docs/internal/specs/2026-09-05-shock-family-interp-diagnosis.md``, #2066,
    which is what a family-aware interpolant would fix). What this envelope
    does guarantee: a value strictly *outside* it receives no contribution
    from any populated cell.

    Parameters
    ----------
    shock_abundance : str
        Abundance short name or full 3MdBs DB name (see
        :func:`_resolve_abundance`).
    shock_component : str
        ``"shock"``, ``"precursor"``, or ``"combined"``. Default
        ``"combined"``.
    shock_model : str
        ``"mappings"`` or ``"flury2025"``. The Flury grid is complete, so it
        returns its full (density, B) hull and ignores the other two arguments.

    Returns
    -------
    tuple[float, float, float, float] or None
        ``(dens_lo, dens_hi, b_lo, b_hi)``: populated envelope in the grid's
        native units (log10(cm^-3), uG). ``nan`` for all four when the
        (abundance, component) combination has no populated cells at all.
        ``None`` for ``shock_abundance="allen2008"``: the Allen+2008 Table 5
        path has no sparsity to guard against.

    Notes
    -----
    **JIT-compatible**: no; build-time only, which is the point (#2065's
    guard needs a concrete Python ``shock_abundance`` string, never legal
    inside a JAX trace).
    """
    g = _shock_grid(shock_model, shock_abundance)
    if g is None:
        return None
    if shock_model == "flury2025":
        dens, b = np.asarray(g["log_density_cm3"]), np.asarray(g["b_axis"])
        return float(dens[0]), float(dens[-1]), float(b[0]), float(b[-1])
    i_abund = _resolve_abundance(shock_abundance, g["abundance_names"])
    mask_field = _COMPONENT_MASK_FIELD.get(shock_component, "combined_pop_mask")
    mask = np.asarray(g[mask_field])[i_abund]  # (N_n, N_B)

    dens_pop = mask.any(axis=1)
    b_pop = mask.any(axis=0)
    if not dens_pop.any() or not b_pop.any():
        return (float("nan"), float("nan"), float("nan"), float("nan"))

    dens_grid = np.asarray(g["log_density_cm3"])
    b_grid = np.asarray(g["b_axis"])
    dens_lo = float(dens_grid[dens_pop][0])
    dens_hi = float(dens_grid[dens_pop][-1])
    b_lo = float(b_grid[b_pop][0])
    b_hi = float(b_grid[b_pop][-1])
    return dens_lo, dens_hi, b_lo, b_hi


# ── Public API ────────────────────────────────────────────────────


def shock_line_ratios(
    shock_velocity: float,
    shock_log_density: float = DEFAULT_SHOCK_LOG_DENSITY,
    shock_b_over_sqrt_n: float = DEFAULT_SHOCK_B_OVER_SQRT_N,
    shock_abundance: str = "solar",
    shock_component: str = "combined",
    templates: ShockTemplateGrid | None = None,
    *,
    shock_model: str = "mappings",
    shock_logZ_gas: float = DEFAULT_SHOCK_LOGZ_GAS,
) -> dict[str, float]:
    """Return emission line luminosity ratios relative to Hβ.

    Loads the MAPPINGS V (3MdBs) grid from ``data/mappings_templates.h5``.
    If the file is missing, raises ``FileNotFoundError``; the Allen+2008
    Table 5 hardcoded subset is used only for ``shock_abundance="allen2008"``.

    Parameters
    ----------
    shock_velocity : float
        Shock velocity in km/s.  Must be within the grid range
        (100–1000 km/s fallback; 200–1000 km/s HDF5).  Raises ``ValueError``
        if out of range.  Continuously interpolated: safe under ``jax.jit``.
    shock_log_density : float
        Log10 pre-shock density in cm⁻³ (e.g. ``0.0`` = 1 cm⁻³).
        Must be within the HDF5 grid's declared axis, ``[-2, 3]`` (this
        function's own range check enforces exactly this; the range
        previously documented here, ``[0, 3]``, was narrower than what the
        code actually accepted -- #2065). Not all of ``[-2, 3]`` is
        *populated* for every abundance: see :func:`population_envelope`
        for the per-abundance coverage. A model built via the
        ``shock={...}`` grammar group additionally gets a build-time guard
        (``SEDModel._validate_shock_coverage``, private) against silently
        landing in an unpopulated region; a direct call to this function
        does not go through that guard. Continuously interpolated via
        triweight kernel: safe under ``jax.jit``. Raises ``ValueError`` if
        out of range.
    shock_b_over_sqrt_n : float
        Absolute B-field strength in μG (3MdBs MAPPINGS V convention).
        Must be within the HDF5 grid's declared axis, ``[0.0001, 1000]`` μG
        (this function's own range check enforces exactly this; the range
        previously documented here, ``[0.0001, 10]``, was narrower than what
        the code actually accepted -- #2065). Continuously interpolated via
        triweight kernel: safe under ``jax.jit``.  Raises ``ValueError`` if
        out of range.
    shock_abundance : str
        Abundance pattern.  Accepted short names:
        ``"solar"``, ``"2xsolar"`` / ``"twice_solar"``, ``"dopita2005"``,
        ``"lmc"``, ``"smc"``.  Full 3MdBs DB names (e.g.
        ``"Allen2008_Solar"``) also accepted.  ``"allen2008"`` selects the
        hardcoded Allen+2008 Table 5 (solar, n=1 cm⁻³, 100-1000 km/s)
        instead of the grid.  Raises ``ValueError`` for unknown names.
    shock_component : str
        Which emission component to return.  One of ``"shock"``,
        ``"precursor"``, ``"combined"`` (default).  Raises ``ValueError``
        for unknown values.
    templates : ShockTemplateGrid, optional
        Pre-loaded ratio cubes, threaded as a JIT argument so they are not
        baked into the compiled graph as constants (#1694). ``None`` (the
        default) reads them from the module-level cache, which is correct but
        costs 3.73 MB per compile. Supplied automatically by
        :class:`~tengri.components.nebular.shock_model.ShockNebular` on the
        model path; callers using this function directly rarely need it.
    shock_model : str
        ``"mappings"`` (MAPPINGS V, 3MdBs; default) or ``"flury2025"``
        (Flury et al. 2025: 50-1000 km/s, 1e-4-10 uG, 0-5 log10(cm^-3);
        ``shock_abundance`` ignored).
        Raises ``ValueError`` for unknown names.
    shock_logZ_gas : float
        Gas metallicity log10(Z/Zsun) in ``[log10(0.05), log10(2)]``. Read by
        ``"flury2025"`` only; ``"mappings"`` ignores it.

    Returns
    -------
    dict[str, float]
        PyNeb-format line name → luminosity ratio relative to Hβ
        [dimensionless].

    Raises
    ------
    ValueError
        If any parameter is outside the grid bounds or invalid.

    References
    ----------
    .. [1] M. G. Allen, B. A. Groves, M. A. Dopita, R. S. Sutherland and L. J. Kewley,
       "The MAPPINGS III Library of Fast Radiative Shock Models," ApJS, 178, 20 (2008).
       https://doi.org/10.1086/589652
    .. [2] R. S. Sutherland and M. A. Dopita, "Effects of Preionization in Radiative
       Shocks. I. Self-consistent Models," ApJS, 229, 34 (2017).
       https://doi.org/10.3847/1538-4365/aa6541
    .. [3] A. Alarie and C. Morisset, "Extensive Online Shock Model Database,"
       Rev. Mex. Astron. Astrofis., 55, 377 (2019).
       https://doi.org/10.22201/ia.01851101p.2019.55.02.21

    Notes
    -----
    **JIT-compatible**: yes, continuous parameters (velocity, density,
    B-field) are interpolated via ``library_lookup`` (masked PCHIP), safe under
    ``jax.jit``. Discrete parameters (abundance, component) are resolved
    at call time and not traced.

    **Missing grid**: If the MAPPINGS V HDF5 grid is missing, raises
    ``FileNotFoundError`` (#3626); download it via
    ``scripts/download_mappings_templates.py``. ``shock_abundance="allen2008"``
    uses the Allen+2008 Table 5 hardcoded array (solar abundance, n=1 cm⁻³,
    8 velocity points) and needs no grid.

    **Interpolation**: masked PCHIP (node-exact, C¹) over the populated cells of
    velocity, density, and B-field (:mod:`tengri.utils.masked_pchip`); the read is
    jitted, so eager calls reuse one compiled kernel.

    Examples
    --------
    >>> ratios = shock_line_ratios(300.0)  # solar, combined, 300 km/s
    >>> ratios = shock_line_ratios(500.0, shock_component="precursor")
    >>> ratios = shock_line_ratios(400.0, shock_abundance="lmc", shock_log_density=1.0)

    """
    g = _shock_grid(shock_model, shock_abundance)

    # ── HDF5 grid path ─────────────────────────────────────────────
    if g is not None and shock_model == "flury2025":
        _validate_shock_params(
            shock_velocity,
            shock_log_density,
            shock_b_over_sqrt_n,
            shock_abundance,
            shock_component,
            g,
            shock_logZ_gas,
        )
        ratio_array = (
            getattr(templates, f"{shock_component}_ratios")
            if templates is not None
            else g[f"{shock_component}_ratios"]
        )
        # (n_z, n_n, n_v, n_B, n_lines) -> (n_z, n_v, n_B, n_n, n_lines); the clip comes
        # before the log10 so a query outside the hull holds at the edge node.
        b_q = jnp.clip(shock_b_over_sqrt_n, g["b_axis"][0], g["b_axis"][-1])
        ratios_vec = _library_lookup(
            jnp.transpose(ratio_array, (0, 2, 3, 1, 4)),
            (g["logZ_axis"], g["velocities_kms"], jnp.log10(g["b_axis"]), g["log_density_cm3"]),
            (
                jnp.clip(shock_logZ_gas, g["logZ_axis"][0], g["logZ_axis"][-1]),
                jnp.clip(shock_velocity, g["velocities_kms"][0], g["velocities_kms"][-1]),
                jnp.log10(b_q),
                jnp.clip(shock_log_density, g["log_density_cm3"][0], g["log_density_cm3"][-1]),
            ),
            extrapolate=(False, False, False, False),
        )
        return {name: ratios_vec[j] for j, name in enumerate(g["line_names"])}

    if g is not None:
        # Validate before any indexing: raises ValueError for out-of-range inputs
        _validate_shock_params(
            shock_velocity,
            shock_log_density,
            shock_b_over_sqrt_n,
            shock_abundance,
            shock_component,
            g,
        )

        # --- static string → integer index (outside JIT tracing) ---
        i_abund = _resolve_abundance(shock_abundance, g["abundance_names"])

        component_map = {
            "shock": "shock_ratios",
            "precursor": "precursor_ratios",
            "combined": "combined_ratios",
        }
        ratio_field = component_map.get(shock_component, "combined_ratios")
        # Prefer the threaded cube: read from ``g`` it is a closure-captured
        # concrete array and XLA inlines all 3.73 MB of it into every compile
        # (#1694). ``templates`` carries the identical values as a traced
        # argument. The axes below stay concrete either way: they are ~730
        # bytes and the bounds checks above need real numbers.
        ratio_array = getattr(templates, ratio_field) if templates is not None else g[ratio_field]
        # shape: (N_abund, N_n, N_v, N_B, N_lines)

        # Clip all three continuous axes to grid bounds before interpolation
        v_grid = g["velocities_kms"]
        b_grid = g["b_axis"]
        log_den_grid = g["log_density_cm3"]
        v_q = jnp.clip(shock_velocity, v_grid[0], v_grid[-1])
        b_q = jnp.clip(shock_b_over_sqrt_n, b_grid[0], b_grid[-1])
        n_q = jnp.clip(shock_log_density, log_den_grid[0], log_den_grid[-1])

        # Slice out categorical abundance axis → (N_n, N_v, N_B, N_lines)
        # Transpose to (N_v, N_B, N_n, N_lines) so leading dims match axes order
        grid_abund = ratio_array[i_abund]  # (N_n, N_v, N_B, N_lines)
        grid_vbn = jnp.transpose(grid_abund, (1, 2, 0, 3))  # (N_v, N_B, N_n, N_lines)

        # The population mask marks which (density, B) pairs are populated.
        # ``_COMPONENT_MASK_FIELD`` is the single component->mask-field mapping,
        # shared with :func:`population_envelope`'s build-time #2065 guard.
        mask_field_name = _COMPONENT_MASK_FIELD.get(shock_component, "combined_pop_mask")
        mask_abund = g[mask_field_name][i_abund]  # (N_n, N_B)

        # --- Masked PCHIP over the populated cells of the three continuous axes ---
        # Queries are already clipped to the grid, so the masked axes hold at their
        # populated hull (#2575) and the velocity axis reads its node hull.
        axes = (v_grid, b_grid, log_den_grid)
        ratios_vec = _library_lookup(
            grid_vbn,
            axes,
            (v_q, b_q, n_q),
            extrapolate=(False, False, False),
            population_mask=mask_abund,
        )
        # ratios_vec: shape (N_lines,)

        return {name: ratios_vec[j] for j, name in enumerate(g["line_names"])}

    # ── Hardcoded Allen+2008 Table 5 (shock_abundance="allen2008") ──
    v_clip = jnp.clip(shock_velocity, 100.0, 1000.0)
    r_oiii = jnp.interp(v_clip, device_table(_FALLBACK_V), device_table(_FALLBACK_R_OIII))
    r_nii = jnp.interp(v_clip, device_table(_FALLBACK_V), device_table(_FALLBACK_R_NII))
    r_sii = jnp.interp(v_clip, device_table(_FALLBACK_V), device_table(_FALLBACK_R_SII))

    return {
        "OII_3726A": jnp.interp(v_clip, device_table(_FALLBACK_V), device_table(_FALLBACK_R_OII))
        / 2.0,
        "OII_3729A": jnp.interp(v_clip, device_table(_FALLBACK_V), device_table(_FALLBACK_R_OII))
        / 2.0,
        "Hb_4861A": jnp.array(1.0),
        "O3_4959A": r_oiii / _OIII_DOUBLET_RATIO,
        "O3_5007A": r_oiii,
        "OI_6300A": jnp.interp(v_clip, device_table(_FALLBACK_V), device_table(_FALLBACK_R_OI)),
        "HA_6563A": jnp.interp(v_clip, device_table(_FALLBACK_V), device_table(_FALLBACK_R_HA)),
        "NII_6548A": r_nii / _NII_DOUBLET_RATIO,
        "NII_6583A": r_nii,
        "SII_6716A": r_sii / 2.0,
        "SII_6731A": r_sii / 2.0,
    }


#: Reference Hα luminosity the float32 shock path carries the shock shape at, as
#: log10 of erg/s (#1206). The shock SED is exactly linear in L_Hα, so any split
#: of the scale is exact; the split point decides whether float32 survives. A
#: unit-Hα reference puts ~41 dex on one log10 offset, whose Jacobian is inf in
#: float32 while the forward stays finite. At 1e30 the carried array and its
#: derivative both sit well inside float32.
SHOCK_LHA_LOG_REF: float = 30.0


def _shock_line_arrays(
    shock_velocity: float,
    l_shock_halpha: float,
    shock_log_density: float = DEFAULT_SHOCK_LOG_DENSITY,
    shock_b_over_sqrt_n: float = DEFAULT_SHOCK_B_OVER_SQRT_N,
    shock_abundance: str = "solar",
    shock_component: str = "combined",
    templates: ShockTemplateGrid | None = None,
    *,
    shock_model: str = "mappings",
    shock_logZ_gas: float = DEFAULT_SHOCK_LOGZ_GAS,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Compute shock line wavelengths and absolute luminosities.

    Returns a ``(wavelengths_aa, luminosities_lsun)`` tuple, both shape
    ``(N_lines,)``, ordered consistently with the active grid or fallback.

    The absolute scaling anchors on ``l_shock_halpha``:
    ``L_line = (ratio / r_ha) * l_shock_halpha``.

    ``templates`` is forwarded to :func:`shock_line_ratios`; see it for why.
    """
    ratios = shock_line_ratios(
        shock_velocity,
        shock_log_density=shock_log_density,
        shock_b_over_sqrt_n=shock_b_over_sqrt_n,
        shock_abundance=shock_abundance,
        shock_component=shock_component,
        templates=templates,
        shock_model=shock_model,
        shock_logZ_gas=shock_logZ_gas,
    )

    g = _shock_grid(shock_model, shock_abundance)
    if g is not None:
        line_waves = g["line_wavelengths_aa"]
        line_names = g["line_names"]
    else:
        line_waves = device_table(_FALLBACK_LINE_WAVES)
        line_names = _FALLBACK_LINE_NAMES

    # Halpha key in PyNeb format
    ha_key = "HA_6563A"
    if ha_key not in ratios:
        raise KeyError(f"shock line ratios have no {ha_key!r}; available keys: {sorted(ratios)}")
    r_ha = ratios[ha_key]
    # Guard against zero Hα (e.g. query in unmodeled sparse-grid region): when r_ha=0,
    # all other ratios are also 0, so dividing by 1.0 still gives zero luminosities.
    r_ha_safe = jnp.where(r_ha > 0.0, r_ha, jnp.ones_like(r_ha))

    lums = jnp.array(
        [ratios.get(n, jnp.array(0.0)) / r_ha_safe * l_shock_halpha for n in line_names]
    )
    return line_waves, lums


def compute_shock_sed(
    wavelength: jnp.ndarray,
    shock_velocity: float,
    l_shock_halpha: float,
    shock_log_density: float = DEFAULT_SHOCK_LOG_DENSITY,
    shock_b_over_sqrt_n: float = DEFAULT_SHOCK_B_OVER_SQRT_N,
    shock_abundance: str = "solar",
    shock_component: str = "combined",
    line_sigma_kms: float | Callable = 0.0,
    templates: ShockTemplateGrid | None = None,
    *,
    shock_model: str = "mappings",
    shock_logZ_gas: float = DEFAULT_SHOCK_LOGZ_GAS,
) -> jnp.ndarray:
    """Compute shock emission line SED.

    Places MAPPINGS V (3MdBs) shock emission lines on an arbitrary wavelength
    grid as Gaussians of velocity width ``line_sigma_kms`` (a width of 0 is a delta line).

    Parameters
    ----------
    wavelength : array, shape (n_wave,)
        Wavelength grid in Å (rest-frame, increasing).
    shock_velocity : float
        Shock velocity in km/s.
    l_shock_halpha : float
        Total shock Hα luminosity in erg/s (normalization anchor).
    shock_log_density : float
        Log10 pre-shock density in cm⁻³.
    shock_b_over_sqrt_n : float
        Absolute B-field in μG (3MdBs MAPPINGS V).  Snapped to nearest grid point.
    shock_abundance : str
        Abundance set (see ``shock_line_ratios``).
    shock_component : str
        ``"shock"``, ``"precursor"``, or ``"combined"``.
    line_sigma_kms : float, array_like or callable, optional
        Line velocity dispersion [km/s]: a scalar, a width per line, or a callable
        ``kinematics(line_wavelengths) -> (sigma_kms, delta_v_kms)`` (see
        ``render_nebular_lines``).
    templates : ShockTemplateGrid, optional
        Pre-loaded ratio cubes threaded as a JIT argument instead of baked into
        the graph as 3.73 MB of constants (#1694). Forwarded to
        :func:`shock_line_ratios`; ``None`` reads the module-level cache.
    shock_model : str
        ``"mappings"`` or ``"flury2025"``; see :func:`shock_line_ratios`.
    shock_logZ_gas : float
        Gas metallicity log10(Z/Zsun); read by ``"flury2025"`` only.

    Returns
    -------
    ndarray, shape (n_wave,)
        Shock emission SED in erg/s/Hz [erg/s/Hz].

    Notes
    -----
    **JIT-compatible**: yes, all operations use ``jnp`` primitives and
    calls to ``_shock_line_arrays`` and ``_render_lines``.

    **Line placement**: Emission lines are Gaussians integrated over the grid cells
    (a width of 0 puts a line in its cell), normalized by cell width to preserve flux.

    """
    line_waves, line_lums = _shock_line_arrays(
        shock_velocity,
        l_shock_halpha,
        shock_log_density=shock_log_density,
        shock_b_over_sqrt_n=shock_b_over_sqrt_n,
        shock_abundance=shock_abundance,
        shock_component=shock_component,
        templates=templates,
        shock_model=shock_model,
        shock_logZ_gas=shock_logZ_gas,
    )

    return _render_lines(line_waves, line_lums, wavelength, line_sigma_kms)

# SPDX-License-Identifier: BSD-3-Clause
"""Precompute adapter for MAPPINGS III+V shock emission model.

Implements :class:`~tengri.forward.precompute.protocol.PrecomputeModule` for
the Allen+2008 MAPPINGS III and Alarie+Morisset 2019 MAPPINGS V shock grids,
exposing a 4D preintegrated line-luminosity grid:

    (shock_velocity, shock_b_over_sqrt_n, shock_log_density, shock_abundance)

with discrete abundance selections and continuous velocity/B-field/density
interpolation via triweight kernel. Lines are preintegrated through filter
curves via a precomputed ``(n_lines, n_filt)`` weight matrix.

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

"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from tengri.components.nebular._constants import (
    _LSUN_ERG,
)
from tengri.components.nebular.shock import (
    _load_mappings_grids,
    _resolve_abundance,
    _shock_grid,
)
from tengri.observation.line_projection import grid_share
from tengri.utils.band_projection import delta_line_matrix
from tengri.utils.filter_convention import FilterConvention
from tengri.utils.grid_interp import (
    library_lookup,
)
from tengri.utils.interpolation import edges_for_grid
from tengri.utils.physics_constants import C_KM_S

# Axis parameters for shock grid.
# Note: shock_abundance is discrete and selected at build time.
AXIS_PARAMS: tuple[str, ...] = (
    "shock_velocity",
    "shock_b_over_sqrt_n",
    "shock_log_density",
)


def precompute(
    filter_waves: list,
    filter_trans: list,
    redshift: float,
    parameters: Any,
    *,
    shock_abundance: str = "solar",
    shock_component: str = "combined",
    shock_model: str = "mappings",
    convention: FilterConvention,
) -> dict:
    """Build preintegrated MAPPINGS shock grid, auto-collapsing Fixed axes.

    Loads the HDF5 grid (or hardcoded fallback), selects an abundance and
    component, then preintegrates emission lines through filter curves.

    Parameters
    ----------
    filter_waves : list[ndarray]
        Wavelength grid per filter [Angstrom], observed frame.
    filter_trans : list[ndarray]
        Transmission per filter (0–1).
    redshift : float
        Source redshift. [dimensionless]
    parameters : Parameters or None
        Parameters spec, used to detect Fixed-axis parameters.
    shock_abundance : str, keyword-only
        Abundance set: ``"solar"``, ``"2xsolar"``, ``"dopita2005"``, ``"lmc"``,
        or ``"smc"``. Or full name from database. Default: ``"solar"``.
    shock_component : str, keyword-only
        Component: ``"shock"``, ``"precursor"``, or ``"combined"``.
        Default: ``"combined"``.
    shock_model : str, keyword-only
        Only ``"mappings"`` is supported: the Flury grid has a fourth axis
        (metallicity) that this 3-axis table does not carry.

    Returns
    -------
    dict
        Keys:

        - ``line_wavelengths``: (n_lines,) array [Angstrom].
        - ``ha_index``: index of the Halpha line in the line list.
        - ``grid_axes``: tuple of full grid axes (jax arrays).
        - ``axes``: tuple of remaining (non-collapsed) grid axes.
        - ``line_ratios_grid``: grid of line-to-Hβ ratios.
        - ``_preint``: metadata (axes, edges).

    References
    ----------
    .. [1] M. G. Allen, B. A. Groves, M. A. Dopita, R. S. Sutherland and L. J. Kewley,
           "The MAPPINGS III Library of Fast Radiative Shock Models," ApJS, 178, 20 (2008).
    .. [3] A. Alarie and C. Morisset, "Extensive Online Shock Model Database,"
           Rev. Mex. Astron. Astrofis., 55, 377 (2019).

    Notes
    -----
    **JIT-compatible**: no, this is a build-time function using NumPy.

    The abundance and component are chosen at precompute time, not at runtime.
    Continuous parameters (velocity, B-field, density) use triweight
    interpolation at runtime.

    """
    if shock_model != "mappings":
        raise ValueError(
            f"The shock precompute table supports shock_model='mappings' only, got "
            f"{shock_model!r}: the Flury grid has a metallicity axis it does not carry."
        )
    grids = _load_mappings_grids()

    if grids is None or "mappings5" not in grids:
        raise ValueError(
            "MAPPINGS shock grid not found. Download via scripts/download_mappings_templates.py"
        )

    g = grids["mappings5"]

    # Resolve abundance and component indices
    i_abund = _resolve_abundance(shock_abundance, g["abundance_names"])

    component_map = {
        "shock": "shock_ratios",
        "precursor": "precursor_ratios",
        "combined": "combined_ratios",
    }
    ratio_array = g[component_map.get(shock_component, "combined_ratios")]
    # Shape: (N_abund, N_n, N_v, N_B, N_lines)

    # Build the (n_lines, n_filt) filter projection matrix
    len(g["line_names"])
    len(filter_waves)
    line_waves = np.asarray(g["line_wavelengths_aa"])
    line_weight_matrix = delta_line_matrix(
        line_waves, filter_waves, filter_trans, redshift, convention
    )

    # Grid axes: (velocity, B-field, log_density) from shock grid
    v_grid = np.asarray(g["velocities_kms"])
    b_grid = np.asarray(g["b_axis"])
    log_den_grid = np.asarray(g["log_density_cm3"])

    axes_np = (
        v_grid,
        b_grid,
        log_den_grid,
    )

    axes_jax = tuple(jnp.asarray(ax) for ax in axes_np)

    # Slice out abundance axis → (N_n, N_v, N_B, N_lines)
    # Transpose to (N_v, N_B, N_n, N_lines) for consistent axis ordering
    grid_abund = ratio_array[i_abund]  # (N_n, N_v, N_B, N_lines)
    grid_vbn = np.transpose(grid_abund, (1, 2, 0, 3))  # (N_v, N_B, N_n, N_lines)

    # Auto-collapse: identify Fixed axes
    fixed: dict[int, float] = {}
    if parameters is not None:
        for i, pname in enumerate(AXIS_PARAMS):
            if parameters.is_fixed(pname):
                fixed[i] = float(parameters.fixed_value(pname))

    remaining_axes = tuple(ax for i, ax in enumerate(axes_jax) if i not in fixed)

    return {
        "line_wavelengths": jnp.asarray(line_waves),
        "ha_index": list(g["line_names"]).index("HA_6563A"),
        "line_weight_matrix": jnp.asarray(line_weight_matrix),
        "line_ratios_grid": jnp.asarray(grid_vbn),
        "grid_axes": axes_jax,
        "axes": remaining_axes,
        "_preint_edges": tuple(edges_for_grid(np.asarray(ax)) for ax in axes_np),
        "_collapsed_axes": fixed,
    }


def build_lookup(preint: dict, **kwargs: Any) -> dict:
    """Build the runtime MAPPINGS shock emission lookup from preintegrated data.

    Returns a callable with signature::

        fn(l_shock_halpha, shock_velocity, shock_b_over_sqrt_n, shock_log_density)
            -> (line_wavelengths, line_lum)

    Returns
    -------
    dict
        Keys:

        - ``predict_lines``: JIT-compiled callable.
        - ``line_wavelengths``: line vacuum wavelengths [Angstrom].

    Notes
    -----
    **JIT-compatible**: yes, the returned function is fully JAX-native.

    **Gradient-safe**: yes, triweight interpolation is fully differentiable.

    """
    line_wavelengths = preint["line_wavelengths"]
    line_ratios_grid = preint["line_ratios_grid"]
    grid_axes = preint["grid_axes"]
    collapsed_axes = preint.get("_collapsed_axes", {})
    # A hand-built table without the index anchors on its last line.
    ha_index = preint.get("ha_index", -1)

    @jax.jit
    def predict_lines(l_shock_halpha, *free_axis_vals):
        """Compute MAPPINGS shock emission lines via triweight interpolation.

        Parameters
        ----------
        l_shock_halpha : float
            Total shock Hα luminosity [erg/s] (normalization anchor).
        *free_axis_vals : tuple of float
            Per remaining axis values (after collapse): velocity [km/s],
            B-field [μG], log_density [cm^-3].

        Returns
        -------
        wavelengths : ndarray, shape (n_lines,)
            Line vacuum wavelengths [Angstrom].
        luminosities : ndarray, shape (n_lines,)
            Line luminosities [L_sun], scaled by Hα and normalized to unity
            Hα ratio.

        """
        # Reconstruct full grid point from free params and fixed values
        full_point = []
        free_idx = 0
        for axis_idx in range(len(grid_axes)):
            if axis_idx in collapsed_axes:
                full_point.append(collapsed_axes[axis_idx])
            else:
                full_point.append(free_axis_vals[free_idx])
                free_idx += 1

        # PCHIP lookup over all axes jointly (#2861); clamps to the grid per axis.
        ratios_interp = library_lookup(line_ratios_grid, grid_axes, full_point)
        # ratios_interp: shape (n_lines,)

        # Normalize to unity H-alpha ratio, found by name
        r_ha = ratios_interp[ha_index]
        r_ha_safe = jnp.where(r_ha > 0.0, r_ha, jnp.ones_like(r_ha))

        # L_line = (ratio / r_ha) * l_shock_halpha
        line_lum = (ratios_interp / r_ha_safe) * l_shock_halpha / _LSUN_ERG

        return line_wavelengths, line_lum

    return {
        "predict_lines": predict_lines,
        "line_wavelengths": line_wavelengths,
    }


def shock_band_coefficients(
    filter_waves: list,
    filter_trans: list,
    redshift: float,
    wave: object,
    line_sigma_kms: object,
    line_delta_v_kms: object,
    *,
    convention: FilterConvention,
    shock_model: str = "mappings",
) -> object:
    """Band of one unit-luminosity shock line through each filter, both frames.

    The composable shock renders its lines at the width and offset of the observation's
    kinematic groups, and the band of a line is linear in its luminosity. The filter band of
    the shock SED is therefore the luminosity vector contracted with these coefficients,
    exactly, at any shock velocity, B-field, density and H-alpha normalization (#2324).

    Parameters
    ----------
    filter_waves, filter_trans : list of array_like
        Filter curves, one per band (the padded set the photometry path uses).
    redshift : float
        Source redshift for the observed frame. A single Fixed value.
    wave : array_like, shape (n_wave,)
        Rest-frame SED wavelength grid [Angstrom].
    line_sigma_kms, line_delta_v_kms : array_like, shape (n_lines,)
        Width and offset of each MAPPINGS V line [km/s], from the observation's kinematic
        groups (``line_kinematics_at``).
    shock_model : str, keyword-only
        The shock library whose line list the coefficients follow: ``"mappings"``
        or ``"flury2025"``.

    Returns
    -------
    ndarray, shape (n_lines, 2, n_filt) or None
        Observed (index 0, at ``redshift``) and rest (index 1, at 0) band of a
        unit-luminosity line [erg/s/Hz per erg/s]; ``n_lines`` follows the
        line list of the ``shock_model`` grid. None when the grid is absent,
        since the backend then runs on a different line list.

    Notes
    -----
    **JIT-compatible**: no, build-time only.
    """
    grid = _shock_grid(shock_model)
    if grid is None:
        return None
    line_waves = np.asarray(grid["line_wavelengths_aa"], dtype=np.float64)
    # The band of a line is its Gaussian profile through the filter, not the node spike the
    # SED renders it as (#4255): the same response the exact projection reads, so the two
    # paths agree line by line. Only the share of the profile on the SED grid counts.
    centers = line_waves * (1.0 + np.asarray(line_delta_v_kms) / C_KM_S)
    share = np.asarray(grid_share(wave, centers, line_sigma_kms))[:, None]
    rows = [
        delta_line_matrix(
            line_waves,
            filter_waves,
            filter_trans,
            frame_z,
            convention,
            sigma_kms=np.asarray(line_sigma_kms, dtype=np.float64),
            delta_v_kms=np.asarray(line_delta_v_kms, dtype=np.float64),
        )
        * share
        for frame_z in (float(redshift), 0.0)
    ]
    return np.stack(rows, axis=1)


#: Band-table slots this adapter provides, read through :func:`band_table`.
BAND_SLOTS: tuple[str, ...] = ("band_table",)


def _band_table_refusal(ctx, shock, stellar) -> str | None:
    """Why the shock line-band coefficients must not engage, or None (#2324)."""
    if not ctx.wave_precomp:
        return "approx=WavePrecomp() not enabled"
    if shock is None:
        return "no composable shock component"
    if "redshift" not in ctx.spec.fixed_params or ctx.z_nodes is not None:
        return "redshift is a runtime input (the band coefficients are built at one redshift)"
    st = getattr(stellar, "_state", None)
    if st is None or getattr(st, "phot_fw_padded", None) is None:
        return "the photometry filter cache is absent (no WavePrecomp filters)"
    return None


def band_table(ctx, *, component: str, slot: str):
    """Build the shock line-band coefficients, or the refusal that says why they are absent.

    The coefficients are built at the model's one fixed redshift on the chain's photometry
    filter cache, and the line list is that of the shock component's own grid.
    """
    from tengri.components.nebular._shared import free_line_kinematics, rendered_line_kinematics
    from tengri.components.nebular.shock_model import ShockNebular
    from tengri.forward.precompute.band_table import BandTable, Decline

    shock = next((c for c in ctx.chain if isinstance(c, ShockNebular)), None)
    stellar = next((c for c in ctx.chain if getattr(c, "name", "") == "stellar"), None)
    reason = _band_table_refusal(ctx, shock, stellar)
    if reason is not None:
        return Decline(reason)
    grid = _shock_grid(shock.config.model, shock.config.abundance)
    if grid is None:
        return Decline(
            "abundance='allen2008' runs on the hardcoded table, so the line list is not fixed"
        )
    waves = grid["line_wavelengths_aa"]
    free = free_line_kinematics(ctx, waves)
    if free:
        return Decline(
            f"{free} is free (line band coefficients are fixed at one width and offset per line)"
        )
    sigma_kms, delta_v_kms, _ = rendered_line_kinematics(ctx, waves)
    st = stellar._state
    coeff = shock_band_coefficients(
        st.phot_fw_padded,
        st.phot_ft_padded,
        float(ctx.spec.fixed_value("redshift")),
        ctx.wave,
        sigma_kms,
        delta_v_kms,
        convention=ctx.bands.convention,
        shock_model=shock.config.model,
    )
    if coeff is None:
        return Decline("the shock line grid is absent, so the line list is not fixed")
    return BandTable(coeff)

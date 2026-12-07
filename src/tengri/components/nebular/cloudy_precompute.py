# SPDX-License-Identifier: BSD-3-Clause
"""Precompute adapter for CLOUDY nebular grid.

CLOUDY is unusual: its preintegration happens inside the
:class:`CloudyGridBackend` init path because the grid shape depends on the
loaded HDF5 file.  This module exposes the Protocol surface so the registry
lookup works uniformly; callers should construct the backend via the normal
configuration path, and access its preintegrated state via the backend
attributes.

The auto-collapse for `met_logzsol`, `age`, and `neb_logU` Fixed parameters is
already wired inside `CloudyGridBackend._preintegrate_photometry` (see
cloudy_grid.py:360-434).  This module documents the axis mapping.
"""

from __future__ import annotations

import numpy as np

from tengri.utils.filter_convention import FilterConvention

# CLOUDY continuum grid axes: (log_met, log_age, log_U). The line grid uses
# the same axes. Auto-collapse is currently done at backend init: see
# CloudyGridBackend._preintegrate_photometry in cloudy_grid.py.
AXIS_PARAMS: tuple[str, ...] = ("met_logzsol", "log_age", "neb_logU")

# "log_age" is an internal grid-axis label, not a declared user parameter.
# It is intentionally not collapsed by the collapse_fixed_axes logic; the
# CLOUDY backend handles its own axis management. See issue #1827.
INTERNAL_AXES: frozenset[str] = frozenset({"log_age"})


def _span(parameters: object, name: str) -> tuple[float, float] | None:
    """Support of a declared parameter: its prior bounds, or a Fixed value as a point.

    Returns None when the spec does not declare ``name`` (the caller decides
    what an absent parameter means).
    """
    if name in parameters.free_params:
        return tuple(float(b) for b in parameters.get_distribution(name).bounds)
    if name in parameters.fixed_params:
        value = float(parameters.fixed_value(name))
        return (value, value)
    return None


def nebular_axis_ranges(parameters: object) -> tuple[tuple[float, float], tuple[float, float]]:
    """Absolute (log10 Z_gas, log10 U) ranges the spec can reach.

    ``neb_logZ_gas`` is solar-relative and the table takes it absolute. When
    the spec does not declare it, the gas is tied to the stellar metallicity
    (``CloudyGridBackend`` reads ``neb_logZ_gas=None`` as tied), so the
    ``met_logzsol`` support is used.
    """
    from tengri.parameters.translate import LOG10_ZSUN

    gas = _span(parameters, "neb_logZ_gas")
    if gas is None:
        met = _span(parameters, "met_logzsol") or (0.0, 0.0)
        gas = met
    z_abs = (gas[0] + LOG10_ZSUN, gas[1] + LOG10_ZSUN)
    u_span = _span(parameters, "neb_logU")
    if u_span is None:
        # Declared NEB_LOGU_DEFAULT when absent (component.py common kwargs).
        from tengri.components.nebular.nebular_grid_precompute import NEB_LOGU_DEFAULT

        u_span = (float(NEB_LOGU_DEFAULT), float(NEB_LOGU_DEFAULT))
    return z_abs, u_span


def precompute(
    filter_waves: list,
    filter_trans: list,
    redshift: float,
    parameters: object = None,
    *,
    backend: object = None,
    wave: object = None,
    line_sigma_kms: object = None,
    line_delta_v_kms: object = None,
    convention: FilterConvention,
    **kwargs: object,
) -> object:
    """Build the age-resolved CLOUDY band table, or return None (#2324).

    With no ``backend`` this stays the Protocol marker it always was: CLOUDY
    preintegration runs inside :class:`CloudyGridBackend`. With a backend, it
    builds the band table of :mod:`cloudy_band_table` for the fixed filters,
    redshift and line width, and returns it only when the table's (Z_gas, logU)
    axes contain the spec's reachable ranges. Otherwise it returns None, and the
    caller keeps the per-call path.

    Parameters
    ----------
    filter_waves : list
        Filter wavelength arrays [Angstrom] (observed frame).
    filter_trans : list
        Filter transmission curves (unitless).
    redshift : float
        Source redshift (a single Fixed value).
    parameters : Parameters, optional
        Parameter spec; supplies the priors of ``neb_logZ_gas`` and ``neb_logU``.
    backend : CloudyGridBackend, keyword-only, optional
        The nebular backend whose grid, Q_H table and young bins are tabulated.
    wave : array_like, keyword-only, optional
        SED wavelength grid the per-call path projects onto (``state.wave``).
    line_sigma_kms, line_delta_v_kms : array_like, shape (n_lines,), keyword-only, optional
        Fixed velocity width and offset of each line of the backend's catalog [km/s],
        from ``line_kinematics_at``; required with ``backend``.
    convention : FilterConvention, keyword-only
        Bandpass weight of the table's band integrals, the observation's.
    **kwargs
        Ignored, for Protocol consistency.

    Returns
    -------
    CloudyBandTable or None
        None when no backend is given or the axes do not cover the priors.

    Notes
    -----
    **JIT-compatible**: no, build-time only.
    """
    if backend is None:
        return None
    if wave is None or line_sigma_kms is None or line_delta_v_kms is None:
        raise ValueError(
            "cloudy precompute with a backend needs wave=, line_sigma_kms= and line_delta_v_kms="
        )
    from tengri.components.nebular.cloudy_band_table import (
        build_cloudy_band_table,
        table_covers,
    )

    table = build_cloudy_band_table(
        backend,
        wave,
        filter_waves,
        filter_trans,
        float(redshift),
        line_sigma_kms,
        line_delta_v_kms,
        convention=convention,
    )
    if parameters is not None:
        z_range, u_range = nebular_axis_ranges(parameters)
        if not table_covers(table, z_range, u_range):
            return None
    return table


def build_lookup(preint: object, **kwargs: object) -> object:
    """Protocol marker for CLOUDY runtime lookup (handled internally).

    CLOUDY runtime lookup is internal to CloudyGridBackend; no Protocol-level
    lookup function is exposed here. This function serves as a Protocol marker.

    Parameters
    ----------
    preint : object
        Unused: CLOUDY preintegration is handled inside CloudyGridBackend.
    **kwargs
        Additional arguments (ignored for Protocol consistency).

    Returns
    -------
    None
        CLOUDY runtime lookup is performed directly in CloudyGridBackend.

    Notes
    -----
    **JIT-compatible**: no, returns None (metadata function).

    """
    return None


#: Band-table slots this adapter provides, read through :func:`band_table`.
BAND_SLOTS: tuple[str, ...] = ("band_table",)

#: Free ``neb_*`` / ``gas_*`` / ``ionspec_*`` parameters the CLOUDY band table
#: can absorb. Its axes are (Z_gas, logU); Q_H and the k-factor are runtime.
CLOUDY_TABLE_FREE_OK: frozenset[str] = frozenset(
    {"neb_logU", "neb_logZ_gas", "neb_fesc", "neb_fesc_lya", "neb_fdust_frac"}
)


def _rendered_line_kinematics(ctx, nebular):
    """Width, offset and parameter names of the lines the CLOUDY backend renders.

    Returns ``(sigma_kms, delta_v_kms, names)``: the per-line values from the
    observation's kinematic groups at the spec's Fixed values (``line_kinematics_at``),
    and the names of the group parameters any rendered line reads.
    """
    from tengri.observation.eline_marginalization import (
        kinematic_membership,
        kinematic_param_names,
        line_kinematics_at,
    )

    waves = np.asarray(nebular.backend.grid.line_wavelengths, dtype=np.float64)
    membership = kinematic_membership(ctx.observation, waves)
    names = tuple(
        name
        for index in sorted(set(membership.index.tolist()))
        for name in kinematic_param_names(membership.groups[index])
    )
    fixed = {n: float(ctx.spec.fixed_value(n)) for n in names if n in ctx.spec.fixed_params}
    sigma, delta_v = line_kinematics_at({}, fixed, ctx.observation, waves)
    return np.asarray(sigma), np.asarray(delta_v), names


def _free_line_kinematics(ctx, nebular) -> str:
    """Names of the free kinematic parameters a rendered line reads, comma-joined ('' if none)."""
    _, _, names = _rendered_line_kinematics(ctx, nebular)
    return ", ".join(n for n in names if n in ctx.spec.free_params)


def _band_table_refusal(ctx, nebular) -> str | None:
    """Why the CLOUDY band table must not engage, or None when it may.

    The gate of #2324: every condition under which the table would differ
    from the per-call path, or would not be built from the same inputs.
    """
    from tengri.components.nebular.cloudy_grid import CloudyGridBackend
    from tengri.components.nebular.nebular_grid_precompute import _dig_may_be_active

    if not ctx.wave_precomp:
        return "approx=WavePrecomp() not enabled"
    if nebular is None or not isinstance(nebular.backend, CloudyGridBackend):
        return "the nebular backend is not the CLOUDY grid"
    # The band table's (Z, U) contraction reads with the backend's own scheme: node-exact
    # PCHIP (the default, cloudy_band_table._pchip_log) or bilinear ("linear",
    # cloudy_band_table._bilinear_log). Triweight has no table read, so it is refused.
    if nebular.backend._grid_interp not in ("pchip", "linear"):
        return (
            f"the CLOUDY backend interpolates with grid_interp="
            f"{nebular.backend._grid_interp!r}; the band table reproduces only 'pchip' "
            f"and 'linear'"
        )
    if _dig_may_be_active(ctx.spec):
        return "the diffuse ionized gas may be active (neb_dig_frac is not pinned to zero)"
    if "redshift" not in ctx.spec.fixed_params or ctx.z_nodes is not None:
        return "redshift is a runtime input (the band table is built at one redshift)"
    free_kinematics = _free_line_kinematics(ctx, nebular)
    if free_kinematics:
        return (
            f"{free_kinematics} is free (line band coefficients are fixed at one width and offset "
            f"per line)"
        )
    bad = sorted(
        p
        for p in ctx.spec.free_params
        if p.startswith(("neb_", "gas_", "ionspec_")) and p not in CLOUDY_TABLE_FREE_OK
    )
    if bad:
        return f"free nebular parameters outside the table's axes: {bad}"
    state = nebular._state
    if state is None or state.filter_waves is None:
        return "the nebular filter cache is absent (no WavePrecomp filters)"
    return None


def band_table(ctx, *, component: str, slot: str):
    """Build the CLOUDY band table of ``component``, or the refusal that says why it is absent.

    The table is built at the model's one fixed redshift from the nebular backend of the
    chain, and returned only when its (Z_gas, logU) axes contain the spec's priors.
    """
    from tengri.components.nebular.component import NebularSEDComponent
    from tengri.forward.precompute.band_table import BandTable, Decline

    nebular = next((c for c in ctx.chain if isinstance(c, NebularSEDComponent)), None)
    reason = _band_table_refusal(ctx, nebular)
    if reason is not None:
        return Decline(reason)
    sigma_kms, delta_v_kms, _ = _rendered_line_kinematics(ctx, nebular)
    table = precompute(
        nebular._state.filter_waves,
        nebular._state.filter_trans,
        float(ctx.spec.fixed_value("redshift")),
        parameters=ctx.spec,
        backend=nebular.backend,
        wave=ctx.wave,
        line_sigma_kms=sigma_kms,
        line_delta_v_kms=delta_v_kms,
        convention=ctx.bands.convention,
    )
    if table is None:
        return Decline(
            "the table's (Z_gas, logU) axes do not contain the spec's priors "
            "for neb_logZ_gas and neb_logU"
        )
    return BandTable(table)

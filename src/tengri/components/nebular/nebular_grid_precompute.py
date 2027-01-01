# SPDX-License-Identifier: BSD-3-Clause
r"""Adaptive-axis nebular line grid: variable ionization via precompute (#950).

Generalizes the fixed-ionization line-per-Q_H table (#955) to a grid over the
ionization parameters that are **free** in a given model. Cue makes each
nebular line luminosity exactly linear in the hydrogen-
ionizing photon rate Q_H. For one star formation history the per-Q_H factor
depends only on the stellar metallicity (which sets the ionizing-spectrum shape)
and the gas conditions (logU, gas-phase metallicity). Where it also depends on
stellar age (composite Cue, CLOUDY, CB19) the table stands for the history it was
built on, and a model whose history can change is refused (#4569). So

.. math::

    F_{\rm line}(\theta) = \frac{n_{\rm ion}(\theta)\,
        \ell\bigl(Z_\star, \log U, \log Z_{\rm gas}\bigr)}{4\pi\,d_L(z)^2}

where :math:`\ell` is a stored **luminosity per Q_H** (distance-independent, so
the cosmology is applied at the evaluation redshift) interpolated over whichever
of ``met_logzsol`` / ``neb_logU`` / ``neb_logZ_gas`` are free. Fixed parameters
are baked into the grid at their spec value, so a tighter setup gets a smaller,
faster grid automatically:

* all three fixed  → 0 axes (one template; pure Q_H scaling: the #955 case);
* ``neb_logU`` free → 1 axis;
* ``neb_logU`` + ``neb_logZ_gas`` free → 2 axes; …

Interpolation is **node-exact** monotone-cubic PCHIP
(:func:`tengri.utils.grid_interp.interp_nd_pchip`, the SKIRTOR pattern) in
log10-luminosity space, so the reconstruction is exact at grid nodes,
JIT/gradient-safe, and free of the smoothing bias a kernel smoother introduces on
the steeply logU-varying lines. The ionizing-spectrum shape is
**not** a grid axis: at a given history it is carried by the ``met_logzsol`` axis
(#1018).

When a dust component takes the nebular emission from the grid (has a stellar
energy-balance LUT), the grid includes dust-channel fields: observed and
rest-frame sub-band nebular photometry, flux-weighted wavelength per sub-band,
and dust-absorbed nebular luminosity per unit Q_H on the optical-depth grid
(signed to preserve the dust screen's direction of integration).

See issue #950.
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import itertools
import math
import warnings

import jax
import jax.numpy as jnp
import numpy as np

from tengri.components.nebular._params import (
    DEFAULT_NEB_FDUST_FRAC,
    DEFAULT_NEB_FESC,
    PARAMS as _NEB_PARAM_DECLARATIONS,
)
from tengri.components.nebular._shared import _FixedLineCells
from tengri.components.nebular.component import NebularSEDComponent
from tengri.components.nebular.gutkin16 import LYA_WAVE_AA
from tengri.components.nebular.ionizing_spectrum import straight_through_clip
from tengri.components.nebular.nebular_band_z import (
    continuum_band_from_slab,
    continuum_z_slab,
    continuum_ztable,
    delta_line_band_kernel,
    ln1pz_grid,
    z_bracket,
)
from tengri.components.nebular.nebular_grid_dust_build import (
    _build_dust_channels,
    _nebular_eb_channel,  # noqa: F401  (re-exported build helper)
    _nebular_screen_for,  # noqa: F401  (re-exported build helper)
    _nebular_subband_channels,
)
from tengri.components.stellar.reference_history import (
    reference_history_params,
    stellar_config_of,
)
from tengri.config.exceptions import PrecomputeRefusal, TengriError
from tengri.observation.eline_marginalization import line_kinematics_at
from tengri.observation.line_projection import grid_share
from tengri.parameters.resolve import merge_fixed_params
from tengri.parameters.translate import LOG10_ZSUN
from tengri.protocols.component import declared_default
from tengri.utils.filter_convention import FilterConvention
from tengri.utils.grid_interp import interp_nd_pchip
from tengri.utils.host_array import device_table
from tengri.utils.physics_constants import C_KM_S, LYMAN_LIMIT_AA
from tengri.utils.scale import apply_log10_scale, log10_four_pi_dl2, pow10, representable_floor


def _log10_four_pi_dl2(redshift) -> jnp.ndarray:
    """log10(4 pi d_L(z)^2) [dex]: the line luminosity -> observed flux divisor."""
    from tengri.cosmology import luminosity_distance

    dl_cm = jnp.asarray(luminosity_distance(jnp.asarray(redshift))).reshape(())
    return log10_four_pi_dl2(dl_cm)


#: Parameters that may become grid axes when free. ``met_logzsol`` sets the
#: ionizing-spectrum shape; ``neb_logU`` / ``neb_logZ_gas`` are the gas
#: conditions. ``neb_fesc`` and ``neb_fdust_frac`` are applied at reconstruction
#: (table built at zero for both, every channel scaled by ``lyc_dust_escape_factor``),
#: and the ionizing-spectrum params are SSP-derived. ``neb_logU`` also joins the
#: axes whenever DIG mixing could be active, even when it is itself Fixed (#2222):
#: see ``_dig_may_be_active``.
_CANDIDATE_AXES = ("met_logzsol", "neb_logU", "neb_logZ_gas")

#: Nebular parameters applied at reconstruction as one scalar on every channel
#: (``lyc_dust_escape_factor``). The table is built at zero for both.
_RECONSTRUCTION_SCALED = ("neb_fesc", "neb_fdust_frac")
#: Nebular parameters applied at reconstruction by mixing two lookups (#2222).
_RECONSTRUCTION_MIXED = ("neb_dig_frac", "neb_dig_delta_logU")
#: Name stems of the kinematic parameters (width and offset of the default and every named
#: group): the grid renders its lines at the build-time values, so a free one is baked.
_LINE_KINEMATIC_STEMS = ("eline_sigma_kms", "eline_delta_v_kms")
#: Prefixes of the parameters the nebular component owns.
_NEBULAR_PREFIXES = ("neb_", "ionspec_", "gas_")
#: Prefixes of the stellar-metallicity parameters. They set the ionizing spectrum, and only
#: ``met_logzsol`` is an axis: a history (ramp, bins, ...) or a scatter is baked (#4412).
_METALLICITY_PREFIXES = ("met_", "chem_")


def grid_baked_free_params(spec) -> tuple[str, ...]:
    """Free parameters the per-Q_H grid holds at their build value.

    A nebular or stellar-metallicity parameter is either a grid axis, applied at
    reconstruction, or baked into every node. Derived from the parameter namespace, so a
    parameter the grid does not handle is reported without being listed here.

    Parameters
    ----------
    spec : Parameters
        The model's parameter specification.

    Returns
    -------
    tuple of str
        Sorted names; empty when the grid represents every free parameter it depends on.
    """
    handled = set(_CANDIDATE_AXES) | set(_RECONSTRUCTION_SCALED) | set(_RECONSTRUCTION_MIXED)
    return tuple(
        sorted(
            name
            for name in spec.untied().free_params
            if (name.startswith(_NEBULAR_PREFIXES + _METALLICITY_PREFIXES) and name not in handled)
            or name.startswith(_LINE_KINEMATIC_STEMS)
        )
    )


#: Fallback grid bounds used ONLY when a free axis's prior exposes no finite
#: support (e.g. an unbounded Gaussian). Kept at least as wide as the standard
#: priors (met_logzsol ~ Uniform(-2, 0.2/0.5)) so the fallback still spans the
#: sampled region: the primary path reads the prior's actual bounds.
_DEFAULT_RANGE = {
    "met_logzsol": (-2.0, 0.5),
    "neb_logU": (-4.0, -1.0),
    "neb_logZ_gas": (-1.0, 0.5),
    # Only reached if neb_dig_delta_logU is free with a prior exposing no
    # finite bounds; mirrors its registered Uniform(-4, 0) support (#2222).
    "neb_dig_delta_logU": (-4.0, 0.0),
}

#: ``neb_logU``'s declared registry default (#2222): the query-point value
#: used for the HII lookup when ``neb_logU`` joins ``axis_names`` purely
#: because DIG mixing could be active and the caller's params dict does not
#: carry an explicit value for it (a Fixed parameter is not guaranteed
#: present in every params dict a caller builds by hand). Read from the one
#: declaration (``NebularSEDComponent``'s ``PARAMS``) rather than repeated as
#: a literal, so this and ``component.py``'s own ``common_kwargs`` default
#: cannot drift apart.
NEB_LOGU_DEFAULT: float = declared_default(_NEB_PARAM_DECLARATIONS, "neb_logU")

#: ``neb_dig_delta_logU``'s declared registry default, for the same reason
#: (used only internally, by :func:`_dig_delta_logU_support`).
_NEB_DIG_DELTA_LOGU_DEFAULT: float = declared_default(
    _NEB_PARAM_DECLARATIONS, "neb_dig_delta_logU"
)

#: Extra resolution on the ``met_logzsol`` axis relative to the smooth gas axes.
#:
#: Applied **only** when the met axis cannot be snapped to the SSP metallicity
#: nodes (``snap_met_to_ssp_nodes=False``, or a model exposing no SSP metallicity
#: grid). A snapped axis has a knot on every node, where the forward's tangents
#: change; an unsnapped one has to resolve them by density, so it needs the extra
#: points more (#1020, #3516).
_MET_AXIS_DENSITY_FACTOR = 2

#: A uniform grid point within this fraction of a cell width of an SSP metallicity
#: node is dropped in favor of the node (see :func:`_snap_axis_to_nodes`), so
#: snapping never creates a near-degenerate interpolation cell.
_SNAP_MERGE_FRAC = 0.25

#: Points used for an axis the caller did not resolve explicitly: both the
#: scalar default and the per-axis fallback for a dict that omits an axis.
_DEFAULT_N_GRID = 16

#: Fewest points an interpolation axis can carry. One knot cannot interpolate;
#: an axis that should not vary belongs fixed in the spec, not shrunk to a point.
_MIN_N_GRID = 2


def validate_n_grid(n_grid):
    """Validate a scalar or per-axis ``n_grid`` before any grid is built.

    Parameters
    ----------
    n_grid : int or dict
        Points per free ionization axis. A scalar applies to every axis; a dict
        ``{axis_name: n}`` sets axes individually and falls back to
        :data:`_DEFAULT_N_GRID` for any it omits.

    Returns
    -------
    None

    Raises
    ------
    TypeError
        If ``n_grid``, or any dict value, is not an integer.
    ValueError
        If a dict key names something that is not a griddable axis, or any
        resolution is below :data:`_MIN_N_GRID`.

    Notes
    -----
    Runs both at :class:`~tengri.forward.sed_model.FeaturePrecomp` construction
    and again inside :func:`precompute_nebular_grid`, so a misspelled axis raises
    where it was written. Before #1311 an unrecognized key was silently dropped
    by the ``dict.get(name, default)`` lookup and the axis quietly took the
    default resolution: the user got a grid they did not ask for, with no
    warning.
    """

    def _check_one(value, where):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise TypeError(
                f"n_grid{where} must be an integer; got {type(value).__name__} ({value!r})."
            )
        if int(value) < _MIN_N_GRID:
            raise ValueError(
                f"n_grid{where} must be >= {_MIN_N_GRID} (an interpolation axis needs at "
                f"least two knots); got {value}. To drop an axis entirely, fix its "
                f"parameter in the spec rather than shrinking its grid."
            )

    if isinstance(n_grid, dict):
        unknown = sorted(k for k in n_grid if k not in _CANDIDATE_AXES)
        if unknown:
            raise ValueError(
                f"n_grid names {unknown!r}, which are not griddable ionization axes. "
                f"Valid axes are {', '.join(_CANDIDATE_AXES)}. Axes omitted from the "
                f"dict default to {_DEFAULT_N_GRID}."
            )
        for name, value in n_grid.items():
            _check_one(value, f"[{name!r}]")
    else:
        _check_one(n_grid, "")


#: Grid nodes evaluated per vmapped batch at build time.
#:
#: The build vmaps one Cue forward per node. vmap is *batched*, not streamed, so a
#: single call over every node holds every node's intermediates live at once, and
#: peak memory scales with the node count: a three-axis grid at ``n_grid=8``
#: (16 x 8 x 8 = 1024 nodes, ~11 MB of intermediates each) peaked at **11.7 GB**,
#: enough to OOM a 16 GB CI runner or an ordinary laptop (#1361).
#:
#: Chunking bounds that peak at ``chunk x per-node`` while evaluating exactly the
#: same nodes: vmap applies no cross-node reduction, so the per-node result does
#: not depend on who else is in the batch. Grids at or below this size take the
#: single-call path unchanged, so the common one-axis grid is untouched.
_BUILD_CHUNK_NODES = 64
_DUST_TAU_NAMES = ("dust_tau_bc", "dust_tau_diff", "dust_tau_v", "dust_tau_neb")


@dataclasses.dataclass(frozen=True)
class NebularGridTable:
    """Adaptive-axis grid of per-Q_H line luminosities for variable ionization.

    A dust component that takes the nebular emission from the grid populates these
    dust-channel fields: ``log_phot_subband_per_qh``, ``phot_subband_waves_rest``,
    ``log_restband_subband_per_qh``, ``restband_subband_waves_rest``,
    ``eb_absorbed_per_qh`` (signed), ``eb_tau_a_grid``, and ``eb_tau_b_grid``. The
    energy-balance channel is signed to preserve the dust screen's direction of
    integration.

    Attributes
    ----------
    axis_names : tuple of str
        Free parameters gridded, in interpolation order (subset of
        :data:`_CANDIDATE_AXES`). Empty when all ionization params are fixed.
        ``neb_logU`` is included even when Fixed whenever DIG mixing could be
        active (:func:`_dig_may_be_active`), since the DIG lookup always
        needs a second query point distinct from the HII one (#2222).
    axes : tuple of ndarray
        One grid-value array per axis, ascending.
    log_line_per_qh : ndarray, shape ``(*grid_dims, n_lines)``
        ``log10`` of the line **luminosity** per unit ``nion`` [erg/s per
        (photons/s)], distance-independent. Stored in log space because line
        luminosities span decades across (met, logU, logZ_gas): geometric
        (log-space) interpolation is far more accurate than arithmetic there.
        ``grid_dims`` matches ``axes``; a 0-axis table is shape ``(n_lines,)``.
    wavelengths : ndarray, shape (n_lines,)
        Rest-frame vacuum line wavelengths [Angstrom].
    log_phot_per_qh : ndarray, shape ``(*grid_dims, n_filter)`` or None
        ``log10`` of the **intrinsic** (un-reddened) nebular filter-integrated
        rest-frame ``L_nu`` per unit ``nion`` [erg/s/Hz per (photons/s)]: the
        broadband analog of ``log_line_per_qh``, one column per photometric
        filter. Reconstructs ``nebular_phot_lnu_precomp`` (the key
        :meth:`Observation.predict_via_precomp` consumes) without the per-eval
        Cue forward + filter integration. ``None`` when the reference model had
        no ``WavePrecomp`` filters to integrate against (line-only grid).
    axis_kinds : tuple of str
        Interpolation kind per axis (``'pchip'`` / ``'linear'``), matching
        ``axes``. Every axis this builder makes is ``'pchip'``, the ``met_logzsol``
        axis included: the forward reads the SSP metallicity axis by a monotone
        PCHIP, C1 at the nodes, so the exact emissivity has no kink there and a
        cubic on knots snapped to the nodes follows it (#3516). Empty tuple means
        PCHIP everywhere.
    log_restband_per_qh : ndarray, shape ``(*grid_dims, n_filter)`` or None
        The **rest-frame** twin of ``log_phot_per_qh``: the same filters
        integrated at ``redshift=0`` instead of at the model redshift, so the
        band sits in the rest frame and samples the rest SED at its own pivot
        (#1148). Reconstructs ``nebular_restband_lnu_precomp``.

        This channel exists because the two publishes are **twins**: the exact
        path emits them together, so a grid carrying only the observed band
        makes every rest-frame consumer silently lose the nebular contribution.
        That was #1665: all 13 spectral indices moved, worst ``HgA`` by +1733%,
        with no exception raised. ``None`` only on tables built before #1665;
        :func:`precompute_nebular_grid` now always populates it alongside
        ``log_phot_per_qh``, and a table missing it disables the fast path
        rather than serving a half-answer.
    reference_redshift : float or None
        The redshift the model was evaluated at while the table was built. A
        convention only: the fixed value for a fixed-redshift model, else the
        lower bound of the prior (or of ``catalog_z_range``), floored at 1e-3.
        Every per-Q_H channel except the redshift-dependent band photometry
        below is independent of it (the line table to 8e-6 relative, measured on
        the FSPS/MILES SSP between ``z_ref = 0.1`` and ``17.3``, and the rest
        band exactly).
    sed_line_waves : ndarray, shape (n_sed_lines,) or None
        Rest wavelengths of the lines **as the nebular SED renders them**
        [Angstrom, vacuum]. For Cue these are the network wavelengths, converted
        from the weights file's air labels once at load (H-beta at 4862.7); the
        published catalog (``wavelengths`` above is a subset of it) is the same
        array.
    sed_line_node_waves : ndarray, shape (n_sed_lines, 5) or None
        The five SED-grid wavelengths nearest each line [Angstrom]; the SED renderer puts
        a line's flux on grid nodes, and a screen that steps across a line (the IGM at
        Lyman-alpha) must be evaluated where the flux is.
    sed_line_node_weights : ndarray, shape (n_sed_lines, 5) or None
        Share of each line's rendered flux on those nodes (rows sum to 1).
    log_sed_lines_per_qh : ndarray, shape ``(*grid_dims, n_sed_lines)`` or None
        ``log10`` of every SED line's luminosity per unit ``nion`` [erg/s per
        (photons/s)], floored at -300 for a dark line.
    line_sigma_kms, line_delta_v_kms : ndarray, shape (n_sed_lines,) or None
        Velocity width and offset of each SED line [km/s] (the observation's kinematic
        groups at the build-time values; a free width or offset refuses the grid), read by
        the runtime line kernel of a redshift-tabulated table.
    line_band_kernel_fixed : ndarray, shape (n_sed_lines, n_filter) or None
        Exact band response of each rendered unit-luminosity line [1/Hz] at
        ``reference_redshift``. Present only for a model whose redshift is a
        build-time constant; ``None`` means the lines are evaluated as delta
        lines at the traced redshift.
    cont_lnz : ndarray, shape (n_z,) or None
        ``ln(1+z)`` at the continuum table's redshift nodes (uniform). One node
        for a fixed-redshift model.
    log_cont_ztable_per_qh : ndarray, shape ``(*grid_dims, n_z, n_filter)`` or None
        ``log10`` of the continuum's band ``L_nu`` per unit ``nion``
        [erg/s/Hz per (photons/s)] at each redshift node, float32. Where the
        band is exactly zero (below the 915 Angstrom truncation) the entry is a
        placeholder and ``cont_keep`` is False.
    cont_keep : ndarray, shape (n_z, n_filter) or None
        Bool: False where the continuum band is exactly zero at every node.
    cont_subband_frac : ndarray, shape (n_z, n_filter, K) or None
        Fraction of the continuum band in each of K quadrature chunks at each redshift
        node (rows sum to 1); present when a dust screen is served. Taken at the
        middle grid node.
    cont_subband_waves_rest : ndarray, shape (n_z, n_filter, K) or None
        Flux-weighted rest wavelength of the continuum in each chunk [Angstrom].
    cont_shape : ndarray, shape (n_shape,) or None
        Middle-grid-node continuum spectrum, divided by its own maximum [dimensionless],
        over the rest wavelengths of every band the Lyman-alpha step can fall in. Zero
        when the middle node has no continuum.
    cont_shape_waves : ndarray, shape (n_shape,) or None
        The nodes of the SED rest grid ``cont_shape`` is given at [Angstrom].
    band_filter_waves, band_filter_trans : tuple of ndarray
        The observed-frame filter curves the band channels were built with.
    log_phot_subband_per_qh : ndarray, shape ``(*grid_dims, n_filter, K)`` or None
        log10 of the intrinsic rest-frame L_nu per unit nion integrated through
        sub-band chunk k of each OBSERVED-frame filter [erg/s/Hz per (photon/s)];
        sum_k 10**x == 10**log_phot_per_qh to 1e-10 rel.
    phot_subband_waves_rest : ndarray, shape ``(*grid_dims, n_filter, K)`` or None
        Rest-frame flux-weighted wavelength of the nebular SED inside chunk k [Angstrom];
        chunk filter-mass centroid where the chunk integral is <= 0.
    log_restband_subband_per_qh : ndarray, shape ``(*grid_dims, n_filter, K)`` or None
        Rest-frame twin (filters at redshift 0), same shape and units.
    restband_subband_waves_rest : ndarray, shape ``(*grid_dims, n_filter, K)`` or None
        Rest-frame twin of the node wavelengths.
    eb_absorbed_per_qh : ndarray, shape ``(*grid_dims, K, n_tau_a, n_tau_b)`` or None
        SIGNED LyC-masked absorbed nebular luminosity per unit nion through the model's
        NEBULAR dust screen at tau node (a, b) [erg/s per (photon/s)],
        positively oriented (+1 for a net absorber); exactly 0
        where the screen is unity.
    eb_tau_a_grid : ndarray, shape (n_tau_a,) or None
        The stellar EnergyBalanceLUT's tau_bc_grid (two_component) or
        ``[0.0]`` (single screen).
    eb_tau_b_grid : ndarray, shape (n_tau_b,) or None
        The stellar EnergyBalanceLUT's tau_diff_grid (two_component) or its tau_v
        grid (single screen).
    lyc_in_energy_balance : bool
        The LyC-mask choice baked into eb_absorbed_per_qh (must equal
        dust.config.lyc_in_energy_balance).
    """

    axis_names: tuple
    axes: tuple
    log_line_per_qh: jnp.ndarray
    wavelengths: jnp.ndarray
    log_phot_per_qh: jnp.ndarray | None = None
    axis_kinds: tuple = ()
    log_restband_per_qh: jnp.ndarray | None = None
    reference_redshift: float | None = None
    sed_line_waves: jnp.ndarray | None = None
    line_sigma_kms: jnp.ndarray | None = None
    line_delta_v_kms: jnp.ndarray | None = None
    sed_line_node_waves: jnp.ndarray | None = None
    sed_line_node_weights: jnp.ndarray | None = None
    log_sed_lines_per_qh: jnp.ndarray | None = None
    line_band_kernel_fixed: jnp.ndarray | None = None
    cont_lnz: jnp.ndarray | None = None
    log_cont_ztable_per_qh: jnp.ndarray | None = None
    cont_keep: jnp.ndarray | None = None
    cont_subband_frac: jnp.ndarray | None = None
    cont_subband_waves_rest: jnp.ndarray | None = None
    cont_shape: jnp.ndarray | None = None
    cont_shape_waves: jnp.ndarray | None = None
    band_filter_waves: tuple = ()
    band_filter_trans: tuple = ()
    #: Bandpass weight the table's band channels were integrated with (the observation's
    #: ``BandSpec.convention``); the runtime kernels read it, so build and apply agree.
    band_convention: FilterConvention | None = None
    #: Cue ``cue_clamped_qh_share`` at the build's reference history (#3573). The grid fixes
    #: the ionizing shape at build, so the published share is this constant: the build-time
    #: reference history's share; the shape is fixed at build.
    cue_clamped_qh_share: float | None = None
    #: Per-age build (#3573, build only; ``None`` on every composite table). Every field below
    #: is ``None`` unless the table is a per-age Cue table (``ionizing_combine='per_age'``).
    #:
    #: ``per_age_log_line_per_qh`` : ndarray, shape ``(*grid_dims, n_age, n_line)``, float32
    #:     ``log10`` of each SSP age's line luminosity per ionizing photon of that age
    #:     [erg/s per (photon/s)]; ``-inf`` where the age has no photon or the line is zero.
    #: ``per_age_u`` : ndarray, shape ``(*grid_dims, n_age, 15)``, float32
    #:     Per-age factor of the compression at ``per_age_rank`` (singular values folded in,
    #:     divided by a fixed power of two that ``per_age_v`` carries).
    #: ``per_age_v`` : ndarray, shape ``(*grid_dims, 15, n_ch)``, float32
    #:     Channel factor (the Q_H-mean scale and that power of two folded in);
    #:     ``(q @ per_age_u) @ per_age_v`` reconstructs
    #:     ``q @ M`` for a per-age share vector ``q``.
    #: ``per_age_columns`` : tuple of (name, start, stop)
    #:     Column layout of ``M`` (the channels ``per_age_v`` reconstructs).
    #: ``per_age_bytes`` : int
    #:     Stored bytes of the per-age factors across the grid.
    #: ``per_age_worst_error`` : float
    #:     The build's worst relative departure over every node, channel group and probe
    #:     history (dimensionless); the build refuses above 1e-3.
    #: ``per_age_worst_where`` : str
    #:     The node, channel group and probe that produced ``per_age_worst_error``.
    per_age_log_line_per_qh: jnp.ndarray | None = None
    per_age_u: jnp.ndarray | None = None
    per_age_v: jnp.ndarray | None = None
    per_age_columns: tuple | None = None
    per_age_bytes: int | None = None
    per_age_worst_error: float | None = None
    per_age_worst_where: str | None = None
    #: ``per_age_rank`` : int
    #:     The smallest rank from the floor whose row and probe bounds both pass, and
    #:     ``per_age_rank_cap`` : int, the largest rank the byte budget allows (the search ran
    #:     to it). Both enter the compile signature and the engagement report.
    per_age_rank: int | None = None
    per_age_rank_cap: int | None = None
    #: Per-age tables only: flux-weighted wavelength a sub-band chunk takes when it carries no
    #: flux, observed and rest frame, shape ``(n_filter, K)`` [Angstrom]. Filter-only, so static.
    per_age_subband_fallback_obs: jnp.ndarray | None = None
    per_age_subband_fallback_rest: jnp.ndarray | None = None
    #: Per-age tables only: the rest-frame centers [Angstrom] and widths [km/s] of the lines the
    #: IGM can reach, which the sub-band channels carry as their own trailing columns so the IGM
    #: reads each at its profile-averaged transmission (#4255). Static.
    uv_line_waves: jnp.ndarray | None = None
    uv_line_sigma_kms: jnp.ndarray | None = None

    @property
    def serves_split_bands(self) -> bool:
        """Whether photometry is served as lines + continuum at the evaluation redshift."""
        return self.log_cont_ztable_per_qh is not None

    @property
    def redshift_is_tabulated(self) -> bool:
        """Whether the band photometry depends on the evaluation redshift.

        ``False`` for a table built for one fixed redshift (its line
        responses and single-redshift continuum are the answer at that redshift).
        """
        return self.serves_split_bands and self.line_band_kernel_fixed is None

    log_phot_subband_per_qh: jnp.ndarray | None = None
    phot_subband_waves_rest: jnp.ndarray | None = None
    log_restband_subband_per_qh: jnp.ndarray | None = None
    restband_subband_waves_rest: jnp.ndarray | None = None
    eb_absorbed_per_qh: jnp.ndarray | None = None
    eb_tau_a_grid: jnp.ndarray | None = None
    eb_tau_b_grid: jnp.ndarray | None = None
    lyc_in_energy_balance: bool = False
    #: Trained ``(lo, hi)`` range of ``neb_logU`` the DIG query is held inside, from the
    #: backend's ``trained_log_u`` (#3683); ``None`` when the backend declares none.
    trained_log_u: tuple | None = None
    _heating_line_cells: _FixedLineCells | None = None

    def _per_age_has(self, *names: str) -> bool:
        """Whether a per-age table stores every named channel group (its column layout)."""
        stored = {name for name, _, _ in self.per_age_columns or ()}
        return set(names) <= stored

    @property
    def serves_bands(self) -> bool:
        """Whether the grid serves the observed and rest-band photometry channels.

        A per-age table serves them through its window (:func:`per_age_window`), so the
        composite fields are read off its column layout instead.
        """
        if self.per_age_columns is not None:
            return self._per_age_has("band_obs", "band_rest")
        return self.log_phot_per_qh is not None and self.log_restband_per_qh is not None

    @property
    def serves_dust_bands(self) -> bool:
        """Whether the grid carries the observed and rest-frame dust sub-bands."""
        if self.per_age_columns is not None:
            return (
                self._per_age_has("sub_obs", "sub_rest", "prod_obs", "prod_rest")
                and self.per_age_subband_fallback_obs is not None
            )
        if self.serves_split_bands and self.cont_subband_frac is None:
            return False
        return all(
            getattr(self, attr) is not None
            for attr in (
                "log_phot_subband_per_qh",
                "phot_subband_waves_rest",
                "log_restband_subband_per_qh",
                "restband_subband_waves_rest",
            )
        )

    @property
    def serves_dust(self) -> bool:
        """Whether the grid carries both dust sub-bands and absorbed energy."""
        if self.per_age_columns is not None:
            return (
                self.serves_dust_bands
                and self._per_age_has("eb")
                and self.eb_tau_a_grid is not None
            )
        return (
            self.serves_dust_bands
            and self.eb_absorbed_per_qh is not None
            and self.eb_tau_a_grid is not None
            and self.eb_tau_b_grid is not None
        )


def _ssp_met_nodes(model):
    """The SSP metallicity grid nodes, in user-facing ``met_logzsol`` units.

    Returns ``None`` when the model exposes no SSP metallicity axis.
    """
    ssp = getattr(model, "ssp_data", None)
    lgmet = getattr(ssp, "ssp_lgmet", None)
    if lgmet is None:
        return None
    return np.asarray(lgmet, dtype=float) - LOG10_ZSUN  # absolute log10(Z) -> log10(Z/Zsun)


def _snap_axis_to_nodes(lo, hi, n, nodes):
    """Ascending grid on ``[lo, hi]``: the uniform axis **plus** every interior node.

    ``met_logzsol`` reaches the forward through a monotone PCHIP over the SSP
    metallicity axis, node-exact and C1, with tangents that change at every node and a
    curved read inside each cell (linear before #3434). The exact per-Q_H emissivity is
    piecewise-smooth with its changes of curvature at *known* locations, the nodes. A
    PCHIP interpolant on knots that include the nodes resolves each cell separately; a
    linear read of the same knots left a ~1 % [OIII] floor in the widest near-solar cell
    (#3516).

    The nodes are **added to** a uniform axis of ``n`` points rather than replacing
    it. Two measured facts force that choice (dense 401-point sweep, FSPS/MILES):

    * Distributing a fixed budget across the node intervals -- by width, or by
      greedily bisecting the widest cell -- leaves the near-solar cells unrefined and
      the worst-case [OIII] error pinned at ~1.9 % regardless of ``n``. The residual
      is **curvature-driven, not width-driven**: it sits in a cell *narrower* than the
      widest one, because the SSP spectra vary fastest near solar.
    * Adding the nodes on top of the uniform axis keeps the density everywhere at
      least that of the uniform grid, so the snapped axis cannot be worse -- it is
      strictly the uniform grid with the kinks resolved.

    Uniform points landing within ``_SNAP_MERGE_FRAC`` of a cell width of a node are
    dropped in favor of the node, so the axis never develops a degenerate cell.

    Parameters
    ----------
    lo, hi : float
        Axis bounds [log10(Z/Zsun)].
    n : int
        Uniform-axis point count. The returned axis has ``n`` to ``n + n_interior``
        points depending on how many uniform points merge into nodes.
    nodes : array_like, shape (n_ssp_met,)
        SSP metallicity nodes [log10(Z/Zsun)]; those outside ``(lo, hi)`` are ignored.

    Returns
    -------
    ndarray, shape (>= n,)
        Strictly ascending grid including ``lo``, ``hi``, and every interior node.
    """
    n = int(n)
    uniform = np.linspace(lo, hi, n)
    nodes = np.unique(np.asarray(nodes, dtype=float))
    tol = 1e-9 * max(hi - lo, 1.0)
    interior = nodes[(nodes > lo + tol) & (nodes < hi - tol)]
    if interior.size == 0:
        return uniform

    # drop uniform points that a node effectively replaces (no degenerate cells)
    merge_within = _SNAP_MERGE_FRAC * (hi - lo) / max(n - 1, 1)
    keep = np.min(np.abs(uniform[:, None] - interior[None, :]), axis=1) > merge_within
    keep[0] = keep[-1] = True  # lo/hi are not nodes' to consume
    return np.sort(np.concatenate([uniform[keep], interior]))


def _finite_prior_bounds(dist):
    """(lo, hi) finite bounds of ``dist``, or ``None`` if it exposes none.

    Reads the bounded prior's support (``bounds`` tuple, else ``lo``/``hi``: the
    attributes tengri's :class:`Uniform` / :class:`LogUniform` expose). Shared
    by :func:`_axis_range` (candidate grid axes) and
    :func:`_dig_delta_logU_support` (``neb_dig_delta_logU``, not itself an
    axis, but read the same way to size the DIG-extended ``neb_logU`` range,
    #2222), so the bound-extraction rule cannot drift between the two.
    """
    candidates = []
    b = getattr(dist, "bounds", None)
    if b is not None:
        with contextlib.suppress(TypeError, ValueError, IndexError):
            candidates.append((float(b[0]), float(b[1])))
    lo, hi = getattr(dist, "lo", None), getattr(dist, "hi", None)
    if lo is not None and hi is not None:
        with contextlib.suppress(TypeError, ValueError):
            candidates.append((float(lo), float(hi)))
    for clo, chi in candidates:
        if math.isfinite(clo) and math.isfinite(chi) and clo < chi:
            return clo, chi
    return None


def _axis_range(spec, name):
    """(lo, hi) grid bounds for a free axis: from its prior's finite support.

    Only when the prior has no finite support (e.g. an unbounded Gaussian used
    as an axis) does it fall back to :data:`_DEFAULT_RANGE`, and it warns
    rather than silently ignoring the prior: a too-narrow grid would
    extrapolate and bias the fit.
    """
    dist = spec.get_distribution(name)
    bounds = _finite_prior_bounds(dist)
    if bounds is not None:
        return bounds
    warnings.warn(
        f"nebular grid: prior for {name!r} ({type(dist).__name__}) exposes no "
        f"finite [lo, hi] support; falling back to default range "
        f"{_DEFAULT_RANGE[name]}. If the prior is wider, pass ranges={{'{name}': "
        f"(lo, hi)}} or the grid will extrapolate. ",
        stacklevel=4,
    )
    return _DEFAULT_RANGE[name]


#: Floor of a dark line's ``log10`` luminosity per Q_H [dex]: the same 1e-300
#: floor every other channel of this table takes.
_LOG_DARK_LINE = -300.0

#: Lowest reference redshift the grid is built at [dimensionless]. Keeps
#: ``4 pi d_L^2`` (which the line channel divides out and back in) away from the
#: ``d_L = 0`` singularity at exactly z = 0.
_REF_Z_FLOOR = 1e-3

#: Redshift nodes in the continuum table when the model's own ``WavePrecomp`` does
#: not say (its ``n_z`` default).
_DEFAULT_N_Z = 250


def reference_redshift(model) -> float:
    """The redshift a nebular grid is built at: deterministic, and only a convention.

    Every table channel that does not depend on redshift (the line and rest-band
    channels; the band photometry is tabulated over redshift instead) is built
    by evaluating ``model`` at one redshift. That redshift used to be
    ``spec.sample(PRNGKey(0))["redshift"]``: a prior draw for a free redshift
    (17.3 for ``Uniform(0, 20)``), the placeholder for a catalog fit. It is now

    * the ``Fixed`` value, for a model whose redshift is a build-time constant;
    * the lower bound of ``catalog_z_range`` for a catalog fit (the ``Fixed``
      placeholder means nothing);
    * the lower bound of a bounded prior for a free redshift;

    each floored at :data:`_REF_Z_FLOOR` except a ``Fixed`` value, which is used
    as given.

    Parameters
    ----------
    model : SEDModel
        The model the grid is built from.

    Returns
    -------
    float
        Reference redshift [dimensionless].

    Notes
    -----
    **JIT-compatible**: no; build-time.
    """
    spec = model.spec
    catalog = getattr(model, "_catalog_z_range", None)
    dist = spec.get_distribution("redshift")
    if catalog is not None:
        return max(float(catalog[0]), _REF_Z_FLOOR)
    if dist.is_fixed:
        return float(merge_fixed_params(spec.untied(), {})["redshift"])
    bounds = _finite_prior_bounds(dist)
    return max(bounds[0], _REF_Z_FLOOR) if bounds is not None else _REF_Z_FLOOR


def nebular_z_request(model) -> tuple[float, float, int] | None:
    """The redshift range and node count the continuum table must cover.

    Mirrors how the stellar z-table sizes its own grid, so the two cover the same
    redshifts: the prior support padded by 1 % (``catalog_z_range`` unpadded),
    overridden by ``WavePrecomp(z_min=, z_max=)``, at the node count the stellar table
    resolves (``WavePrecomp.n_z``; 250 when unset, or the width-based count of
    :func:`~tengri.forward.sed_model.resolve_n_z` under a ``catalog_z_range``), uniform in
    :math:`\\ln(1+z)`.

    Parameters
    ----------
    model : SEDModel
        The model the grid is built from.

    Returns
    -------
    tuple of (float, float, int) or None
        ``(z_min, z_max, n_z)``, or ``None`` when the redshift is a build-time
        constant (``Fixed`` and no ``catalog_z_range``): the table is then built
        at that one redshift, exactly.

    Notes
    -----
    **JIT-compatible**: no; build-time.
    """
    spec = model.spec
    catalog = getattr(model, "_catalog_z_range", None)
    dist = spec.get_distribution("redshift")
    if dist.is_fixed and catalog is None:
        return None
    cfg = getattr(model, "_approx_config_wave", None)
    if catalog is not None:
        z_lo, z_hi = catalog
        pad = 0.0
    else:
        bounds = _finite_prior_bounds(dist)
        if bounds is None:
            z_lo, z_hi, pad = 0.001, 3.0, 0.0
        else:
            z_lo, z_hi = bounds
            pad = 0.01 * (z_hi - z_lo)
    cfg_zmin = getattr(cfg, "z_min", None)
    cfg_zmax = getattr(cfg, "z_max", None)
    z_min = float(cfg_zmin) if cfg_zmin is not None else max(0.001, float(z_lo) - pad)
    z_max = float(cfg_zmax) if cfg_zmax is not None else float(z_hi) + pad
    if getattr(cfg, "n_z", None) is None and not hasattr(cfg, "catalog_z_range"):
        return z_min, z_max, int(_DEFAULT_N_Z)
    from tengri.forward.sed_model import resolve_n_z

    return z_min, z_max, int(resolve_n_z(cfg, z_min, z_max))


def _nebular_component(model):
    """The model's (exact-path) nebular component, or ``None`` if it has no chain.

    A ``ForwardModel`` holds no chain itself, so a single-population one answers for its inner
    ``SEDModel`` (#4395). Other topologies have no one nebular component and give ``None``.
    """
    if hasattr(model, "_inner_sed_for_delegation"):
        if not model._supports_jit_threading():
            return None
        model = model._inner_sed_for_delegation()
    chain = getattr(model, "_cached_component_chain", None)
    if chain is None and hasattr(model, "_build_component_chain"):
        chain = model._cached_component_chain = model._build_component_chain()
    return next((c for c in chain or () if isinstance(c, NebularSEDComponent)), None)


def _backend_trained_log_u(model):
    """The nebular backend's declared trained ``neb_logU`` range, or ``None`` (#3683)."""
    comp = _nebular_component(model)
    return None if comp is None else comp._backend_cls.trained_log_u


def _log_nion_of_state(state) -> jnp.ndarray:
    """log10 Q_H [dex re photons/s], never materializing the ~1e53 linear value.

    Q_H overflows float32 (max 3.4e38) at any physical ionizing rate, so the
    stellar component publishes the log key alongside the linear one for
    exactly this reason, in the same ``apply()`` call -- one is never present
    without the other (#1206 §C). This no longer falls back to a ``jnp.log10``
    of the linear publish for a hypothetical state that carries only that key:
    that branch was unreachable on every real model and was the tree's last
    allow-listed raw linear-Q_H read
    (``tests/regression/precision/test_no_raw_nion_read.py``), so a caller
    that genuinely lacks the log publish now raises here rather than silently
    materializing the overflow it exists to avoid.
    """
    log_nion = state.derived["log_nion"]
    log_nion = jnp.asarray(log_nion)
    if not jnp.ndim(log_nion):
        return log_nion
    # ``_nion_of_state`` sums a multi-component Q_H; the log-domain sum is
    # logsumexp, not ``log10(sum(10**x))``, whose intermediate is the overflow
    # this helper exists to avoid.
    from jax.scipy.special import logsumexp

    ln10 = jnp.log(jnp.asarray(10.0, dtype=log_nion.dtype))
    return logsumexp(log_nion * ln10) / ln10


def _scale_line_flux(flux, log10_scale):
    """``flux * 10**log10_scale``, with a dark line staying 0 whatever the scale.

    Where Q_H or the flux is 0 the offsets reach ~+87 dex, and ``0 * inf`` is NaN in float32.
    """
    flux = jnp.asarray(flux)
    return jnp.where(flux != 0.0, apply_log10_scale(flux, log10_scale), 0.0)


def _refuse_tabulated_metallicity(model):
    """Refuse a tabulated metallicity, whose LUT axis cannot exist (#1718).

    The axes are ``tuple(p for p in _CANDIDATE_AXES if p in free)``: free
    *parameters*. ``met_mode='table'`` declares none, so ``met_logzsol`` is not
    merely fixed, it is absent, and the metallicity axis disappears from the grid
    with nothing raised. The table is then built at a single reference
    metallicity and reconstructed at that one value for every galaxy.

    Measured against the exact path on a tabulated SFH whose Z(t) runs -2.1 to
    +0.4: **OIII_5007 off by 17.5%**, NII_6584 by 5.3%, against 0.3% for the same
    model with a parametric metallicity. Metal-line ratios are what a nebular
    fit is *for*, so this is refused rather than warned about.

    This is the same reasoning as the fixed-ionization requirement of the
    retired fixed-axis line table (#955), which refuses a *free* ionization
    parameter because the single-metallicity axis makes reconstruction wrong
    away from its reference. Here the axis is missing outright.

    A tabulated **SFH** is fine and deliberately still allowed: the table is
    per-Q_H and so SFH-independent to 0.3% end-to-end (see
    ``components/stellar/reference_history.py`` for the measurement).

    Raises
    ------
    ValueError
        If the model's ``metallicity_model`` is ``'table'``.
    """
    from tengri.components.stellar.reference_history import stellar_config_of

    cfg = stellar_config_of(model)
    if cfg is None or getattr(cfg, "metallicity_model", None) != "table":
        return
    raise PrecomputeRefusal(
        "FeaturePrecomp cannot serve a tabulated metallicity. Its grid axes are "
        "the model's free parameters, and met={'type': 'table'} declares "
        "none: so met_logzsol is absent, the metallicity axis silently drops, "
        "and the whole table would be built at one reference metallicity. "
        "Measured that way against the exact path, OIII_5007 came out 17.5% "
        "wrong and NII_6584 5.3%, which is precisely the line-ratio information "
        "a nebular fit exists to use. Either drop FeaturePrecomp and keep the "
        "exact line path (WavePrecomp alone is unaffected and still applies), or "
        "use a parametric metallicity: a tabulated SFH with a free met_logzsol "
        "is supported and agrees with exact to 0.3% (#1718)."
    )


def _is_per_age_cue(model) -> bool:
    """Whether the model's nebular is Cue with ``ionizing_combine='per_age'``."""
    backend = getattr(_nebular_component(model), "backend", None)
    return getattr(backend, "ionizing_combine", "composite") == "per_age"


def _refuse_non_composite_cue(model):
    """Refuse a young/old Cue: its per-photon lines depend on the SFH.

    The per-Q_H table holds per-photon line output at one SFH, which ``composite`` supports
    for a fixed-shape history (#4569); under ``young_old`` the split moves the per-photon
    lines with the SFH. A ``per_age`` table keeps the SFH dependence per age (see
    :func:`~tengri.components.nebular.nebular_grid_per_age.build_per_age_table`) and is not
    refused here.
    """
    backend = getattr(_nebular_component(model), "backend", None)
    combine = getattr(backend, "ionizing_combine", "composite")
    if combine == "composite":
        return
    label = "per-age" if combine == "per_age" else combine
    raise PrecomputeRefusal(
        f"{label} Cue has no table; the exact path serves. Its per-photon line output "
        "depends on the star formation history, which the per-Q_H table does not carry "
        f"(ionizing_combine={combine!r})."
    )


# Shape probe (#3526). The per-Q_H table is built on a constant-SFR stand-in, and the
# per-photon line luminosity depends on the ionizing spectrum, which depends on the
# SFH: a quenched history's ionizing mix differs from the stand-in's. A tabulated SFH
# is runtime data the build cannot see, so the probe measures one quenched reference
# history against the stand-in, at the grid center, and refuses the grid when they differ.
#: Delayed-tau reference history [Gyr] of the probe: the quenched shape of #3526.
_SHAPE_PROBE_TAU_GYR = 0.5
#: Tolerance on the probe's worst strong-line departure [relative]. Measured at the grid
#: center (z = 0.1, a quenched tau = 0.5 Gyr history against the constant-SFR stand-in):
#: MIST C3K hr noNE departs 85 % (OIII_5007 1.85x); fsps_prsc_miles_chabrier departs
#: 0.14 % (OIII_5007 0.9986x). At the #1718 test point (logU -2.5, logZ_gas -0.2,
#: met -0.3) MIST OIII is 3.16x, the issue's 3.2x. 5 % sits between the two grids.
_SHAPE_DRIFT_TOL = 0.05
#: Lines weaker than this fraction of the strongest per-photon line are not judged.
_SHAPE_PROBE_LINE_FLOOR = 1e-3


class NebularShapeDriftError(PrecomputeRefusal):
    """An explicit FeaturePrecomp whose ionizing shape departs from its stand-in (#3526).

    The ``approx="auto"`` policy catches exactly this class and falls back to the exact
    line path with a warning; every other error surfaces.

    Attributes
    ----------
    line : str
        The strongest-departing target line, named from the line catalog when possible.
    ratio : float
        Per-photon luminosity of the reference history over the stand-in, for that line.
    departure : float
        ``|ratio - 1|``, the relative departure the tolerance is applied to.
    """

    def __init__(self, message: str, *, line: str, ratio: float, departure: float):
        super().__init__(message)
        self.line = line
        self.ratio = ratio
        self.departure = departure


def _quenched_reference_history(ref_params):
    """The stand-in's time axis carrying a delayed-tau quenched SFH (#3526 probe).

    Peak-normalized to 40 Msun/yr; the table is per-Q_H, so the amplitude divides out.
    """
    t = np.asarray(ref_params["sfh_t_gyr"])
    sfr = (t / _SHAPE_PROBE_TAU_GYR) * np.exp(-t / _SHAPE_PROBE_TAU_GYR)
    sfr = sfr * (40.0 / sfr.max())
    sfr[0] = 0.0
    return {**ref_params, "sfh_sfr": jnp.asarray(sfr)}


def _line_per_qh_kernel(model):
    """The jitted per-Q_H line probe of ``model``; build once and reuse for every history.

    The model is closed over, not a static argument: a static argument would stay
    referenced by JAX's jit cache for the life of the process. The memoized chain is built
    eagerly here, since built inside the trace it would cache tracers.
    """
    model._full_state_chain()
    return jax.jit(functools.partial(_probe_line_per_qh, model))


def _log10_line_per_qh(kernel, p, wavelengths):
    """log10 of the per-Q_H line fluxes at one point, from a :func:`_line_per_qh_kernel`.

    Distance and IGM factors are omitted: both histories are evaluated at the same
    wavelengths and redshift, so they cancel in the ratio the probe takes.
    """
    log_nion, flux = kernel(p, wavelengths)
    log_nion = float(log_nion)
    with np.errstate(divide="ignore"):
        return np.log10(np.asarray(flux, dtype=float)) - log_nion


def _probe_line_per_qh(model, p, wavelengths):
    """Traced body of :func:`_log10_line_per_qh`: ``(log10 Q_H, line fluxes)``."""
    state = model.predict_state(p, fixed_values={})
    flux = model.predict_line_fluxes(
        p,
        target_wavelengths=wavelengths,
        redden=False,
        state=state,
        params_are_resolved=True,
        contributors=False,
    )
    return _log_nion_of_state(state), flux


#: Distance to a catalog line within which a probe target is labeled by that line [Angstrom]; the
#: label is display only, so it is looser than line identity.
_LINE_NAME_TOL_AA: float = 1.0


def _line_names(wavelengths) -> list[str]:
    """Catalog names for the target lines, falling back to the wavelength."""
    from tengri.observation.eline_marginalization import _match_to_catalog
    from tengri.observation.line_list import LineList

    cat = LineList.default_optical()
    targets = np.asarray(wavelengths, dtype=float)
    near, ok, _ = _match_to_catalog(targets, np.asarray(cat.wavelengths), _LINE_NAME_TOL_AA)
    return [
        str(cat.names[int(n)]) if bool(m) else f"{w:.1f} A" for w, n, m in zip(targets, near, ok)
    ]


def _probe_wavelengths(wavelengths):
    """The lines the probe judges: the grid's targets, else the strong optical set.

    A photometry-only grid tabulates no target lines, but the probe still needs lines to
    judge the ionizing shape by, so it falls back to the four strongest optical lines.
    """
    if len(np.asarray(wavelengths)) > 0:
        return jnp.asarray(wavelengths)
    from tengri.observation.line_list import LineList

    cat = LineList.default_optical()
    wanted = ("Hbeta", "OIII_5007", "Halpha", "NII_6584")
    pairs = [(n, w) for n, w in zip(cat.names, cat.wavelengths, strict=True) if n in wanted]
    return jnp.asarray([float(w) for _, w in pairs])


def probe_ionizing_shape_drift(model, ref_params, *, axes, axis_names, wavelengths):
    """Worst strong-line departure of a quenched history from the stand-in (#3526).

    One point, the grid center: the per-photon line luminosity of the stand-in and of a
    delayed-tau quenched history (``_SHAPE_PROBE_TAU_GYR``), both evaluated by the jitted
    probe kernel. A real history weights the ionizing regimes by their photons, so this is
    the shape a quenched history actually produces.

    Returns
    -------
    tuple or None
        ``(departure, line, ratio)``: the worst relative departure over the judged lines,
        the line's name and the quenched/stand-in per-photon ratio. ``None`` for a
        parametric SFH (no tabulated history to probe) or when no line is judged.
    """
    if "sfh_t_gyr" not in ref_params:
        return None
    waves = _probe_wavelengths(wavelengths)
    center = {n: jnp.asarray(float(a[len(a) // 2])) for n, a in zip(axis_names, axes, strict=True)}
    quenched = _quenched_reference_history(ref_params)
    kernel = _line_per_qh_kernel(model)
    std = _log10_line_per_qh(kernel, {**ref_params, **center}, waves)
    qnc = _log10_line_per_qh(kernel, {**quenched, **center}, waves)
    lin_std = 10.0**std
    ok = (
        np.isfinite(std)
        & np.isfinite(qnc)
        & (lin_std > _SHAPE_PROBE_LINE_FLOOR * np.nanmax(lin_std))
    )
    if not np.any(ok):
        return None
    ratios = np.where(ok, 10.0 ** (qnc - np.where(ok, std, 0.0)), np.nan)
    departures = np.where(ok, np.abs(ratios - 1.0), -np.inf)
    index = int(np.argmax(departures))
    return float(departures[index]), _line_names(waves)[index], float(ratios[index])


def _is_sfh_normalization(name: str) -> bool:
    """True for a parameter that only sets the SFH's amplitude, never its shape.

    Every parametric family renormalizes its SFR to ``10**log_total_mass``
    (``sfh_<family>_log_total_mass``), so the per-photon lines, which divide Q_H out,
    do not depend on it. Any other ``sfh_*`` parameter can change the shape.
    """
    return name.startswith("sfh_") and name.endswith("_log_total_mass")


def _sfh_shape_can_change(spec) -> bool:
    """True when a draw can give a history of another shape than the one at build (#3526, #4569).

    The stochastic field does, although its latent is not among ``free_params``. So does any
    free ``sfh_*`` parameter, tied ones included, except the mass of a single component. The
    masses of several components set the mixture, so one free mass beside a Fixed one counts;
    masses all tied to one source keep the mixture.
    """
    if spec.stochastic:
        return True
    free = {n for n in map(str, spec.untied().free_params) if n.startswith("sfh_")}
    masses = {n for n in map(str, spec.all_params) if _is_sfh_normalization(n)}
    if free - masses:
        return True
    return bool(free) and len({spec.mirrors.get(n, n) for n in masses}) > 1


def _refuse_unrepresented_history(model):
    """Refuse a per-Q_H table for a model whose star formation history can change (#4569).

    The table holds line output per ionizing photon at the history it was built on. Where the
    backend's per-photon lines depend on stellar age (``line_per_qh_depends_on_age``) that
    table is right for that history only: not for a tabulated history, a free shape, or a
    redshift that is an input, at which the history's timings are read against another age of
    the universe.

    Raises
    ------
    PrecomputeRefusal
        Naming which of the three applies.
    """
    from tengri.forward.sed_model import redshift_is_runtime

    component = _nebular_component(model)
    backend = None if component is None else component._backend_cls
    if not getattr(backend, "line_per_qh_depends_on_age", True):
        return
    spec = model.spec
    if getattr(stellar_config_of(model), "sfh_model", None) == "table":
        why = "the star formation history is a runtime table"
    elif _sfh_shape_can_change(spec):
        why = (
            "the star formation history has free shape parameters, a stochastic field or a "
            "free mixture of components"
        )
    elif redshift_is_runtime(
        spec.get_distribution("redshift"), model._catalog_z_range, model._z_runtime
    ):
        why = "the redshift is free or per-galaxy, and the history depends on it"
    else:
        return
    raise PrecomputeRefusal(
        f"FeaturePrecomp: {why}, and {getattr(backend, 'config_name', 'nebular')} line "
        "output per ionizing photon depends on stellar age, which a per-Q_H table built "
        "on one history does not carry. Use WavePrecomp without FeaturePrecomp (the exact "
        "line path), or, for Cue at a fixed redshift, the default per-age table (#4569)."
    )


def _history_follows_redshift(model) -> bool:
    """True when the redshift is an input and the backend's table is served there (#4569).

    Such a backend declares ``line_per_qh_depends_on_age = False``. That holds only while the
    stars it leaves out of its lines emit no ionizing light, which depends on the SSP, so the
    shape probe checks it.
    """
    from tengri.forward.sed_model import redshift_is_runtime

    component = _nebular_component(model)
    backend = None if component is None else component._backend_cls
    return not getattr(backend, "line_per_qh_depends_on_age", True) and redshift_is_runtime(
        model.spec.get_distribution("redshift"), model._catalog_z_range, model._z_runtime
    )


def _tabulated_sfh_twin(model):
    """The model rebuilt with a tabulated SFH: same SSP, nebular, dust and observation.

    The probe needs to run a quenched history through the same nebular and SSP, which
    a parametric SFH cannot take at runtime. The twin is the exact build with the SFH
    group swapped for ``{'type': 'table'}``; the rest of the grammar is round-tripped
    through ``to_groups``. A tied parameter becomes one of its own there, because the grid
    sets every axis value itself and the grammar has no spelling for a tie.

    Raises
    ------
    TengriError, ValueError, TypeError, NotImplementedError
        The build's refusals of an unsupported configuration; the caller turns them into a
        refusal (#3526). Any other exception is a bug and propagates.
    """
    from tengri.forward.sed_model import SEDModel, agn_lbol_probe_suspended

    groups = dict(model.spec.untied().to_groups())
    groups["sfh"] = {"type": "table"}
    with warnings.catch_warnings(), agn_lbol_probe_suspended():
        warnings.simplefilter("ignore")
        return SEDModel.build(ssp_data=model.ssp_data, observation=model.observation, **groups)


def _twin_probe_params(twin, ref_params):
    """The model's reference point with the twin's own stand-in history in place."""
    kept = {k: v for k, v in ref_params.items() if not str(k).startswith("sfh_")}
    return {
        **kept,
        **reference_history_params(twin, redshift=float(ref_params["redshift"])),
    }


def _refuse_ionizing_shape_drift(model, ref_params, *, axes, axis_names, wavelengths):
    """Refuse a table whose per-photon lines move with a quenched history (#3526).

    Which model the probe runs on depends on the SFH:

    - tabulated: the model itself (its history is runtime data);
    - free parametric or stochastic: a tabulated twin of the model (its history is unknown at
      build); if the twin cannot be built the grid is refused, never silently built unverified;
    - fixed parametric at a runtime redshift: the same twin, because the history's ages
      follow the redshift;
    - fixed parametric at a fixed redshift: nothing to probe. The table is built on the
      model's own fixed history (``ref_params`` carries it), so its per-photon lines are that
      history's by construction, not a stand-in's.

    Raises
    ------
    NebularShapeDriftError
        When the worst judged line departs from the quenched history by more than
        ``_SHAPE_DRIFT_TOL``, or when the probe's twin cannot be built.
    """
    if "sfh_t_gyr" in ref_params:
        probe_model, probe_params = model, ref_params
    elif _sfh_shape_can_change(model.spec) or _history_follows_redshift(model):
        try:
            twin = _tabulated_sfh_twin(model)
        except (TengriError, ValueError, TypeError, NotImplementedError) as exc:
            raise NebularShapeDriftError(
                f"FeaturePrecomp cannot verify this grid: the shape probe runs on a "
                f"tabulated twin of the model (sfh={{'type': 'table'}}, same SSP, nebular "
                f"and observation), and building that twin failed ({exc}). The table is "
                f"refused unverified rather than built silently. Fix: use the exact Cue "
                f"path (no FeaturePrecomp). See #3526.",
                line="(probe unavailable)",
                ratio=float("nan"),
                departure=float("nan"),
            ) from exc
        probe_model, probe_params = twin, _twin_probe_params(twin, ref_params)
    else:
        return
    probed = probe_ionizing_shape_drift(
        probe_model,
        probe_params,
        axes=axes,
        axis_names=axis_names,
        wavelengths=wavelengths,
    )
    if probed is None or probed[0] <= _SHAPE_DRIFT_TOL:
        return
    departure, line, ratio = probed
    grid = ", ".join(axis_names) or "no free axes"
    raise NebularShapeDriftError(
        f"FeaturePrecomp refuses this grid (axes: {grid}). Its per-photon line table is "
        f"built on a constant-SFR stand-in history, and the SFH is not known at build "
        f"(a free or tabulated history, or a redshift that is an input). "
        f"For line {line}, the per-photon luminosity of a "
        f"quenched delayed-tau = {_SHAPE_PROBE_TAU_GYR:g} Gyr history is {ratio:.3f}x the "
        f"stand-in's, a {departure:.1%} departure, above the {_SHAPE_DRIFT_TOL:.0%} "
        f"tolerance. The cause: this history's ionizing spectrum differs from the "
        f"constant-SFR stand-in the table was built on. Fix: use the exact Cue path (no "
        f"FeaturePrecomp; WavePrecomp alone keeps the photometry table). See #3526.",
        line=line,
        ratio=ratio,
        departure=departure,
    )


def _refuse_freed_optional_axes(spec):
    """Refuse parameters freed but baked into the per-Q_H grid (#2307).

    Nebular and stellar-metallicity parameters that are neither grid axes nor
    applied at reconstruction are baked in at reference values. A fit that frees one samples a
    parameter the likelihood cannot see: the fast grid holds it at its reference
    value while the sampler explores it freely. This guard refuses the mismatch.

    Parameters
    ----------
    spec : Parameters
        The model's parameter specification.

    Raises
    ------
    ValueError
        When any baked parameter is freed.
    """
    offenders = list(grid_baked_free_params(spec))
    if not offenders:
        return

    detail = ", ".join(offenders)
    first = offenders[0]
    if first.startswith(_LINE_KINEMATIC_STEMS):
        pin = f"{first}=Fixed(value) (a build keyword of the model)"
    elif first.startswith(_METALLICITY_PREFIXES):
        pin = f"met={{..., '{first.split('_', 1)[1]}': Fixed(value)}}"
    else:
        pin = f"neb={{..., '{first.removeprefix('neb_')}': Fixed(value)}}"

    raise PrecomputeRefusal(
        f"enable_fast_nebular refuses to proceed with free parameters the grid bakes in: "
        f"{detail}. The fast grid's axes are {', '.join(_CANDIDATE_AXES)} only; "
        f"every other parameter is baked in at its reference value, so a "
        f"freed one is held fixed by the grid while the sampler varies it, and "
        f"the likelihood never sees the freed dimension.\n"
        f"Fix (one of):\n"
        f"  1. Pin the parameters instead: {pin}.\n"
        f"  2. Do not call enable_fast_nebular; the exact line path takes "
        f"every parameter."
    )


def _dig_may_be_active(spec) -> bool:
    """True if DIG mixing may be active: ``neb_dig_frac`` free, or fixed non-zero.

    One predicate, three consumers, so none of them can disagree with the
    others about whether DIG is active for a given spec:

    - Two grid-building decisions (#2222): whether ``neb_logU`` joins
      ``axis_names`` even when it is itself Fixed (the DIG lookup always
      needs a second query point distinct from the HII one), and how far
      the ``neb_logU`` axis range must extend to cover it
      (:func:`_dig_extended_logU_range`).
    - The evaluation-count decision (#2262): resolved once in
      ``SEDModel._build_chain_configs`` into the frozen
      ``NebularSEDComponentConfig.dig_active`` field threaded through
      ``build_components``, and read directly by
      ``SEDModel.predict_line_fluxes``'s own grid-reconstruction call --
      when ``False``, the second HII/DIG evaluation is skipped outright
      rather than run and zero-weighted.

    Before #2222 this same predicate (then named ``_refuse_active_dig_mixing``)
    raised ``DIGNotOnNebularGridError``; the grid now serves DIG mixing via two
    lookups (:func:`~tengri.components.nebular.dig.mix_dig_grid_reconstruction`)
    rather than refusing it.

    Parameters
    ----------
    spec : Parameters
        The model's parameter specification.

    Returns
    -------
    bool
        Whether ``neb_dig_frac`` can take a nonzero value for this spec.
    """
    if "neb_dig_frac" not in spec.all_params:
        return False
    spec = spec.untied()
    if "neb_dig_frac" in spec.free_params:
        return True
    value = spec.fixed_value("neb_dig_frac")
    return value is not None and float(value) != 0.0


def _own_logU_support(spec):
    """(lo, hi) support of ``neb_logU`` itself: prior bounds if free, else its
    pinned scalar as a degenerate ``(value, value)`` point.

    The "own" support this model's ``neb_logU`` explores, before any
    DIG-driven extension (:func:`_dig_extended_logU_range`) widens it.
    """
    if "neb_logU" in spec.free_params:
        return _axis_range(spec, "neb_logU")
    value = spec.fixed_value("neb_logU")
    value = NEB_LOGU_DEFAULT if value is None else float(value)
    return value, value


def _dig_delta_logU_support(spec):
    """(lo, hi) support of ``neb_dig_delta_logU``: prior bounds if free, else
    its pinned scalar as a degenerate ``(value, value)`` point.
    """
    if "neb_dig_delta_logU" not in spec.all_params:
        return _NEB_DIG_DELTA_LOGU_DEFAULT, _NEB_DIG_DELTA_LOGU_DEFAULT
    if "neb_dig_delta_logU" not in spec.free_params:
        value = spec.fixed_value("neb_dig_delta_logU")
        value = _NEB_DIG_DELTA_LOGU_DEFAULT if value is None else float(value)
        return value, value
    dist = spec.get_distribution("neb_dig_delta_logU")
    bounds = _finite_prior_bounds(dist)
    if bounds is not None:
        return bounds
    warnings.warn(
        f"nebular grid: prior for 'neb_dig_delta_logU' ({type(dist).__name__}) "
        f"exposes no finite [lo, hi] support; falling back to its registered "
        f"range {_DEFAULT_RANGE['neb_dig_delta_logU']}. The neb_logU axis "
        f"extension for active DIG mixing (#2222) may be too narrow.",
        stacklevel=3,
    )
    return _DEFAULT_RANGE["neb_dig_delta_logU"]


def _dig_extended_logU_range(own_lo, own_hi, delta_bounds, trained_log_u=None):
    r"""Extend a ``neb_logU`` range to cover the DIG-shifted query point (#2222).

    DIG mixing evaluates the grid a second time at
    :math:`\log U + \Delta\log U` (:func:`~tengri.components.nebular.dig.
    mix_dig_grid_reconstruction`). The returned range is the union of
    ``(own_lo, own_hi)`` with that range shifted by ``delta_bounds`` (the
    Minkowski sum of the two intervals), so a subsequent
    ``jnp.linspace(lo, hi, n)`` axis covers both the HII query point and every
    DIG query point the model's priors can produce -- never clipping, which
    :func:`~tengri.utils.grid_interp.interp_nd_pchip` does silently outside the
    axis and which an earlier probe (kept in the #2222 research notes) measured
    at 3/10 random seeds giving 5.1e-2 / 4.2e-1 worst-case relative error,
    versus 1.17e-3 / 1.41e-3 with the range extended (measured on this
    implementation; see :func:`precompute_nebular_grid`'s Notes).

    Parameters
    ----------
    own_lo, own_hi : float
        ``neb_logU``'s own support (:func:`_own_logU_support`). [log10(U)]
    delta_bounds : tuple of float
        ``(lo, hi)`` support of ``neb_dig_delta_logU``
        (:func:`_dig_delta_logU_support`). [dex]

    Returns
    -------
    tuple of float
        ``(lo, hi)`` extended range. [log10(U)]
    """
    delta_lo, delta_hi = delta_bounds
    dig_lo, dig_hi = own_lo + delta_lo, own_hi + delta_hi
    if trained_log_u is not None:
        # The DIG image is held inside the trained range (#3683), so it stops at the
        # edge. The HII support is held there too, in the axis loop, before the union.
        t_lo, t_hi = trained_log_u
        dig_lo, dig_hi = (min(max(v, t_lo), t_hi) for v in (dig_lo, dig_hi))
    return min(own_lo, dig_lo), max(own_hi, dig_hi)


def _dig_logU_axis_extension(spec, user_range, trained_log_u=None):
    r"""Resolve whether ``neb_logU`` needs a DIG-extended axis, and its range.

    Single entry point for both the axis-selection decision (does
    ``neb_logU`` join ``axis_names``?) and the range that axis is built over,
    so the two cannot disagree (#2222 review I2, I3).

    The "own" (HII) range is ``user_range`` when the caller supplied one for
    ``neb_logU`` via ``ranges=`` -- the ruling is that a user-supplied range
    is the HII support, and the DIG image is derived from it exactly like the
    prior-derived case, rather than bypassing the extension (review I2,
    measured 5.4e-2 worst-case relative error, above this module's own 3e-2
    ceiling, when an explicit ``ranges={'neb_logU': (lo, hi)}`` was taken
    verbatim) -- else :func:`_own_logU_support`.

    A **degenerate** extension (``ext_lo == ext_hi``, e.g. ``neb_logU`` Fixed
    with ``neb_dig_delta_logU`` Fixed at exactly 0.0: the HII and DIG query
    points then coincide) means DIG mixing is arithmetically the HII term at
    every possible query, so no axis is needed -- an all-identical axis is
    otherwise silently a divide-by-zero for
    :func:`~tengri.utils.grid_interp.interp_nd_pchip`'s PCHIP slopes, which
    returned NaN with no warning before this fix (review I3). Before #2222
    this combination was refused outright (``DIGNotOnNebularGridError``); it
    needs no refusal now because it needs no axis.

    Parameters
    ----------
    spec : Parameters
        The model's parameter specification.
    user_range : tuple of float or None
        Caller-supplied ``(lo, hi)`` for ``neb_logU`` (``ranges.get("neb_logU")``),
        or ``None`` to use the spec's own support.

    Returns
    -------
    needs_axis : bool
        Whether ``neb_logU`` should join ``axis_names``.
    own_lo, own_hi : float
        The "own" (HII) range used as the extension's base -- ``user_range``
        if given, else :func:`_own_logU_support`. [log10(U)]
    ext_lo, ext_hi : float
        The DIG-extended range. Equal to ``(own_lo, own_hi)`` when
        ``needs_axis`` is ``False``. [log10(U)]
    """
    if not _dig_may_be_active(spec):
        own_lo, own_hi = user_range if user_range is not None else _own_logU_support(spec)
        return False, own_lo, own_hi, own_lo, own_hi
    own_lo, own_hi = user_range if user_range is not None else _own_logU_support(spec)
    ext_lo, ext_hi = _dig_extended_logU_range(
        own_lo, own_hi, _dig_delta_logU_support(spec), trained_log_u
    )
    return ext_lo != ext_hi, own_lo, own_hi, ext_lo, ext_hi


def _preserve_spacing_n(base_n, own_lo, own_hi, ext_lo, ext_hi):
    """Node count for an extended ``neb_logU`` axis that keeps the original spacing.

    When ``neb_logU`` was already going to be a free axis before DIG-awareness
    widened its range, resolving the wider range at the SAME node count
    (``base_n``) would thin out the nodes covering the original HII-only
    region, degrading ``neb_dig_frac = 0`` parity purely because DIG was
    armed elsewhere in the spec. Scaling the node count by the range ratio
    keeps the spacing, and hence that parity, unchanged (#2222).

    Parameters
    ----------
    base_n : int
        Node count :func:`precompute_nebular_grid` would have used for
        ``neb_logU`` absent the DIG extension.
    own_lo, own_hi : float
        ``neb_logU``'s own (un-extended) support. [log10(U)]
    ext_lo, ext_hi : float
        The DIG-extended range (:func:`_dig_extended_logU_range`). [log10(U)]

    Returns
    -------
    int
        Node count for the extended axis. Equal to ``base_n`` when
        ``own_lo == own_hi`` (``neb_logU`` is Fixed and joins the axis purely
        because DIG could be active: there is no pre-existing spacing to
        preserve), else scaled up to hold the un-extended spacing fixed.
    """
    if own_hi <= own_lo:
        return base_n
    dx = (own_hi - own_lo) / max(base_n - 1, 1)
    width = ext_hi - ext_lo
    return max(_MIN_N_GRID, math.ceil(width / dx) + 1)


def reconstruction_escape_factor(params) -> jnp.ndarray:
    """``lyc_dust_escape_factor`` at the evaluation's ``neb_fesc`` and ``neb_fdust_frac``.

    This is the single place the grid reads the escape and dust-destruction
    fractions; every other reference to them in the reconstruction path is
    through the amplitude scaling.

    Parameters
    ----------
    params : Mapping
        Evaluation parameters; ``neb_fesc`` and ``neb_fdust_frac`` default to 0.

    Returns
    -------
    ndarray, shape ()
        The escape factor [dimensionless].
    """
    from tengri.components.lyc import lyc_shares
    from tengri.components.nebular._recombination_coeffs import lyc_dust_escape_factor

    f_esc, f_dust, _ = lyc_shares(
        jnp.asarray(params.get("neb_fesc", DEFAULT_NEB_FESC)),
        jnp.asarray(params.get("neb_fdust_frac", DEFAULT_NEB_FDUST_FRAC)),
    )
    return lyc_dust_escape_factor(f_esc, f_dust)


def reconstruction_amplitude_log10(log_nion, params) -> jnp.ndarray:
    r"""log10 of the amplitude every grid channel is scaled by.

    .. math::

        \log_{10} A = \log_{10} Q_H + \log_{10} k(f_{\rm esc}, f_{\rm dust})

    where :math:`Q_H` is the ionizing photon rate [photon/s] and :math:`k` the
    escape factor of
    ``lyc_dust_escape_factor``
    [dimensionless].

    Parameters
    ----------
    log_nion : ndarray, shape ()
        :math:`\log_{10} Q_H` [dex re photon/s].
    params : Mapping
        Evaluation parameters; ``neb_fesc`` and ``neb_fdust_frac`` default to 0.

    Returns
    -------
    ndarray, shape ()
        The amplitude [dex]; ``-inf`` when every ionizing photon is lost.

    Notes
    -----
    JIT/grad/vmap-safe: the ``k = 0`` case takes the where-dummy path.
    """
    k = reconstruction_escape_factor(params)
    positive = k > 0
    log_k = jnp.where(positive, jnp.log10(jnp.where(positive, k, 1.0)), -jnp.inf)
    return jnp.asarray(log_nion) + log_k


def build_reference_params(model, ref_params: dict | None = None) -> tuple[dict, float]:
    """The resolved reference parameters the nebular grid is evaluated at, and their redshift.

    Parameters
    ----------
    model : SEDModel
        The model whose spec supplies the sample and the Fixed values.
    ref_params : dict, optional
        Caller-supplied reference point (its ``redshift`` is honored); default a deterministic
        sample of the spec.

    Returns
    -------
    ref_params : dict
        The resolved point, with the DIG mix and the reconstruction-scaled channels at zero.
    ref_z : float
        The reference redshift.
    """
    spec = model.spec
    caller_z = None
    if ref_params is None:
        ref_params = dict(spec.sample(jax.random.PRNGKey(0)))
    else:
        ref_params = dict(ref_params)
        caller_z = ref_params.get("redshift")
    # spec.sample() (and any caller-supplied stand-in) is free-only (#2296):
    # merge the spec's Fixed values in explicitly, so e.g. a Fixed redshift is
    # actually present below rather than silently defaulting to 0.0.
    ref_params = merge_fixed_params(spec, ref_params)
    # The reference redshift is a documented convention, not a prior draw: the
    # per-Q_H channels below are independent of it, and the band photometry is
    # tabulated over redshift.
    ref_z = caller_z if caller_z is not None else reference_redshift(model)
    ref_params["redshift"] = ref_z
    # A tabulated SFH declares no parameters, so `spec.sample` cannot produce
    # its runtime arrays and the stellar component raises before the first row.
    # The stand-in serves only where the table does not depend on the SFH that built it:
    # per-photon lines without age dependence, and the per-age table (#1718). Every other
    # backend is refused a tabulated SFH (`_refuse_unrepresented_history`, #4569).
    ref_params = {**reference_history_params(model, redshift=ref_z), **ref_params}
    # The table stores ONE photoionization regime per node (pure HII, no DIG):
    # DIG mixing happens at RECONSTRUCTION time via two lookups into this same
    # table (dig.py's mix_dig_grid_reconstruction), not by baking a mix into
    # the node itself. Each per-node build below calls model.predict_state /
    # predict_line_fluxes on the ORIGINAL (not-yet-grid-attached) chain, which
    # still applies the exact path's own DIG mix
    # (mix_dig_emission/mix_dig_line_luminosities) whenever neb_dig_frac is
    # nonzero -- and ref_params may carry the model's actual Fixed value
    # (#2222 allows building a grid from a DIG-active model). A Python-literal
    # 0.0 here makes that mix's own short-circuit fire during every node
    # build, regardless of the reference model's disposition, so the stored
    # per-Q_H value is always the undiluted HII term.
    ref_params["neb_dig_frac"] = 0.0
    # The table stores the emission of a nebula that reprocesses every ionizing
    # photon; the escape and dust-destruction fractions rescale every channel by
    # one scalar and are applied at reconstruction from the evaluation's values.
    for _name in _RECONSTRUCTION_SCALED:
        ref_params[_name] = 0.0
    return ref_params, ref_z


def nebular_grid_axes(
    model, *, n_grid=16, ranges: dict | None = None, snap_met_to_ssp_nodes: bool = True
) -> tuple[tuple[str, ...], tuple, tuple[str, ...]]:
    """Return the grid's axes for ``model``: names, node values and interpolation kinds.

    The build and the estimate of its cost both read the axes here, so they cannot disagree
    about the number of nodes. Evaluates no model.

    Parameters
    ----------
    model : SEDModel
        Model whose free ionization parameters set the axes.
    n_grid : int or dict, default 16
        Points per axis, as in :func:`precompute_nebular_grid`.
    ranges : dict, optional
        ``{param: (lo, hi)}`` overrides of the axis bounds.
    snap_met_to_ssp_nodes : bool, default True
        Add the SSP metallicity nodes to the ``met_logzsol`` axis.

    Returns
    -------
    tuple of (tuple of str, tuple of ndarray, tuple of str)
        Axis names, the nodes of each axis, and the interpolation kind of each axis. Empty
        tuples when no ionization parameter needs an axis.
    """
    spec = model.spec.untied()
    free = set(spec.free_params)
    ranges = ranges or {}
    # neb_logU joins the axes whenever DIG mixing could be active (#2222) AND
    # the resulting extension is non-degenerate (#2222 review I3): the DIG
    # lookup needs a second query point (neb_logU + neb_dig_delta_logU)
    # distinct from the HII one, but if that second point coincides with the
    # first (neb_logU Fixed, neb_dig_delta_logU Fixed at exactly 0.0), DIG
    # mixing is arithmetically the HII term and no axis is needed. The
    # extension itself honors a user-supplied ranges['neb_logU'] as the HII
    # support to extend from, not only the spec's own (review I2), computed
    # once here and reused unchanged in the per-axis loop below.
    trained_log_u = _backend_trained_log_u(model)
    (
        dig_logU_needs_axis,
        dig_logU_own_lo,
        dig_logU_own_hi,
        dig_logU_ext_lo,
        dig_logU_ext_hi,
    ) = _dig_logU_axis_extension(spec, ranges.get("neb_logU"), trained_log_u)
    # The DIG-extended support, held at the trained edge: a degenerate one (a prior wholly
    # outside [-4, -1]) collapses to one point, so the logU axis is dropped (#3683).
    logu_collapsed = False
    if trained_log_u is not None:
        t_lo, t_hi = trained_log_u
        held_lo, held_hi = (min(max(v, t_lo), t_hi) for v in (dig_logU_ext_lo, dig_logU_ext_hi))
        logu_collapsed = held_lo == held_hi
    axis_names = tuple(
        p
        for p in _CANDIDATE_AXES
        if (p in free or (dig_logU_needs_axis and p == "neb_logU"))
        and not (p == "neb_logU" and logu_collapsed)
    )

    met_nodes = _ssp_met_nodes(model) if snap_met_to_ssp_nodes else None

    # Per-axis resolution matched to the physics. A scalar ``n_grid`` resolves every
    # axis at ``n_grid``; a dict ``{axis: n}`` sets each explicitly and the rest fall
    # back to ``_DEFAULT_N_GRID``. An UNSNAPPED met axis is densified by
    # ``_MET_AXIS_DENSITY_FACTOR`` because it must resolve the SSP-node kinks by brute
    # force; a snapped one gets the nodes for free. Densification applies to the
    # *default* only: a per-axis number is an explicit request and is honored verbatim,
    # so ``{'met_logzsol': 30}`` builds 30 knots rather than silently doubling to 60.
    def _axis_n(name):
        if isinstance(n_grid, dict):
            if name in n_grid:
                return int(n_grid[name])
            requested = _DEFAULT_N_GRID
        else:
            requested = n_grid
        if name == "met_logzsol" and met_nodes is None:
            return int(requested * _MET_AXIS_DENSITY_FACTOR)
        return int(requested)

    # Guard: an UNSNAPPED free met axis cannot resolve the C0 kinks the ionizing-
    # spectrum tables put at every SSP metallicity node, so the forbidden lines
    # converge only as O(h) there. Snapping is the default; this fires when the
    # caller disabled it or the model exposes no SSP metallicity grid (#1020).
    if "met_logzsol" in axis_names and met_nodes is None:
        warnings.warn(
            f"nebular fast grid: met_logzsol is a FREE axis resolved on a UNIFORM "
            f"grid of {_axis_n('met_logzsol')} points. The exact per-Q_H emissivity "
            f"changes tangent at every SSP metallicity node (the forward reads the "
            f"ionizing-spectrum tables by PCHIP over them), which a uniform axis does "
            f"not resolve: a dense sweep shows [OIII] worst-case ~1.2 % at n=23 versus "
            f"~0.4 % for a node-snapped axis of 23 points. Balmer lines are "
            f"shape-insensitive and are less affected. Prefer snap_met_to_ssp_nodes=True "
            f"(the default), which needs a model carrying ssp_data.ssp_lgmet.",
            stacklevel=3,
        )

    axes, axis_kinds = [], []
    for name in axis_names:
        if name == "neb_logU" and dig_logU_needs_axis:
            # Extend to cover the DIG-shifted query point (never clip, never
            # refuse: #2222) -- on top of a user-supplied ranges['neb_logU']
            # too (review I2), and preserve the node spacing neb_logU would
            # have had absent DIG so neb_dig_frac=0 parity does not degrade.
            # dig_logU_ext_lo/hi/own_lo/own_hi are computed once, above, by
            # _dig_logU_axis_extension, which already folded in ranges.
            lo, hi = dig_logU_ext_lo, dig_logU_ext_hi
            n_points = _preserve_spacing_n(_axis_n(name), dig_logU_own_lo, dig_logU_own_hi, lo, hi)
        elif name in ranges:
            lo, hi = ranges[name]
            n_points = _axis_n(name)
        else:
            lo, hi = _axis_range(spec, name)
            n_points = _axis_n(name)
        if name == "neb_logU" and trained_log_u is not None:
            # Cue holds gas logU inside its trained range (#3683): a node below the
            # edge would only repeat the edge value, so the axis stops at it.
            lo, hi = (min(max(v, trained_log_u[0]), trained_log_u[1]) for v in (lo, hi))
        if name == "met_logzsol" and met_nodes is not None:
            # the forward's metallicity read is C1 at the nodes, so a cubic on knots that
            # include them follows it; a linear read left a ~1 % [OIII] floor (#3516)
            axes.append(jnp.asarray(_snap_axis_to_nodes(lo, hi, n_points, met_nodes)))
            axis_kinds.append("pchip")
        else:
            axes.append(jnp.linspace(lo, hi, n_points))
            axis_kinds.append("pchip")
    return axis_names, tuple(axes), tuple(axis_kinds)


def precompute_nebular_grid(
    model,
    wavelengths,
    *,
    n_grid: int = 16,
    ranges: dict | None = None,
    ref_params: dict | None = None,
    snap_met_to_ssp_nodes: bool = True,
    redshift_range="auto",
    n_z: int | None = None,
    dust_component=None,
    eb_tau_grids=None,
    n_subbands=None,
) -> NebularGridTable:
    """Build the adaptive-axis per-Q_H line grid for ``model``.

    Auto-detects which of ``met_logzsol`` / ``neb_logU`` / ``neb_logZ_gas`` are
    free in ``model.spec`` and grids exactly those; fixed ones are baked at their
    spec value. The table is built on one history, and where the backend's per-photon
    lines depend on stellar age (Cue in composite, CLOUDY and CB19) it stands for that
    history only, so a runtime history table, a free SFH shape parameter, or a free or
    per-galaxy redshift raises :class:`~tengri.config.exceptions.PrecomputeRefusal`
    (#4569). The per-age table carries the history itself. Gutkin+2016 takes its lines from
    stars younger than 100 Myr only, so its table serves any history unless older stars of
    the SSP emit ionizing light, which :func:`_refuse_ionizing_shape_drift` probes.

    ``neb_logU`` is also gridded, and its range extended (never fixed at a
    single point), whenever DIG mixing could be active (``neb_dig_frac`` free,
    or fixed non-zero; see :func:`_dig_may_be_active`), because
    :func:`~tengri.components.nebular.dig.mix_dig_grid_reconstruction` needs a
    second query point at ``neb_logU + neb_dig_delta_logU`` (#2222).

    Parameters
    ----------
    model : SEDModel
        A model with a Q_H-linear nebular backend (Cue / CloudyGrid).
    wavelengths : array_like, shape (n_lines,)
        Rest-frame vacuum target line wavelengths [Angstrom].
    n_grid : int or dict, default 16
        Grid points per free axis. As a scalar it resolves the smooth gas axes
        (``neb_logU`` / ``neb_logZ_gas``) at ``n_grid``; the ``met_logzsol`` axis
        also starts at ``n_grid`` and then gains the interior SSP metallicity nodes
        (see ``snap_met_to_ssp_nodes``), so it ends up slightly larger. Pass a dict
        ``{axis_name: n}`` to set each axis explicitly; omitted axes take
        :data:`_DEFAULT_N_GRID`, and an explicit per-axis number is used verbatim
        (the unsnapped-met densification applies only to the default). Keys are
        validated against :data:`_CANDIDATE_AXES`, so a misspelled axis raises
        instead of silently selecting the default (#1311). Since build cost is the
        *product* over axes, per-axis resolution is the lever for a model whose
        axes differ in sensitivity. Validate any accuracy claim with a dense sweep
        strictly inside the grid range, never with random draws: a narrow feature
        hides from random draws, and an error that ignores ``n_grid`` is an
        unresolved kink, not interpolation error.
    ranges : dict, optional
        Override ``{param: (lo, hi)}`` grid bounds. Defaults to each free param's
        prior support (else :data:`_DEFAULT_RANGE`).
    ref_params : dict, optional
        Reference parameter dict (grid axes are overwritten per point). Defaults
        to a mid-range sample, with the redshift set by :func:`reference_redshift`
        (a deterministic convention, not a prior draw): a caller-supplied
        ``redshift`` is honored.
    redshift_range : tuple of float, None or "auto", optional
        Redshift range the band photometry is tabulated over (see Notes).
        ``"auto"`` (default) asks the model (:func:`nebular_z_request`);
        ``None`` builds for the single reference redshift, which is only right
        for a model whose redshift is a build-time constant; ``(z_min, z_max)``
        forces a range.
    n_z : int, optional
        Nodes in the redshift table (uniform in ln(1+z)); default the count the model's
        ``WavePrecomp`` resolves (250 when ``n_z`` is unset, fewer for a narrow
        ``catalog_z_range``).
    snap_met_to_ssp_nodes : bool, optional
        Add the SSP metallicity nodes to the ``met_logzsol`` knots (default True);
        the axis is read by PCHIP either way. ``met_logzsol`` reaches the forward
        through a monotone PCHIP over ``ssp_data.ssp_lgmet`` whose tangents change
        at each node, so a knot on every node resolves each cell the forward
        curves in separately (#3516). Set False for a uniform axis.
    dust_component : SEDModelComponent or None, optional
        The chain's DustSEDComponent or DustAttenuationSEDComponent, or None (then
        the dust channels stay None).
    eb_tau_grids : tuple or None, optional
        (tau_a_grid, tau_b_grid) from the stellar EnergyBalanceLUT; None -> eb_absorbed_per_qh
        stays None.
    n_subbands : int or None, optional
        K; None -> the sub-band channels stay None.

    Returns
    -------
    NebularGridTable

    Notes
    -----
    **Build cost**: ``n_grid ** n_free_axes`` forward evaluations, once at
    construction. They are JIT'd and vmapped over the grid: one compile, not one
    eager forward per node: and evaluated in batches of
    :data:`_BUILD_CHUNK_NODES` so peak memory is bounded by the chunk rather than
    by the node count (#1361). (This note previously described a build-time loop
    over concrete grid points; that was the pre-vmap implementation.)

    **Accuracy** (dense 401-point sweep inside the bounds; FSPS/MILES, dpl SFH,
    z = 0.15, met the only free axis; worst-case relative error, requires the
    #1018 ionizing-shape fix):

    ==========================  ========  ==========
    met axis                    n points  [OIII]5007
    ==========================  ========  ==========
    snapped + linear (pre-#3516)      23      0.95 %
    snapped + linear (pre-#3516)      34      0.82 %
    uniform + PCHIP                   23      1.21 %
    uniform + PCHIP                   34      0.47 %
    snapped + PCHIP                   23      0.40 %
    snapped + PCHIP                   34      0.44 %
    snapped + PCHIP                   64      0.10 %
    ==========================  ========  ==========

    (121-point sweep inside ``[-1.75, 0.15]``, 2026-12-21, main 7ce8ed95d; the
    table is the one the sweep of
    ``test_snapped_met_axis_beats_uniform_on_a_dense_sweep`` measures.)

    **Band photometry follows the evaluation redshift.** The nebular SED is a
    continuum plus a line catalog, both linear in :math:`Q_H`, and both are
    tabulated separately. The lines are stored as luminosities per :math:`Q_H`
    and placed in each band at the traced redshift as delta lines
    (:func:`~tengri.components.nebular.nebular_band_z.delta_line_band_kernel`);
    the continuum's band value is tabulated at ``n_z`` redshifts uniform in
    :math:`\\ln(1+z)` and interpolated
    (:func:`~tengri.components.nebular.nebular_band_z.continuum_band_at_z`). The
    former single table, projected at a build-time reference redshift, was wrong
    at every other redshift by 8 to 22 % of the band flux on a dust-free Cue
    model. For a model whose redshift is a build-time constant the lines'
    exact rendered responses and a one-node continuum table are stored
    instead (exact there). Measured against the exact projection on the
    FSPS/MILES SSP: FREE ``Uniform(0, 20)`` p95 9.4e-4 / max 0.19, and
    ``Uniform(0.05, 2)`` p95 5.3e-5 / max 1.7e-2, of the nebular band; lines
    median 1.3e-4, p95 1.4e-2, max 6.2e-2 of the nebular band (narrow-band
    edges), at most 6e-3 of the total flux.

    **Memory**: the continuum table is ``n_z x n_filter`` floats (float32) per
    grid node: about 8.8 MB for a two-axis 16 x 16 grid and 70 MB for three
    axes at 12 filters and 250 redshifts. The fast path threads it as a runtime
    JIT argument (``template_data["nebular_grid"]``), not a closure constant.

    **DIG mixing (#2222)**: two lookups against this same table (HII at
    ``neb_logU``, DIG at ``neb_logU + neb_dig_delta_logU``), mixed by
    ``neb_dig_frac``. Measured worst-case relative error over 10 seeds
    (FSPS/MILES, dpl SFH, z = 0.15, ``neb_logU`` the only free axis,
    ``neb_dig_delta_logU = -1.0``, against the exact path): 1.17e-3
    (photometry) / 1.41e-3 (lines) at ``neb_dig_frac = 0.3`` with the axis
    extended from ``(-4, -1)`` to ``(-5, -1)`` (14 nodes to 19) to cover both
    query points, versus 1.72e-3 / 2.04e-3 at ``neb_dig_frac = 0`` (DIG
    absent, un-extended, 14 nodes) on the same fixture -- DIG mixing costs no
    accuracy relative to the table's own baseline; both comfortably inside
    this repository's 3e-2 parity ceiling. Freeing ``neb_dig_frac`` too (same
    fixture) gives 1.34e-3 / 1.91e-3; freeing ``neb_dig_delta_logU`` as well
    (the widest extension, ``(-8, -1)``, 32 nodes) and querying at a forced
    ``neb_dig_frac = 0`` still gives 4.6e-4 / 1.35e-3 -- at least as tight as
    the baseline, confirming the node-spacing preservation
    (:func:`_preserve_spacing_n`) does its job. Without the extension,
    :func:`~tengri.utils.grid_interp.interp_nd_pchip` clips the DIG query
    silently whenever it falls outside the un-extended axis: an earlier probe
    (#2222 research notes) measured 3 of 10 seeds at 5.1e-2 / 4.2e-1, an order
    of magnitude worse. Before #2222 an active ``neb_dig_frac`` raised
    ``ValueError`` at this call (``DIGNotOnNebularGridError``, now removed);
    this is the only
    unsupported-combination refusal this module carried, so removing it
    leaves ``_refuse_tabulated_metallicity`` as the sole remaining one.
    """
    validate_n_grid(n_grid)

    axis_names, axes, axis_kinds = nebular_grid_axes(
        model, n_grid=n_grid, ranges=ranges, snap_met_to_ssp_nodes=snap_met_to_ssp_nodes
    )
    trained_log_u = _backend_trained_log_u(model)

    _refuse_tabulated_metallicity(model)
    # A per-age Cue table carries the SFH dependence in its per-age rows (#3573); the
    # composite and young/old splits are the ones a per-Q_H table can stand for.
    per_age = _is_per_age_cue(model)
    if not per_age:
        _refuse_non_composite_cue(model)

    # The precompute states its wavelength table's dtype once for the whole build (#3027,
    # #3184); the line-IGM seam does the same inside _line_igm_transmission.
    wavelengths = device_table(wavelengths)
    ref_params, ref_z = build_reference_params(model, ref_params)
    # A neb_logU that is not a grid axis is baked at the reference point, so hold it
    # the way the reader does (#3683): the table then sits at the trained edge.
    if trained_log_u is not None and "neb_logU" not in axis_names and "neb_logU" in ref_params:
        ref_params["neb_logU"] = straight_through_clip(ref_params["neb_logU"], *trained_log_u)
    log10_ref_divisor = _log10_four_pi_dl2(ref_z)  # observed flux -> luminosity
    # Cancel the IGM transmission (#2520) the same way the line above cancels
    # the distance: each per-node probe below calls the model's own
    # ``predict_line_fluxes``, which applies the profile-averaged IGM
    # factor at ``ref_z``. Left uncanceled, that factor would be
    # baked into the cached per-Q_H grid AND reapplied at read time by the
    # SAME reconstruction call, squaring the transmission (T instead of T^2
    # at every query). Dividing it back out here, per line, keeps the grid
    # IGM-free -- exactly the "distance-free" contract it already has for
    # ``log10_ref_divisor`` -- so IGM enters exactly once, at read time.
    # One jitted program for the transmission and its log10 (the stencil is the eager
    # hot spot of this build). The wavelengths are closed over as concrete values: the
    # kinematic groups are matched on host values, which a traced argument cannot be.
    log10_ref_divisor = jax.jit(
        lambda p, z, d: (
            d
            - jnp.log10(
                model._line_igm_transmission(p, wavelengths, z, kinematic_waves=wavelengths)
            )
        )
    )(ref_params, ref_z, log10_ref_divisor)

    # The table is built on the stand-in; a tabulated SFH is runtime data the build cannot
    # see, so the table is refused when a quenched history moves the per-photon lines past
    # the tolerance (#3526).
    # The per-age table carries the SFH dependence itself (its per-photon rows are per
    # age), so the stand-in drift probe, which judges a single stand-in table, does not apply.
    if not per_age:
        _refuse_ionizing_shape_drift(
            model,
            ref_params,
            axes=axes,
            axis_names=axis_names,
            wavelengths=wavelengths,
        )
        _refuse_unrepresented_history(model)

    def _params_at(point_values):
        """Resolved reference parameters with the grid axes set to ``point_values``."""
        p = dict(ref_params)
        for name, v in zip(axis_names, point_values, strict=True):
            p[name] = jnp.asarray(float(v))
        return p

    collect_sed = n_subbands is not None or (
        dust_component is not None and eb_tau_grids is not None
    )
    neb_comp = _nebular_component(model)
    neb_state = getattr(neb_comp, "_state", None)
    filter_waves = getattr(neb_state, "filter_waves", None)
    filter_trans = getattr(neb_state, "filter_trans", None)
    # The band channels can be split (lines + continuum) only where the model
    # carries the filters the photometry is projected through.
    can_split = filter_waves is not None and filter_trans is not None
    band_spec = getattr(neb_state, "band_spec", None)
    # Without filters no band channel is built and the weight is never read.
    convention = None if band_spec is None else band_spec.convention

    def _split_row(p, state, neg_log_qh):
        """(continuum, line waves, log line luminosities), each per unit Q_H."""
        from tengri.forward.orchestrator import slice_params_for_component

        cont, sed_wave, log_lum = neb_comp.split_sed(
            state, slice_params_for_component(neb_comp, p)
        )
        return (
            apply_log10_scale(cont, neg_log_qh),
            sed_wave,
            jnp.maximum(log_lum + neg_log_qh, _LOG_DARK_LINE),
        )

    def _row_traced(row, *, want_phot, want_split=False, want_lines=False):
        """Per-Q_H line (and optionally phot) vector at one grid point, tracer-safe.

        ``row`` is a ``(n_axes,)`` array so this vmaps: ``predict_state`` compiles
        once and runs batched over every node, instead of one eager forward per node
        (the #950 build looped ``predict_state`` ~n_grid**n_axes times: 256 eager
        forwards, ~11 min; vmapped it is one compile, ~seconds).
        """
        p = dict(ref_params)
        for i, name in enumerate(axis_names):
            p[name] = row[i]
        # `p` is already fully resolved (ref_params was built from the spec's
        # Fixed values + the forced neb_dig_frac=0.0 override above, #2296):
        # `fixed_values={}` is predict_state's "already resolved, trust me"
        # escape hatch, so this internal build-time probe is not refused for
        # carrying a Fixed key it deliberately overrides.
        if collect_sed:
            # The attenuator re-publishes ``sed_nebular`` reddened. Its optical
            # depths are pinned to zero so the captured continuum is the intrinsic
            # one every dust screen is later applied to; nothing else read here
            # (line luminosities with ``redden=False``, the nebular photometry
            # channels) depends on them.
            p.update({k: jnp.zeros(()) for k in _DUST_TAU_NAMES if k in p})
        state = model.predict_state(p, fixed_values={})
        # Q_H is ~1e53 photons/s, so the LINEAR ``nion`` is ``inf`` in float32 and
        # ``inv_qh`` is then exactly 0. The reciprocal is only ever used as a
        # divisor, so take it as a log offset instead and it never materializes
        # (#1859). ``log10(1e-30) == -30`` reproduces the old clamp.
        neg_log_qh = -jnp.maximum(_log_nion_of_state(state), -30.0)
        # intrinsic (redden=False) observed flux -> luminosity per Q_H.
        # ``params_are_resolved=True`` is this method's own "already
        # resolved, trust me" escape hatch (predict_state's ``fixed_values={}``
        # above serves the same role for that call).
        flux = model.predict_line_fluxes(
            p,
            target_wavelengths=wavelengths,
            redden=False,
            state=state,
            params_are_resolved=True,
            contributors=False,
        )
        # The un-divided luminosity is ~1e40 against a float32 max of 3.4e38, so
        # recovering it from the flux and *then* dividing by Q_H was ``inf * 0``.
        # Both offsets are ~+55 and ~-53 dex and cancel to an O(1e-13) answer;
        # applying them together is what keeps every intermediate in range.
        line_per_qh = _scale_line_flux(flux, log10_ref_divisor + neg_log_qh)
        if not want_phot:
            return line_per_qh, None, None, None, None
        # intrinsic nebular filter-integrated rest-frame L_nu per Q_H (the exact
        # per-eval publish, captured once at build time). Absent when the model
        # has no WavePrecomp filters (line-only grid).
        # Same reciprocal, same reason: ``inv_qh`` is ~1e-53, below float32's
        # smallest subnormal (1.4e-45), so the linear multiply flushes the whole
        # band to zero even though the ~1e-25 answer is representable.
        neb_phot = state.derived.get("nebular_phot_lnu_precomp")
        phot_per_qh = (
            None if neb_phot is None else apply_log10_scale(jnp.asarray(neb_phot), neg_log_qh)
        )
        # ...and its rest-frame twin, captured in the SAME forward (#1665).
        # Capturing only the observed band is what silently stripped the nebular
        # contribution out of every rest-frame band on the fast path.
        neb_rest = state.derived.get("nebular_restband_lnu_precomp")
        rest_per_qh = (
            None if neb_rest is None else apply_log10_scale(jnp.asarray(neb_rest), neg_log_qh)
        )
        # The materialized nebular continuum, only when a dust channel is built
        # from it: per-node SEDs are the memory cost of the dust channels.
        # Before any screen: an attenuator republishes ``sed_nebular`` reddened.
        sed_key = (
            "sed_nebular_intrinsic"
            if state.derived.get("sed_nebular_intrinsic") is not None
            else "sed_nebular"
        )
        sed_neb = (
            jnp.asarray(state.derived[sed_key])
            if collect_sed and sed_key in state.derived
            else None
        )
        base = (line_per_qh, phot_per_qh, rest_per_qh, sed_neb, neg_log_qh)
        if want_lines and sed_neb is not None:
            # The rendered lines, apart from the node SED, for the sub-band channels (#4255).
            from tengri.components.nebular.nebular_grid_per_age import _line_pieces

            one = jnp.ones((1,), dtype=bool)
            pieces = _line_pieces(state.derived, sed_neb[None], one, neg_log_qh[None], state.wave)
            empty = jnp.zeros((0,))
            base = (
                *base,
                pieces["dep_pp"][0] if pieces else jnp.zeros_like(sed_neb),
                pieces["lum_pp"][0] if pieces else empty,
                pieces.get("line_waves", empty),
                pieces.get("line_sigma_kms", empty),
            )
        if not want_split:
            return base
        return (*base, *_split_row(p, state, neg_log_qh))

    if not axis_names:
        grid_shape: tuple = ()
        points: list = [()]
    else:
        grid_shape = tuple(len(a) for a in axes)
        points = list(itertools.product(*[list(a) for a in axes]))

    pts_arr = jnp.asarray([[float(v) for v in pt] for pt in points])  # (n_points, n_axes)

    # Channel structure from the tracer-safe row's ABSTRACT output: jax.eval_shape
    # traces the forward without compiling or running it. Whether a channel is None
    # is a Python-level decision (``state.derived.get``), so it survives the trace
    # as a None leaf; the arrays come back as ShapeDtypeStructs (#2914).
    _, phot_struct, rest_struct, _, _ = jax.eval_shape(
        lambda row: _row_traced(row, want_phot=True), pts_arr[0]
    )
    has_phot = phot_struct is not None
    if has_phot and rest_struct is None:
        # The exact path publishes the observed band and its rest-frame twin
        # together, so a reference model that emits one without the other is a
        # contract break upstream, not a grid variant. Refuse at BUILD time:
        # shipping the half-grid is what made #1665 silent for a whole release.
        raise RuntimeError(
            "nebular fast grid: the reference model published "
            "'nebular_phot_lnu_precomp' but not 'nebular_restband_lnu_precomp'. "
            "The two are twins (#1148/#1665); a grid carrying only the observed "
            "band silently drops the nebular contribution from every rest-frame "
            "band. Refusing to build a half-grid."
        )

    def _in_chunks(fn, pts, n_out, chunk=_BUILD_CHUNK_NODES):
        """Run the vmapped ``fn`` over ``pts`` in batches of ``chunk`` nodes.

        Each chunk is forced to completion before the next is dispatched. Without
        that, JAX's async dispatch queues every chunk and holds all their
        intermediates live anyway: which is the very thing chunking is for.
        """
        n = pts.shape[0]
        if n <= chunk:
            return fn(pts)
        parts = []
        for i in range(0, n, chunk):
            part = fn(pts[i : i + chunk])
            parts.append(jax.block_until_ready(part))
        # Host chunks (NumPy, from the per-age build) join on host: an eager jnp concatenate
        # would compile once per output shape.
        first = parts[0] if n_out == 1 else parts[0][0]
        cat = np.concatenate if isinstance(first, np.ndarray) else jnp.concatenate
        if n_out == 1:
            return cat(parts, axis=0)
        return tuple(cat([p[k] for p in parts], axis=0) for k in range(n_out))

    if per_age:
        from tengri.components.nebular.nebular_grid_per_age import build_per_age_table

        return build_per_age_table(
            model,
            ref_params=ref_params,
            ref_z=ref_z,
            axes=axes,
            axis_names=axis_names,
            axis_kinds=axis_kinds,
            pts=pts_arr,
            wavelengths=wavelengths,
            dust_component=dust_component,
            eb_tau_grids=eb_tau_grids,
            n_subbands=n_subbands,
            chunk_runner=lambda fn, pts, n_out, chunk: _in_chunks(fn, pts, n_out, chunk),
            trained_log_u=trained_log_u,
        )

    want_split = has_phot and can_split
    want_lines = has_phot and n_subbands is not None
    split_all = lines_all = None
    if has_phot:

        @jax.jit
        @jax.vmap
        def _eval_all(row):
            line, phot, rest, sed_neb, neg_log_qh, *extra = _row_traced(
                row, want_phot=True, want_split=want_split, want_lines=want_lines
            )
            outs = [line, phot, rest]
            if collect_sed:
                if sed_neb is None:
                    raise RuntimeError(
                        "nebular fast grid: a dust channel was requested but the reference "
                        "model does not publish 'sed_nebular' (a BakedIn or line-only nebular "
                        "has no continuum to tabulate)."
                    )
                outs += [sed_neb, neg_log_qh]
            return (*outs, *extra)

        # (n_points, n_line), 2 x (n_points, n_phot); when a dust channel is built
        # (n_points, n_wave), (n_points,); when split: (n_points, n_wave) continuum,
        # (n_points, n_sed_lines) waves and (n_points, n_sed_lines) log luminosities; with
        # sub-bands, the line deposit, luminosities, waves and widths come before the split.
        n_lines_out = 4 if want_lines else 0
        n_out = 3 + (2 if collect_sed else 0) + n_lines_out + (3 if want_split else 0)
        outs = list(_in_chunks(_eval_all, pts_arr, n_out))
        line_all, phot_all, rest_all = outs[:3]
        rest_outs = outs[3:]
        sed_all, neg_log_qh_all = rest_outs[:2] if collect_sed else (None, None)
        if want_lines:
            dep, lum, waves, sigma = (np.asarray(a) for a in rest_outs[2:6])
            lines_all = {
                "dep_pp": dep,
                "lum_pp": lum,
                "line_waves": waves[0],
                "line_sigma_kms": sigma[0],
            }
        split_all = rest_outs[(2 if collect_sed else 0) + n_lines_out :] if want_split else None
    else:

        @jax.jit
        @jax.vmap
        def _eval_line(row):
            line = _row_traced(row, want_phot=False)[0]
            return line

        line_all = _in_chunks(_eval_line, pts_arr, 1)  # (n_points, n_line)
        phot_all = None
        rest_all = None
        sed_all = neg_log_qh_all = None

    def _stack_log(arr) -> jnp.ndarray:
        # log space: nebular luminosities span decades across the ionization grid
        floor = representable_floor(1e-300)
        return jnp.log10(jnp.maximum(arr, floor)).reshape(*grid_shape, arr.shape[-1])

    log_line = _stack_log(line_all)
    log_phot = None if phot_all is None else _stack_log(phot_all)
    log_rest = None if rest_all is None else _stack_log(rest_all)

    split_fields = {}
    if split_all is not None:
        cont_all, sed_wave_all, sed_log_all = split_all
        request = nebular_z_request(model) if redshift_range == "auto" else redshift_range
        split_fields = _split_band_fields(
            params0=_params_at(points[0]),
            # ``predict_state`` puts exactly this array in ``ForwardState.wave`` and
            # no component rewrites it: read it, not a whole eager forward (#2914).
            wave=model._rest_wavelength,
            cont_nodes=cont_all,
            sed_line_waves=sed_wave_all[0],
            log_sed_lines=sed_log_all,
            grid_shape=grid_shape,
            filters=(filter_waves, filter_trans),
            ref_z=ref_z,
            request=request,
            n_z=n_z,
            n_subbands=n_subbands if collect_sed else None,
            convention=convention,
            observation=model.observation,
        )
    dust_channels = _build_dust_channels(
        model,
        grid_shape=grid_shape,
        phot_all=phot_all,
        rest_all=rest_all,
        sed_all=sed_all,
        neg_log_qh_all=neg_log_qh_all,
        wave_rest=np.asarray(model._rest_wavelength),
        ref_params=ref_params,
        dust_component=dust_component,
        eb_tau_grids=eb_tau_grids,
        n_subbands=n_subbands,
        convention=convention,
        lines=lines_all,
    )

    # Traced, like the grid's rows: the build runs no eager forward (#2914).
    ref_share = jax.jit(
        lambda p: model.predict_state(p, fixed_values={}).derived.get("cue_clamped_qh_share")
    )(ref_params)
    return NebularGridTable(
        cue_clamped_qh_share=None if ref_share is None else float(ref_share),
        axis_names=axis_names,
        axes=axes,
        log_line_per_qh=log_line,
        wavelengths=wavelengths,
        log_phot_per_qh=log_phot,
        axis_kinds=axis_kinds,
        log_restband_per_qh=log_rest,
        reference_redshift=float(ref_z),
        trained_log_u=trained_log_u,
        **split_fields,
        **dust_channels,
    )


def _igm_step_window(wave, filter_waves, z_max) -> slice:
    """Nodes of the rest grid that a band holding the Lyman-alpha step can cover.

    Such a band starts below Lyman-alpha (a tenth of margin for a damping wing), so it ends
    below that times the widest band's ratio of edges. The window opens below the bluest band
    at ``z_max`` and below the Lyman limit, whose step the band integral brackets.
    """
    edges = [(float(np.min(fw)), float(np.max(fw))) for fw in filter_waves]
    lo = min(min(a for a, _ in edges) / (1.0 + z_max), 0.95 * LYMAN_LIMIT_AA)
    hi = 1.1 * LYA_WAVE_AA * max(b / a for a, b in edges)
    first = max(int(np.searchsorted(wave, lo)) - 1, 0)
    return slice(first, int(np.searchsorted(wave, hi)) + 1)


def _split_band_fields(
    *,
    params0,
    wave,
    cont_nodes,
    sed_line_waves,
    log_sed_lines,
    grid_shape,
    filters,
    ref_z,
    request,
    n_z,
    n_subbands=None,
    convention: FilterConvention,
    observation=None,
) -> dict:
    """The redshift-dependent band channels of :class:`NebularGridTable`.

    Parameters
    ----------
    params0 : dict
        Resolved reference parameters at the first grid node (source of the width and
        offset of each line, through ``line_kinematics_at``).
    observation : Observation or None, keyword-only
        The model's observation, whose kinematic groups assign each line its width and
        offset.
    wave : array_like, shape (n_wave,)
        The model's rest wavelength grid [Angstrom].
    cont_nodes : ndarray, shape (n_nodes, n_wave)
        Continuum per Q_H at every node [erg/s/Hz per photon/s].
    sed_line_waves : ndarray, shape (n_sed_lines,)
        Line wavelengths as the SED renders them [Angstrom].
    log_sed_lines : ndarray, shape (n_nodes, n_sed_lines)
        ``log10`` line luminosity per Q_H at every node.
    grid_shape : tuple of int
        Grid node counts per axis (empty for a zero-axis table).
    filters : tuple of (sequence, sequence)
        Observed-frame filter waves and transmissions.
    ref_z : float
        Reference redshift.
    request : tuple or None
        ``(z_min, z_max, n_z)`` from :func:`nebular_z_request`, or ``None`` for a
        build-time-constant redshift.
    n_z : int or None
        Override for the node count.
    n_subbands : int or None
        When given (a dust screen will be applied to the nebular), also tabulate how
        the continuum band divides into ``n_subbands`` quadrature chunks at each
        redshift, with each chunk's flux-weighted rest wavelength.

    Returns
    -------
    dict
        The new :class:`NebularGridTable` fields.
    """
    filter_waves, filter_trans = filters
    wave_np = np.asarray(wave, dtype=np.float64)
    n_lines = int(np.asarray(sed_line_waves).shape[0])
    sigma, delta_v = line_kinematics_at(params0, {}, observation, np.asarray(sed_line_waves))
    if request is None:
        lnz = ln1pz_grid(ref_z, ref_z, 1)
        kernel = delta_line_band_kernel(
            ref_z,
            sed_line_waves,
            filter_waves,
            filter_trans,
            convention,
            sigma_kms=sigma,
            delta_v_kms=delta_v,
        )
    else:
        z_lo, z_hi, n_default = request
        if z_hi <= z_lo:
            z_hi = z_lo + 1e-3
        lnz = ln1pz_grid(z_lo, z_hi, max(2, int(n_z if n_z is not None else n_default)))
        kernel = None

    table = continuum_ztable(
        cont_nodes, wave_np, filter_waves, filter_trans, lnz, convention=convention
    )
    zero = np.all(table <= 0.0, axis=0)  # (n_z, n_filter): exactly dark at every node
    positive = table[table > 0.0]
    floor = 1e-3 * float(positive.min()) if positive.size else 1e-300
    log_table = np.log10(np.maximum(table, floor)).astype(np.float32)
    n_filt = table.shape[-1]
    sub = {}
    if n_subbands is not None:
        # The continuum's chunk fractions and wavelengths at each redshift, taken at
        # the node in the middle of every axis: the continuum shape across a band depends
        # only weakly on the ionization parameters, and the dust screen is applied to
        # the chunk it falls in. The lines carry their own exact wavelengths.
        k = int(n_subbands)
        row = np.ravel_multi_index([n // 2 for n in grid_shape], grid_shape) if grid_shape else 0
        mid = np.asarray(cont_nodes)[row : row + 1]
        window = _igm_step_window(wave_np, filter_waves, float(np.expm1(lnz[-1])))
        cont_shape = np.asarray(mid[0], dtype=np.float64)[window]
        cont_max = float(np.max(cont_shape))
        cont_shape = cont_shape / cont_max if cont_max > 0.0 else np.zeros_like(cont_shape)
        filters_np = [
            (np.asarray(fw, dtype=np.float64), np.asarray(ft, dtype=np.float64))
            for fw, ft in zip(filter_waves, filter_trans, strict=True)
        ]
        frac = np.zeros((lnz.size, n_filt, k))
        lam = np.zeros_like(frac)
        for iz, z in enumerate(np.expm1(lnz)):
            phi, lam_z = _nebular_subband_channels(
                mid, wave_np, filters_np, float(z), k, convention
            )
            tot = phi[0].sum(axis=-1, keepdims=True)
            frac[iz] = np.where(tot > 0.0, phi[0] / np.where(tot > 0.0, tot, 1.0), 1.0 / k)
            lam[iz] = lam_z[0]
        sub = {
            "cont_subband_frac": jnp.asarray(frac),
            "cont_subband_waves_rest": jnp.asarray(lam),
            "cont_shape": jnp.asarray(cont_shape, dtype=np.float32),
            "cont_shape_waves": jnp.asarray(wave_np[window]),
        }
    # The exact path reads a dust screen at the line as drawn, linear between the two nodes
    # around it, so those nodes carry the same weights (the velocity offset moves them, #4255).
    stretch = 1.0 + np.asarray(delta_v, np.float64) / C_KM_S
    drawn = np.asarray(sed_line_waves, np.float64) * stretch
    above = np.clip(np.searchsorted(wave_np, drawn), 1, wave_np.size - 1)
    step = wave_np[above] - wave_np[above - 1]
    frac_above = np.clip((drawn - wave_np[above - 1]) / step, 0.0, 1.0)
    # Share of each line on the SED grid, as in the SED; 30 dex down stands for "none of it".
    share = np.maximum(np.asarray(grid_share(wave_np, drawn, sigma)), 1e-30)
    center = np.clip(above, 2, wave_np.size - 3)
    idx = center[:, None] + np.arange(-2, 3)[None, :]
    weights = np.where(idx == above[:, None], frac_above[:, None], 0.0)
    weights = weights + np.where(idx == above[:, None] - 1, 1.0 - frac_above[:, None], 0.0)
    return {
        **sub,
        "sed_line_node_waves": jnp.asarray(wave_np[idx]),
        "sed_line_node_weights": jnp.asarray(weights),
        "sed_line_waves": jnp.asarray(sed_line_waves),
        "line_sigma_kms": sigma,
        "line_delta_v_kms": delta_v,
        "log_sed_lines_per_qh": (jnp.asarray(log_sed_lines) + jnp.log10(share)).reshape(
            *grid_shape, n_lines
        ),
        "line_band_kernel_fixed": None if kernel is None else jnp.asarray(kernel),
        "cont_lnz": jnp.asarray(lnz),
        "log_cont_ztable_per_qh": jnp.asarray(log_table.reshape(*grid_shape, lnz.size, n_filt)),
        "cont_keep": jnp.asarray(~zero),
        "band_filter_waves": tuple(jnp.asarray(fw) for fw in filter_waves),
        "band_filter_trans": tuple(jnp.asarray(ft) for ft in filter_trans),
        "band_convention": convention,
    }


def _kinds(table):
    """Per-axis interpolation kinds, tolerating tables pickled before #1020."""
    return tuple(table.axis_kinds) or None


def reconstruct_nebular_lines(nion, params, redshift, table) -> jnp.ndarray:
    r"""Reconstruct observed line fluxes from the grid: no Cue forward.

    .. math::

        F_{\rm line} = \frac{n_{\rm ion}\,
            \mathrm{interp}(\ell;\,Z_\star,\log U,\log Z_{\rm gas})}{4\pi\,d_L(z)^2}

    Parameters
    ----------
    nion : float
        Ionizing photon rate for this evaluation (stellar-published; == q_h).
    params : Mapping
        Parameter dict: the free-axis values (``params[name]`` for ``name`` in
        ``table.axis_names``) locate the query point.
    redshift : float
        Evaluation redshift: the cosmology is applied here, not baked in.
    table : NebularGridTable
        The grid from :func:`precompute_nebular_grid`.

    Returns
    -------
    ndarray, shape (n_lines,)
        Observed line fluxes [erg/s/cm^2] at the evaluation redshift.

    Notes
    -----
    **JIT-compatible / gradient-safe**: yes, node-exact PCHIP interpolation + a
    scalar multiply + the cosmology divisor.
    """
    # The intrinsic luminosity (~1e40 erg/s) and the divisor (~1e57) are both out
    # of float32 range and in opposite directions while the flux (~1e-16) is not,
    # so neither end is materialized: one exponent, one ``pow10`` (#1859).
    return pow10(
        reconstruct_nebular_line_log_lums(jnp.log10(jnp.asarray(nion)), params, table)
        - _log10_four_pi_dl2(redshift)
    )


def reconstruct_nebular_line_lums(nion, params, table) -> jnp.ndarray:
    r"""Intrinsic line **luminosities** [erg/s] from the grid: no Cue, no cosmology.

    The distance-independent core of :func:`reconstruct_nebular_lines`. Returns
    the intrinsic (un-reddened) line luminosities so a caller can apply dust
    attenuation at the line wavelengths and the cosmology dimming itself: the
    order :meth:`SEDModel.predict_line_fluxes` uses (redden the intrinsic
    catalog, then convert ``L / 4 pi d_L^2``).

    Parameters
    ----------
    nion : float
        Ionizing photon rate for this evaluation (stellar-published; == q_h).
    params : Mapping
        Parameter dict: the free-axis values (``params[name]`` for ``name`` in
        ``table.axis_names``) locate the query point. Use full public names
        (``met_logzsol`` / ``neb_logU`` / ``neb_logZ_gas``).
    table : NebularGridTable
        The grid from :func:`precompute_nebular_grid`.

    Returns
    -------
    ndarray, shape (n_lines,)
        Intrinsic line luminosities [erg/s].

    Notes
    -----
    **Not float32-safe, by construction**: a line luminosity is ~1e40 erg/s and
    ``nion`` ~1e53, both past float32's 3.4e38 ceiling, so this returns ``inf``
    there. That is a property of the erg/s contract, not a defect. Callers that
    must work at either precision take
    :func:`reconstruct_nebular_line_log_lums` and stay in the exponent, which is
    what :meth:`~tengri.forward.sed_model.SEDModel.predict_line_fluxes` does.
    """
    return pow10(reconstruct_nebular_line_log_lums(jnp.log10(jnp.asarray(nion)), params, table))


def _refuse_raw_per_age(table):
    if table.per_age_columns is not None:
        raise ValueError(
            "NebularGridTable is a per-age grid; use grid_reader with per_age_log_shares."
        )


def reconstruct_nebular_line_log_lums(log_nion, params, table) -> jnp.ndarray:
    r"""log10 intrinsic line luminosities from the grid — the float32-safe form.

    .. math::

        \log_{10} L_{\rm line} = \log_{10} n_{\rm ion} + \log_{10}\ell

    with :math:`\ell` the interpolated luminosity-per-Q_H and :math:`n_{\rm ion}`
    the ionizing photon rate [photons/s].

    The linear sibling :func:`reconstruct_nebular_line_lums` multiplies a ~1e53
    :math:`n_{\rm ion}` by a ~1e-13 table value. Against a float32 max of 3.4e38
    the factor is ``inf`` before the multiply and the ~1e40 product would be out of
    range anyway, so the linear spelling is ``inf`` and the flux it feeds is
    ``nan`` (#1859) — while the ~1e-16 flux at the end of the chain is
    representable throughout. Adding the exponents keeps every intermediate in
    range, and it is the same closing step :func:`reconstruct_nebular_phot`
    already uses for the broadband twin — the line channel simply never got it.

    Parameters
    ----------
    log_nion : ndarray, shape ()
        log10 ionizing photon rate [dex re photons/s] (stellar-published
        ``log_nion``; == log10(q_h)).
    params : Mapping
        Parameter dict: the free-axis values (``params[name]`` for ``name`` in
        ``table.axis_names``) locate the query point. Use full public names
        (``met_logzsol`` / ``neb_logU`` / ``neb_logZ_gas``).
    table : NebularGridTable
        The grid from :func:`precompute_nebular_grid`.

    Returns
    -------
    ndarray, shape (n_lines,)
        log10 intrinsic line luminosities [dex re erg/s].

    Notes
    -----
    **JIT-compatible / gradient-safe**: yes, node-exact PCHIP interpolation plus
    a scalar add.
    """
    _refuse_raw_per_age(table)
    if not table.axis_names:
        log_lpq = table.log_line_per_qh
    else:
        point = _query_point(params, table)
        log_lpq = interp_nd_pchip(table.log_line_per_qh, table.axes, point, _kinds(table))
    return jnp.asarray(log_nion) + log_lpq  # node-exact geometric interp


def reconstruct_nebular_phot(
    log_nion,
    params,
    table,
    redshift=None,
    *,
    packed: bool = False,
) -> jnp.ndarray:
    r"""Reconstruct the intrinsic nebular photometry precompute: no Cue forward.

    The broadband analog of :func:`reconstruct_nebular_lines`. Returns the
    **rest-frame** filter-integrated ``L_nu`` (one column per filter) that the
    nebular component would publish as ``nebular_phot_lnu_precomp`` **at the
    evaluation redshift**:

    .. math::

        L_\nu^{\rm neb}(b) = \sum_l 10^{\log_{10} n_{\rm ion}+\log_{10}\ell_l}\,
            K_{lb}(z) + 10^{\log_{10} n_{\rm ion}}\,c_b(z)

    with :math:`\ell_l` the line luminosities per :math:`Q_H`,
    :math:`K_{lb}(z)` the line band response (delta lines at the traced
    redshift, :func:`~tengri.components.nebular.nebular_band_z.delta_line_band_kernel`),
    and :math:`c_b(z)` the tabulated continuum band value
    (:func:`~tengri.components.nebular.nebular_band_z.continuum_band_at_z`). One
    grid-axis interpolation serves both terms.

    **No cosmology or dust here**: unlike the line channel, this matches the
    intrinsic precompute contract: :meth:`Observation.predict_via_precomp`
    applies the young-limit dust screen (at the filter level) and the
    ``(1+z)/(4 pi d_L^2)`` dimming downstream, exactly as it does for the exact
    per-eval publish.

    Parameters
    ----------
    log_nion : float
        log10 ionizing photon rate for this evaluation [dex re photons/s]
        (stellar-published; == log10(q_h)).
    params : Mapping
        Parameter dict: the free-axis values locate the query point.
    table : NebularGridTable
        The grid from :func:`precompute_nebular_grid`, built from a
        ``WavePrecomp`` model so the photometry channels are populated.
    redshift : float or ndarray, shape (), optional
        Evaluation redshift [dimensionless]; may be traced. Required when the
        table tabulates redshift (:attr:`NebularGridTable.redshift_is_tabulated`).
        A table built for a build-time-constant redshift ignores it.
    packed : bool, keyword-only
        Return the per-line rows and the continuum row stacked instead of their
        sum: what one linear DIG mix (:func:`mix_dig_grid_reconstruction`) needs
        to keep the two terms separable. Default ``False``.

    Returns
    -------
    ndarray, shape (n_filter,) or (n_sed_lines + 1, n_filter)
        Intrinsic nebular filter-integrated rest-frame ``L_nu`` [erg/s/Hz]; with
        ``packed=True`` the rows are the SED lines (at ``table.sed_line_waves``)
        followed by the continuum.

    Raises
    ------
    ValueError
        If the table carries no photometry channel (``log_phot_per_qh is None``),
        or it tabulates redshift and none was given: rebuild from a
        ``WavePrecomp`` model with photometric filters, and pass the evaluation
        redshift.

    Notes
    -----
    **JIT-compatible / gradient-safe**: yes, node-exact PCHIP over the grid axes,
    a piecewise-linear redshift dependence (finite gradient everywhere, including
    where the continuum band is exactly zero). The line term is exponentiated as
    ``10^(log_nion + log l + log K)``, so the ~1e40 erg/s luminosity is never
    materialized and float32 stays finite (#1859).

    A table without the split channels (built before the band photometry
    followed the evaluation redshift) serves ``log_phot_per_qh`` as it always did:
    correct at the redshift it was built at.
    """
    _refuse_raw_per_age(table)
    if not table.serves_split_bands:
        if packed:
            raise ValueError("NebularGridTable has no split (lines + continuum) band channels.")
        return _reconstruct_band_channel(log_nion, params, table, "log_phot_per_qh", "photometry")
    if table.redshift_is_tabulated and redshift is None:
        raise ValueError(
            "This NebularGridTable tabulates the band photometry over redshift; "
            "pass the evaluation redshift (redshift=...). Serving it without one would "
            "return the value at an arbitrary reference redshift."
        )
    interp = _node_interpolator(params, table)
    n_lines = table.log_sed_lines_per_qh.shape[-1]
    # ONE grid-axis interpolation for the lines and for the two bracketing
    # redshift rows of the continuum: they share the axes, so they share the
    # weights (and the cost).
    slab, lower, weight = continuum_z_slab(
        table.log_cont_ztable_per_qh, table.cont_lnz, 0.0 if redshift is None else redshift
    )
    lead = table.log_sed_lines_per_qh.shape[:-1]
    joint = jnp.concatenate(
        [
            table.log_sed_lines_per_qh,
            slab.astype(table.log_sed_lines_per_qh.dtype).reshape(*lead, -1),
        ],
        axis=-1,
    )
    out = interp(joint)
    log_lum = out[:n_lines]  # (n_sed_lines,) log10 erg/s per Q_H
    log_bands = out[n_lines:].reshape(slab.shape[-2:])
    if table.line_band_kernel_fixed is not None:
        kernel = table.line_band_kernel_fixed
    else:
        kernel = delta_line_band_kernel(
            redshift,
            table.sed_line_waves,
            table.band_filter_waves,
            table.band_filter_trans,
            convention=table.band_convention,
            sigma_kms=table.line_sigma_kms,
            delta_v_kms=table.line_delta_v_kms,
        )
    lit = kernel > 0.0
    safe = jnp.where(lit, kernel, 1.0)
    # Safe-where on the EXPONENT: where the line misses the band the exponent is set to
    # a value whose pow10 is finite in float32 (the unmasked ``log_nion + log l`` is ~41,
    # past float32's 38.5 and overflows), so the discarded branch has a finite gradient.
    expo = jnp.where(lit, jnp.asarray(log_nion) + log_lum[:, None] + jnp.log10(safe), 0.0)
    lines = jnp.where(lit, pow10(expo), 0.0)
    continuum = continuum_band_from_slab(log_nion, log_bands, table.cont_keep, lower, weight)
    if packed:
        return jnp.concatenate([lines, continuum[None, :]], axis=0)
    return lines.sum(axis=0) + continuum


def nebular_subband_decomposition(packed, redshift, table):
    r"""The observed nebular band as sub-band chunks at the evaluation redshift.

    What the dust screen needs: ``sum_k Phi_k T(lambda_k)`` per filter. Each SED
    line is its own chunk at its rest wavelength (the screen is evaluated where
    the line is), and the continuum band is divided into the tabulated quadrature
    chunks of that redshift.

    Parameters
    ----------
    packed : ndarray, shape (n_sed_lines + 1, n_filter)
        ``reconstruct_nebular_phot(..., packed=True)``: line rows, then the continuum.
    redshift : float or ndarray, shape ()
        Evaluation redshift [dimensionless]; may be traced.
    table : NebularGridTable
        A table with the continuum chunk channels.

    Returns
    -------
    phi : ndarray, shape (n_filter, 5 n_sed_lines + K)
        Band ``L_nu`` of each chunk [erg/s/Hz]; sums over the last axis to the band.
    lam : ndarray, shape (n_filter, 5 n_sed_lines + K)
        Rest wavelength of each chunk [Angstrom].

    Notes
    -----
    **JIT-compatible / gradient-safe**: yes.
    """
    lines, cont = packed[:-1], packed[-1]
    i, w = z_bracket(table.cont_lnz, redshift, extrapolate=True)
    frac_t, lam_t = table.cont_subband_frac, table.cont_subband_waves_rest
    if table.cont_lnz.shape[0] == 1:
        frac, lam_c = frac_t[0], lam_t[0]
    else:
        f2 = jax.lax.dynamic_slice_in_dim(frac_t, i, 2, axis=0)
        l2 = jax.lax.dynamic_slice_in_dim(lam_t, i, 2, axis=0)
        # Chunk fractions are a partition of the band. Past the table the edge cell's
        # line can drive one negative, so there (only) floor at zero and renormalize;
        # inside the table the convex blend is already a partition and is untouched.
        linear = (1.0 - w) * f2[0] + w * f2[1]
        # The 0.0 floor is a physical non-negativity floor on a partition weight. Its
        # result is used only where ``beyond`` (w outside [0, 1]) holds. Inside the
        # table ``linear`` is a convex blend of non-negative fractions, so it is >= 0
        # and the floor is never selected (tests/regression/bug/
        # test_bug_3042_nebular_z_extrapolation_positive.py checks 9 redshifts across
        # the table against the plain blend). Past the table it binds only when the
        # edge cell's line drives a chunk below zero, which no positive extrapolation
        # can: the chunks that stay positive are returned unchanged up to renormalizing.
        floored = jnp.maximum(linear, 0.0)
        total = jnp.sum(floored, axis=-1, keepdims=True)
        beyond = ((w < 0.0) | (w > 1.0)) & (total > 0.0)
        frac = jnp.where(beyond, floored / jnp.where(total > 0.0, total, 1.0), linear)
        lam_c = (1.0 - w) * l2[0] + w * l2[1]
    n_filt = cont.shape[0]
    # Each line sits on the two grid nodes around it, weighted linearly, so a dust screen
    # evaluated at the nodes is the screen the exact path reads at the line.
    line_lam = jnp.asarray(table.sed_line_node_waves).reshape(-1)  # (n_lines*m,)
    w_u = jnp.asarray(table.sed_line_node_weights)  # (n_lines, m)
    phi_lines = (lines[:, None, :] * w_u[:, :, None]).reshape(-1, n_filt)
    line_lam = jnp.broadcast_to(line_lam[None, :], (n_filt, line_lam.shape[0]))
    phi = jnp.concatenate([phi_lines.T, cont[:, None] * frac], axis=-1)
    lam = jnp.concatenate([line_lam, lam_c], axis=-1)
    return phi, lam


def _query_point(params, table):
    """Interpolation point over ``table.axis_names``, with ``neb_logU`` held in range (#3683).

    The exact path holds the HII ``neb_logU`` at Cue's trained edge before the network,
    so the grid reader holds it too; without this a query below the edge would be
    extrapolated past the last node.
    """
    point = []
    for name in table.axis_names:
        value = jnp.asarray(params[name]).reshape(())
        if name == "neb_logU" and table.trained_log_u is not None:
            value = straight_through_clip(value, *table.trained_log_u)
        point.append(value)
    return tuple(point)


def _node_interpolator(params, table):
    """``slab -> value`` interpolation of the leading grid axes at ``params``."""
    if not table.axis_names:
        return lambda slab: slab
    point = _query_point(params, table)
    kinds = _kinds(table)
    return lambda slab: interp_nd_pchip(slab, table.axes, point, kinds)


def _reconstruct_band_channel(log_nion, params, table, field, label) -> jnp.ndarray:
    """Shared core of the two per-filter reconstructions (#1665).

    ``reconstruct_nebular_phot`` and :func:`reconstruct_nebular_restband` differ
    only in which grid channel they read: same axes, same interpolation, same
    ``L_nu = 10^(log_nion + log_channel)`` closing step. One body so the twins
    cannot drift apart, which is the failure this issue was.

    Parameters
    ----------
    log_nion : float
        log10 ionizing photon rate [dex re photons/s].
    params : Mapping
        Parameter dict; free-axis values locate the query point.
    table : NebularGridTable
        The grid from :func:`precompute_nebular_grid`.
    field : str
        Grid attribute to read (``'log_phot_per_qh'`` / ``'log_restband_per_qh'``).
    label : str
        Human name of the channel for the error message (``'photometry'`` /
        ``'rest-band'``).

    Returns
    -------
    ndarray, shape (n_filter,)
        Intrinsic nebular filter-integrated rest-frame ``L_nu`` [erg/s/Hz].

    Notes
    -----
    **JIT-compatible / gradient-safe**: yes, node-exact PCHIP + log-domain add.
    """
    _refuse_raw_per_age(table)
    log_channel = getattr(table, field, None)
    if log_channel is None:
        raise ValueError(
            f"NebularGridTable has no {label} channel ({field} is None). "
            "Rebuild precompute_nebular_grid from a model built with "
            "approx=WavePrecomp() and photometric filters."
        )
    if not table.axis_names:
        log_cpq = log_channel
    else:
        point = _query_point(params, table)
        log_cpq = interp_nd_pchip(log_channel, table.axes, point, _kinds(table))
    return pow10(jnp.asarray(log_nion) + log_cpq)  # rest-frame L_nu; consumer applies dust + z


def reconstruct_nebular_restband(log_nion, params, table) -> jnp.ndarray:
    r"""Intrinsic nebular **rest-band** ``L_nu`` from the grid: the twin of phot.

    Same filters as :func:`reconstruct_nebular_phot`, integrated at
    ``redshift=0`` so the band sits in the rest frame (#1148). Reconstructs
    ``nebular_restband_lnu_precomp``, which every rest-frame consumer
    (spectral indices, rest-frame colors) reads.

    Parameters
    ----------
    log_nion : float
        log10 ionizing photon rate for this evaluation [dex re photons/s]
        (stellar-published; == log10(q_h)).
    params : Mapping
        Parameter dict: the free-axis values locate the query point.
    table : NebularGridTable
        The grid from :func:`precompute_nebular_grid`, built from a
        ``WavePrecomp`` model so ``log_restband_per_qh`` is populated.

    Returns
    -------
    ndarray, shape (n_filter,)
        Intrinsic nebular rest-frame band-integrated ``L_nu`` [erg/s/Hz].

    Raises
    ------
    ValueError
        If the table predates #1665 and carries no rest-band channel: rebuild
        the grid rather than serving the observed band in its place.

    Notes
    -----
    **JIT-compatible / gradient-safe**: yes, node-exact PCHIP + log-domain add.

    Omitting this publish on the fast path was #1665: all 13 spectral indices
    moved off the exact path, worst ``HgA`` by +1733%, silently.
    """
    return _reconstruct_band_channel(log_nion, params, table, "log_restband_per_qh", "rest-band")


def reconstruct_nebular_phot_subband(log_nion, params, table) -> jnp.ndarray:
    r"""Intrinsic nebular sub-band photometry from the grid: (n_filter, K).

    The per-chunk L_nu per unit Q_H, where chunks are equal filter-mass intervals.

    Parameters
    ----------
    log_nion : float
        log10 ionizing photon rate [dex re photons/s].
    params : Mapping
        Parameter dict: the free-axis values locate the query point.
    table : NebularGridTable
        The grid from :func:`precompute_nebular_grid`.

    Returns
    -------
    ndarray, shape (n_filter, K)
        Intrinsic nebular L_nu per sub-band chunk [erg/s/Hz].

    Notes
    -----
    **JIT-compatible / gradient-safe**: yes, node-exact PCHIP + log-domain add.
    """
    return _reconstruct_band_channel_subband(
        log_nion, params, table, "log_phot_subband_per_qh", "photometry"
    )


def reconstruct_nebular_restband_subband(log_nion, params, table) -> jnp.ndarray:
    r"""Intrinsic nebular rest-band sub-band photometry from the grid: (n_filter, K).

    Twin of :func:`reconstruct_nebular_phot_subband`, integrated at redshift=0.

    Parameters
    ----------
    log_nion : float
        log10 ionizing photon rate [dex re photons/s].
    params : Mapping
        Parameter dict: the free-axis values locate the query point.
    table : NebularGridTable
        The grid from :func:`precompute_nebular_grid`.

    Returns
    -------
    ndarray, shape (n_filter, K)
        Intrinsic nebular rest-frame L_nu per sub-band chunk [erg/s/Hz].

    Notes
    -----
    **JIT-compatible / gradient-safe**: yes, node-exact PCHIP + log-domain add.
    """
    return _reconstruct_band_channel_subband(
        log_nion, params, table, "log_restband_subband_per_qh", "rest-band"
    )


def _reconstruct_band_channel_subband(log_nion, params, table, field, label) -> jnp.ndarray:
    """Shared core of the two per-filter sub-band reconstructions.

    Parameters
    ----------
    log_nion : float
        log10 ionizing photon rate [dex re photons/s].
    params : Mapping
        Parameter dict; free-axis values locate the query point.
    table : NebularGridTable
        The grid from :func:`precompute_nebular_grid`.
    field : str
        Grid attribute to read ('log_phot_subband_per_qh' / 'log_restband_subband_per_qh').
    label : str
        Human name of the channel for the error message.

    Returns
    -------
    ndarray, shape (n_filter, K)
        Intrinsic nebular filter-integrated rest-frame L_nu per chunk [erg/s/Hz].

    Notes
    -----
    **JIT-compatible / gradient-safe**: yes, node-exact PCHIP + log-domain add.
    """
    _refuse_raw_per_age(table)
    log_channel = getattr(table, field, None)
    if log_channel is None:
        raise ValueError(
            f"NebularGridTable has no {label} sub-band channel ({field} is None). "
            "Rebuild precompute_nebular_grid with n_subbands=."
        )
    if not table.axis_names:
        log_cpq = log_channel
    else:
        point = _query_point(params, table)
        log_cpq = interp_nd_pchip(log_channel, table.axes, point, _kinds(table))
    return pow10(jnp.asarray(log_nion) + log_cpq)  # rest-frame L_nu; consumer applies dust + z


def reconstruct_nebular_subband_waves(params, table, *, rest: bool) -> jnp.ndarray:
    r"""Flux-weighted wavelength of nebular sub-band chunks from the grid.

    Parameters
    ----------
    params : Mapping
        Parameter dict: the free-axis values locate the query point.
    table : NebularGridTable
        The grid from :func:`precompute_nebular_grid`.
    rest : bool
        Whether to interpolate the rest-frame or observed-frame nodes.

    Returns
    -------
    ndarray, shape (n_filter, K)
        Linear interpolation over the nebular axes [Angstrom].

    Notes
    -----
    **JIT-compatible / gradient-safe**: yes, linear interpolation.
    """
    _refuse_raw_per_age(table)
    field = "restband_subband_waves_rest" if rest else "phot_subband_waves_rest"
    waves = getattr(table, field, None)
    if waves is None:
        raise ValueError(
            f"NebularGridTable has no sub-band wave channel ({field} is None). "
            "Rebuild precompute_nebular_grid with n_subbands=."
        )
    if not table.axis_names:
        return waves
    n_ax = len(table.axes)
    point = _query_point(params, table)
    # Wavelengths are interpolated linearly on every axis: a node wavelength is
    # a flux-weighted centroid, not a positive log-scale quantity.
    flat = waves.reshape(*waves.shape[:n_ax], -1)
    return interp_nd_pchip(flat, table.axes, point, ("linear",) * n_ax).reshape(waves.shape[n_ax:])


def reconstruct_nebular_eb_absorbed_per_qh(params, table) -> jnp.ndarray:
    r"""Absorbed nebular luminosity per unit Q_H at the energy-balance tau grid.

    Parameters
    ----------
    params : Mapping
        Parameter dict: the free-axis values locate the query point.
    table : NebularGridTable
        The grid from :func:`precompute_nebular_grid`.

    Returns
    -------
    ndarray, shape (K, n_tau_a, n_tau_b)
        SIGNED per unit nion (one channel per pure nebular screen),
        interpolated over the nebular axes
        [erg/s per (photon/s)], positively oriented (+1 for a net absorber).

    Notes
    -----
    **JIT-compatible / gradient-safe**: yes, node-exact interpolation.
    """
    _refuse_raw_per_age(table)
    eb_arr = getattr(table, "eb_absorbed_per_qh", None)
    if eb_arr is None:
        raise ValueError(
            "NebularGridTable has no energy-balance channel. "
            "Rebuild precompute_nebular_grid with eb_tau_grids=."
        )
    if not table.axis_names:
        return eb_arr
    point = _query_point(params, table)
    # Reshape to flatten the last axis (tau grid), interpolate, reshape back
    shape_grid_dims = eb_arr.shape[: len(table.axes)]
    shape_tau = eb_arr.shape[len(table.axes) :]
    eb_flat = eb_arr.reshape(*shape_grid_dims, -1)
    result_flat = interp_nd_pchip(eb_flat, table.axes, point, _kinds(table))
    return result_flat.reshape(shape_tau)

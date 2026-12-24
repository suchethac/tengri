# SPDX-License-Identifier: BSD-3-Clause
"""Precompute adapter for the composable AGN runner.

Implements :class:`tengri.forward.precompute.protocol.PrecomputeModule` for
any recipe of registered AGN blocks. The composable runner is exact + JIT-
composable today; this module adds the missing third mode (precomputed
photometry lookup) so single-galaxy interactive fits don't pay the full
block-compile cost when the recipe is template-heavy.

How it works
------------
For a fixed :class:`Recipe` (a 5-tuple of block selectors) and a set of
"fast axes" (params the user wants to vary in fits), this module:

1. Loads templates **once** outside the JIT trace, hoisted into a closure
   so blocks don't reload them inside the grid loop.
2. Evaluates :func:`composable_agn_l_nu` on the outer product of the axis
   grids, holding non-axis params at their defaults (or user-provided
   fixed values).
3. Pre-integrates the resulting spectra through the user's filter set via
   the shared :func:`precompute_template_photometry` helper (same path
   used by :mod:`~tengri.components.dust.dust_emission_precompute`).
4. Returns the standard ``{grid_phot, axes, _preint, _collapsed_axes?}``
   dict consumed by :func:`build_template_photometry_lookup` at runtime.

Auto-collapse
-------------
Any axis whose corresponding parameter is :class:`~tengri.parameters.priors.Fixed`
in the user's :class:`Parameters` is collapsed at construction time via
:func:`slice_fixed_axes`, as in
:mod:`~tengri.components.dust.dust_emission_precompute`.

References
----------
Plan: ``~/.claude/plans/enumerated-watching-rainbow.md``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from tengri.components.agn._params import DEFAULT_AGN_LOG_LBOL, DEFAULT_AGN_TORUS_FRAC
from tengri.components.agn.blocks._protocol import BlockTemplates, collect_block_templates
from tengri.components.agn.blocks.recipe import Recipe
from tengri.components.agn.blocks.runner import composable_agn_l_nu
from tengri.forward.precompute.band_table import BandTable, BandTableContext, Decline
from tengri.forward.precompute.templates import (
    build_template_photometry_lookup,
    collapse_fixed_axes,
    precompute_template_photometry,
)
from tengri.parameters.translate import add_internal_fn_params
from tengri.utils.filter_convention import FilterConvention
from tengri.utils.grid_interp import (
    library_lookup,
)

__all__ = [
    "AXIS_PARAMS",
    "UNWIRED_AXES",
    "UNWIRED_BLOCKS",
    "build_lookup",
    "lookup_from_table",
    "precompute",
    "table_arrays",
]

#: Free parameters the table is not built over, with the measurement that excludes them. The
#: table interpolates ``ln`` flux with PCHIP on uniform nodes; a parameter that moves the band
#: fluxes through a feature narrower than the node spacing is not represented to a usable
#: accuracy by any node count the build can afford. Empty: whether an axis is represented depends
#: on the recipe and the prior, so the build measures each table at its cell centers instead
#: (``_agn_table_cell_center_error``). It declines, for example, SKIRTOR's agn_cos_inc
#: (the disc passes behind the torus: 4.2e-1 at 17 nodes) and the kubota_done disc over its whole
#: agn_log_lbol prior (its flux jumps near lbol 9.8: 3.9e-1 at 33 nodes), see
#: ``tests/contract/test_agn_precompute_table_wired.py``.
UNWIRED_AXES: dict[str, str] = {}

#: Blocks the table is never built over, keyed ``"<category>/<name>"`` (``category`` one of the
#: composable stages), each with the reason. Empty: every block builds, and the build measures
#: each table at its cell centers and declines one that misses ``_AGN_TABLE_RTOL``, so a
#: block needs an entry here only if its table cannot be built at all.
UNWIRED_BLOCKS: dict[str, str] = {}

#: Smallest band flux kept when the table is stored as ``ln`` [erg/s/Hz]. A band the recipe
#: leaves empty (no emission there at a node) stores ``_LN_PHOT_FLOOR`` rather than ``-inf``.
#: Held in log space: the flux floor 1e-300 is exactly 0.0 in float32, so it is written as ln.
_LN_PHOT_FLOOR = -690.7755278982137  # ln(1e-300)

#: Per-axis reparametrization applied ONLY to the coordinate the triweight
#: kernel interpolates over, not to the physics evaluation (#1206 follow-up,
#: coordinator review item 3). ``grahsp_sbpl``'s photometry is linear in
#: *linear* l5100 (``compute_grahsp_sed``'s own docstring: "GRAHSP outputs
#: are linear in l5100"), but ``agn_grahsp_log_l5100`` (#1206 SS D) is the
#: axis coordinate users supply, so grid_phot is EXPONENTIAL in it. Triweight
#: is a local weighted average, not an exact interpolant: averaging an
#: exponential over an interval is biased high (Jensen's inequality), and the
#: bias grows with interval width. Measured at the doc's original 5-node
#: default across the declared prior (42-47 dex): base (linear axis, #1206's
#: merge-base) already had substantial bias (median 55.7%, max 342% relative
#: error vs the exact block, 20 random points) but the log axis was
#: measurably worse (median 245%, max 348%). Interpolating over the
#: exponentiated coordinate (mirroring what the linear axis already gave the
#: kernel for free) removes the log axis's part of that gap without
#: widening any test tolerance or touching the shared triweight kernel.
#: Build-time transform: applied to NumPy axis-grid arrays outside JIT.
_INTERP_AXIS_TRANSFORM: dict[str, Any] = {
    "agn_grahsp_log_l5100": lambda values: 10.0 ** np.asarray(values, dtype=np.float64),
}
#: Runtime transform: applied to (possibly-traced) JAX query scalars inside
#: the JIT-compiled lookup. Same math as the build-time transform above,
#: expressed with jnp so it works under tracing.
_INTERP_AXIS_TRANSFORM_JAX: dict[str, Any] = {
    "agn_grahsp_log_l5100": lambda value: 10.0 ** jnp.asarray(value),
}

#: Placeholder. Unlike per-model precompute modules, the composable
#: recipe determines its own axes via ``Recipe.axis_params``. The
#: ``PrecomputeModule`` Protocol requires this attribute, so we expose
#: an empty tuple here as the contract baseline; callers always pass
#: ``axis_grids`` explicitly to :func:`precompute`.
AXIS_PARAMS: tuple[str, ...] = ()


def _build_template_state(recipe: Recipe) -> BlockTemplates:
    """Load the recipe's template libraries per stage, as the model build threads them.

    Keyed ``"<category>/<name>"`` (:func:`collect_block_templates`), so each stage reads its
    own library. A flat ``{"grahsp": ...}`` bundle is handed by the runner to every stage, which
    gives a non-GRAHSP block (the disc, the torus) the GRAHSP library as its own. The result's
    ``templates`` is empty when no block of the recipe declares a loader; its ``declines`` name
    every loader whose data file could not be read.
    """
    stages = {
        key.removeprefix("agn_").removesuffix("_block"): name
        for key, name in recipe.as_selector_dict().items()
    }
    return collect_block_templates(stages)


def _evaluate_recipe_on_grid(
    wave_rest: np.ndarray,
    recipe: Recipe,
    axis_grids: Mapping[str, np.ndarray],
    fixed_values: Mapping[str, float] | None,
    agn_log_lbol_default: float,
) -> np.ndarray:
    r"""Evaluate ``composable_agn_l_nu`` on the outer product of axis grids.

    Returns a 4-D array shaped ``(*grid_dims, n_wave)`` ready for the
    template-photometry helper.
    """
    fixed_values = dict(fixed_values or {})
    template_state = _build_template_state(recipe).templates or None
    axis_names = recipe.axis_params or tuple(axis_grids.keys())
    grids = [np.asarray(axis_grids[name], dtype=np.float64) for name in axis_names]
    grid_shape = tuple(g.size for g in grids)

    wave_jax = jnp.asarray(wave_rest)

    @jax.jit
    def _one_point(**call_params):
        # Convert L_nu (composable_agn_l_nu output) back to L_lambda for
        # the standard precompute_template_photometry helper, which prefers
        # L_lambda for the L_nu integration convention.
        l_nu = composable_agn_l_nu(
            wave_jax,
            template_state=template_state,
            strict_keys=False,
            **recipe.as_selector_dict(),
            **call_params,
        )
        return l_nu

    # Iterate over the cartesian product of axis grids. The inner call is
    # JITed once and reused; the Python loop is over axis-grid indices,
    # which is fine because total grid size is small (typical <100 points).
    n_total = int(np.prod(grid_shape))
    indices = np.indices(grid_shape).reshape(len(grid_shape), n_total).T
    spectra = np.zeros((n_total, wave_rest.size), dtype=np.float64)

    base_call = dict(fixed_values)
    base_call.setdefault("agn_log_lbol", agn_log_lbol_default)
    base_call.setdefault("agn_lum_ratio", 1.0)

    for flat_idx, multi_idx in enumerate(indices):
        call = dict(base_call)
        for name, grid, idx in zip(axis_names, grids, multi_idx, strict=True):
            call[name] = float(grid[idx])
        # The blocks read internal names: a public axis such as agn_inc_deg reaches them as
        # agn_cos_inc only through the same translation the forward chain applies.
        spectra[flat_idx] = np.asarray(_one_point(**add_internal_fn_params(call)))

    return spectra.reshape(*grid_shape, wave_rest.size)


#: The historical hard-coded default grid for :func:`precompute`: 100 A to
#: 1e6 A in 1500 log-spaced points. Kept only as the density reference --
#: :func:`default_wave_rest` reproduces its points-per-decade so a widened
#: grid is not also a coarser one.
_LEGACY_DEFAULT_LOG10_LO = 2.0
_LEGACY_DEFAULT_LOG10_HI = 6.0
_LEGACY_DEFAULT_N = 1500


def default_wave_rest(recipe: Recipe, agn_norm: str = "cigale_joint") -> np.ndarray:
    """Rest-frame grid a recipe's own blocks need, at the legacy density.

    The hard-coded ``np.logspace(2.0, 6.0, 1500)`` this replaces covered
    neither end of the SKIRTOR templates' native 10 A - 1e8 A axis, which is
    where ``skirtor_disc_dust_ratio`` builds the polar dust's absorbed-power
    reference. Measured (``disc='skirtor'``, ``torus='skirtor'``,
    ``polar_dust``, i=30, ``agn_ir_frac=0.3``), ``int(polar)/int(torus)`` came
    out 0.286324800 on that grid against 0.264046724 on a covering one --
    **+8.44%**, and invisible to the build-time guard because this grid is
    chosen inside the helper and never becomes the model's rest wavelength.

    The range is now derived from the same declared native support the guard
    requires -- through ``forward.sed_model._polar_reference_required_extent_aa``,
    the function that reads the requirement off the template axis -- unioned
    with the legacy span so no existing caller loses coverage, and sampled at
    the legacy points-per-decade (374.75) with a floor of 1500 points.

    Parameters
    ----------
    recipe : Recipe
        The block selectors this precompute will evaluate.
    agn_norm : str, optional
        Cross-block normalization policy, since the tie that sets the
        requirement is only active under ``'cigale_joint'``.

    Returns
    -------
    ndarray
        Log-spaced rest-frame wavelength grid [A].

    Notes
    -----
    **JIT-compatible**: not applicable -- build-time only.
    """
    from tengri.forward.sed_model import _polar_reference_required_extent_aa

    lo10, hi10 = _LEGACY_DEFAULT_LOG10_LO, _LEGACY_DEFAULT_LOG10_HI
    if (
        recipe.agn_attenuation_block == "polar_dust"
        and str(agn_norm or "cigale_joint") == "cigale_joint"
    ):
        required = _polar_reference_required_extent_aa(recipe.agn_torus_block)
        if required is not None:
            lo10 = min(lo10, float(np.log10(required[0])))
            hi10 = max(hi10, float(np.log10(required[1])))

    per_decade = (_LEGACY_DEFAULT_N - 1) / (_LEGACY_DEFAULT_LOG10_HI - _LEGACY_DEFAULT_LOG10_LO)
    n = max(_LEGACY_DEFAULT_N, int(np.ceil(per_decade * (hi10 - lo10))) + 1)
    return np.logspace(lo10, hi10, n, dtype=np.float64)


def precompute(
    filter_waves: list,
    filter_trans: list,
    redshift: float,
    parameters: Any | None = None,
    *,
    recipe: Recipe,
    axis_grids: Mapping[str, np.ndarray],
    fixed_values: Mapping[str, float] | None = None,
    wave_rest: np.ndarray | None = None,
    agn_log_lbol_default: float = DEFAULT_AGN_LOG_LBOL,
    extra_redshifts: tuple[float, ...] = (),
    convention: FilterConvention,
) -> dict:
    r"""Build a preintegrated photometry grid for a composable AGN recipe.

    Parameters
    ----------
    filter_waves : list[ndarray]
        Per-filter wavelength arrays [Å, observed frame].
    filter_trans : list[ndarray]
        Per-filter transmission curves.
    redshift : float
        Source redshift.
    parameters : Parameters or None, optional
        Used to detect ``Fixed`` axes for auto-collapse. ``None`` skips
        auto-collapse and returns the full grid.
    recipe : Recipe
        Block selectors + axis-params for this fit. Constructed via
        :meth:`Recipe.from_parameters` or :meth:`Recipe.from_selectors`.
    axis_grids : Mapping[str, ndarray]
        ``{param_name: grid_values}`` per fast axis. Keys must match
        ``recipe.axis_params`` (or, when that's empty, be supplied in order).
    fixed_values : Mapping[str, float], optional
        Static values for non-axis params (block kwargs). Overrides the
        registry defaults baked into each block.
    wave_rest : ndarray, optional
        Rest-frame wavelength grid the spectra are evaluated on. Default:
        :func:`default_wave_rest` for this recipe -- the legacy 100 Å - 1e6 Å
        span unioned with whatever native support the recipe's own blocks
        declare, at the legacy points-per-decade. A grid passed here is
        checked by the same rule that guards a model's rest-wavelength grid
        (R66) and raises the same
        :class:`~tengri.config.exceptions.ConfigError`.
    agn_log_lbol_default : float, optional
        Default ``agn_log_lbol`` when not in ``fixed_values`` or
        ``axis_grids``. Defaults to the declared
        ``agn_log_lbol`` default.
    extra_redshifts : tuple of float, optional
        Further redshifts to integrate the same spectra at (for example ``0.0`` for the
        rest-frame band). Their ``ln`` band fluxes are stored under ``_ln_phot_extra``, one array
        per redshift and in order, without re-evaluating the recipe.

    Returns
    -------
    dict
        Keys: ``grid_phot`` (preintegrated photometry array),
        ``axes`` (tuple of axis arrays), ``_preint`` (:class:`PreintegratedGrid`),
        optionally ``_collapsed_axes`` when any axis was auto-collapsed.

    Notes
    -----
    Build time scales with ``prod(axis_grid_sizes)``; runtime lookup is
    independent of grid size.
    """
    axis_names = recipe.axis_params or tuple(axis_grids.keys())
    if not axis_names:
        raise ValueError(
            "composable_precompute requires at least one axis_param; pass "
            "axis_grids={'agn_log_lbol': np.linspace(43, 47, 5)} or similar."
        )

    # Imported here, not at module scope: ``forward.sed_model`` imports the
    # parameter-translation layer, which imports this package.
    from tengri.forward.sed_model import _check_polar_reference_grid_extent

    _agn_norm = str(dict(fixed_values or {}).get("agn_norm", "cigale_joint") or "cigale_joint")
    # _agn_norm is used below only to choose the wave-grid extent (R71) and
    # the grid-extent refusal message (R66) -- both Python-level, composition
    # -time calls. The spectra themselves are evaluated by
    # _evaluate_recipe_on_grid's jax.jit-wrapped _one_point(**call_params),
    # where fixed_values (this same Mapping) is unpacked into TRACED keyword
    # arguments: a string value there cannot survive tracing (JAX has no
    # array representation for a Python str), so composable_agn_l_nu /
    # compose_l_nu can only ever run under their own internal default,
    # 'cigale_joint' (params.get("agn_norm", "cigale_joint") in
    # blocks.runner.compose_l_nu). A caller setting fixed_values['agn_norm']
    # to anything else would silently get a wave grid and refusal chosen for
    # a policy the evaluation can never apply -- assert the assumption
    # explicitly instead of letting that happen by accident.
    if _agn_norm != "cigale_joint":
        raise ValueError(
            f"composable_precompute.precompute: fixed_values['agn_norm'] is "
            f"{_agn_norm!r}, but the evaluated recipe can only ever run under "
            "'cigale_joint' -- _evaluate_recipe_on_grid's inner call is "
            "jax.jit-wrapped with fixed_values passed through as traced "
            "keyword arguments, so a different agn_norm string could not "
            "reach composable_agn_l_nu even if this check did not catch it "
            "first. Omit 'agn_norm' from fixed_values (the default) or set "
            "it to 'cigale_joint' explicitly."
        )
    if wave_rest is None:
        wave_rest = default_wave_rest(recipe, _agn_norm)
    else:
        wave_rest = np.asarray(wave_rest, dtype=np.float64)
    # A grid the caller chose gets the same refusal the model build gives, for
    # the same reason and with the same message: under polar_dust + the
    # cigale_joint SKIRTOR tie, a grid short of the templates' native axis has
    # the disc zero-filled over the difference and renormalized on what is
    # left. The derived default above already covers it; this is for the
    # caller who overrides it.
    _check_polar_reference_grid_extent(
        wave_rest,
        attenuation_block=recipe.agn_attenuation_block,
        agn_norm=_agn_norm,
        torus_block=recipe.agn_torus_block,
    )

    spectra = _evaluate_recipe_on_grid(
        wave_rest, recipe, axis_grids, fixed_values, agn_log_lbol_default
    )

    # An axis this call will auto-collapse (below) must NOT be reparametrized:
    # ``collapse_fixed_axes`` matches the Fixed value straight from
    # ``parameters.get_fixed_values()`` (untransformed) against the stored
    # axis array, so transforming only the axis would silently collapse at
    # the wrong grid location. Declaring a param both an ``axis_param`` (to
    # sweep) and ``Fixed`` in the same ``Parameters`` is an unusual setup;
    # falling back to the pre-existing (biased but *correct*) untransformed
    # behavior for it is safer than risking a silently wrong collapse.
    # Mirrors collapse_fixed_axes's own two collapse triggers exactly (a
    # param Fixed in ``parameters``, or not free and present in ``defaults``
    # a.k.a. our own ``fixed_values`` argument) so this guard never misses a
    # case that function would actually collapse.
    _would_collapse: set[str] = set()
    if parameters is not None:
        _param_fixed = set(parameters.get_fixed_values())
        _free_names = set(getattr(parameters, "free_params", ()) or ())
        _would_collapse |= _param_fixed
        _would_collapse |= {
            name
            for name in axis_names
            if name not in _param_fixed
            and name not in _free_names
            and name in (fixed_values or {})
        }
    _transformed_axes = tuple(
        name
        for name in axis_names
        if name in _INTERP_AXIS_TRANSFORM and name not in _would_collapse
    )

    def _interp_axis_values(name: str) -> np.ndarray:
        raw = np.asarray(axis_grids[name], dtype=np.float64)
        if name in _transformed_axes:
            return _INTERP_AXIS_TRANSFORM[name](raw)
        return raw

    preint = precompute_template_photometry(
        templates=spectra,
        wave_rest=wave_rest,
        filter_waves=[np.asarray(fw, dtype=np.float64) for fw in filter_waves],
        filter_trans=[np.asarray(ft, dtype=np.float64) for ft in filter_trans],
        axes=tuple(_interp_axis_values(name) for name in axis_names),
        redshift=redshift,
        dl_cm=1.0,
        # composable_agn_l_nu returns L_nu; tell the helper not to convert
        # via L_nu = L_lambda * lambda^2 / c again.
        energy_normalize=False,
        units="lnu",
        convention=convention,
    )

    def _ln_band_flux(grid) -> np.ndarray:
        phot = np.asarray(grid.phot, dtype=np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            ln_phot = np.log(phot)
        return np.where(phot > 0.0, np.maximum(ln_phot, _LN_PHOT_FLOOR), _LN_PHOT_FLOOR)

    extra_ln_phot = tuple(
        _ln_band_flux(
            precompute_template_photometry(
                templates=spectra,
                wave_rest=wave_rest,
                filter_waves=[np.asarray(fw, dtype=np.float64) for fw in filter_waves],
                filter_trans=[np.asarray(ft, dtype=np.float64) for ft in filter_trans],
                axes=tuple(_interp_axis_values(name) for name in axis_names),
                redshift=float(z_extra),
                dl_cm=1.0,
                energy_normalize=False,
                units="lnu",
                convention=convention,
            )
        )
        for z_extra in extra_redshifts
    )

    result: dict[str, Any] = {
        "grid_phot": preint.phot,
        "axes": tuple(jnp.asarray(axis_grids[name]) for name in axis_names),
        "_preint": preint,
        "_axis_names": tuple(axis_names),
        "_interp_axis_transform": _transformed_axes,
        "_ln_phot": _ln_band_flux(preint),
        "_ln_phot_extra": extra_ln_phot,
    }

    # Auto-collapse Fixed axes (mirror qsogen_precompute).
    collapsed, remaining_axes, fixed_indices = collapse_fixed_axes(
        preint,
        axis_names,
        parameters,
        defaults=fixed_values,
        origin="composable_precompute",
    )
    if not fixed_indices:
        return result

    return {
        "grid_phot": collapsed.phot,
        "axes": remaining_axes,
        "_preint": collapsed,
        "_axis_names": tuple(axis_names),
        "_collapsed_axes": fixed_indices,
        "_interp_axis_transform": _transformed_axes,
    }


class ComposableLookup:
    """Callable wrapper exposing the precompute's axis names statically.

    The :func:`build_lookup` callable from this module is bundled with the
    list of axis parameter names so the JIT-compiled kernel can extract
    the right values from its local namespace at trace time. Existing
    callers continue to use it as a callable.

    Attributes
    ----------
    lookup : callable
        The JIT-compiled ``(scale, *free_axis_values) -> photometry``
        function from :func:`build_template_photometry_lookup`.
    axis_names : tuple of str
        Names of the remaining (non-collapsed) axis parameters, in the
        order ``lookup`` expects.
    """

    # Note: no __slots__. ``jax.jit(ComposableLookup_instance)`` weak-refs
    # the wrapper internally; __slots__ would block that.

    def __init__(self, lookup, axis_names: tuple[str, ...]) -> None:
        self.lookup = lookup
        self.axis_names = axis_names

    def __call__(self, *args, **kwargs):
        return self.lookup(*args, **kwargs)


def build_lookup(preint: dict, *, free_param_names: tuple[str, ...] | None = None):
    r"""Build the runtime photometry lookup from a preintegrated dict.

    Returns a :class:`ComposableLookup` whose ``__call__`` matches the
    shared :func:`build_template_photometry_lookup` signature::

        fn(scale, *free_axis_values) -> ndarray, shape (n_filters,)

    The ``axis_names`` attribute lists the remaining free-axis parameter
    names so downstream consumers (e.g. the SEDModel kernel) can pass the
    right values positionally at JIT trace time.

    Parameters
    ----------
    preint : dict
        Output of :func:`precompute`.
    free_param_names : tuple of str, optional
        Names of the remaining free axes (after auto-collapse). Currently
        unused but accepted for API symmetry with sibling modules.
    """
    del free_param_names

    # Reconstruct the surviving axis-name list from the preint dict.
    # ``precompute`` stored the full list under ``_axis_names`` and any
    # auto-collapsed indices under ``_collapsed_axes`` (keys = axis index).
    full_names: tuple[str, ...] = preint.get("_axis_names", ())
    collapsed = preint.get("_collapsed_axes") or {}
    surviving_names = tuple(name for i, name in enumerate(full_names) if i not in collapsed)

    # Axes whose STORED coordinate (``_preint``/``axes``) is a
    # reparametrization of the caller-facing axis value -- see
    # ``_INTERP_AXIS_TRANSFORM``. Queries below must apply the same
    # transform before reaching the triweight kernel, since it interpolates
    # in the stored (possibly transformed) coordinate.
    transformed: tuple[str, ...] = tuple(preint.get("_interp_axis_transform", ()))

    def _query_transform(name: str, value):
        fn = _INTERP_AXIS_TRANSFORM_JAX.get(name) if name in transformed else None
        return fn(value) if fn is not None else value

    if not collapsed:
        inner = build_template_photometry_lookup(preint["_preint"])

        if not transformed:
            return ComposableLookup(inner, axis_names=surviving_names)

        @jax.jit
        def _lookup_transformed(scale, *free_axis_values):
            mapped = tuple(
                _query_transform(name, v) for name, v in zip(surviving_names, free_axis_values)
            )
            return inner(scale, *mapped)

        return ComposableLookup(_lookup_transformed, axis_names=surviving_names)

    grid_phot = preint["grid_phot"]
    axes = preint["axes"]

    @jax.jit
    def _lookup_collapsed(scale, *free_axis_values):
        """Triweight lookup on the remaining free axes."""
        if not axes:
            return scale * grid_phot
        mapped = tuple(
            _query_transform(name, v) for name, v in zip(surviving_names, free_axis_values)
        )
        normed = library_lookup(grid_phot, axes, mapped)
        return scale * normed

    return ComposableLookup(_lookup_collapsed, axis_names=surviving_names)


def table_arrays(preint: dict, model: str = "composable_agn") -> dict:
    """The arrays a table lookup reads, as a pytree that can ride through ``jax.jit``.

    Parameters
    ----------
    preint : dict
        Output of :func:`precompute` with no axis collapsed (``parameters=None``).
    model : str, optional
        Registry key; the composable table is the same for every recipe.

    Returns
    -------
    dict
        ``{"ln_phot": (*n_axes, n_filters * (1 + n_extra)), "axes": {param_name: (n_nodes,)}}``;
        the bands at each extra redshift follow the ones at the model redshift. The axes are
        stored in sorted-name order (a ``jit`` boundary re-sorts dict keys), and ``ln_phot`` is
        transposed to match, so a lookup takes its axis values in ``sorted(table["axes"])``
        order.

    Raises
    ------
    ValueError
        If ``precompute`` collapsed an axis, because the collapse is a triweight average of the
        linear flux and the table interpolates ``ln`` flux.
    """
    del model
    if preint.get("_collapsed_axes"):
        raise ValueError(
            "composable_precompute.table_arrays needs the full grid; call precompute with "
            "parameters=None and only the free parameters as axes."
        )
    names = tuple(preint["_axis_names"])
    order = sorted(range(len(names)), key=names.__getitem__)
    ln_phot = jnp.concatenate(
        [jnp.asarray(preint["_ln_phot"]), *map(jnp.asarray, preint.get("_ln_phot_extra", ()))],
        axis=-1,
    )
    return {
        "ln_phot": jnp.transpose(ln_phot, (*order, ln_phot.ndim - 1)),
        "axes": {names[i]: jnp.asarray(preint["axes"][i]) for i in order},
    }


def lookup_from_table(table: dict, model: str, amplitude, *axis_values):
    """Band fluxes [erg/s/Hz] from :func:`table_arrays` data; traceable under ``jax.jit``.

    Interpolates ``ln`` flux through :func:`~tengri.utils.grid_interp.library_lookup`
    (node-exact PCHIP), so the lookup passes through every node and keeps C1 gradients; the
    nodes span the priors, and a query past the outermost node follows that function's
    edge rule.

    Parameters
    ----------
    table : dict
        Output of :func:`table_arrays`.
    model : str
        Registry key (unused; the table carries its own axes).
    amplitude : float
        Factor multiplying the tabulated fluxes (the luminosity ratio the table was built at 1).
    *axis_values : float
        One query value per axis, in ``sorted(table["axes"])`` order.

    Returns
    -------
    ndarray, shape (n_filters,)
        ``amplitude`` times the exponentiated interpolant.
    """
    del model
    ln_phot = table["ln_phot"]
    if not table["axes"]:
        # A constant table (a fully Fixed recipe): one row of band fluxes, no interpolation.
        return amplitude * jnp.exp(ln_phot)
    axes = tuple(table["axes"][name] for name in sorted(table["axes"]))
    normed = jnp.exp(library_lookup(ln_phot, axes, tuple(axis_values)))
    return amplitude * normed


#: Band-table slots this adapter provides, read through :func:`band_table`. The two term
#: slots are the generic rank-1 path shared with the radio and X-ray adapters.
BAND_SLOTS: tuple[str, ...] = ("band_table", "term_band_response", "term_shape_table")

#: Per-axis node count of the composable AGN band table, by the number of free axes. The
#: build evaluates the recipe at every node of the cartesian product, so the count falls
#: with the dimension and more than four free axes is refused.
_AGN_TABLE_NODES: dict[int, int] = {1: 129, 2: 17, 3: 11, 4: 7}

#: Largest relative error of a band flux the AGN table may carry, measured at build.
_AGN_TABLE_RTOL: float = 1e-3


def band_table(ctx: BandTableContext, *, component: str, slot: str) -> BandTable | Decline:
    """Build the composable AGN band table of the model, or the reason it is declined.

    Parameters
    ----------
    ctx : BandTableContext
        The model state the table is built from.
    component : str
        The component whose slot is requested; the AGN is found in ``ctx.chain``.
    slot : str
        ``"band_table"``, or a term slot of the AGN, which the generic path builds.

    Returns
    -------
    BandTable or Decline
        The table, or the refusal with the reason it gives.

    Raises
    ------
    ValueError
        If ``slot`` is not one of ``BAND_SLOTS``.
    """
    if slot != "band_table":
        from tengri.components._term_response_table import term_band_table

        return term_band_table(ctx, component=component, slot=slot)
    reason = _agn_band_table_gate(ctx)
    if reason is not None:
        return Decline(reason)
    table, reason = _build_agn_band_table(ctx)
    if table is None:
        return Decline(reason)
    return BandTable(table)


def _agn_band_table_gate(ctx: BandTableContext) -> str | None:
    """Reason the composable AGN band table cannot represent this model, or ``None``.

    A ``composable`` model and a deprecated preset (``agn={'type': 'skirtor'}``) both run
    the composable runner, so both are eligible. The selectors and norm are read from
    :meth:`AGNSEDComponent.resolved_recipe`, not the config, which holds the grammar's
    defaults for a preset. A self-contained model is declined as not composable.
    """
    from tengri.components.agn.component import AGNSEDComponent
    from tengri.components.agn.unified import is_composable_recipe

    spec = ctx.spec
    agn = next((c for c in ctx.chain if isinstance(c, AGNSEDComponent)), None)
    fixed = spec.get_fixed_values()
    ir_frac = fixed.get("agn_ir_frac")
    free = sorted(p for p in spec.free_params if p.startswith("agn_"))
    axes = [p for p in free if p != "agn_lum_ratio"]

    if agn is None or not is_composable_recipe(getattr(agn.config, "model", None)):
        return "the AGN is not a composable recipe"
    recipe = agn.resolved_recipe()
    if not ctx.wave_precomp:
        return "WavePrecomp is off"
    if ctx.padded_filters[0] is None:
        return "no padded filter curves"
    if ctx.z_nodes is not None:
        return "the registry adapter is built at one redshift and the redshift is not Fixed"
    if recipe["norm"] != "cigale_joint" or recipe["polar_law"] != "smc":
        return (
            "the table is evaluated under agn_norm='cigale_joint' and polar_law='smc' "
            f"(this AGN resolves to norm={recipe['norm']!r}, "
            f"polar_law={recipe['polar_law']!r})"
        )
    if ir_frac is None or float(ir_frac) != 0.0:
        return "agn_ir_frac is not Fixed at 0, so the torus fraction follows the stellar dust"
    if len(axes) > max(_AGN_TABLE_NODES):
        return f"{len(axes)} free AGN parameters exceed the {max(_AGN_TABLE_NODES)}-axis cap"
    unwired = [p for p in axes if p in UNWIRED_AXES]
    if unwired:
        return f"{unwired[0]} is not tabulated: {UNWIRED_AXES[unwired[0]]}"
    for category in ("disc", "nlr", "blr", "feii", "torus", "attenuation"):
        key = f"{category}/{recipe[category]}"
        if key in UNWIRED_BLOCKS:
            return f"{key} is not tabulated: {UNWIRED_BLOCKS[key]}"
    unbounded = [
        p for p in axes if not all(np.isfinite(b) for b in spec.get_distribution(p).bounds)
    ]
    if unbounded:
        return f"the priors of {unbounded} have no finite bounds to span with nodes"
    if isinstance(ctx.ask("agn", "term_band_response"), BandTable):
        # Every sub-block is a fixed shape times its amplitude, so the per-term band
        # response (#1118) is exact at the same per-call cost; a table would only add
        # interpolation error.
        return "the rank-1 term band response serves this AGN exactly"
    return None


def _build_agn_band_table(ctx: BandTableContext) -> tuple[dict | None, str | None]:
    """Run the ``composable_agn`` adapter over the free axes; ``(table, reason)``."""
    from tengri.components.agn.component import AGNSEDComponent, numeric_agn_kwargs
    from tengri.forward.precompute import reach_axes, registry

    spec = ctx.spec
    agn = next(c for c in ctx.chain if isinstance(c, AGNSEDComponent))
    module = registry.resolve("composable_agn")
    fixed = spec.get_fixed_values()
    axes_names = sorted(
        p for p in spec.free_params if p.startswith("agn_") and p != "agn_lum_ratio"
    )
    user_grids = dict(ctx.agn_axis_grids or {})
    not_free = sorted(set(user_grids) - set(axes_names))
    if not_free:
        return None, (
            f"agn_axis_grids names {not_free}, which are not free AGN parameters of this model"
        )
    # A fully Fixed AGN has no free axis: its band fluxes are one exact evaluation at the
    # fixed agn_log_lbol, held as a single node (the table is then a constant row).
    fixed_only = not axes_names
    n_nodes = 1 if fixed_only else _AGN_TABLE_NODES[len(axes_names)]
    axis_grids = {}
    for name in axes_names:
        bounds = tuple(float(b) for b in spec.get_distribution(name).bounds)
        support = reach_axes.active_support(name, spec, bounds)
        if name in user_grids:
            axis = np.asarray(user_grids[name], dtype=np.float64)
            reach_axes.check_user_axis(name, axis, support)
        else:
            axis = reach_axes.default_axis(name, n_nodes, support, declared=bounds)
        axis_grids[name] = axis

    agn_fixed = {k: v for k, v in fixed.items() if k.startswith("agn_") and np.ndim(v) == 0}
    call_fixed = agn.disc_opening_kwargs(
        numeric_agn_kwargs(agn_fixed, agn_fixed.get("agn_torus_frac", DEFAULT_AGN_TORUS_FRAC))
    )
    fixed_values = {
        k: float(v) for k, v in call_fixed.items() if k not in axis_grids and k != "agn_lum_ratio"
    }
    if "agn_log_lbol" in fixed:
        fixed_values["agn_log_lbol"] = float(fixed["agn_log_lbol"])
    if fixed_only:
        lbol = float(fixed.get("agn_log_lbol", DEFAULT_AGN_LOG_LBOL))
        axis_grids = {"agn_log_lbol": np.asarray([lbol], dtype=np.float64)}
        fixed_values.pop("agn_log_lbol", None)
    selectors = agn.resolved_recipe()
    recipe = Recipe.from_selectors(
        disc=selectors["disc"],
        nlr=selectors["nlr"],
        blr=selectors["blr"],
        feii=selectors["feii"],
        torus=selectors["torus"],
        attenuation=selectors["attenuation"],
        axis_params=tuple(axis_grids) if fixed_only else tuple(axes_names),
    )
    filter_waves, filter_trans = ctx.bands.filters

    def _tabulate(grids):
        return module.table_arrays(
            module.precompute(
                [np.asarray(w, dtype=np.float64) for w in filter_waves],
                [np.asarray(t, dtype=np.float64) for t in filter_trans],
                float(fixed["redshift"]),
                None,
                recipe=recipe,
                axis_grids=grids,
                fixed_values=fixed_values,
                wave_rest=np.asarray(ctx.wave, dtype=np.float64),
                extra_redshifts=(0.0,),
                convention=ctx.bands.convention,
            ),
            "composable_agn",
        )

    table = _tabulate(axis_grids)
    if fixed_only:
        # One node per axis and no free axis: the table is the single row of band fluxes.
        return {"ln_phot": jnp.reshape(table["ln_phot"], (-1,)), "axes": {}}, None
    worst = _agn_table_cell_center_error(module, table, _tabulate, axis_grids)
    if not worst <= _AGN_TABLE_RTOL:
        return None, (
            f"the table misses its {_AGN_TABLE_RTOL:g} accuracy: {worst:.2e} at the cell "
            f"centers of its {dict((k, len(v)) for k, v in axis_grids.items())} nodes (a band "
            "flux that is not smooth over the priors, e.g. a regime switch in the disc or the "
            "disc passing behind the torus)"
        )
    return table, None


def _agn_table_cell_center_error(module, table, tabulate, axis_grids) -> float:
    """Worst relative error of the AGN table at the centers of its cells.

    The recipe is evaluated once more at every cell center (each axis at the midpoints of
    its nodes), the point farthest from the nodes the table passes through, and compared
    with the table read there. A band flux that is smooth over the axes is reproduced far
    below the bound; a kink or a step between nodes is not, whatever its cause.
    """
    centers = {k: 0.5 * (v[1:] + v[:-1]) for k, v in axis_grids.items()}
    probe = np.asarray(tabulate(centers)["ln_phot"])
    names = sorted(centers)
    mesh = np.meshgrid(*(centers[k] for k in names), indexing="ij")
    points = np.stack([m.ravel() for m in mesh], axis=-1)
    read = jax.vmap(lambda q: module.lookup_from_table(table, "composable_agn", 1.0, *q))(
        jnp.asarray(points)
    )
    want = probe.reshape(points.shape[0], -1)
    got = np.log(np.asarray(read))
    # Bands the recipe leaves empty sit at the ln floor in both; they carry no flux to compare.
    live = want > _LN_PHOT_FLOOR + 1.0
    if not np.any(live):
        return 0.0
    return float(np.max(np.abs(np.expm1(got[live] - want[live]))))

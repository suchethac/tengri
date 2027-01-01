# SPDX-License-Identifier: BSD-3-Clause
"""Precompute Protocol, the contract each component's precompute module implements.

Each component that supports preintegration (wavelength-integral cached against
filter curves, optionally with parameter-axis triweight interpolation) exposes
a module that satisfies :class:`PrecomputeModule`. This makes
:class:`~tengri.SEDModel` discover and wire precompute uniformly across
every physics component via :mod:`tengri.forward.precompute.registry`.

Shape of a compliant module
---------------------------

Each `components/<component>/<name>_precompute.py` file defines:

- ``AXIS_PARAMS``: an ordered tuple (or dict keyed by model variant) naming the
  user-facing parameter for each grid axis. Empty tuple means no grid axes
  (scalar template, e.g. a fixed-shape IR template scaled by L_absorbed only).
  This is the only member the Protocol requires (#3648).

  Each entry must be a name the component actually declares, the *full*
  prefixed parameter (``agn_cos_inc``, not ``cat3d_cos_inc`` and not the bare
  ``cos_inc``), because it is matched against ``Parameters.get_fixed_values()``
  keys. Nothing forces the two namespaces to agree, so a rename on either side
  severs the link silently: no axis collapses, and nothing is raised. Six
  modules shipped exactly that (#1738). The order is equally load-bearing:
  entry ``i`` must be axis ``i`` of the grid, since the position *is* the axis
  index passed to the collapse.

A module whose runtime path tabulates a grid (the dust emission, dust analytic
and composable AGN adapters) additionally exposes
``precompute(filter_waves, filter_trans, redshift, parameters, **kwargs)`` to
build the preintegrated grid and a table/lookup builder to read it. These are
conventions of those modules, not Protocol requirements: no runtime code calls
``build_lookup`` on any registered module, and the radio, X-ray, nebular and
shock adapters are consumed through the sibling
:class:`~tengri.forward.precompute.band_table.BandTableProvider` contract
instead (#3648 removed their grid machinery).

A module-level ``precompute`` that builds a grid is responsible for:

1. Loading templates (disk / memory).
2. Building grid axes.
3. Calling
   :func:`tengri.utils.grid_interp.preintegrate_grid` (or the
   component-specific equivalent, K&D has its own dataclass).
4. Auto-collapsing axes whose corresponding parameter in ``parameters`` is
   :class:`~tengri.parameters.priors.Fixed`, by calling
   :func:`tengri.forward.precompute.templates.collapse_fixed_axes`. Do not
   hand-roll this step: it was copied into eleven modules, which is how six
   of them came to declare axis names that could never match and how two
   shipped declarations that disagree with their own grid, with no error in
   either case (#1738). The shared helper carries both checks.
5. Returning a precompute result (``PreintegratedGrid`` or a component
   dataclass).

AGN adapters: convention for the leading argument
--------------------------------------------------

Every AGN precompute adapter returns a lookup function
whose leading argument is **agn_log_lbol = log10(L_bol / L_sun)**. The
lookup internally applies ``10.0**agn_log_lbol`` to convert to linear erg/s,
so its output scales as ``10**x`` in the leading argument. All adapters use
this unified convention.

Auto-collapse is a first-class feature, not an afterthought. A user who fixes
``dust_qpah`` should get a 1D DL07 grid instead of a 2D one, for free.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class PrecomputeModule(Protocol):
    """Structural type for a component precompute module.

    This is a runtime-checkable Protocol, so `isinstance(module, PrecomputeModule)`
    validates that a component module exports the right surface. We use module
    objects (not classes) because each file is the natural unit of registration.

    Attributes
    ----------
    AXIS_PARAMS : tuple or dict
        Ordered tuple of parameter names defining preintegration grid axes,
        or dict mapping model variant to tuple (for multi-variant components).
        Empty tuple means scalar template (no grid axes). [dimensionless]

    Notes
    -----
    ``AXIS_PARAMS`` is the only required member (#3648). Modules whose runtime
    path tabulates a grid also expose ``precompute`` and a table/lookup builder;
    band-table providers (radio, X-ray, nebular, shock, AGN term slots) implement
    :class:`~tengri.forward.precompute.band_table.BandTableProvider` instead and
    need neither.

    Implementations live in ``components/<component>/<component>_precompute.py``
    and are auto-discovered via :mod:`~tengri.forward.precompute.registry`.
    """

    AXIS_PARAMS: Any  # tuple[str, ...] or dict[str, tuple[str, ...]] for multi-variant components

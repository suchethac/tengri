# SPDX-License-Identifier: BSD-3-Clause
"""Publish a forward state in physical units (#1388).

In float32 the SED arrays travel through the component chain as ``hat = L_nu / U`` with
``U = 2**100`` (:attr:`~tengri.protocols.ForwardState.sed_unit_log10`), so reverse-mode
cotangents stay O(1). Every surface a user, a test or a downstream reader sees must be in the
physical unit the key declares. :meth:`SEDModel.predict_state` runs the chain without the unit.
The fit kernels, which differentiate the state, call :meth:`SEDModel._predict_state_scaled` and
keep it. A reader that may be handed such a state undoes the unit here, and only here.

Which keys carry the unit is explicit metadata beside the units table,
``orchestrator._SED_UNIT_CARRIED``. ``test_sed_unit_published_state`` checks it against
measurement on every recipe and requires every spectral (``erg/s/Hz``) key of the table to be
classified as carried or as ``_SED_UNIT_PHYSICAL_SPECTRAL``, so a new SED key fails until it is.
"""

from __future__ import annotations

from tengri.protocols.derived_state import DerivedState
from tengri.utils.scale import SED_UNIT_LOG2, require_static_sed_unit

__all__ = ["carries_sed_unit", "publish_physical_state", "sed_unit_keys"]

#: The factor a hat array is multiplied by: a power of two, so the product is exact.
_UNIT = 2.0**SED_UNIT_LOG2


def carries_sed_unit(key: str) -> bool:
    """Whether the derived key ``key`` is carried as ``value / U`` when the state has a unit.

    Parameters
    ----------
    key : str
        A :class:`~tengri.protocols.derived_state.DerivedState` key.

    Returns
    -------
    bool
        Membership in ``orchestrator._SED_UNIT_CARRIED``, the explicit set kept beside the units
        table and checked against measurement by ``test_sed_unit_published_state``.
    """
    from tengri.forward.orchestrator import _SED_UNIT_CARRIED

    return key in _SED_UNIT_CARRIED


def sed_unit_keys() -> tuple[str, ...]:
    """Every typed derived key that is carried in the float32 SED unit."""
    return tuple(k for k in DerivedState.field_names() if carries_sed_unit(k))


def publish_physical_state(state):
    """Return ``state`` with the float32 SED unit removed (physical erg/s/Hz, erg/s).

    Parameters
    ----------
    state : ForwardState
        A state straight from the component chain.

    Returns
    -------
    ForwardState
        ``state`` itself when its ``sed_unit_log10`` is 0.0 (float64, or a chain with a component
        that does not carry the unit). Otherwise a copy with ``sed_intrinsic`` and
        ``sed_attenuated`` multiplied by ``U = 2**100``, every derived key for which
        :func:`carries_sed_unit` is true multiplied by ``U``, and ``sed_unit_log10 = 0.0``, so
        every reader of the copy sees an ordinary physical state.

    Notes
    -----
    A float32 array that is physically above about 3.4e38 becomes ``inf`` on publication, exactly
    as it did before the unit existed (``L_age`` of a galaxy is ~1e43 erg/s); read ``log_L_age``
    for it. ``L_nu`` of any galaxy is far below that limit. Differentiating through the published
    state multiplies cotangents by ``U``: fit kernels must use the scaled state.

    **JIT-compatible**: yes.
    """
    if require_static_sed_unit(getattr(state, "sed_unit_log10", 0.0)) == 0.0:
        return state
    derived = {
        key: value * _UNIT if carries_sed_unit(key) else value
        for key, value in state.derived.items()
    }
    overrides = {
        name: getattr(state, name) * _UNIT
        for name in ("sed_intrinsic", "sed_attenuated")
        if getattr(state, name) is not None
    }
    return state.with_(
        derived=DerivedState.from_dict(derived, allow_extras=True), sed_unit_log10=0.0, **overrides
    )

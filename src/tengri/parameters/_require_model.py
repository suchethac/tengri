# SPDX-License-Identifier: BSD-3-Clause
"""Refusal of a component that is switched on without naming its model."""

from __future__ import annotations

from collections.abc import Iterable

from tengri.config.exceptions import ParameterError


def require_model(
    name: str | None, what: str, spelling: str, valid: Iterable[str], lister: str | None = None
) -> str:
    """Return ``name``, or raise when it is ``None``.

    Parameters
    ----------
    name : str or None
        Model the user named.
    what : str
        Component, as the message calls it, e.g. ``"shock"``.
    spelling : str
        What the user must write, e.g. ``"shock={'type': ...}"``.
    valid : iterable of str
        Names to list in the message.
    lister : str or None
        Public function that describes them, e.g. ``"tengri.list_shock_models()"``.

    Returns
    -------
    str
        ``name`` unchanged.

    Raises
    ------
    ParameterError
        If ``name`` is ``None``.
    """
    if name is not None:
        return name
    described = f" ({lister} describes them)" if lister else ""
    raise ParameterError(
        f"The {what} model is not named: give {spelling}. "
        f"Choose one of {', '.join(map(repr, valid))}{described}."
    )

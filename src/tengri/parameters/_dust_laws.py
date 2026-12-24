# SPDX-License-Identifier: BSD-3-Clause
"""Single owner of the (dust_law_bc, dust_law_diff) resolution rule.

Two callers need the concrete ``(dust_law_bc, dust_law_diff)`` pair for a given
``dust_model``: :class:`~tengri.parameters.parameters.Parameters`
(``_init_dust_config``) and the model table in ``tengri.registry``. Before this
module ``_init_dust_config`` silently discarded ``dust_law_diff`` on
``dust_model="single_component"`` (#2224).

Pure string logic with no ``tengri`` imports, so both call sites share
this module without a layering cycle, and the rule is testable without
constructing a ``Parameters`` or loading any SSP data.

The two-/off/wg00 inheritance rule below is unchanged from PR #1989 and the
publicly documented contract (``CHANGELOG.md``, "The low-level
``Parameters(dust_law_bc=...)`` kwargs path is unchanged and still inherits
``dust_law_diff`` from ``dust_law_bc``."); only ``single_component``'s rule
changed, from silent discard to an explicit refusal.
"""

from __future__ import annotations


def resolve_dust_screen_laws(
    dust_model: str, law_bc: str | None, law_diff: str | None
) -> tuple[str, str]:
    """Resolve the birth-cloud / diffuse-ISM attenuation law pair.

    The single owner of the ``(dust_law_bc, dust_law_diff)`` pair for a given
    ``dust_model``, shared by ``Parameters._init_dust_config`` and
    ``tengri.registry`` so the two cannot disagree about what a given triple of
    inputs means.

    On ``dust_model="single_component"`` there is exactly one attenuation
    screen, so ``dust_law_diff`` has nothing to select: a lone
    ``dust_law_diff`` used to be silently discarded and a disagreeing pair
    used to silently keep ``dust_law_bc``, building physics nobody asked for
    (#2224). Both shapes now raise, naming the offending kwarg(s) and the
    fix. An *equal* pair is accepted without complaint -- it is exactly what
    the grammar path (``_translate_dust_attenuation``) already writes for
    ``single_component``, which stores its single ``law`` on both
    ``result["dust_law_bc"]`` and ``result["dust_law_diff"]`` before this
    function ever sees it.

    On ``dust_model`` in ``("two_component", "wg00", "off")`` the rule is
    unchanged from PR #1989 (see ``CHANGELOG.md``): either law given alone
    inherits into the other, both given pass through unmodified, and neither
    given defaults to ``"power_law"`` for both screens.

    Parameters
    ----------
    dust_model : str
        One of ``"single_component"``, ``"two_component"``, ``"wg00"``,
        ``"off"``. Already validated by the caller.
    law_bc : str or None
        Explicit birth-cloud law, or ``None`` if not given.
    law_diff : str or None
        Explicit diffuse-ISM law, or ``None`` if not given.

    Returns
    -------
    tuple of (str, str)
        ``(dust_law_bc, dust_law_diff)``, both concrete law-registry keys.

    Raises
    ------
    ValueError
        On ``single_component``, if ``dust_law_diff`` is given without a
        matching ``dust_law_bc``, or if both are given and disagree.

    Notes
    -----
    **JIT-compatible**: no (construction-time Python).

    References
    ----------
    #2224 : ``dust_model="single_component"`` silently discarded
        ``dust_law_diff``.
    #1989 : ``two_component``/``wg00``/``off`` inheritance rule (unchanged
        here; preserved for backward compatibility).
    """
    if dust_model == "single_component":
        return _resolve_single_component(law_bc, law_diff)
    return _resolve_two_screen(law_bc, law_diff)


def _resolve_single_component(law_bc: str | None, law_diff: str | None) -> tuple[str, str]:
    """Resolve the single-screen pair; see :func:`resolve_dust_screen_laws`."""
    if law_bc is None and law_diff is None:
        return "power_law", "power_law"
    if law_diff is None:
        return law_bc, law_bc
    if law_bc is None:
        raise ValueError(
            f"dust_model='single_component' has a single attenuation screen, so "
            f"only dust_law_bc is applied -- dust_law_diff={law_diff!r} would be "
            f"silently discarded. Set dust_law_bc={law_diff!r} instead of "
            f"dust_law_diff, or drop dust_law_diff."
        )
    if law_bc != law_diff:
        raise ValueError(
            f"dust_model='single_component' has a single attenuation screen, so "
            f"dust_law_bc={law_bc!r} and dust_law_diff={law_diff!r} cannot both "
            f"apply -- only one screen exists to satisfy them. Set "
            f"dust_law_bc={law_diff!r} instead of dust_law_diff, or drop "
            f"dust_law_diff."
        )
    return law_bc, law_diff


def _resolve_two_screen(law_bc: str | None, law_diff: str | None) -> tuple[str, str]:
    """Resolve the two-/off/wg00-screen pair (#1989, unchanged)."""
    if law_bc is None and law_diff is None:
        return "power_law", "power_law"
    if law_bc is None:
        return law_diff, law_diff
    if law_diff is None:
        return law_bc, law_bc
    return law_bc, law_diff

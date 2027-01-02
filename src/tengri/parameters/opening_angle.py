# SPDX-License-Identifier: BSD-3-Clause
"""The one public opening angle ``agn_oa_deg`` and the internal name each torus reads.

``agn_oa_deg`` is the half-opening angle of the torus from the equatorial plane [deg]
(the SKIRTOR / CIGALE ``oa`` convention). Each torus block keeps its own internal name
(``agn_oa_skirtor``, ``agn_oa_nenkova``, ``agn_fritz_oa``, ``agn_theta_torus``), so the
kernels and libraries are unchanged. :data:`OPENING_ANGLE` is the one table that says,
per torus, which internal name it is, how the public angle converts to it, the torus's
own default and the library range. The runner, the default fill of the spec and the
retired-spelling errors all read it.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

#: The public opening-angle parameter, in degrees from the equatorial plane.
PUBLIC_OPENING_ANGLE = "agn_oa_deg"

#: The generic gray Type-1/2 mask default [deg] for tori that read no opening axis of
#: their own (``agn_theta_torus``).
HIDDEN_MASK_THETA_DEFAULT = 30.0

#: Torus blocks that read an AGNfitter-rX torus library. The library is already evaluated
#: along the sightline, so these tori take no gray Type-1/2 visibility mask; as in
#: AGNfitter-rX, which applies none, the disc is obscured only by its own reddening,
#: ``agn_ebv_disc`` (the EBVbbb analog), which a build leaves free unless the caller sets
#: it (#4129).
LIBRARY_GEOMETRY_TORI: frozenset[str] = frozenset(
    {
        "skirtor_agnfitter",
        "skirtor_agnfitter_1p",
        "skirtor_agnfitter_2p",
        "nenkova_agnfitter",
        "nenkova_agnfitter_2p",
        "nenkova_agnfitter_3p",
    }
)


def _identity(oa):
    """The internal angle equals the public half-opening angle."""
    return oa


def _fritz_polar_half_angle(oa):
    """Fritz tabulates the half-angle from the pole: ``theta_c = 90 - oa``."""
    return 90.0 - oa


class OpeningAngle(NamedTuple):
    """How one torus block reads the public opening angle.

    Attributes
    ----------
    internal : str
        The internal parameter the torus block reads.
    to_internal : callable
        ``oa_deg -> internal value``; traced values stay traced.
    default : float
        The torus block's own default, so the default build equals main's [deg].
    lo, hi : float
        The library range of the public angle [deg].
    """

    internal: str
    to_internal: Callable
    default: float
    lo: float
    hi: float


_SKIRTOR_OA = OpeningAngle("agn_oa_skirtor", _identity, 40.0, 10.0, 80.0)
_NENKOVA_OA = OpeningAngle("agn_oa_nenkova", _identity, 40.0, 15.0, 70.0)
_GRAY_OA = OpeningAngle("agn_theta_torus", _identity, 30.0, 0.0, 90.0)

#: Torus block -> how it reads ``agn_oa_deg``. A torus absent here has no opening axis.
OPENING_ANGLE: dict[str, OpeningAngle] = {
    "skirtor": _SKIRTOR_OA,
    "skirtor_agnfitter": _SKIRTOR_OA,
    "skirtor_agnfitter_2p": _SKIRTOR_OA,
    "nenkova_agnfitter_2p": _NENKOVA_OA,
    "nenkova_agnfitter_3p": _NENKOVA_OA,
    "fritz": OpeningAngle("agn_fritz_oa", _fritz_polar_half_angle, 30.0, 30.0, 70.0),
    "cat3d_wind": _GRAY_OA,
    "cat3d_wind_lowfwd": _GRAY_OA,
    "simple": _GRAY_OA,
    "two_temperature": _GRAY_OA,
}

#: Self-contained AGN models (``agn={'type': ...}`` with no torus block) that read an opening
#: angle of their own, keyed by model name. ``skirtor_stalevski`` reads the SKIRTOR library.
SELF_CONTAINED_OPENING_ANGLE: dict[str, OpeningAngle] = {"skirtor_stalevski": _SKIRTOR_OA}

#: Disc blocks that attenuate their continuum through a torus library's geometry, keyed by
#: disc block. ``schartmann2005_skirtor_atten`` reads the SKIRTOR library, so it reads the
#: same one public ``agn_oa_deg`` as a SKIRTOR torus; it owns the angle on a build whose
#: torus has none. Beside a torus with another default it keeps its own default until the
#: angle is given (:func:`disc_keeps_own_opening`).
DISC_OPENING_ANGLE: dict[str, OpeningAngle] = {"schartmann2005_skirtor_atten": _SKIRTOR_OA}

_GRAY_ADVICE = (
    "(the same degrees; gray Type-1/2 tori). The tori 'nenkova_agnfitter' and "
    "'skirtor_agnfitter_1p' have no opening angle"
)

#: Retired public spellings -> the conversion the error names. Retired in every group.
RETIRED_OPENING_ANGLE: dict[str, str] = {
    "agn_oa_skirtor": "agn_oa_deg = agn_oa_skirtor (the same degrees; SKIRTOR family)",
    "oa_skirtor": "agn_oa_deg = oa_skirtor (the same degrees; SKIRTOR family)",
    "agn_oa_nenkova": "agn_oa_deg = agn_oa_nenkova (the same degrees; NK08 AGNfitter tori)",
    "oa_nenkova": "agn_oa_deg = oa_nenkova (the same degrees; NK08 AGNfitter tori)",
    "agn_fritz_oa": "agn_oa_deg = 90 - agn_fritz_oa (Fritz tabulates from the pole)",
    "fritz_oa": "agn_oa_deg = 90 - fritz_oa (Fritz tabulates from the pole)",
    "agn_theta_torus": f"agn_oa_deg = agn_theta_torus {_GRAY_ADVICE}",
    "theta_torus": f"agn_oa_deg = theta_torus {_GRAY_ADVICE}",
}


def opening_owner(agn_model: str | None, torus: str | None, disc: str | None = None) -> str | None:
    """The key whose opening angle a build reads: a self-contained model, its torus, its disc.

    Parameters
    ----------
    agn_model : str or None
        The AGN model of the build (``'composable'``, a self-contained model name, ...).
    torus : str or None
        The selected torus block (``'none'`` for a self-contained model, and on a flat spec
        that names a preset model).
    disc : str or None, optional
        The selected disc block. It owns the angle only when the torus has none and the
        disc reads a library's geometry (:data:`DISC_OPENING_ANGLE`).

    Returns
    -------
    str or None
        ``agn_model`` when it reads its own opening angle, otherwise the torus, otherwise a
        disc that reads one.
    """
    if agn_model in SELF_CONTAINED_OPENING_ANGLE:
        return agn_model
    if torus in (None, "none") and isinstance(agn_model, str):
        # A preset name (``agn_model='skirtor'``) fixes its torus block without setting
        # ``agn_torus_block`` on a flat spec; read the block off the preset.
        from tengri.components.agn.unified import _AGN_PRESETS

        torus = _AGN_PRESETS.get(agn_model, {}).get("agn_torus_block") or torus
    if torus not in OPENING_ANGLE and disc in DISC_OPENING_ANGLE:
        return disc
    return torus


def _spec_of(owner: str | None) -> OpeningAngle | None:
    """The opening-angle entry of a torus block or a self-contained model, or None."""
    return (
        OPENING_ANGLE.get(owner)
        or SELF_CONTAINED_OPENING_ANGLE.get(owner)
        or DISC_OPENING_ANGLE.get(owner)
    )


def opening_default(torus: str | None) -> float | None:
    """The torus's own default ``agn_oa_deg`` [deg], or None when it has no opening axis.

    Parameters
    ----------
    torus : str or None
        The selected torus block.

    Returns
    -------
    float or None
        The per-block default; None for a torus without an opening axis.
    """
    spec = _spec_of(torus)
    return None if spec is None else spec.default


def opening_only_moves_edge(
    owner: str | None, disc: str | None = None, atten: str | None = None
) -> bool:
    """Whether ``agn_oa_deg`` acts only through the hard Type-1/2 edge, so its gradient is zero.

    Parameters
    ----------
    owner : str or None
        The key whose opening angle the build reads (:func:`opening_owner`).
    disc : str or None, optional
        The selected disc block.
    atten : str or None, optional
        The selected attenuation block, when its polar cone follows the torus.

    Returns
    -------
    bool
        True for the gray Type-1/2 tori, whose templates have no opening-angle axis, unless
        the disc reads the angle through a torus library (:data:`DISC_OPENING_ANGLE`) or
        polar dust takes its covering fraction, hence its infrared emission, from it.
    """
    return _spec_of(owner) is _GRAY_OA and disc not in DISC_OPENING_ANGLE and atten != "polar_dust"


def disc_keeps_own_opening(owner: str | None, disc: str | None) -> bool:
    """Whether an ``agn_oa_deg`` nobody gave leaves the disc at a default of its own.

    Parameters
    ----------
    owner : str or None
        The key whose opening angle the build reads (:func:`opening_owner`).
    disc : str or None
        The selected disc block.

    Returns
    -------
    bool
        True when the disc reads a library's opening angle and its default differs from the
        owner's (``schartmann2005_skirtor_atten``, 40 deg, beside a torus at 30 deg).
    """
    own, spec = DISC_OPENING_ANGLE.get(disc), _spec_of(owner)
    return own is not None and spec is not None and own.default != spec.default


def opening_range(owner: str | None, disc: str | None = None) -> tuple[float, float]:
    """The range of ``agn_oa_deg`` every reading block's library covers [deg].

    Parameters
    ----------
    owner : str
        The key whose opening angle the build reads (:func:`opening_owner`).
    disc : str or None, optional
        The selected disc block.

    Returns
    -------
    tuple of float
        ``(lo, hi)`` [deg]: the owner's range, cut to the disc's when the disc reads one.
    """
    specs = [spec for spec in (_spec_of(owner), DISC_OPENING_ANGLE.get(disc)) if spec]
    return max(spec.lo for spec in specs), min(spec.hi for spec in specs)


def internal_opening(
    params: dict, torus: str | None, disc: str | None = None, *, disc_at_default: bool = False
) -> dict:
    """``params`` with each reading block's internal opening name set from ``agn_oa_deg``.

    The torus and a disc that reads a library's geometry (:data:`DISC_OPENING_ANGLE`) see
    the one public angle, each in its own internal name.

    A missing ``agn_oa_deg`` takes each block's own default, so a kernel called without
    the public key reads the same values as the default build. Returns a new dict.

    Parameters
    ----------
    params : dict
        Parameters keyed by public name.
    torus : str or None
        The selected torus block.
    disc : str or None, optional
        The selected disc block.
    disc_at_default : bool, optional
        Keep the disc at its own default beside the torus's angle: ``agn_oa_deg`` in
        ``params`` is the torus's default, not a given angle.

    Returns
    -------
    dict
        ``params`` plus each reading block's internal opening name; unchanged when no
        selected block has an opening axis.
    """
    owner = opening_owner(None, torus, disc)
    specs = [spec for spec in (_spec_of(owner), DISC_OPENING_ANGLE.get(disc)) if spec]
    out = params
    for spec in dict.fromkeys(specs):
        if PUBLIC_OPENING_ANGLE not in out and spec.internal in out:
            # A caller below the seam that already holds the internal value keeps it.
            continue
        # Each block's own default when the angle was not given, so the default build matches.
        given = spec is _spec_of(owner) or not disc_at_default
        oa = out.get(PUBLIC_OPENING_ANGLE, spec.default) if given else spec.default
        out = {**out, spec.internal: spec.to_internal(oa)}
    return out


def tori_with_opening_angle() -> tuple[str, ...]:
    """The torus blocks that take ``agn_oa_deg``, sorted by name.

    Returns
    -------
    tuple of str
        The keys of :data:`OPENING_ANGLE`.
    """
    return tuple(sorted(OPENING_ANGLE))


def models_with_opening_angle() -> tuple[str, ...]:
    """The self-contained AGN models that take ``agn_oa_deg``, sorted by name.

    Returns
    -------
    tuple of str
        The keys of :data:`SELF_CONTAINED_OPENING_ANGLE`.
    """
    return tuple(sorted(SELF_CONTAINED_OPENING_ANGLE))


def no_opening_angle_message(torus) -> str:
    """The error text for ``agn_oa_deg`` given to a build whose blocks have no opening angle.

    Worded as the grammar's unread-key refusal, so it reads (and parses) like every other.
    """
    return (
        f"agn 'torus' type {torus!r} does not read the key 'agn_oa_deg', so writing it here "
        f"would be silently ignored: that torus has no opening angle. Tori that take one: "
        f"{', '.join(tori_with_opening_angle())}; self-contained models: "
        f"{', '.join(models_with_opening_angle())}; discs that read a torus library: "
        f"{', '.join(sorted(DISC_OPENING_ANGLE))}. Select one of those, or drop 'oa_deg'."
    )


def opening_prior(torus, registry_default, disc=None):
    """The effective ``agn_oa_deg`` distribution of a torus that has an opening angle.

    The declared registry prior (``Uniform(0, 90)``) is narrowed to the torus's library
    range (and to that of a disc reading a library of its own) and given its own default, so
    a free fit samples the library range.

    Parameters
    ----------
    torus : str
        The selected torus block.
    registry_default : Distribution
        The declared ``agn_oa_deg`` distribution.
    disc : str or None, optional
        The selected disc block.

    Returns
    -------
    Distribution
        ``Uniform(lo, hi, default=...)`` from the table, or ``Fixed`` at the declared default
        when the torus has no opening angle.
    """
    from tengri.parameters.priors import Fixed, Uniform

    spec = _spec_of(torus)
    if spec is None:
        # Inert for this torus: pinned, so no free fit or wildcard sees it.
        return Fixed(float(registry_default.default))
    return Uniform(
        *opening_range(torus, disc),
        registry_default.description,
        units=registry_default.units,
        default=spec.default,
    )


def check_opening_prior(torus, dist, disc=None) -> None:
    """Refuse a user ``agn_oa_deg`` that the selected torus cannot take.

    Parameters
    ----------
    torus : str
        The selected torus block.
    dist : Distribution
        The distribution the user gave for ``agn_oa_deg`` (a value or a prior).
    disc : str or None, optional
        The selected disc block.

    Raises
    ------
    ParameterError
        If the torus has no opening angle, or a value or the support of a prior lies outside
        a reading block's library range (a ``ValueError`` subclass).
    """
    from tengri.config.exceptions import ParameterError

    spec = _spec_of(torus)
    if spec is None:
        raise ParameterError(no_opening_angle_message(torus))
    if dist.is_fixed:
        lo = hi = float(dist.value)
    else:
        lo, hi = (float(b) for b in dist.bounds)
    lib_lo, lib_hi = opening_range(torus, disc)
    if lo < lib_lo or hi > lib_hi:
        blocks = f"torus {torus!r}"
        if (lib_lo, lib_hi) != (spec.lo, spec.hi):
            blocks += f" with disc {disc!r}"
        what = "Fixed value" if dist.is_fixed else "prior support"
        raise ParameterError(
            f"'agn_oa_deg' {what} [{lo:g}, {hi:g}] deg lies outside the library range "
            f"[{lib_lo:g}, {lib_hi:g}] deg of {blocks}."
        )

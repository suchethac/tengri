# SPDX-License-Identifier: BSD-3-Clause
"""Emission-line treatment of an observation.

One frozen object holds how emission lines are fit: the mode, the catalog, the
amplitude priors, the doublet constraint and the kinematic groups. ``Observation``
holds it and both the spectroscopy and the photometry read it.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from typing import TYPE_CHECKING

from tengri._cache_keys import KeyPolicy, content, derive_key
from tengri.observation.constants import ELINE_MODES

if TYPE_CHECKING:
    from tengri.observation.line_list import LineList

#: Frozen form of ``kinematics``: ``(group, lines, add)`` per group, hashable.
KinematicGroups = tuple[tuple[str, tuple[str, ...], bool], ...]


def _kinematics_as_mapping(
    kinematics: Mapping[str, Mapping] | KinematicGroups,
) -> dict[str, dict]:
    """Return ``kinematics`` as ``{group: {"lines": [...], "add": bool}}``.

    Accepts the user's mapping or the frozen tuple :class:`LineTreatment` stores.
    """
    if isinstance(kinematics, tuple):
        return {g: {"lines": list(lines), "add": add} for g, lines, add in kinematics}
    return {str(g): dict(spec) for g, spec in kinematics.items()}


@dataclasses.dataclass(frozen=True)
class LineTreatment:
    """How emission lines are fit in an observation.

    Parameters
    ----------
    mode : str
        ``"off"`` (default), ``"marginalized"`` (line amplitudes integrated out
        analytically) or ``"fitted"`` (line amplitudes as sampled parameters).
    catalog : LineList or None
        Line catalog. ``None`` falls back to ``LineList.default_13()``.
    prior_sigma : float
        Width [data units] of the zero-mean Gaussian prior on each marginalized
        line amplitude. Default: 100.0.
    prior_type : str
        ``"flat"`` (uninformative), ``"cloudy"`` (CLOUDY-grid-interpolated) or
        ``"model"`` (centered on the model's own attenuated line luminosity).
        Default: ``"flat"``.
    prior_width_dex : float
        Prior scatter [dex] for the ``"cloudy"`` and ``"model"`` priors. Default: 0.3.
    fix_doublets : bool
        Enforce atomic-physics doublet ratios. Default: True.
    kinematics : mapping or None
        Kinematic groups, ``{group: {"lines": [names], "add": bool}}``. Every line of a
        group shares ``eline_sigma_kms_<group>`` and ``eline_delta_v_kms_<group>``;
        ``"add": True`` gives the named lines a second component with its own
        amplitude. Default: None (one group).

    Notes
    -----
    With photometry and spectroscopy together, each line has one amplitude shared by the
    bands and the pixels, which assumes both are on one flux scale: an aperture loss, or a
    fitted spectrum calibration, must be modeled for the two to agree. With Student-t noise
    every datum has its own mixing weight, so an outlier in one channel reaches the other only
    through the shared amplitudes, and the marginal is evaluated at the Laplace mode (an
    approximation).

    Plain data, no JAX arrays: safe to build at import time and to key a cache.
    ``kinematics`` is stored as a hashable tuple after validation against the catalog.
    """

    mode: str = "off"
    catalog: object | None = dataclasses.field(default=None, hash=False)
    prior_sigma: float = 100.0
    prior_type: str = "flat"
    prior_width_dex: float = 0.3
    fix_doublets: bool = True
    kinematics: Mapping[str, Mapping] | KinematicGroups | None = None

    def __post_init__(self) -> None:
        if self.mode not in ELINE_MODES:
            if self.mode == "fixed":
                raise ValueError(
                    f"LineTreatment(mode='fixed') is no longer supported. "
                    f"Pass 'off' for no emission line fitting, or "
                    f"'marginalized'/'fitted' for the analysis modes. "
                    f"Valid modes: {ELINE_MODES}"
                )
            raise ValueError(f"mode must be one of {ELINE_MODES}, got {self.mode!r}")
        if self.kinematics is not None:
            groups = _kinematics_as_mapping(self.kinematics)
            # Validate against the catalog now, so a bad group fails at construction.
            self._base_catalog().with_kinematics(groups)
            has_added = any(spec.get("add", False) for spec in groups.values())
            if has_added and self.prior_type != "flat":
                raise ValueError(
                    f"prior_type={self.prior_type!r} centers each line's "
                    "amplitude on a predicted flux, which has no share for a second "
                    "component ('add': True in kinematics); use prior_type='flat'"
                )
            frozen = tuple(
                (g, tuple(spec.get("lines", ())), bool(spec.get("add", False)))
                for g, spec in groups.items()
            )
            object.__setattr__(self, "kinematics", frozen)

    @classmethod
    def desi_like(cls) -> LineTreatment:
        """DESI line fit: marginalized lines, optical catalog, CLOUDY priors, doublets.

        Returns
        -------
        LineTreatment
            The line treatment that :meth:`Spectroscopy.desi_like` used to bundle.
        """
        from tengri.observation.line_list import LineList

        return cls(
            mode="marginalized",
            catalog=LineList.default_optical(),
            prior_type="cloudy",
            fix_doublets=True,
        )

    @property
    def has_fitting(self) -> bool:
        """True if emission lines are fit (marginalized or fitted mode)."""
        return self.mode in ("marginalized", "fitted")

    @property
    def effective_catalog(self) -> LineList:
        """The catalog with the kinematic groups applied; ``default_13()`` if unset."""
        catalog = self._base_catalog()
        if self.kinematics:
            return catalog.with_kinematics(_kinematics_as_mapping(self.kinematics))
        return catalog

    def _base_catalog(self) -> LineList:
        """The configured catalog before kinematic groups, or ``LineList.default_13()``."""
        from tengri.observation.line_list import LineList

        if self.catalog is None:
            return LineList.default_13()
        if not isinstance(self.catalog, LineList):
            raise TypeError(f"catalog must be a LineList, got {type(self.catalog).__name__}")
        return self.catalog

    def cache_key(self) -> tuple:
        """Return a hashable cache key for this line treatment.

        Returns
        -------
        tuple
            Key over every field: any change to the mode, catalog, priors, doublet
            constraint or kinematic groups changes it.
        """
        return derive_key(self, _LINE_TREATMENT_CACHE_KEY_POLICY)


_LINE_TREATMENT_CACHE_KEY_POLICY: KeyPolicy = {
    "mode": content("emission line fitting mode changes the likelihood"),
    "catalog": content("emission line catalog determines which lines to fit"),
    "prior_sigma": content("emission line prior width affects marginalization"),
    "prior_type": content("emission line prior type (flat vs cloudy) affects marginalization"),
    "prior_width_dex": content("emission line prior width in dex affects marginalization"),
    "fix_doublets": content("doublet ratio constraints affect the likelihood"),
    "kinematics": content("kinematic groups set the line widths, offsets and components"),
}

# SPDX-License-Identifier: BSD-3-Clause
"""The measurement record: what came back from the telescope.

``Observation`` is the schema (instrument: filters, wave grid, noise
character, which lines); ``Data`` is one record conforming to it.
Validation happens in exactly one place (``validate_against``) so
shape errors, boolean-censor traps, NaNs, and unknown line names all
fail loudly with the offending channel named. See the API spec
(2026-07-23) sections 3.2-3.3 and issue #1321.
"""

from __future__ import annotations

import dataclasses
from typing import NamedTuple

import jax.numpy as jnp
import numpy as np


def _bad_indices(values, predicate) -> np.ndarray:
    """Indices where ``predicate`` flags a value as unusable."""
    return np.flatnonzero(predicate(np.asarray(values)))


def _describe(bad: np.ndarray, names=None, limit: int = 5) -> str:
    """Name the offending channels, band names when known, else indices."""
    if names is not None:
        labels = [str(names[i]) for i in bad[:limit]]
    else:
        labels = [f"index {i}" for i in bad[:limit]]
    more = f" (+{bad.size - limit} more)" if bad.size > limit else ""
    return ", ".join(labels) + more


def _presence_mask(flags, n: int, name: str, entry: str) -> np.ndarray:
    """Return ``flags`` as a boolean array of length ``n``, ``True`` = measured."""
    if flags is None:
        return np.ones(n, dtype=bool)
    flags = np.asarray(flags)
    if flags.shape != (n,):
        raise ValueError(
            f"{name} has shape {flags.shape}; expected ({n},), one entry per {entry}."
        )
    valid = np.isin(flags, (0, 1))
    if not valid.all():
        raise ValueError(
            f"{name} has invalid value(s) {np.unique(flags[~valid]).tolist()}; expected 0 "
            "(absent) or 1 (measured) only."
        )
    return flags.astype(bool)


def _reject_nonfinite(
    values, channel: str, names=None, present: np.ndarray | bool = True, remedy: str = ""
) -> None:
    """Raise if any measured value is NaN or inf, naming the offending channel."""
    bad = _bad_indices(values, lambda a: ~np.isfinite(a) & present)
    if bad.size:
        raise ValueError(
            f"NaN/inf {channel} at {_describe(bad, names)}: a single-galaxy "
            "Data must be complete, drop the channel from the Observation "
            f"instead of passing a placeholder (spec 3.3){remedy}."
        )


def _reject_nonpositive_sigma(
    values, channel: str, names=None, present: np.ndarray | bool = True
) -> None:
    """Raise if any measured uncertainty is <= 0.

    A zero sigma divides by zero; a *negative* one is worse, because ``chi^2``
    squares the sign away, the fit then runs to completion and reports a
    confidently wrong answer with no warning anywhere.
    """
    bad = _bad_indices(values, lambda a: np.isfinite(a) & (a <= 0) & present)
    if bad.size:
        raise ValueError(
            f"non-positive {channel} at {_describe(bad, names)}: uncertainties "
            "must be > 0. A negative sigma is squared away by chi^2 and would "
            "silently weight that channel as if the sign were positive."
        )


class ValidatedData(NamedTuple):
    flux: jnp.ndarray | None  # (n_filters,) [erg/s/cm^2/Hz]
    noise: jnp.ndarray | None  # (n_filters,)
    spec_flux: jnp.ndarray | None  # (n_pix,)
    spec_noise: jnp.ndarray | None  # (n_pix,)
    censor: jnp.ndarray | None  # (n_filters,) in {0, 1, -1}
    line_values: dict | None  # name -> (value, err)
    presence: jnp.ndarray | None  # (n_filters,) 1 = measured, 0 = absent
    spectrum_presence: jnp.ndarray | None  # (n_pix,)
    lines_mw_corrected: bool | None  # lines corrected for Milky Way extinction


@dataclasses.dataclass(frozen=True)
class Data:
    """One galaxy's measurements, validated against an ``Observation``.

    Parameters
    ----------
    photometry : tuple of (flux, err) or None
        Each ``array_like, shape (n_filters,)`` [erg/s/cm^2/Hz].
    spectrum : tuple of (flux, err) or None
        Each ``array_like, shape (n_pix,)`` [erg/s/cm^2/Hz].
    lines : dict or None
        ``{line_name: (value, err)}``, or
        ``{line_name: (value, err, 'upper'|'lower')}`` [erg/s/cm^2]; names
        must be a subset of the observation's ``LineList``. The optional
        third element marks the flux as a censored limit rather than a
        detection, using the same vocabulary as
        :meth:`~tengri.observation.line_flux_data.LineFluxData.from_dict`.
        Line limits belong here, not in ``censor``, that field is
        per-photometric-band.
    censor : array_like or None
        Per-band censoring flags, shape ``(n_filters,)``: ``0`` =
        detected, ``1`` = upper limit, ``-1`` = lower limit. Boolean
        arrays are rejected (they silently invert the semantics).
    presence : array_like or None
        Per-band presence, shape ``(n_filters,)``: ``1`` = measured,
        ``0`` = absent. Absent bands contribute nothing to the likelihood
        and their flux and uncertainty may be NaN or otherwise invalid.
        Boolean arrays are accepted, ``True`` = present. This is the
        opposite sense of a numpy masked array, where ``True`` means
        masked / hidden.
    spectrum_presence : array_like or None
        Per-pixel presence, shape ``(n_pix,)``: ``1`` = measured,
        ``0`` = absent. Same sense as ``presence``: absent pixels contribute
        nothing to the likelihood and may hold NaN or invalid values.
    lines_mw_corrected : bool or None
        Whether ``lines`` are already corrected for Milky Way extinction. Required (``True``
        or ``False``) when the model has a foreground; see ``LineFluxData.mw_corrected``.
    """

    photometry: tuple | None = None
    spectrum: tuple | None = None
    lines: dict | None = None
    censor: object | None = None
    presence: object | None = None
    spectrum_presence: object | None = None
    lines_mw_corrected: bool | None = None

    def validate_against(self, observation) -> ValidatedData:
        if self.photometry is None and self.spectrum is None and not self.lines:
            raise ValueError("Data is empty: provide photometry=, spectrum=, or lines=.")
        if self.presence is not None and self.photometry is None:
            raise ValueError(
                "presence= requires photometry=: this record has no photometric channel."
            )
        if self.spectrum_presence is not None and self.spectrum is None:
            raise ValueError(
                "spectrum_presence= requires spectrum=: this record has no spectroscopic channel."
            )
        flux = noise = spec_flux = spec_noise = censor = None
        present = spec_present = None
        if self.photometry is not None:
            phot_schema = getattr(observation, "photometry", None)
            if phot_schema is None:
                raise ValueError(
                    "Data has photometry but the Observation declares no photometric filters."
                )
            flux, noise = (jnp.asarray(a) for a in self.photometry)
            n = phot_schema.n_filters
            if flux.shape != (n,) or noise.shape != (n,):
                raise ValueError(
                    f"photometry shape {flux.shape} does not match the "
                    f"observation's {n} filters "
                    f"({', '.join(phot_schema.names)})."
                )
            present = _presence_mask(self.presence, n, "presence", "photometric band")
            bad = np.flatnonzero(~np.isfinite(np.asarray(flux)) & present)
            if bad.size:
                names = [phot_schema.names[i] for i in bad]
                raise ValueError(
                    f"NaN/inf flux in bands {names}: a single-galaxy Data "
                    "must be complete, drop the filter from the "
                    "Observation instead (spec 3.3), or mark the band absent "
                    "with presence=."
                )
            # The uncertainties are half the record and were previously unchecked,
            # so a NaN or sign-flipped error bar reached the likelihood untouched.
            _reject_nonfinite(
                noise,
                "photometry uncertainty",
                phot_schema.names,
                present,
                ", or mark the band absent with presence=",
            )
            _reject_nonpositive_sigma(noise, "photometry uncertainty", phot_schema.names, present)
        if self.censor is not None:
            c = np.asarray(self.censor)
            if c.dtype == bool:
                raise ValueError(
                    "censor must use flags 0/1/-1 (0=detected, 1=upper, "
                    "-1=lower); boolean arrays are rejected because True "
                    "would silently mean 'upper limit'."
                )
            if flux is None or present is None or c.shape != flux.shape:
                raise ValueError(f"censor must align with photometry, got shape {c.shape}.")
            # Reject garbage flags (-99, 2, 0.5, NaN, ...) here, at the seam.
            # ``censored_neg_log_likelihood`` dispatches with
            # ``jnp.where(mask == 1, upper, jnp.where(mask == -1, lower, detected))``,
            # so every unrecognized value falls through to the DETECTED branch:
            # a sentinel-coded or mis-scaled column silently turns upper limits
            # into detections and biases the fit. ``ingest_catalog`` has always
            # rejected these on the catalog side; the two seams must agree.
            in_range = np.isin(c, (-1, 0, 1))
            if not in_range.all():
                bad = np.unique(c[~in_range]).tolist()
                raise ValueError(
                    f"censor has invalid flag value(s) {bad}; allowed: 0 (detected), "
                    "1 (upper limit), -1 (lower limit). Unrecognized values would be "
                    "silently treated as detections by the censored likelihood."
                )
            censor = jnp.asarray(c)
            both = np.flatnonzero(~present & (c != 0))
            if both.size:
                raise ValueError(
                    f"bands {[phot_schema.names[i] for i in both]} are marked absent by "
                    "presence= and as limits by censor=; a limit is a measurement, so a "
                    "band cannot be both."
                )
        if self.spectrum is not None:
            spec_schema = getattr(observation, "spectroscopy", None)
            if spec_schema is None:
                raise ValueError(
                    "Data has a spectrum but the Observation declares no spectroscopy."
                )
            spec_flux, spec_noise = (jnp.asarray(a) for a in self.spectrum)
            npix = spec_schema.wave_obs.shape[0]
            if spec_flux.shape != (npix,):
                raise ValueError(
                    f"spectrum shape {spec_flux.shape} does not match the wave grid ({npix} pix)."
                )
            # Only the flux length was checked before, so a short or long noise array
            # broadcast silently against the residual instead of failing.
            if spec_noise.shape != (npix,):
                raise ValueError(
                    f"spectrum noise shape {spec_noise.shape} does not match the "
                    f"wave grid ({npix} pix); flux and uncertainty must align."
                )
            spec_present = _presence_mask(
                self.spectrum_presence, npix, "spectrum_presence", "spectrum pixel"
            )
            remedy = ", or mark the pixel absent with spectrum_presence="
            _reject_nonfinite(spec_flux, "spectrum flux", None, spec_present, remedy)
            _reject_nonfinite(spec_noise, "spectrum uncertainty", None, spec_present, remedy)
            _reject_nonpositive_sigma(spec_noise, "spectrum uncertainty", None, spec_present)
        if self.lines:
            declared = getattr(observation, "lines", None)
            declared_names = set(getattr(declared, "names", []) or [])
            unknown = set(self.lines) - declared_names
            if unknown:
                raise ValueError(
                    f"lines {sorted(unknown)} are not declared in the "
                    "Observation's LineList, declare WHICH lines on the "
                    "schema; supply their VALUES here (spec 3.2)."
                )
            # Line fluxes carry the same NaN / sign-flip exposure as the continuum,
            # and each is named individually so the offending line is obvious.
            for line_name, pair in self.lines.items():
                value, err, *limit = pair
                # A line is either a detection (two elements) or a censored
                # limit carrying the same marker vocabulary as
                # ``LineFluxData.from_dict``. Anything else would fall through
                # to the detected branch of the censored likelihood and fit a
                # non-detection as a measurement (#1460, the line-side twin of
                # the #1321 photometry trap).
                if len(limit) > 1:
                    raise ValueError(
                        f"line {line_name!r}: expected (flux, err) or "
                        f"(flux, err, 'upper'|'lower'), got {len(pair)} elements."
                    )
                if limit and limit[0] not in ("upper", "lower"):
                    raise ValueError(
                        f"line {line_name!r}: limit marker must be 'upper' or "
                        f"'lower', got {limit[0]!r}. An unrecognized marker "
                        "would be treated as a detection, biasing the fit "
                        "toward flux the galaxy does not have."
                    )
                _reject_nonfinite([value], f"{line_name} line flux", [line_name])
                _reject_nonfinite([err], f"{line_name} line uncertainty", [line_name])
                _reject_nonpositive_sigma([err], f"{line_name} line uncertainty", [line_name])
        masks = [m for m in (present, spec_present) if m is not None]
        if masks and not any(m.any() for m in masks):
            raise ValueError("presence marks every datum absent; there is nothing to fit.")
        return ValidatedData(
            flux,
            noise,
            spec_flux,
            spec_noise,
            censor,
            self.lines,
            None if self.presence is None else jnp.asarray(present, dtype=float),
            None if self.spectrum_presence is None else jnp.asarray(spec_present, dtype=float),
            self.lines_mw_corrected,
        )

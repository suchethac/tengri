# SPDX-License-Identifier: BSD-3-Clause
"""Observed emission line flux data for direct fitting.

Provides a declarative container for observed emission line fluxes
(integrated flux in erg/s/cm^2) that can be compared against model
predictions from the nebular backend. Unlike spectroscopic emission
line fitting (which operates on pixel-level spectra), this handles
the case where users have measured line fluxes from narrow-band
imaging, IFU analyses, or line-finding pipelines.

Usage::

    from tengri.observation.line_flux_data import LineFluxData

    lines = LineFluxData.from_dict(
        {
            "Halpha": (1.2e-16, 0.1e-16),
            "Hbeta": (3.5e-17, 0.5e-17),
            "OIII_5007": (8.0e-17, 0.8e-17),
        }
    )
"""

from __future__ import annotations

import dataclasses

import jax.numpy as jnp

from tengri._cache_keys import KeyPolicy, content, derive_key, shape
from tengri.observation.line_list import (
    _NAME_TO_WAVELENGTH,  # noqa: F401, the name tests import
    _line_wavelength,
)
from tengri.utils.cosmology import luminosity_distance_mpc as _default_luminosity_distance_mpc
from tengri.utils.physics_constants import C_AA, C_KM_S


def _scaled_entries(line_data: dict[str, tuple], factor_of) -> dict[str, tuple]:
    """Multiply each entry's value and error by ``factor_of(rest wavelength [Angstrom])``."""
    scaled = {}
    for name, (value, error, *limit) in line_data.items():
        factor = factor_of(_line_wavelength(name))
        scaled[name] = (value * factor, error * factor, *limit)
    return scaled


def refuse_unstated_foreground(spec, line_data, name: str) -> None:
    """Refuse line data that do not say whether the Milky Way foreground is still in them.

    Parameters
    ----------
    spec : Parameters
        The model's parameter spec; ``spec.foreground_ebmv_mw`` is 0 without a foreground.
    line_data : LineFluxData, LineRatioData or None
        The line data the model is compared with.
    name : str
        The observation field, used in the message.

    Raises
    ------
    ParameterError
        If the model has a foreground and ``line_data.mw_corrected`` is ``None``.

    Notes
    -----
    Not JIT-compatible: a construction-time check on concrete values.
    """
    ebmv = getattr(spec, "foreground_ebmv_mw", 0.0)
    if line_data is None or not ebmv > 0.0 or line_data.mw_corrected is not None:
        return
    from tengri.config.exceptions import ParameterError

    raise ParameterError(
        f"The model has a Milky Way foreground (foreground={{'ebmv_mw': {ebmv}}}) and the "
        f"observation's {name} do not say whether they are already corrected for it. Pass "
        f"mw_corrected=False to {type(line_data).__name__} for fluxes as observed (the model "
        "lines are reddened like the photometry), or mw_corrected=True for values already "
        "corrected for Milky Way extinction. With Data(lines=...), pass "
        "lines_mw_corrected=True or False."
    )


@dataclasses.dataclass(frozen=True)
class LineFluxData:
    """Observed emission line fluxes for fitting.

    Parameters
    ----------
    names : tuple[str, ...]
        Line identifiers matching ``LineList`` convention
        (e.g. ``"Halpha"``, ``"OIII_5007"``).
    fluxes : jnp.ndarray
        Observed integrated line fluxes in erg/s/cm^2, shape ``(n_lines,)``.
    errors : jnp.ndarray
        1-sigma uncertainties on fluxes in erg/s/cm^2, shape ``(n_lines,)``.
    wavelengths : jnp.ndarray
        Rest-frame vacuum wavelengths in Angstrom, shape ``(n_lines,)``.
        Used to match against the nebular backend's line output.
    mw_corrected : bool or None, default None
        Whether the values are already corrected for Milky Way extinction. ``False``: they are
        as observed, and the model applies its foreground to the lines it compares with them.
        ``True``: the model leaves its foreground off these lines. ``None`` (not stated) is
        refused by a model that has a foreground, and has no effect on a model without one.

    Returns
    -------
    LineFluxData
        Emission line flux container with validation.

    Attributes
    ----------
    names : tuple[str, ...]
        Line identifiers.
    fluxes : ndarray, shape (n_lines,)
        Observed line fluxes [erg/s/cm²].
    errors : ndarray, shape (n_lines,)
        1-sigma measurement uncertainties [erg/s/cm²].
    wavelengths : ndarray, shape (n_lines,)
        Rest-frame vacuum wavelengths [Angstrom].
    is_upper_limit : ndarray or None
        Boolean mask indicating upper limits [dimensionless].
    is_lower_limit : ndarray or None
        Boolean mask indicating lower limits [dimensionless].

    Notes
    -----
    **Immutable container**: All fields are read-only by convention. Construct
    once with validated data, do not modify.

    **Upper limits**: The ``is_upper_limit`` field marks lines that are
    non-detections (typically <2-3σ); ``fluxes`` carries the limit value.
    In the fit these enter as censored data points:
    ``ln L = ln Φ((F_lim − F_model)/σ)``, zero penalty when the model sits
    safely below the limit, smoothly rising as it crosses.

    **Lower limits**: ``is_lower_limit`` mirrors this for saturated or
    blended measurements that only bound the flux from below:
    ``ln L = ln Φ((F_model − F_lim)/σ)``. A line cannot be both an upper
    and a lower limit.

    Examples
    --------
    >>> from tengri.observation import LineFluxData
    >>> lfd = LineFluxData.from_dict(
    ...     {
    ...         "Halpha": (1.2e-16, 0.1e-16),
    ...         "Hbeta": (3.5e-17, 0.5e-17),
    ...         "OIII_5007": (8.0e-17, 0.8e-17),
    ...     }
    ... )
    >>> lfd.n_lines
    3
    >>> lfd.names
    ('Halpha', 'Hbeta', 'OIII_5007')
    """

    names: tuple[str, ...]
    fluxes: jnp.ndarray = dataclasses.field(hash=False)
    errors: jnp.ndarray = dataclasses.field(hash=False)
    wavelengths: jnp.ndarray = dataclasses.field(hash=False)
    is_upper_limit: jnp.ndarray | None = dataclasses.field(default=None, hash=False)
    is_lower_limit: jnp.ndarray | None = dataclasses.field(default=None, hash=False)
    mw_corrected: bool | None = None

    def __post_init__(self) -> None:
        n = len(self.names)
        if n == 0:
            raise ValueError("LineFluxData requires at least one line.")

        fluxes = jnp.asarray(self.fluxes)
        errors = jnp.asarray(self.errors)
        wavelengths = jnp.asarray(self.wavelengths)

        if fluxes.shape != (n,):
            raise ValueError(
                f"fluxes shape {fluxes.shape} does not match expected ({n},) for {n} lines"
            )
        if errors.shape != (n,):
            raise ValueError(
                f"errors shape {errors.shape} does not match expected ({n},) for {n} lines"
            )
        if wavelengths.shape != (n,):
            raise ValueError(
                f"wavelengths shape {wavelengths.shape} does not match "
                f"expected ({n},) for {n} lines"
            )
        if not bool(jnp.all(jnp.isfinite(fluxes))):
            raise ValueError("fluxes must be finite; drop missing lines instead of passing NaN")
        if not bool(jnp.all(jnp.isfinite(errors) & (errors > 0.0))):
            raise ValueError("errors must be finite and > 0; drop missing lines instead")

        for field_name in ("is_upper_limit", "is_lower_limit"):
            mask = getattr(self, field_name)
            if mask is not None:
                mask = jnp.asarray(mask)
                if mask.shape != (n,):
                    raise ValueError(
                        f"{field_name} shape {mask.shape} does not match "
                        f"expected ({n},) for {n} lines"
                    )
        if self.is_upper_limit is not None and self.is_lower_limit is not None:
            both = jnp.asarray(self.is_upper_limit) & jnp.asarray(self.is_lower_limit)
            if bool(jnp.any(both)):
                bad = [nm for nm, b in zip(self.names, both) if bool(b)]
                raise ValueError(f"lines marked as BOTH upper and lower limit: {bad}, pick one.")

    def cache_key(self) -> tuple:
        """Return a hashable cache key for this line flux data.

        Returns
        -------
        tuple
            Cache key derived from line names, wavelengths, limit masks, and array shapes.

        Notes
        -----
        Line names, wavelengths, and limit flags are keyed by content as they
        define the likelihood function. Flux and error values are keyed by
        shape only (array values don't affect the program, only the per-galaxy
        data does).
        """
        return derive_key(self, _LINE_FLUX_DATA_CACHE_KEY_POLICY)

    @property
    def limit_mask(self) -> jnp.ndarray | None:
        """Trinary censoring mask: 0 = detected, +1 = upper limit, -1 = lower limit.

        Returns
        -------
        ndarray, shape (n_lines,), or None
            ``None`` when no line carries a limit flag (all detections);
            callers use this to select the plain Gaussian likelihood.
        """
        if self.is_upper_limit is None and self.is_lower_limit is None:
            return None
        n = len(self.names)
        mask = jnp.zeros(n)
        if self.is_upper_limit is not None:
            mask = jnp.where(jnp.asarray(self.is_upper_limit), 1.0, mask)
        if self.is_lower_limit is not None:
            mask = jnp.where(jnp.asarray(self.is_lower_limit), -1.0, mask)
        return mask

    @property
    def n_lines(self) -> int:
        """Number of observed lines.

        Returns
        -------
        int
            Number of lines in this dataset.

        Notes
        -----
        Computed from the length of the ``names`` tuple. Constant for
        the lifetime of the object (immutable).

        """
        return len(self.names)

    def chi2(self, model_fluxes: jnp.ndarray) -> jnp.ndarray:
        """Chi-squared statistic for detected lines (excludes all limits).

        Parameters
        ----------
        model_fluxes : ndarray, shape (n_lines,)
            Model-predicted line fluxes [erg/s/cm^2].

        Returns
        -------
        ndarray, shape ()
            Sum of ((obs - model) / error)^2 over detected lines only
            [dimensionless].

        Notes
        -----
        **JIT-compatible**: yes, uses only jnp primitives.

        **Gradient-safe**: yes, differentiable w.r.t. ``model_fluxes``.

        Upper limit and lower limit lines are both excluded from the sum.
        Only lines marked as detections contribute.

        """
        residual = (self.fluxes - model_fluxes) / self.errors
        chi2_per_line = residual**2
        # Mask out both upper and lower limits
        detected = jnp.ones(len(self.names), dtype=bool)
        if self.is_upper_limit is not None:
            detected = detected & ~jnp.asarray(self.is_upper_limit)
        if self.is_lower_limit is not None:
            detected = detected & ~jnp.asarray(self.is_lower_limit)
        chi2_per_line = jnp.where(detected, chi2_per_line, 0.0)
        return jnp.sum(chi2_per_line)

    def log_likelihood(
        self, model_fluxes: jnp.ndarray, model_sigma_frac: jnp.ndarray | None = None
    ) -> jnp.ndarray:
        """Normalized log-likelihood: Gaussian for detections, censored for limits.

        For detected lines:
            ln L = -0.5 * ((obs - model) / error)^2 - ln(error) - 0.5*ln(2π)

        For upper limits:
            ln L = ln Φ((f_upper - model) / error)

        For lower limits:
            ln L = ln Φ((model - f_lower) / error)

        where Φ is the standard normal CDF.

        Parameters
        ----------
        model_fluxes : ndarray, shape (n_lines,)
            Model-predicted line fluxes [erg/s/cm^2].
        model_sigma_frac : ndarray, shape (n_lines,), optional
            Fractional 1-sigma model error per line [dimensionless]. Default: none.

        Returns
        -------
        ndarray, shape ()
            Total log-likelihood summed over all lines [dimensionless].

        Notes
        -----
        **JIT-compatible**: yes. **Gradient-safe**: yes, differentiable w.r.t.
        ``model_fluxes``.

        The energy is :func:`~tengri.observation.noise.censored_neg_log_likelihood`, the one
        censored term every inference path scores line fluxes and photometry with; the
        Gaussian constant ``-0.5 ln(2π)`` of each detected line is added here so the value
        is normalized.
        """
        from tengri.observation.noise import censored_neg_log_likelihood

        mask = self.limit_mask
        if mask is None:
            mask = jnp.zeros(len(self.names), dtype=jnp.int32)
        energy = censored_neg_log_likelihood(
            self.fluxes,
            self.errors,
            model_fluxes,
            mask,
            model_sigma_frac=model_sigma_frac,
        )
        n_detected = jnp.sum(mask == 0)
        return -energy - 0.5 * n_detected * jnp.log(2.0 * jnp.pi)

    @classmethod
    def from_dict(
        cls,
        line_data: dict[str, tuple],
        *,
        mw_corrected: bool | None = None,
    ) -> LineFluxData:
        """Construct from a dict of ``{name: (flux, error[, limit])}``.

        Line names are looked up in the optical and infrared catalogs
        (:meth:`LineList.default_infrared` lists the infrared names) to determine
        rest-frame wavelengths.

        Parameters
        ----------
        line_data : dict[str, tuple]
            Mapping from line name to ``(flux, error)``, both
            [erg/s/cm^2], with an optional third element ``"upper"`` or
            ``"lower"`` marking the flux as a censored limit rather than a
            detection. E.g.
            ``{"Halpha": (1.2e-16, 0.1e-16), "Hbeta": (3.5e-17, 0.5e-17, "upper")}``.
        mw_corrected : bool, optional
            Whether the values are already corrected for Milky Way extinction (see the class).

        Returns
        -------
        LineFluxData
            Line flux data object with names, fluxes, errors, wavelengths,
            and any limit flags populated from the input dict.

        Raises
        ------
        ValueError
            If any line name is not found in the catalogs (the message suggests the
            closest name), or a limit marker is not ``"upper"`` / ``"lower"``.

        Notes
        -----
        Wavelengths are looked up from the optical and infrared emission line
        catalogs (vacuum wavelengths).

        """
        names = []
        fluxes = []
        errors = []
        wavelengths = []
        upper = []
        lower = []

        for name, entry in line_data.items():
            wavelength = _line_wavelength(name)
            flux, error, *limit = entry
            if limit and limit[0] not in ("upper", "lower"):
                raise ValueError(
                    f"Line {name!r}: limit marker must be 'upper' or 'lower', got {limit[0]!r}."
                )
            names.append(name)
            fluxes.append(flux)
            errors.append(error)
            wavelengths.append(wavelength)
            upper.append(bool(limit and limit[0] == "upper"))
            lower.append(bool(limit and limit[0] == "lower"))

        return cls(
            names=tuple(names),
            fluxes=jnp.array(fluxes),
            errors=jnp.array(errors),
            wavelengths=jnp.array(wavelengths),
            is_upper_limit=jnp.array(upper) if any(upper) else None,
            is_lower_limit=jnp.array(lower) if any(lower) else None,
            mw_corrected=mw_corrected,
        )

    @classmethod
    def from_jy_km_s(
        cls,
        line_data: dict[str, tuple],
        redshift: float,
        *,
        mw_corrected: bool | None = None,
    ) -> LineFluxData:
        r"""Construct from line fluxes in Jy km/s, as ``{name: (S dv, error[, limit])}``.

        Parameters
        ----------
        line_data : dict[str, tuple]
            Same layout as :meth:`from_dict`, with the flux and error in
            [Jy km/s] instead of [erg/s/cm^2].
        redshift : float
            Redshift of the source [dimensionless]; sets the observed frequency
            of every line.
        mw_corrected : bool, optional
            Whether the values are already corrected for Milky Way extinction (see the class).

        Returns
        -------
        LineFluxData
            Line fluxes in [erg/s/cm^2].

        Raises
        ------
        ValueError
            As :meth:`from_dict`.

        Notes
        -----
        Not JIT-compatible. The conversion is done in float64 on the host, so a flux
        near 1e-18 erg/s/cm^2 enters the arrays as :meth:`from_dict` would store it.

        .. math::

            F = 10^{-23}\, (S\,\Delta v)\, \frac{\nu_\mathrm{obs}}{c}

        with :math:`S\,\Delta v` [Jy km/s], :math:`\nu_\mathrm{obs} = \nu_\mathrm{rest}/(1+z)`
        [Hz] and :math:`c` [km/s]. :math:`\nu_\mathrm{rest} = c/\lambda` from the
        catalog wavelength.
        """
        return cls.from_dict(
            _scaled_entries(
                line_data, lambda wave: 1.0e-23 * C_AA / (wave * (1.0 + redshift)) / C_KM_S
            ),
            mw_corrected=mw_corrected,
        )

    @classmethod
    def from_k_km_s_pc2(
        cls,
        line_data: dict[str, tuple],
        redshift: float,
        luminosity_distance_mpc: float | None = None,
        *,
        mw_corrected: bool | None = None,
    ) -> LineFluxData:
        r"""Construct from line luminosities in K km/s pc^2, as ``{name: (L', error[, limit])}``.

        Parameters
        ----------
        line_data : dict[str, tuple]
            Same layout as :meth:`from_dict`, with the luminosity and error in
            [K km/s pc^2] instead of [erg/s/cm^2].
        redshift : float
            Redshift of the source [dimensionless].
        luminosity_distance_mpc : float, optional
            Luminosity distance [Mpc]. Default: the distance of
            :func:`tengri.utils.cosmology.luminosity_distance_mpc` at ``redshift``,
            its default cosmology. Pass it explicitly when the model uses another.
        mw_corrected : bool, optional
            Whether the values are already corrected for Milky Way extinction (see the class).

        Returns
        -------
        LineFluxData
            Line fluxes in [erg/s/cm^2].

        Raises
        ------
        ValueError
            If the luminosity distance is not positive (at ``redshift=0`` the default
            distance is zero), or as :meth:`from_dict`.

        Notes
        -----
        Not JIT-compatible. Inverts the line luminosity definition of Solomon & Vanden
        Bout (2005) [1]_ to :math:`S\,\Delta v`, then converts as :meth:`from_jy_km_s`:

        .. math::

            L' = 3.25\times10^{7}\, (S\,\Delta v)\, \nu_\mathrm{obs}^{-2}\, D_L^2\, (1+z)^{-3}

        with :math:`L'` [K km/s pc^2], :math:`S\,\Delta v` [Jy km/s],
        :math:`\nu_\mathrm{obs}` [GHz] and :math:`D_L` [Mpc].

        References
        ----------
        .. [1] Solomon, P. M., Vanden Bout, P. A., 2005, "Molecular Gas at High
               Redshift", Annual Review of Astronomy and Astrophysics 43, 677.
               doi:10.1146/annurev.astro.43.051804.102221
        """
        if luminosity_distance_mpc is None:
            luminosity_distance_mpc = float(_default_luminosity_distance_mpc(redshift))
        if not luminosity_distance_mpc > 0.0:
            raise ValueError(
                f"luminosity_distance_mpc must be positive [Mpc], got {luminosity_distance_mpc}; "
                "pass it explicitly (it is zero at redshift 0)."
            )

        def factor(wave: float) -> float:
            nu_obs_hz = C_AA / (wave * (1.0 + redshift))
            s_dv_per_lprime = (
                (nu_obs_hz / 1.0e9) ** 2
                * (1.0 + redshift) ** 3
                / (3.25e7 * luminosity_distance_mpc**2)
            )
            return s_dv_per_lprime * 1.0e-23 * nu_obs_hz / C_KM_S

        return cls.from_dict(_scaled_entries(line_data, factor), mw_corrected=mw_corrected)

    def summary(self) -> str:
        """Return a one-line summary.

        Returns
        -------
        str
            Summary string (e.g., "3 lines (Halpha, Hbeta, OIII_5007)").

        Notes
        -----
        Intended for logging and diagnostics, not for programmatic parsing.

        """
        return f"{self.n_lines} lines ({', '.join(self.names)})"


_LINE_FLUX_DATA_CACHE_KEY_POLICY: KeyPolicy = {
    "names": content("line names determine the likelihood function"),
    "fluxes": shape("per-galaxy data, not part of the structural program"),
    "errors": shape("per-galaxy data, not part of the structural program"),
    "wavelengths": content("line wavelengths determine the likelihood function"),
    "is_upper_limit": content("upper limit flags define the likelihood function"),
    "is_lower_limit": content("lower limit flags define the likelihood function"),
    "mw_corrected": content("decides whether the model line fluxes carry the foreground"),
}

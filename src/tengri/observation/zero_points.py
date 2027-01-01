# SPDX-License-Identifier: BSD-3-Clause
"""The photometric zero-point errors of a band set, as one frozen setting."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from typing import TYPE_CHECKING

import jax.numpy as jnp
import numpy as np

from tengri.config.exceptions import ParameterError
from tengri.parameters.priors import Distribution, Gaussian

if TYPE_CHECKING:
    from tengri.observation.photometry_config import Photometry

__all__ = ["ZeroPoints"]

#: Prefix of the sampled offsets: ``phot_zp_offset_<filter name>``.
ZERO_POINT_PREFIX = "phot_zp_offset_"


@dataclasses.dataclass(frozen=True)
class ZeroPoints:
    r"""Fractional zero-point error of each photometric band.

    The model flux of band :math:`b` is multiplied by

    .. math::

        1 + e_b, \qquad e_b \sim \mathcal{N}(0, s_b^2),

    where :math:`e_b` is the zero-point error (dimensionless) and :math:`s_b` is
    ``prior_sigma``. Set it as
    ``Photometry.from_names([...], calibration=ZeroPoints(...))``.

    Parameters
    ----------
    prior_sigma : float or sequence of float, shape (n_filters,)
        Width :math:`s_b` of the Gaussian prior on each band's error (dimensionless;
        0.02 is 2 % of the flux, about 0.022 mag). A single number applies to every band.
        Required: the right value is the zero-point uncertainty of the data.
    marginalize : bool, optional
        ``False`` (default) samples one parameter per band, ``phot_zp_offset_<filter>``.
        ``True`` integrates the errors out of the likelihood and adds no parameter.

    Raises
    ------
    ValueError
        If ``prior_sigma`` is missing, or any width is not finite and positive.

    Notes
    -----
    Build-time configuration, not a JAX pytree.

    With Gaussian flux errors :math:`\sigma_b` the integral over :math:`e_b` is exact and
    gives a Gaussian of variance

    .. math::

        \sigma_{\mathrm{eff},b}^2 = \sigma_b^2 + (s_b\,F_b)^2,

    where :math:`F_b` is the model flux [erg/s/cm^2/Hz]. The normalization
    :math:`\ln \sigma_{\mathrm{eff},b}` depends on the model and is part of the likelihood.

    With a Student-t noise model (``NoiseModel(student_t_dof=...)``) the marginalized form is
    an approximation: :math:`\sigma_{\mathrm{eff},b}` becomes the scale of the Student-t, while
    the exact integral of a Student-t over a Gaussian error is not a Student-t. It is close
    when :math:`s_b F_b` is small beside :math:`\sigma_b`, and exact for infinite degrees of
    freedom. Sample the offsets (``marginalize=False``) where this matters.

    Each fitted object has its own errors. In a catalog or population fit the errors are
    independent between galaxies, so a zero-point error shared by every galaxy of a survey is
    not described by this setting: the fit treats it as independent scatter.

    Upper and lower limits are widened in the same way as measurements when the errors are
    marginalized, by the model flux of the band. The variational methods and the population
    fit refuse limits together with marginalized zero points.

    Examples
    --------
    >>> import tengri
    >>> zero_points = tengri.ZeroPoints(prior_sigma=0.02, marginalize=True)
    >>> phot = tengri.Photometry.from_names(["sdss_g", "sdss_r"], calibration=zero_points)
    >>> phot.calibration.marginalize
    True
    """

    prior_sigma: float | tuple[float, ...] | None = None
    marginalize: bool = False

    def __post_init__(self) -> None:
        if self.prior_sigma is None:
            raise ValueError(
                "ZeroPoints needs prior_sigma, the fractional zero-point uncertainty of the "
                "bands (one number, or one per band); there is no default."
            )
        widths = np.asarray(self.prior_sigma, dtype=float)
        if widths.ndim > 1 or widths.size == 0 or not np.all(np.isfinite(widths) & (widths > 0)):
            raise ValueError(
                "ZeroPoints prior_sigma must be finite and > 0, one number or one per band, "
                f"got {self.prior_sigma}"
            )
        value = float(widths) if widths.ndim == 0 else tuple(float(w) for w in widths)
        object.__setattr__(self, "prior_sigma", value)

    def band_sigmas(self, n_filters: int) -> tuple[float, ...]:
        """Prior width of each band (dimensionless).

        Parameters
        ----------
        n_filters : int
            Number of bands.

        Returns
        -------
        tuple of float, length n_filters
            One width per band, in band order.

        Raises
        ------
        ParameterError
            If ``prior_sigma`` lists a different number of bands.
        """
        widths = self.prior_sigma
        assert widths is not None  # refused at construction
        if not isinstance(widths, tuple):
            return (widths,) * n_filters
        if len(widths) != n_filters:
            raise ParameterError(
                f"ZeroPoints prior_sigma has {len(widths)} widths but the photometry "
                f"has {n_filters} filters; give one number, or one width per filter"
            )
        return widths


def check_zero_points(photometry: Photometry) -> None:
    """Refuse a zero-point setting that does not fit its filter set."""
    calibration = photometry.calibration
    if calibration is None:
        return
    if not isinstance(calibration, ZeroPoints):
        raise ParameterError(
            "Photometry(calibration=...) takes a ZeroPoints setting, got "
            f"{type(calibration).__name__}"
        )
    calibration.band_sigmas(photometry.n_filters)
    if not calibration.marginalize and len(set(photometry.names)) != photometry.n_filters:
        raise ParameterError(
            "sampled ZeroPoints name one parameter per filter, but the filter names repeat: "
            f"{photometry.names}. Use marginalize=True, or give each filter its own name."
        )


def zero_point_params(photometry: Photometry | None) -> dict[str, Distribution]:
    """Priors of the sampled zero-point errors, by parameter name; empty if none is sampled."""
    if photometry is None or photometry.calibration is None or photometry.calibration.marginalize:
        return {}
    calibration = photometry.calibration
    sigmas = calibration.band_sigmas(photometry.n_filters)
    return {
        f"{ZERO_POINT_PREFIX}{name}": Gaussian(0.0, sigma)
        for name, sigma in zip(photometry.names, sigmas, strict=True)
    }


def apply_zero_points(
    phot_fnu: jnp.ndarray, photometry: Photometry | None, params: Mapping[str, jnp.ndarray]
) -> jnp.ndarray:
    r"""Multiply each band flux by :math:`1 + e_b`, the sampled zero-point error.

    Parameters
    ----------
    phot_fnu : ndarray, shape (n_filters,)
        Model band fluxes [erg/s/cm^2/Hz].
    photometry : Photometry or None
        Band set. Without sampled zero points the fluxes are returned unchanged.
    params : Mapping
        Parameter values, holding ``phot_zp_offset_<filter>`` (dimensionless).

    Returns
    -------
    ndarray, shape (n_filters,)
        Scaled band fluxes [erg/s/cm^2/Hz].

    Notes
    -----
    **JIT-compatible**: yes; differentiable in the offsets.
    """
    if photometry is None or photometry.calibration is None or photometry.calibration.marginalize:
        return phot_fnu
    offsets = jnp.stack(
        [
            jnp.asarray(params[f"{ZERO_POINT_PREFIX}{name}"]).reshape(())
            for name in photometry.names
        ]
    )
    return phot_fnu * (1.0 + offsets.astype(phot_fnu.dtype))

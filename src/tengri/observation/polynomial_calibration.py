# SPDX-License-Identifier: BSD-3-Clause
"""The multiplicative calibration polynomial of a spectrum, as one frozen setting."""

from __future__ import annotations

import dataclasses

import numpy as np

from tengri.observation.calibration_segments import CAL_PRIORS, check_cal_scale_prior

__all__ = ["PolynomialCalibration"]


@dataclasses.dataclass(frozen=True)
class PolynomialCalibration:
    r"""Chebyshev calibration polynomial between a model spectrum and the data.

    The model spectrum is multiplied by

    .. math::

        C(x) = 1 + \sum_{j=1}^{N} c_j\,T_j(x),

    where :math:`T_j` is the Chebyshev polynomial of degree :math:`j`, :math:`x` is the
    wavelength scaled to [-1, 1] over the spectrum's grid, and :math:`N` is ``order``.
    Set it as ``Spectroscopy(calibration=PolynomialCalibration(...))``.

    Parameters
    ----------
    order : int
        Number of coefficients :math:`N` (dimensionless). At least 1, or 0 when
        ``segments`` gives the multiplier its own free scales.
    prior_sigma : float or None
        Width of the Gaussian prior on each coefficient (dimensionless). Required
        with ``prior="gaussian"``: the right value is the calibration error of the
        data. Not accepted with ``prior="scale_free"``.
    marginalize : bool, optional
        ``False`` (default) samples ``cal_c1`` ... ``cal_cN`` as free parameters.
        ``True`` integrates the coefficients out of the likelihood analytically.
    prior : {"gaussian", "scale_free"}, optional
        ``"gaussian"`` (default) is ``N(0, prior_sigma^2)`` on each coefficient and
        ``N(1, prior_sigma^2)`` on each segment scale. ``"scale_free"`` is flat in
        data-flux units and needs ``marginalize=True``.
    segments : tuple of int, ndarray of int, shape (n_pix,), or None, optional
        Camera segments, each with its own free scale: the pixel count of each
        segment, or one id per pixel in ``0 .. n_seg - 1``. Needs ``marginalize=True``.
        Default None (no segment scales).
    scale_prior : tuple of float or None, optional
        ``(log10_center, sigma_dex)`` of a log-normal prior on the mean multiplier
        ``q`` over the window, which becomes the sampled parameter
        ``cal_log_q = ln q``. Needs ``marginalize=True``. Default None.
    scale_window : tuple of float or None, optional
        ``(lo, hi)`` [Angstrom, observed frame] over which ``q`` is averaged. Default
        None: every pixel of the segment that contains the r band's effective
        wavelength (6231 Angstrom). Needs ``scale_prior``.

    Raises
    ------
    ValueError
        If a value is out of range, ``prior_sigma`` is missing, or an option that acts
        only on the analytic marginal is given with ``marginalize=False``.

    Notes
    -----
    Build-time configuration, not a JAX pytree. The marginal over the coefficients is
    exact for Gaussian noise and a Laplace approximation for Student-t noise.

    Examples
    --------
    >>> import tengri
    >>> cal = tengri.PolynomialCalibration(order=3, prior_sigma=0.1, marginalize=True)
    >>> cal.order
    3
    """

    order: int
    prior_sigma: float | None = None
    marginalize: bool = False
    prior: str = "gaussian"
    segments: tuple[int, ...] | np.ndarray | None = dataclasses.field(default=None, hash=False)
    scale_prior: tuple[float, float] | None = None
    scale_window: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        if isinstance(self.order, bool) or not isinstance(self.order, (int, np.integer)):
            raise ValueError(f"PolynomialCalibration order must be an integer, got {self.order!r}")
        if self.order < (0 if self.segments is not None else 1):
            raise ValueError(
                f"PolynomialCalibration order must be at least 1 (0 with segments), got "
                f"{self.order}. For no calibration use Spectroscopy(calibration=None)."
            )
        if self.prior not in CAL_PRIORS:
            raise ValueError(
                f"PolynomialCalibration prior must be one of {CAL_PRIORS}, got {self.prior!r}"
            )
        self._check_prior_sigma()
        if not self.marginalize:
            given = [
                name
                for name, is_set in (
                    ("prior='scale_free'", self.prior == "scale_free"),
                    ("segments", self.segments is not None),
                    ("scale_prior", self.scale_prior is not None),
                )
                if is_set
            ]
            if given:
                raise ValueError(
                    f"PolynomialCalibration {', '.join(given)} needs marginalize=True: it acts "
                    "on the analytic marginal over the coefficients."
                )
        if self.scale_window is not None and self.scale_prior is None:
            raise ValueError("PolynomialCalibration scale_window needs scale_prior")
        object.__setattr__(self, "order", int(self.order))
        object.__setattr__(self, "scale_prior", check_cal_scale_prior(self.scale_prior))
        if isinstance(self.segments, list):
            object.__setattr__(self, "segments", tuple(self.segments))

    def _check_prior_sigma(self) -> None:
        """Require a finite positive width for the Gaussian prior, and none otherwise."""
        if self.prior == "scale_free":
            if self.prior_sigma is not None:
                raise ValueError(
                    "PolynomialCalibration prior='scale_free' is flat and takes no prior_sigma"
                )
            return
        if self.prior_sigma is None:
            raise ValueError(
                "PolynomialCalibration needs prior_sigma, the width of the Gaussian prior on "
                "each coefficient; there is no default. Earlier versions used 0.1 for sampled "
                "coefficients and 1.0 for marginalized ones: pass that value to keep a fit "
                "unchanged."
            )
        if not np.isfinite(self.prior_sigma) or self.prior_sigma <= 0.0:
            raise ValueError(
                f"PolynomialCalibration prior_sigma must be finite and > 0, got {self.prior_sigma}"
            )
        object.__setattr__(self, "prior_sigma", float(self.prior_sigma))

# SPDX-License-Identifier: BSD-3-Clause
"""Noise model configuration for observations.

Declarative specification of the noise model: calibration floor and
likelihood shape (Gaussian vs Student-t). Replaces the pattern of
manually adding noise_frac_cal / noise_dof to Parameters.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Literal

import jax.numpy as jnp
import numpy as np

from tengri._cache_keys import KeyPolicy, content, derive_key
from tengri.config.exceptions import ParameterError
from tengri.parameters.priors import Distribution, Fixed


@dataclasses.dataclass(frozen=True)
class NoiseModel:
    r"""Noise model configuration.

    Parameters
    ----------
    calibration_floor : float, Distribution, or array
        Fractional calibration floor [dimensionless] added in quadrature with the
        observational noise [flux units]. A float becomes ``Fixed(value)``; a
        ``Distribution`` (e.g. ``Uniform(0.01, 0.15)``) makes it a free parameter during
        inference. An array of shape ``(n_bands,)`` is a fixed per-band floor, one entry per
        photometric band, in the band order of the observation; it is never a parameter.
        Arrays of Distributions are not supported. Default: 0.0 (no calibration floor).

        .. math::

            \sigma_{\mathrm{eff}, b}^2 = \sigma_{b}^2 + \left(f_{b}\, S_b\right)^2

        where :math:`S_b` is the model flux (``scale='model'``) or the observed flux
        (``scale='observed'``, detected bands only) [flux units] and :math:`f_b` is the
        floor of band :math:`b` (the scalar ``f`` for every band).
    scale : {'model', 'observed'}
        Which flux the floor multiplies. ``'model'`` (default) floors by the predicted
        flux, the likelihood the fits already use, so no existing number moves.
        ``'observed'`` floors by the measured flux, a data-only uncertainty (the CIGALE
        ``additionalerror`` convention). Under ``'observed'`` upper and lower limits keep
        their measurement uncertainty, because their observed value is a limit, not a flux.
        The Student-t and floored-Gaussian fits are wired for both scales; the marginalized
        calibration and line terms, a pixel covariance and the legacy jit engine refuse
        ``'observed'`` by name.
    student_t_dof : float or None
        Degrees of freedom for a Student-t likelihood (heavier tails for
        outlier robustness). ``None`` uses a standard Gaussian likelihood.
        With marginalized calibration or marginalized emission lines the nuisance
        coefficients cannot be integrated out in closed form under Student-t noise; the
        marginal is then a Laplace approximation at the iteratively reweighted
        least-squares mode (within 0.46 nat of numerical integration for independent noise and
        0.03 nat for a pixel covariance in the cases measured, one or two coefficients and 3 to
        30 degrees of freedom; see
        :func:`~tengri.observation.linear_marginal.marginalize_linear_nuisance`).
        Default: None.

    Returns
    -------
    NoiseModel
        Noise model instance with configuration validated.

    Attributes
    ----------
    calibration_floor : float, Distribution, or array
        Fractional calibration uncertainty floor.
    student_t_dof : float or None
        Student-t degrees of freedom (or None for Gaussian).

    Notes
    -----
    **Immutable container**: A frozen dataclass. Fields are read-only by
    convention.

    A frozen dataclass encapsulating noise model configuration. Primarily
    used to register observation-level hyperparameters with the inference
    engine.

    Examples
    --------
    >>> from tengri import NoiseModel, Uniform
    >>> nm = NoiseModel(calibration_floor=Uniform(0.01, 0.1))
    >>> list(nm.get_params().keys())
    ['noise_frac_cal']

    """

    calibration_floor: float | Distribution | jnp.ndarray = 0.0
    student_t_dof: float | None = None
    scale: Literal["model", "observed"] = "model"

    def __post_init__(self) -> None:
        """Validate the Student-t dof and numeric calibration floor, then the floor dtype.

        Raises
        ------
        ValueError
            If ``student_t_dof`` is not None and not positive and finite, or a numeric
            ``calibration_floor`` holds a negative or non-finite value. NaN fails the
            negated comparisons, so it is rejected as well.
        TypeError
            If an array ``calibration_floor`` holds Distributions.
        """
        if self.scale not in ("model", "observed"):
            raise ParameterError(f"scale must be 'model' or 'observed', got {self.scale!r}")
        dof = self.student_t_dof
        if dof is not None and not (math.isfinite(float(dof)) and float(dof) > 0):
            msg = f"student_t_dof must be None or positive and finite, got {dof}"
            raise ValueError(msg)
        # Check if calibration_floor is an array with object dtype
        if (
            isinstance(self.calibration_floor, jnp.ndarray)
            and self.calibration_floor.dtype == object
        ):
            # Check if any element is a Distribution
            for elem in self.calibration_floor.flat:
                if isinstance(elem, Distribution):
                    msg = (
                        "per-band free floor (array of Distributions) is out of scope "
                        "only scalar or array of numeric values are supported"
                    )
                    raise TypeError(msg)
        if not isinstance(self.calibration_floor, Distribution):
            floor_values = np.asarray(self.calibration_floor, dtype=float)
            if not np.all(np.isfinite(floor_values) & (floor_values >= 0.0)):
                msg = (
                    "calibration_floor must be finite and non-negative, "
                    f"got {self.calibration_floor}"
                )
                raise ValueError(msg)

    def cache_key(self) -> tuple:
        """Return a hashable cache key for this noise model.

        Returns
        -------
        tuple
            Cache key derived from calibration floor and Student-t degrees of freedom.

        Notes
        -----
        Both fields are included by content as they define the likelihood function.
        """
        return derive_key(self, _NOISE_MODEL_CACHE_KEY_POLICY)

    def validate_array_length(self, n_filters: int) -> None:
        """Validate that array calibration_floor matches the number of filters.

        Parameters
        ----------
        n_filters : int
            Expected number of filters.

        Raises
        ------
        ParameterError
            If calibration_floor is an array whose length is not ``n_bands``.
        """
        floor = self.per_band_floor
        if floor is not None and floor.shape[0] != n_filters:
            msg = (
                f"calibration_floor per-band array has length {floor.shape[0]} but the "
                f"observation has n_bands={n_filters}: got {floor.shape[0]}, expected {n_filters}"
            )
            raise ParameterError(msg)

    @property
    def per_band_floor(self) -> jnp.ndarray | None:
        """The per-band floor array [dimensionless], or ``None`` for a scalar or free floor."""
        floor = self.calibration_floor
        if isinstance(floor, Distribution) or np.ndim(floor) == 0:
            return None
        return jnp.asarray(self.calibration_floor, dtype=float)

    def get_params(self) -> dict[str, object]:
        """Return Parameters entries for the noise model.

        Returns
        -------
        dict[str, Distribution]
            Mapping of parameter names (``"noise_frac_cal"``, ``"noise_dof"``)
            to Distribution objects. Empty dict if no noise parameters are needed.
            Per-band array floors are fixed and not added as parameters.

        Notes
        -----
        Parameters are only included if they are non-trivial (calibration
        floor > 0 or Student-t dof is not None). Array calibration floors are
        fixed and not added as free parameters.

        """
        params: dict[str, object] = {}

        if isinstance(self.calibration_floor, Distribution):
            params["noise_frac_cal"] = self.calibration_floor
        elif isinstance(self.calibration_floor, jnp.ndarray):
            # Array floors are fixed, not added as parameters
            pass
        elif self.calibration_floor > 0:
            params["noise_frac_cal"] = Fixed(self.calibration_floor)

        if self.student_t_dof is not None:
            params["noise_dof"] = Fixed(self.student_t_dof)

        return params

    def summary(self) -> str:
        """Return a one-line summary of the noise configuration.

        Returns
        -------
        str
            Single-line summary string with calibration floor and likelihood
            settings (e.g., ``"cal floor=0.05 (fixed), Student-t dof=10"``).

        Notes
        -----
        Used for logging and diagnostics. Returns ``"Gaussian (default)"`` if
        no custom noise settings are configured.

        """
        parts = []
        if isinstance(self.calibration_floor, Distribution):
            parts.append(f"cal floor={self.calibration_floor!r} (free)")
        elif isinstance(self.calibration_floor, jnp.ndarray):
            parts.append(f"cal floor=per-band array len={len(self.calibration_floor)} (fixed)")
        elif self.calibration_floor > 0:
            parts.append(f"cal floor={self.calibration_floor:.3f} (fixed)")
        if self.student_t_dof is not None:
            parts.append(f"Student-t dof={self.student_t_dof}")
        return ", ".join(parts) if parts else "Gaussian (default)"


def observation_noise(model) -> NoiseModel | None:
    """The ``NoiseModel`` an ``SEDModel``'s observation is scored with, or ``None``.

    Marginalized photometric zero points (:class:`~tengri.ZeroPoints`) are a per-band floor
    of the model flux, so they are returned as one, beside the observation's own Student-t
    degrees of freedom.
    """
    observation = getattr(model, "observation", None)
    noise = getattr(observation, "noise", None)
    noise = noise if isinstance(noise, NoiseModel) else None
    photometry = getattr(observation, "photometry", None)
    if photometry is None:
        return noise
    zero_points = getattr(photometry, "calibration", None)
    if zero_points is None or not zero_points.marginalize:
        return noise
    return NoiseModel(
        calibration_floor=jnp.asarray(zero_points.band_sigmas(photometry.n_filters)),
        student_t_dof=None if noise is None else noise.student_t_dof,
    )


def has_variable_noise(model, spec) -> bool:
    """Whether the band errors depend on the model flux or on a noise parameter.

    True for a noise parameter in ``spec`` and for a per-band floor, which is
    parameter-free and therefore absent from ``spec``.
    """
    from tengri.observation.noise import has_noise_model

    noise = observation_noise(model)
    return has_noise_model(spec) or (noise is not None and noise.per_band_floor is not None)


def refuse_unwired_floor(model, path: str) -> None:
    """Raise ``ParameterError`` when ``path`` cannot score the model's floor.

    A per-band array floor and ``scale='observed'`` are wired only through the scorer;
    a legacy engine that reads only the scalar ``noise_frac_cal`` would otherwise score a
    plain Gaussian or a model-scaled floor with no error.
    """
    noise = observation_noise(model)
    if noise is None:
        return
    if noise.per_band_floor is not None:
        msg = (
            f"{path} does not score a per-band calibration_floor array (NoiseModel "
            "calibration_floor=array, parameter-free) or ZeroPoints(marginalize=True); use a "
            "scalar floor, sampled zero points or the scorer path"
        )
        raise ParameterError(msg)
    if noise.scale != "model":
        msg = f"{path} does not score NoiseModel(scale={noise.scale!r}); use scale='model'"
        raise ParameterError(msg)


_NOISE_MODEL_CACHE_KEY_POLICY: KeyPolicy = {
    "calibration_floor": content("calibration floor affects likelihood normalization"),
    "student_t_dof": content("Student-t degrees of freedom changes the likelihood function"),
    "scale": content("calibration floor scale changes the likelihood function"),
}

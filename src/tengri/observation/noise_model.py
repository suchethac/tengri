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
    noise_frac_cal : float, Distribution, or array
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
    noise_frac_cal : float, Distribution, or array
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
    >>> nm = NoiseModel(noise_frac_cal=Uniform(0.01, 0.1))
    >>> list(nm.get_params().keys())
    ['noise_frac_cal']

    """

    noise_frac_cal: float | Distribution | jnp.ndarray = 0.0
    student_t_dof: float | None = None
    scale: Literal["model", "observed"] = "model"

    def __post_init__(self) -> None:
        """Validate the Student-t dof and numeric calibration floor, then the floor dtype.

        Raises
        ------
        ValueError
            If ``student_t_dof`` is not None and not positive and finite, or a numeric
            ``noise_frac_cal`` holds a negative or non-finite value. NaN fails the
            negated comparisons, so it is rejected as well.
        TypeError
            If an array ``noise_frac_cal`` holds Distributions.
        """
        if self.scale not in ("model", "observed"):
            raise ParameterError(f"scale must be 'model' or 'observed', got {self.scale!r}")
        dof = self.student_t_dof
        if dof is not None and not (math.isfinite(float(dof)) and float(dof) > 0):
            msg = f"student_t_dof must be None or positive and finite, got {dof}"
            raise ValueError(msg)
        # Check if noise_frac_cal is an array with object dtype
        if isinstance(self.noise_frac_cal, jnp.ndarray) and self.noise_frac_cal.dtype == object:
            # Check if any element is a Distribution
            for elem in self.noise_frac_cal.flat:
                if isinstance(elem, Distribution):
                    msg = (
                        "per-band free floor (array of Distributions) is out of scope "
                        "only scalar or array of numeric values are supported"
                    )
                    raise TypeError(msg)
        if not isinstance(self.noise_frac_cal, Distribution):
            floor_values = np.asarray(self.noise_frac_cal, dtype=float)
            if not np.all(np.isfinite(floor_values) & (floor_values >= 0.0)):
                msg = f"noise_frac_cal must be finite and non-negative, got {self.noise_frac_cal}"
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
        """Validate that array noise_frac_cal matches the number of filters.

        Parameters
        ----------
        n_filters : int
            Expected number of filters.

        Raises
        ------
        ParameterError
            If noise_frac_cal is an array whose length is not ``n_bands``.
        """
        floor = self.per_band_floor
        if floor is not None and floor.shape[0] != n_filters:
            msg = (
                f"noise_frac_cal per-band array has length {floor.shape[0]} but the "
                f"observation has n_bands={n_filters}: got {floor.shape[0]}, expected {n_filters}"
            )
            raise ParameterError(msg)

    @property
    def per_band_floor(self) -> jnp.ndarray | None:
        """The per-band floor array [dimensionless], or ``None`` for a scalar or free floor."""
        floor = self.noise_frac_cal
        if isinstance(floor, Distribution) or np.ndim(floor) == 0:
            return None
        return jnp.asarray(self.noise_frac_cal, dtype=float)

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

        if isinstance(self.noise_frac_cal, Distribution):
            params["noise_frac_cal"] = self.noise_frac_cal
        elif isinstance(self.noise_frac_cal, jnp.ndarray):
            # Array floors are fixed, not added as parameters
            pass
        elif self.noise_frac_cal > 0:
            params["noise_frac_cal"] = Fixed(self.noise_frac_cal)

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
        if isinstance(self.noise_frac_cal, Distribution):
            parts.append(f"cal floor={self.noise_frac_cal!r} (free)")
        elif isinstance(self.noise_frac_cal, jnp.ndarray):
            parts.append(f"cal floor=per-band array len={len(self.noise_frac_cal)} (fixed)")
        elif self.noise_frac_cal > 0:
            parts.append(f"cal floor={self.noise_frac_cal:.3f} (fixed)")
        if self.student_t_dof is not None:
            parts.append(f"Student-t dof={self.student_t_dof}")
        return ", ".join(parts) if parts else "Gaussian (default)"


def marginal_zero_points(model):
    """The model's marginalized :class:`~tengri.ZeroPoints`, or ``None``."""
    photometry = getattr(getattr(model, "observation", None), "photometry", None)
    zero_points = getattr(photometry, "calibration", None)
    return zero_points if zero_points is not None and zero_points.marginalize else None


def observation_noise(model) -> NoiseModel | None:
    """The ``NoiseModel`` an ``SEDModel``'s observation is scored with, or ``None``.

    Marginalized photometric zero points (:class:`~tengri.ZeroPoints`) are a per-band floor
    of the model flux, so they are returned as one, beside the observation's own Student-t
    degrees of freedom.
    """
    observation = getattr(model, "observation", None)
    noise = getattr(observation, "noise", None)
    noise = noise if isinstance(noise, NoiseModel) else None
    zero_points = marginal_zero_points(model)
    if zero_points is None:
        return noise
    return NoiseModel(
        noise_frac_cal=jnp.asarray(
            zero_points.band_sigmas(model.observation.photometry.n_filters)
        ),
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
            f"{path} does not score a per-band noise_frac_cal array (NoiseModel "
            "noise_frac_cal=array, parameter-free) or ZeroPoints(marginalize=True); use a "
            "scalar floor, sampled zero points or the scorer path"
        )
        raise ParameterError(msg)
    if noise.scale != "model":
        msg = f"{path} does not score NoiseModel(scale={noise.scale!r}); use scale='model'"
        raise ParameterError(msg)


_NOISE_MODEL_CACHE_KEY_POLICY: KeyPolicy = {
    "noise_frac_cal": content("calibration floor affects likelihood normalization"),
    "student_t_dof": content("Student-t degrees of freedom changes the likelihood function"),
    "scale": content("calibration floor scale changes the likelihood function"),
}

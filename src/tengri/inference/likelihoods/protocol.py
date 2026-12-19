# SPDX-License-Identifier: BSD-3-Clause
"""Channel-parameterized :class:`Likelihood` Protocol adapters.

Design rule
-----------
**One class per *math type*, parameterized by which prediction channel
to read.** Don't duplicate the same Gaussian χ² for each observation
type, pin a different ``channel`` string instead.

This module ships four base adapters:

- :class:`GaussianLikelihood`: diagonal Gaussian (the workhorse;
  covers photometry, spectroscopy, line fluxes, spectral indices,
  equivalent widths, anything with diagonal Gaussian errors).
- :class:`StudentTLikelihood`: heavy-tailed alternative for outlier
  tolerance.
- :class:`CensoredLikelihood`: handles upper/lower limits via the
  normal CDF.
- :class:`MultivariateGaussianLikelihood`: correlated noise with a
  pre-inverted covariance matrix.

To add a new observation channel (e.g. ``"line_fluxes"``,
``"indices"``, ``"imaging_fnu_pixel"``, ``"fiber_spec_fnu"``), the
user does NOT need a new class, they instantiate
``GaussianLikelihood(channel="line_fluxes", obs=..., err=...)`` and
compose with :class:`CompositeLikelihood`.

Why not factory functions?
~~~~~~~~~~~~~~~~~~~~~~~~~~
The convenience names :class:`PhotometryLikelihood` and
:class:`SpectroscopyLikelihood` (sister modules) are real subclasses,
not factories, preserves :func:`isinstance` semantics, autocomplete
discoverability, and identifiable :func:`repr`. They each pin
``channel`` to the standard string and inherit :meth:`log_prob`
unchanged.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from dataclasses import KW_ONLY, dataclass

import jax.numpy as jnp
import numpy as np

from tengri._cache_keys import KeyPolicy, content, derive_key, shape
from tengri.inference.likelihoods.gaussian import diag_gaussian_log_prob
from tengri.inference.likelihoods.terms import (
    censored_term,
    correlated_noise_term,
    correlated_term,
    floor_value,
    resolve_floor,
    scored_floor_and_noise,
    student_t_term,
)
from tengri.utils.scale import diag_gaussian_log_normalization

__all__ = [
    "CensoredLikelihood",
    "GaussianLikelihood",
    "MultivariateGaussianLikelihood",
    "StudentTLikelihood",
]


def resolve_channel_data(baked, key, data_slice, data_args):
    """Read a channel's observed data from ``data_args`` at call time.

    The adapters store the arrays they were built with (``baked``), but a
    compiled loss function is shared across Fitters with the same model
    structure (``get_or_build_cached`` in ``jit_engine``). Baked arrays
    become XLA constants, every galaxy after the first would silently be
    fit against the first galaxy's data. Reading through ``data_args``
    keeps the data a traced argument, so one compile serves the whole
    catalog with each galaxy's own data.

    Parameters
    ----------
    baked : ndarray
        The array captured at adapter construction (fallback when the
        caller supplies no ``data_args``, e.g. user-facing ``log_prob``).
    key : str or None
        ``data_args`` entry to read (``"data"``, ``"noise"``,
        ``"line_flux_obs"``, ...). ``None`` → always use ``baked``.
    data_slice : tuple[int, int] or None
        Optional ``(start, stop)`` slice into the ``data_args`` array,
        used by joint phot+spec adapters that each own a segment of the
        concatenated data vector.
    data_args : Mapping or None
        The loss-function data dict, threaded from the call site.

    Returns
    -------
    ndarray
        The call-time array when available, else ``baked``.
    """
    if data_args is None or key is None or key not in data_args:
        return baked
    arr = data_args[key]
    if data_slice is not None:
        arr = arr[data_slice[0] : data_slice[1]]
    return arr


# ─────────────────────────────────────────────────────────────────────
# 1. Diagonal Gaussian, the workhorse
# ─────────────────────────────────────────────────────────────────────


def log_normalization_of(likelihood, data_args=None):
    """Return the constant a likelihood's ``log_prob`` omits, or 0 with a warning (#3427).

    Parameters
    ----------
    likelihood : Likelihood
        Any cohort member or user likelihood.
    data_args : dict, optional
        The traced data bundle the likelihood reads its channels from.

    Returns
    -------
    scalar
        ``log p(d | params) - likelihood.log_prob(...)`` at any parameters, in nats. Zero
        when the class does not implement :meth:`log_normalization`; the evidence then
        omits that class's constant, and a warning says so.
    """
    method = getattr(likelihood, "log_normalization", None)
    if method is None:
        warnings.warn(
            f"{type(likelihood).__name__} has no exact log normalization: log_evidence "
            "omits its constant (#3427).",
            stacklevel=3,
        )
        return 0.0
    return method(data_args)


@dataclass(frozen=True)
class GaussianLikelihood:
    r"""Diagonal Gaussian over any single prediction channel.

    Parameters
    ----------
    obs : ndarray
        Observed values (shape matches the prediction at ``channel``).
    err : ndarray
        1-σ uncertainties.
    channel : str, keyword-only
        Which prediction-dict key to read. Examples: ``"phot_fnu"``,
        ``"spec_fnu"``, ``"line_fluxes"``, ``"indices"``,
        ``"imaging_fnu_pixel"``, ``"fiber_spec_fnu"``.
    sigma_floor : float, keyword-only
        Fractional floor: ``σ_total² = err² + (sigma_floor·obs)²``.
    name : str, keyword-only
        Diagnostic identifier.

    Notes
    -----
    **JIT-compatible**: yes, pure JAX via
    :func:`diag_gaussian_log_prob`.
    """

    obs: jnp.ndarray
    err: jnp.ndarray
    _: KW_ONLY
    channel: str = "phot_fnu"
    sigma_floor: float = 0.0
    name: str = "gaussian"
    obs_key: str | None = None
    err_key: str | None = None
    presence_key: str | None = None
    data_slice: tuple[int, int] | None = None

    def log_prob(
        self,
        prediction: Mapping[str, jnp.ndarray],
        params: Mapping[str, jnp.ndarray] | None = None,
        data_args: Mapping[str, jnp.ndarray] | None = None,
    ) -> jnp.ndarray:
        del params
        obs = resolve_channel_data(self.obs, self.obs_key, self.data_slice, data_args)
        err = resolve_channel_data(self.err, self.err_key, self.data_slice, data_args)
        # Presence mask for heterogeneous catalogs: absent bands contribute 0 to χ²
        presence = None
        if (
            data_args is not None
            and self.presence_key is not None
            and self.presence_key in data_args
        ):
            presence = data_args[self.presence_key]
            if self.data_slice is not None:
                presence = presence[self.data_slice[0] : self.data_slice[1]]
        return diag_gaussian_log_prob(
            prediction[self.channel], obs, err, sigma_floor=self.sigma_floor, presence=presence
        )

    def log_normalization(self, data_args: Mapping[str, jnp.ndarray] | None = None):
        """Return ``-sum_present log sigma_eff - (n_present/2) log 2 pi`` (#3427).

        The fractional floor is a fixed float, so this depends on the data only. Absent
        bands (presence 0) count in neither term.
        """
        obs = resolve_channel_data(self.obs, self.obs_key, self.data_slice, data_args)
        err = resolve_channel_data(self.err, self.err_key, self.data_slice, data_args)
        presence = None
        if (
            data_args is not None
            and self.presence_key is not None
            and self.presence_key in data_args
        ):
            presence = data_args[self.presence_key]
            if self.data_slice is not None:
                presence = presence[self.data_slice[0] : self.data_slice[1]]
        sigma_eff = jnp.hypot(err, self.sigma_floor * obs)
        return diag_gaussian_log_normalization(sigma_eff, presence)

    def declared_parameters(self):
        return []

    def cache_key(self) -> tuple:
        """Return a hashable cache key: ``obs``/``err`` by shape, the rest by content.

        Returns
        -------
        tuple
            Derived from :data:`_GAUSSIAN_LIKELIHOOD_CACHE_KEY_POLICY`.

        Notes
        -----
        ``obs``/``err`` are per-galaxy DATA (identical, for the auto-built case,
        to ``Fitter.data``/``Fitter.noise``): keying them by content would leak
        data values into ``Fitter._engine_cache_key()``, which must depend only
        on data SHAPE (#2163 E.5). Every other field is configuration that
        genuinely changes the likelihood function.
        """
        return derive_key(self, _GAUSSIAN_LIKELIHOOD_CACHE_KEY_POLICY)


_GAUSSIAN_LIKELIHOOD_CACHE_KEY_POLICY: KeyPolicy = {
    "obs": shape("per-galaxy data; program shape depends on length, not values"),
    "err": shape("per-galaxy data; program shape depends on length, not values"),
    "channel": content("which prediction-dict key to read determines the graph"),
    "sigma_floor": content("fractional systematic floor changes the likelihood"),
    "name": content("diagnostic identifier, cheap and harmless to key"),
    "obs_key": content("data_args routing key changes which traced input is read"),
    "err_key": content("data_args routing key changes which traced input is read"),
    "presence_key": content("presence-masking routing key changes the likelihood"),
    "data_slice": content("channel slice changes which part of the traced input is read"),
}


def _channel_norm(name, data, **noise_fields):
    """The constant a channel of :mod:`tengri.inference.channels` omits, for these arrays.

    The shipped likelihood classes keep a ``log_normalization`` method for the composite and
    the user-likelihood path; the constant itself lives once, in the channel's ``log_norm``.
    """
    from tengri.inference.channels import NoiseSpec, channel_keys

    return channel_keys()[name].log_norm(data, NoiseSpec(**noise_fields))


# ─────────────────────────────────────────────────────────────────────
# 2. Student-t, heavy-tailed
# ─────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class StudentTLikelihood:
    r"""Student-t over any single prediction channel.

    Use when outliers (cosmic rays, unmodeled features, calibration
    glitches) would over-weight a Gaussian fit.

    Parameters
    ----------
    obs, err : ndarray
        Same as :class:`GaussianLikelihood`.
    dof : float, keyword-only
        Degrees of freedom. Heavy-tailed values: 2 (Alsing+2022),
        4 (moderate). ``None`` recovers Gaussian.
    f_cal : float, keyword-only
        Fractional calibration uncertainty added in quadrature to
        ``err`` before evaluating the t-density.
    channel : str, keyword-only
        Which prediction-dict key to read.

    Notes
    -----
    **JIT-compatible**: yes, wraps
    :func:`tengri.observation.noise.variable_noise_hamiltonian`
    (sign-flipped: that function returns *energy*, this returns
    log-probability).

    References
    ----------
    .. [1] Hogg, D. W., Bovy, J., & Lang, D. (2010).
           "Data analysis recipes. I. Fitting a model to data."
           arXiv:1008.4686
           ADS: 2010arXiv1008.4686H
           https://doi.org/10.48550/arXiv.1008.4686
    """

    obs: jnp.ndarray
    err: jnp.ndarray
    _: KW_ONLY
    dof: float | None = None
    f_cal: float = 0.0
    f_cal_param: str | None = None
    channel: str = "phot_fnu"
    name: str = "student_t"
    obs_key: str | None = None
    err_key: str | None = None
    data_slice: tuple[int, int] | None = None
    f_cal_array: jnp.ndarray | None = None
    floor_scale: str = "model"

    def log_prob(
        self,
        prediction: Mapping[str, jnp.ndarray],
        params: Mapping[str, jnp.ndarray] | None = None,
        data_args: Mapping[str, jnp.ndarray] | None = None,
    ) -> jnp.ndarray:
        # When ``f_cal_param`` is set, the calibration uncertainty is a
        # free parameter the inference engine fits, read it from the
        # params dict each call. Otherwise fall back to the static
        # ``f_cal`` constant; a per-band array (``f_cal_array``) wins.
        f_cal = resolve_floor(params, self.f_cal_param, self.f_cal, per_band=self.f_cal_array)
        obs = resolve_channel_data(self.obs, self.obs_key, self.data_slice, data_args)
        err = resolve_channel_data(self.err, self.err_key, self.data_slice, data_args)
        err, f_cal = scored_floor_and_noise(obs, err, f_cal, self.floor_scale)
        return student_t_term(prediction[self.channel], obs, err, f_cal, self.dof)

    def declared_parameters(self):
        return []

    def cache_key(self) -> tuple:
        """Return a hashable cache key: ``obs``/``err`` by shape, the rest by content.

        See :meth:`GaussianLikelihood.cache_key` for the rationale.
        """
        return derive_key(self, _STUDENT_T_LIKELIHOOD_CACHE_KEY_POLICY)

    def log_normalization(self, data_args: Mapping[str, jnp.ndarray] | None = None):
        """Return ``-(n/2) log 2 pi``, the constant :meth:`log_prob` omits (#3427).

        The energy already carries ``sum log sigma_eff`` (a free calibration floor
        included) and, for Student-t, the ``lgamma`` term (#2525), so only the ``2 pi``
        constant is missing.
        """
        obs = resolve_channel_data(self.obs, self.obs_key, self.data_slice, data_args)
        err = resolve_channel_data(self.err, self.err_key, self.data_slice, data_args)
        photometry = self.channel == "phot_fnu"
        return _channel_norm(
            "photometry" if photometry else "spectrum",
            {"data": obs, "noise": err},
            data_type="photometry" if photometry else "spectroscopy",
            student_t=True,
        )


_STUDENT_T_LIKELIHOOD_CACHE_KEY_POLICY: KeyPolicy = {
    "obs": shape("per-galaxy data; program shape depends on length, not values"),
    "err": shape("per-galaxy data; program shape depends on length, not values"),
    "dof": content("degrees of freedom changes the likelihood's tail weight"),
    "f_cal": content("fractional calibration uncertainty is baked into the likelihood"),
    "f_cal_param": content("routing to a free f_cal parameter changes the graph"),
    "f_cal_array": content("per-band calibration floor is baked into the likelihood"),
    "floor_scale": content("model or observed flux changes the floored uncertainty"),
    "channel": content("which prediction-dict key to read determines the graph"),
    "name": content("diagnostic identifier, cheap and harmless to key"),
    "obs_key": content("data_args routing key changes which traced input is read"),
    "err_key": content("data_args routing key changes which traced input is read"),
    "data_slice": content("channel slice changes which part of the traced input is read"),
}


# ─────────────────────────────────────────────────────────────────────
# 3. Censored, upper / lower limits
# ─────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class CensoredLikelihood:
    r"""Diagonal Gaussian + per-point CDF for upper / lower limits.

    Parameters
    ----------
    obs, err : ndarray
        Observed values and 1-σ uncertainties. For censored points,
        ``obs`` carries the limit value.
    mask : ndarray, dtype int
        Per-point flag: ``0`` = detected (Gaussian),
        ``1`` = upper limit (CDF), ``-1`` = lower limit (CDF).
    f_cal : float, keyword-only
        Fractional calibration uncertainty for detected points only.
    dof : float | None, keyword-only
        If set, detected points use a Student-t instead of a Gaussian.
    channel : str, keyword-only
        Which prediction-dict key to read.
    model_sigma_frac : ndarray, float or None, keyword-only
        Fractional 1-sigma model error per point [dimensionless]; see
        :func:`tengri.observation.noise.censored_neg_log_likelihood`. ``None``
        (default) treats the model as exact.
    model_sigma_frac_key : str or None, keyword-only
        ``data_args`` entry to read ``model_sigma_frac`` from at call time.

    Notes
    -----
    **JIT-compatible**: yes, wraps
    :func:`tengri.observation.noise.censored_neg_log_likelihood`
    (sign-flipped).
    """

    obs: jnp.ndarray
    err: jnp.ndarray
    mask: jnp.ndarray
    _: KW_ONLY
    f_cal: float = 0.0
    f_cal_param: str | None = None
    dof: float | None = None
    channel: str = "phot_fnu"
    name: str = "censored"
    obs_key: str | None = None
    err_key: str | None = None
    mask_key: str | None = None
    data_slice: tuple[int, int] | None = None
    model_sigma_frac: jnp.ndarray | float | None = None
    model_sigma_frac_key: str | None = None
    f_cal_array: jnp.ndarray | None = None
    floor_scale: str = "model"

    def log_prob(
        self,
        prediction: Mapping[str, jnp.ndarray],
        params: Mapping[str, jnp.ndarray] | None = None,
        data_args: Mapping[str, jnp.ndarray] | None = None,
    ) -> jnp.ndarray:
        f_cal = resolve_floor(params, self.f_cal_param, self.f_cal, per_band=self.f_cal_array)
        obs = resolve_channel_data(self.obs, self.obs_key, self.data_slice, data_args)
        err = resolve_channel_data(self.err, self.err_key, self.data_slice, data_args)
        mask = resolve_channel_data(self.mask, self.mask_key, self.data_slice, data_args)
        err, f_cal = scored_floor_and_noise(obs, err, f_cal, self.floor_scale, detected=mask == 0)
        return censored_term(
            prediction[self.channel],
            obs,
            err,
            mask,
            f_cal,
            self.dof,
            resolve_channel_data(
                self.model_sigma_frac, self.model_sigma_frac_key, self.data_slice, data_args
            ),
        )

    def declared_parameters(self):
        return []

    def cache_key(self) -> tuple:
        """Return a hashable cache key: ``obs``/``err``/``mask`` by shape, the rest by content.

        See :meth:`GaussianLikelihood.cache_key` for the rationale. ``mask``
        is shape-only for the same reason as ``obs``/``err``: the per-point
        censoring FLAGS are per-galaxy data (``Fitter.data_mask``'s own
        PRESENCE, not its values, is what selects this likelihood class at
        all -- see ``ENGINE_POLICY['data_mask']``).
        """
        return derive_key(self, _CENSORED_LIKELIHOOD_CACHE_KEY_POLICY)

    def log_normalization(self, data_args: Mapping[str, jnp.ndarray] | None = None):
        """Return the constant :meth:`log_prob` omits, from the detected bands (#3427).

        Upper and lower limits are normalized CDFs already. Each detected band carries
        ``-(1/2) log 2 pi``, and for Student-t detections the per-point ``lgamma`` term,
        which :func:`~tengri.observation.noise.censored_neg_log_likelihood` leaves out.
        """
        mask = resolve_channel_data(self.mask, self.mask_key, self.data_slice, data_args)
        return _channel_norm("censoring", {"data_mask": mask}, dof=self.dof)


_CENSORED_LIKELIHOOD_CACHE_KEY_POLICY: KeyPolicy = {
    "obs": shape("per-galaxy data; program shape depends on length, not values"),
    "err": shape("per-galaxy data; program shape depends on length, not values"),
    "mask": shape("per-galaxy censoring flags; PRESENCE (not values) selects this class"),
    "f_cal": content("fractional calibration uncertainty is baked into the likelihood"),
    "f_cal_param": content("routing to a free f_cal parameter changes the graph"),
    "f_cal_array": content("per-band calibration floor is baked into the likelihood"),
    "floor_scale": content("model or observed flux changes the floored uncertainty"),
    "dof": content("Student-t vs Gaussian for detected points changes the likelihood"),
    "channel": content("which prediction-dict key to read determines the graph"),
    "name": content("diagnostic identifier, cheap and harmless to key"),
    "obs_key": content("data_args routing key changes which traced input is read"),
    "err_key": content("data_args routing key changes which traced input is read"),
    "mask_key": content("data_args routing key changes which traced input is read"),
    "data_slice": content("channel slice changes which part of the traced input is read"),
    "model_sigma_frac": content(
        "fractional model error baked as a constant when no key routes it: its VALUES change "
        "the traced program, and a float is not array-like, so shape mode cannot key it. "
        "Per-galaxy values arrive through model_sigma_frac_key, where they do not key the program"
    ),
    "model_sigma_frac_key": content(
        "data_args routing key: whether the model error is wired in at all changes the graph"
    ),
}


# ─────────────────────────────────────────────────────────────────────
# 4. Multivariate Gaussian, correlated noise
# ─────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class MultivariateGaussianLikelihood:
    r"""Correlated Gaussian via a pre-inverted covariance matrix.

    Parameters
    ----------
    obs : ndarray, shape (n,)
        Observed values.
    cov_inv : ndarray, shape (n, n)
        Inverse of the noise covariance matrix. Pre-inverted at
        construction so :meth:`log_prob` is a single matrix-vector
        product per call.
    channel : str, keyword-only
        Which prediction-dict key to read.

    Notes
    -----
    **JIT-compatible**: yes, pure JAX.

    Drops the normalization constant
    :math:`-\tfrac{1}{2}\log\det(2\pi\Sigma)`. Add it back if you need
    a true log-evidence.

    For a GP-correlated spectrum, build ``cov_inv`` via the existing
    :func:`tengri.observation.noise.gp_noise_covariance` helper and
    invert once before construction.
    """

    obs: jnp.ndarray
    cov_inv: jnp.ndarray | None = None
    _: KW_ONLY
    chol_data: jnp.ndarray | None = None
    chol_offsets: tuple[int, ...] | None = None
    chol_key: str | None = None
    channel: str = "spec_fnu"
    name: str = "mvn_gaussian"
    obs_key: str | None = None
    presence_key: str | None = None
    data_slice: tuple[int, int] | None = None
    student_t: bool = False
    dof: float | None = None
    f_cal_param: str | None = None

    def log_prob(
        self,
        prediction: Mapping[str, jnp.ndarray],
        params: Mapping[str, jnp.ndarray] | None = None,
        data_args: Mapping[str, jnp.ndarray] | None = None,
    ) -> jnp.ndarray:
        """Return ``-0.5 diff^T C^-1 diff``, evaluated through the banded factor when given.

        With ``chol_data`` the quadratic form is ``-0.5 |L^-1 diff|^2`` for the lower
        factor ``L`` of the covariance, so the dense inverse is never formed.
        """
        obs = resolve_channel_data(self.obs, self.obs_key, self.data_slice, data_args)
        presence = None
        if (
            data_args is not None
            and self.presence_key is not None
            and self.presence_key in data_args
        ):
            presence = data_args[self.presence_key]
            if self.data_slice is not None:
                presence = presence[self.data_slice[0] : self.data_slice[1]]
        chol = None
        if self.chol_data is not None:
            chol = resolve_channel_data(self.chol_data, self.chol_key, None, data_args)
        if self.student_t:
            f_cal = floor_value(params, self.f_cal_param)
            return correlated_noise_term(
                prediction[self.channel],
                obs,
                cov_inv=self.cov_inv,
                chol_data=chol,
                chol_offsets=self.chol_offsets,
                f_cal=f_cal,
                dof=self.dof,
            )
        return correlated_term(
            prediction[self.channel], obs, self.cov_inv, chol, self.chol_offsets, presence
        )

    def declared_parameters(self):
        return []

    def cache_key(self) -> tuple:
        """Return a hashable cache key: ``obs`` by shape, the rest by content.

        ``cov_inv`` is content, not shape: unlike ``obs``, it is built once
        from ``Observation.spectroscopy.covariance`` -- a per-MODEL, not
        per-galaxy, structural input -- so keying it by content is safe
        (over-keying, at worst) and correct if a future caller ever DOES
        vary it per Fitter.
        """
        return derive_key(self, _MULTIVARIATE_GAUSSIAN_LIKELIHOOD_CACHE_KEY_POLICY)

    def log_normalization(self, data_args: Mapping[str, jnp.ndarray] | None = None):
        """Return ``-(1/2) log det C - (n/2) log 2 pi`` (#3427).

        The determinant comes from the banded Cholesky factor when one is given (twice
        the sum of the log of its diagonal), otherwise from the dense inverse. The
        covariance is per model, so this does not depend on the parameters. The correlated
        floor and Student-t variants return their normalization inside ``log_prob``.
        """
        if self.student_t:
            return 0.0
        obs = resolve_channel_data(self.obs, self.obs_key, self.data_slice, data_args)
        if self.chol_data is None:
            return _channel_norm(
                "spectrum",
                {"data": obs, "spec_cov_inv": self.cov_inv},
                data_type="spectroscopy",
                covariance="dense",
            )
        chol = resolve_channel_data(self.chol_data, self.chol_key, None, data_args)
        return _channel_norm(
            "spectrum",
            {"data": obs, "spec_chol_data": chol},
            data_type="spectroscopy",
            covariance="banded",
            chol_offsets=tuple(int(k) for k in np.asarray(self.chol_offsets)),
        )


_MULTIVARIATE_GAUSSIAN_LIKELIHOOD_CACHE_KEY_POLICY: KeyPolicy = {
    "obs": shape("per-galaxy data; program shape depends on length, not values"),
    "cov_inv": content(
        "the noise covariance basis; a per-model structural input, not per-galaxy data"
    ),
    "chol_data": shape("banded factor bands; only their shape fixes the program"),
    "chol_offsets": content("diagonal offsets of the factor are static program structure"),
    "chol_key": content("data_args routing key changes which traced input is read"),
    "student_t": content("heavy-tailed scoring changes the likelihood"),
    "dof": content("degrees of freedom changes the tail weight"),
    "f_cal_param": content("routing to a free calibration floor changes the graph"),
    "channel": content("which prediction-dict key to read determines the graph"),
    "name": content("diagnostic identifier, cheap and harmless to key"),
    "obs_key": content("data_args routing key changes which traced input is read"),
    "presence_key": content("presence-masking routing key changes the likelihood"),
    "data_slice": content("channel slice changes which part of the traced input is read"),
}

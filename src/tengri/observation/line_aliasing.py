# SPDX-License-Identifier: BSD-3-Clause
"""Aliasing of emission lines under point resampling (#3693).

When a spectrum is resampled by POINT sampling, the model is interpolated at
each pixel center instead of being integrated over the pixel. An emission line
narrower than one pixel is then mis-measured: the sampled peak and the
integrated line flux are wrong (up to about 1.2 % of the line flux when the
line's effective sigma is comparable to the pixel width).

This module holds the pure, host-side test that decides whether the narrowest
rendered emission line is unresolved by the pixel grid, and the message naming
the flux-conserving alternative. The call site
(``SEDModel._warn_if_point_resampling_aliases_lines``) emits it once at model
build.

The 1.2 % scale is the worst measured case of #3693 (an H-gamma line of 30 km/s
width on 1 A pixels, point sampling against the pixel integral).
"""

from __future__ import annotations

import math

__all__ = ["point_resampling_alias_warning"]


def point_resampling_alias_warning(
    pixel_width_kms: float,
    sigma_line_kms: float,
    sigma_instrument_kms: float,
    sigma_v_kms: float = 0.0,
) -> str | None:
    """Return a warning when point resampling aliases the narrowest line, else None.

    The narrowest rendered emission line is unresolved by the pixel when its
    effective sigma -- line width, instrument kernel and stellar velocity
    dispersion added in quadrature -- is below one pixel width. In that case
    point sampling (interpolation at pixel centers) mis-measures the line flux
    by up to about 1.2 %; the flux-conserving option integrates the model over
    each pixel instead.

    Parameters
    ----------
    pixel_width_kms : float
        Smallest pixel width on the observed wavelength grid [km/s].
    sigma_line_kms : float
        Lowest width the rendered line can take [km/s]: a Fixed
        ``eline_sigma_kms`` value, or the lower bound of its prior.
    sigma_instrument_kms : float
        Instrument Gaussian sigma [km/s], ``c / (2.3548 * R)`` using the
        largest resolving power (the narrowest kernel). Zero when no instrument
        kernel applies (for example a banded ``resolution_matrix``).
    sigma_v_kms : float, optional
        Lower bound of the stellar ``sigma_v_kms`` [km/s]; zero when the model
        has no such parameter.

    Returns
    -------
    str or None
        The advisory message when the line is unresolved, else ``None``. The
        message names
        :func:`Spectroscopy(resample='conserving') <tengri.observation.spectroscopy.Spectroscopy>`.

    Notes
    -----
    Pure and host-side: only NumPy/scalar arithmetic, no JAX tracers, safe to
    call with static build-time values. Never invoked inside a JIT trace.

    JIT note
    --------
    Host-side and static: this runs once at model build on concrete values and
    is never traced, so it cannot leak tracers or force recompilation.

    References
    ----------
    .. [#3693] Issue #3693: point resampling aliases lines narrower than a pixel;
               the fix names ``resample='conserving'`` and quotes the ~1.2 %
               flux-error scale.
    """
    sigma_eff = math.sqrt(
        float(sigma_line_kms) ** 2 + float(sigma_instrument_kms) ** 2 + float(sigma_v_kms) ** 2
    )
    if sigma_eff >= float(pixel_width_kms):
        return None
    sig = sigma_eff
    pix = float(pixel_width_kms)
    return (
        "Point resampling samples this spectrum at pixel centers, and its narrowest emission "
        f"line (effective sigma {sig:.0f} km/s) is narrower than one pixel ({pix:.0f} km/s). "
        "The sampled line flux is then wrong by up to about 1.2% (#3693). "
        "Use Spectroscopy(resample='conserving') to integrate the model over each pixel."
    )

# SPDX-License-Identifier: BSD-3-Clause
"""Silicate transmission of mid-infrared lines.

The extinction ratio k(lambda) / k(9.7 um) of the Gordon et al. (2023) Milky Way curve
turns one silicate optical depth at 9.7 um into the optical depth at the wavelength of
each H2 rotational line.
"""

from __future__ import annotations

import jax.numpy as jnp

from tengri.config.exceptions import ConfigError
from tengri.utils.host_array import device_table, host_array

#: k(lambda) / k(9.7 um) of ``dust_extinction`` ``G23(Rv=3.1)`` at the H2 S(0) ... S(7)
#: rest wavelengths 28.21884, 17.03485, 12.27861, 9.66491, 8.02504, 6.90951, 6.10856
#: and 5.51118 um [dimensionless].
H2_K_RATIO = host_array(
    [
        0.37807679,
        0.47628174,
        0.42790521,
        0.99283121,
        0.36683445,
        0.30565030,
        0.31147052,
        0.32413171,
    ]
)

#: Below t = 1e-3 the mixed form uses its series; the neglected term is t**2 / 24 in
#: natural-log units, 1.8e-8 in log10.
_SERIES_BELOW = 1e-3

GEOMETRIES = ("screen", "mixed")


def silicate_log_transmission(tau_si, k_ratio, geometry: str):
    r"""Return log10 of the fraction of a line transmitted through silicate dust.

    Parameters
    ----------
    tau_si : array_like
        Silicate optical depth at 9.7 µm [dimensionless]. Broadcasts against ``k_ratio``.
    k_ratio : array_like
        Extinction at the line wavelength relative to 9.7 µm, k(λ) / k(9.7 µm)
        [dimensionless]; ``H2_K_RATIO`` for H2 S(0) to S(7).
    geometry : {"screen", "mixed"}
        ``"screen"``: dust in front of the emitter. ``"mixed"``: emitters and dust
        spread uniformly through the same volume.

    Returns
    -------
    ndarray
        log10 of the transmitted fraction [dimensionless], 0 for no dust.

    Raises
    ------
    ConfigError
        If ``geometry`` is not ``"screen"`` or ``"mixed"``.

    Notes
    -----
    **JIT-compatible**: yes, and differentiable in ``tau_si``; ``geometry`` is static.

    With :math:`t = k_{\rm ratio}\,\tau_{\rm Si}`,

    .. math::

        \log_{10} T_{\rm screen} = -t / \ln 10, \qquad
        \log_{10} T_{\rm mixed} = \log_{10}\frac{1 - e^{-t}}{t}.

    Below :math:`t = 10^{-3}` the mixed form is replaced by its series,
    :math:`-t / (2 \ln 10)`, so that the value is exact and the gradient finite at
    :math:`t = 0`.

    ``H2_K_RATIO`` is repackaged from the Gordon et al. (2023) curve [1]_.

    References
    ----------
    .. [1] K. D. Gordon, G. C. Clayton, M. Decleir, E. L. Fitzpatrick, D. Massa,
       K. A. Misselt, and E. J. Tollerud, "One Relation for All Wavelengths: The
       Far-ultraviolet to Mid-infrared Milky Way Spectroscopic R(V)-dependent Dust
       Extinction Relationship," ApJ, 950, 86 (2023).
       https://doi.org/10.3847/1538-4357/accb59
    """
    if geometry not in GEOMETRIES:
        raise ConfigError(
            f"Unknown silicate geometry {geometry!r}. Valid geometries: "
            + ", ".join(repr(g) for g in GEOMETRIES)
            + "."
        )
    t = device_table(k_ratio) * jnp.asarray(tau_si)
    if geometry == "screen":
        return -t / jnp.log(10.0)
    small = t < _SERIES_BELOW
    # The unselected branch is 0/0 at t = 0, which poisons the gradient unless its
    # argument is also replaced.
    t_safe = jnp.where(small, 1.0, t)
    exact = jnp.log10(-jnp.expm1(-t_safe) / t_safe)
    return jnp.where(small, -t / (2.0 * jnp.log(10.0)), exact)

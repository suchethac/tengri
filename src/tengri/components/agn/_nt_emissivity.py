# SPDX-License-Identifier: BSD-3-Clause
"""Relativistic thin-disc (Novikov-Thorne / Page-Thorne 1974) radial emissivity.

The Kubota & Done (2018) disc, and the QSOSED/RELQSO code that defines it, take the
disc surface temperature from the Page & Thorne (1974) flux of a thin, radiatively
efficient disc around a Kerr black hole of spin ``a`` (Page & Thorne 1974, ApJ 191,
499, Eq. 15n; Novikov & Thorne 1973; Krolik 1999, *Active Galactic Nuclei*, Sec 7.2)::

    sigma T^4(r) = 3 G M Mdot / (8 pi r^3) * Rt(r),          Rt = C / B

    B  = 1 - 3/r + 2 a r^(-3/2)
    C1 = 1 - sqrt(r_isco/r) - 3a/(2 sqrt(r)) ln(sqrt(r/r_isco))
    C2 = sum_{i=1..3}  3 (y_i - a)^2 / (y y_i (y_i - y_j)(y_i - y_k))
                       * ln[(y - y_i) / (y_isco - y_i)]
    C  = C1 - C2,    y = sqrt(r),  y_isco = sqrt(r_isco)        (r in units of R_g)

where ``y_1, y_2, y_3`` are the three roots of ``y^3 - 3 y + 2 a = 0``,
``y_1 = 2 cos[(arccos a - pi)/3]``, ``y_2 = 2 cos[(arccos a + pi)/3]``,
``y_3 = -2 cos(arccos(a)/3)``. This is the ``NTpars`` routine of the public RELQSO
source. ``Rt`` vanishes at the ISCO (zero torque) and tends to 1 far out, where it
reduces to the Newtonian ``3 G M Mdot / 8 pi sigma r^3``.

Two checks pin it (``tests/physics/gradients/test_kubota_nt_emissivity.py``):

* the energy radiated to infinity, ``int 4 pi r E(r) F dr`` with ``E`` the specific
  energy of the circular orbit, equals ``eta(a) Mdot c^2`` (a=0: 0.0572, a=0.998: 0.321);
* the dissipation in the *disc frame*, ``int 4 pi r F dr`` (the quantity K&D 2018 Eq. 2
  and RELQSO use to define ``R_hot``), is ``1.019 eta Mdot c^2`` at a=0.

The dissipation integral that defines ``R_hot`` has no closed form for ``a != 0`` in
these variables, so :func:`nt_h` evaluates it by a fixed 128-node Gauss-Legendre rule in
``ln r``: smooth, deterministic, differentiable in ``a`` by automatic differentiation.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from tengri.utils.host_array import device_table

#: Highest spin the tengri disc accepts (``agn_a_spin`` is clipped to [0, 0.998]).
A_MAX = 0.998

#: Smallest spin used inside :func:`nt_rt`. At exactly ``a = 0`` the root ``y_2`` is 0 and
#: the ``(y_2 - a)^2 / y_2`` term is 0/0; in floating point it is a 1e-16 residue whose
#: derivative is wrong. The term is O(a), so the floor moves ``Rt`` by < 1e-8.
_A_FLOOR = 1.0e-9

_GL_T, _GL_W = np.polynomial.legendre.leggauss(128)

#: Upper limit of the ``R_hot`` bracket, in units of ``R_isco``.
X_MAX = 1.0e4


def isco_radius(a_spin):
    r"""Innermost stable circular orbit in units of R_g = GM/c^2.

    Prograde orbits of a Kerr black hole [1]_:

    .. math::

        r_{\rm isco} = 3 + Z_2 - \sqrt{(3 - Z_1)(3 + Z_1 + 2 Z_2)},
        \quad Z_1 = 1 + (1 - a^2)^{1/3}\left[(1 + a)^{1/3} + (1 - a)^{1/3}\right],
        \quad Z_2 = \sqrt{3 a^2 + Z_1^2},

    with ``a`` the dimensionless spin and ``r_isco`` in units of ``R_g = G M / c^2``.

    Parameters
    ----------
    a_spin : float
        Dimensionless spin parameter (0 to 0.998).

    Returns
    -------
    float
        r_isco / R_g.

    Notes
    -----
    **JIT-compatible**: yes, pure ``jnp``; differentiable in ``a`` (see below).

    ``3 - Z_1`` is evaluated as ``q a^2`` with ``q`` finite and positive, so the square root is
    ``a`` times a smooth function and the slope is right at the Schwarzschild limit, where
    ``r_isco`` falls as ``6 - 4 sqrt(2/3) a``.

    References
    ----------
    .. [1] J. M. Bardeen, W. H. Press and S. A. Teukolsky, "Rotating Black Holes: Locally
       Nonrotating Frames, Energy Extraction, and Scalar Synchrotron Radiation," ApJ, 178,
       347 (1972). https://doi.org/10.1086/151796
    """
    # Prograde spin domain 0 <= a <= A_MAX (a physical boundary, not a denominator floor).
    a = jnp.where(a_spin < 0.0, 0.0, jnp.where(a_spin > A_MAX, A_MAX, a_spin))
    u = (1.0 + a) ** (1.0 / 3.0)
    v = (1.0 - a) ** (1.0 / 3.0)
    s = u + v
    z1 = 1.0 + u * v * s
    z2 = jnp.sqrt(3.0 * a**2 + z1**2)
    # ``3 - z1 = q a^2``, from ``u^3 + v^3 = 2`` and ``u^3 - v^3 = 2 a``. The difference itself is
    # round-off for a small spin, and the square root of it has no slope at 0, where the radius
    # falls as ``6 - 3.27 a`` (#4518).
    q = (
        2.0
        * (1.0 + s)
        * (4.0 + 2.0 * s + s**2)
        / (3.0 * (1.0 + u + u**2) * (1.0 + v + v**2) * (u**2 + u * v + v**2))
    )
    return 3.0 + z2 - a * jnp.sqrt(q * (3.0 + z1 + 2.0 * z2))


def nt_rt(x, a_spin):
    r"""Page-Thorne dimensionless flux factor ``Rt(r)`` at ``x = r / r_isco``.

    The flux of a thin, radiatively efficient disc around a Kerr black hole [1]_:

    .. math::

        \sigma T^4(r) = \frac{3 G M \dot M}{8 \pi r^3}\,R_t(r), \qquad R_t = C / B,

    with ``B`` and ``C`` the relativistic correction factors of the module docstring
    (``r`` in units of ``R_g``, ``y = sqrt(r)``). ``Rt = 0`` at ``x = 1`` (zero torque) and
    ``-> 1`` as ``x -> inf``, where the Newtonian ``3 G M Mdot / 8 pi sigma r^3`` is recovered.

    Parameters
    ----------
    x : array_like
        Radius in units of the ISCO radius, ``x >= 1``.
    a_spin : float
        Dimensionless spin, clipped to [0, 0.998].

    Returns
    -------
    ndarray
        ``Rt(x)``, floored at 0 (rounding next to the ISCO can leave a -1e-17 residue).

    Notes
    -----
    **JIT-compatible**: yes, pure ``jnp``; differentiable in ``x`` and ``a``
    (spin floored at ``1e-9`` so the ``y_2 = 0`` root of ``a = 0`` stays finite).

    References
    ----------
    .. [1] D. N. Page and K. S. Thorne, "Disk-Accretion onto a Black Hole. Time-Averaged
       Structure of Accretion Disk," ApJ, 191, 499 (1974). https://doi.org/10.1086/152990
    """
    # Below the floor the value is the floor and the slope stays 1: the emissivity is linear in
    # the spin there, and a clip would drop its gradient at a_spin = 0 (#4518).
    a_floored = _A_FLOOR + (a_spin - jax.lax.stop_gradient(a_spin))
    a = jnp.where(a_spin < _A_FLOOR, a_floored, jnp.where(a_spin > A_MAX, A_MAX, a_spin))
    r_isco = isco_radius(a)
    r = x * r_isco
    y = jnp.sqrt(r)
    y_isco = jnp.sqrt(r_isco)
    # The three roots of ``y^3 - 3 y + 2 a = 0`` are ``2 cos((theta - pi)/3)``,
    # ``2 cos((theta + pi)/3)`` and ``-2 cos(theta/3)`` with ``theta = arccos a``; they are
    # written here in ``eps = arcsin a = pi/2 - theta``.
    # The same numbers, but ``y2 = 2 sin(eps/3)`` keeps its relative accuracy as ``a -> 0``: as a
    # cosine of an argument next to ``pi/2`` it is rounding noise in float32 (-8.7e-8 for a true
    # 6.7e-10), and ``1/y2`` in the terms below then amplifies a reverse-mode cotangent past the
    # float32 range (#2767).
    eps_third = jnp.arcsin(a) / 3.0
    y1 = 2.0 * jnp.cos(jnp.pi / 6.0 + eps_third)
    y2 = 2.0 * jnp.sin(eps_third)
    y3 = -2.0 * jnp.cos(jnp.pi / 6.0 - eps_third)

    b = 1.0 - 3.0 / r + 2.0 * a / r**1.5
    c1 = 1.0 - y_isco / y - (3.0 * a / (2.0 * y)) * jnp.log(y / y_isco)

    def _term(ya, yb, yc):
        # ``(ya - a)^2 / ya`` for a root of ``y^3 - 3 y + 2 a = 0``: ``a = (3 ya - ya^3) / 2``
        # gives ``ya - a = -ya (1 - ya^2) / 2``, hence ``ya (1 - ya^2)^2 / 4``. Written this way
        # there is no division by the root ``y2 ~ 2a/3``, which is ~7e-10 at ``a -> 0`` and
        # would multiply a reverse-mode cotangent by ~1e9 (#2767).
        return (
            3.0
            * (0.25 * ya * (1.0 - ya**2) ** 2)
            / (y * (ya - yb) * (ya - yc))
            * jnp.log((y - ya) / (y_isco - ya))
        )

    c2 = _term(y1, y2, y3) + _term(y2, y1, y3) + _term(y3, y1, y2)
    # R_t >= 0 by construction; the gate removes round-off negatives at the ISCO, where it is 0.
    r_t = (c1 - c2) / b
    return jnp.where(r_t > 0.0, r_t, 0.0)


@jax.jit
def _gl_tables():
    """The 128-node rule's nodes and weights on ``[-1, 1]``, one called computation per dtype.

    The ``kubota_done`` graph is traced several times on the tied path; a jitted accessor puts
    the tables into one shared sub-jaxpr instead of a literal per ``nt_h`` call (#3044).
    """
    return device_table(_GL_T), device_table(_GL_W)


def nt_h(log_x, a_spin):
    r"""Normalized hot-flow dissipation ``h(x) = int_1^x x'^-2 Rt(x') dx'``.

    Eq. 2 of Kubota & Done (2018) [1]_,

    .. math::

        L_{\rm diss,hot} = 2\int_{R_{\rm isco}}^{R_{\rm hot}} \sigma T_{\rm NT}^4\,
        2\pi R\,dR = L_0\,h(x_{\rm hot}),

    with ``L_0 = 4 pi R_isco^2 sigma T_in^4``, ``T_in^4 = 3 G M Mdot / (8 pi sigma
    R_isco^3)`` and ``x = R / R_isco``; the integrand carries the ``R dR`` area element
    (``x'^-3 Rt x'``). For ``Rt = 1 - x^-1/2`` (Newtonian, zero torque) ``h = 1/3 - 1/x +
    2/(3 x^{3/2})``; here ``Rt`` is the Page-Thorne factor of :func:`nt_rt` [2]_.

    Parameters
    ----------
    log_x : float
        ``ln(R_hot / R_isco)`` (>= 0).
    a_spin : float
        Dimensionless spin.

    Returns
    -------
    float
        ``h`` by 128-node Gauss-Legendre quadrature in ``ln x`` (integrand
        ``Rt(e^u) e^-u``).

    Notes
    -----
    **JIT-compatible**: yes, pure ``jnp`` with a fixed quadrature rule; differentiable in
    ``log_x`` and ``a_spin`` by automatic differentiation.

    References
    ----------
    .. [1] A. Kubota and C. Done, "A physical model of the broad-band continuum of AGN and
       its implications for the UV/X relation and optical variability," MNRAS, 480, 1247
       (2018). arXiv:1804.00171. https://doi.org/10.1093/mnras/sty1890
    .. [2] D. N. Page and K. S. Thorne, ApJ, 191, 499 (1974).
       https://doi.org/10.1086/152990
    """
    gl_t, gl_w = _gl_tables()
    u = 0.5 * log_x * (gl_t + 1.0)
    g = nt_rt(jnp.exp(u), a_spin) * jnp.exp(-u)
    return 0.5 * log_x * jnp.sum(gl_w * g)


def nt_dh_dlogx(log_x, a_spin):
    """``dh/d ln x = Rt(x) / x``, the exact integrand of :func:`nt_h`."""
    x = jnp.exp(log_x)
    return nt_rt(x, a_spin) / x


#: Fraction of ``h(X_MAX)`` the R_hot target is limited to (keeps the root in the bracket).
H_CEILING_FRACTION = 0.99


def nt_h_ceiling(a_spin):
    """Largest ``h`` the R_hot solve accepts: 0.99 of the disc's total, ``h(X_MAX)``."""
    return H_CEILING_FRACTION * nt_h(jnp.log(X_MAX), a_spin)

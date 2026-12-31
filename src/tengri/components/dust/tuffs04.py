# SPDX-License-Identifier: BSD-3-Clause
"""Tuffs et al. (2004) / Popescu et al. (2011) inclination-dependent attenuation.

Implements the Tuffs et al. (2004) / Popescu et al. (2011) attenuation as
parameterized by Doore et al. (2021): the attenuation ``Delta m_lambda`` [mag]
of a stellar population viewed at inclination ``cos_i`` through a clumpy disk
with face-on B-band optical depth ``tau_b_f``.

The coefficient table (disk, thin-disk and bulge polynomials in ``x = 1 - cos_i``)
is repackaged from Popescu et al. (2011). See
``src/tengri/data/tuffs04/PROVENANCE.md``.

This is a pure function (no component class, no registry entry, no parameters);
a registered dust law that consumes it is a separate step.
"""

from __future__ import annotations

from importlib.resources import files

import jax.numpy as jnp
import numpy as np

from tengri.utils.host_array import device_table, host_array

__all__ = ["tuffs04_delta_m"]

# ── Module-scope constants (host-side numpy, loaded once at import) ──────────

_NPZ_PATH = files("tengri.data.tuffs04") / "tuffs04_coefficients.npz"

with _NPZ_PATH.open("rb") as _npz_file, np.load(_npz_file) as _npz:
    # Stored [tau, band, coeff]; float64 host tables. JAX code reaches them
    # only through device_table (see check_host_tables).
    DISK = host_array(np.asarray(_npz["disk"], dtype=np.float64))
    THIN_DISK = host_array(np.asarray(_npz["thin_disk"], dtype=np.float64))
    BULGE = host_array(np.asarray(_npz["bulge"], dtype=np.float64))
    TAU_B_F = host_array(np.asarray(_npz["tau_b_f"], dtype=np.float64))
    WAVE_AA = host_array(np.asarray(_npz["wave_aa"], dtype=np.float64))

#: Extended face-on B-band optical depth nodes [dimensionless], ascending:
#: the tau = 0 row prepended to the tabulated nodes.
TAU_NODES = host_array(np.concatenate([np.array([0.0]), TAU_B_F]))  # (8,): 0, 0.1, ..., 8
#: Extended wavelength nodes [Angstrom], ascending: the tabulated bands with
#: the appended 50000 A column.
WAVE_NODES = host_array(np.concatenate([WAVE_AA, np.array([50000.0])]))  # (15,)

# ── Popescu et al. (2011) Table E.4 ──────────────────────────────────────────

#: ``c_lambda`` from Popescu et al. (2011) Table E.4, ordered to match
#: :data:`WAVE_AA` (912 ... 22000 A) with the appended 50000 A value last.
#: ``f_lambda = (1 - c_lambda) / F_cal`` with ``F_cal = 0.35``.
_C_LAMBDA = np.array(
    [
        0.427,
        0.484,
        0.527,
        0.545,
        0.628,
        0.676,
        0.739,
        0.794,
        0.892,
        0.932,
        0.962,
        0.984,
        0.991,
        0.994,
        0.999,
    ],
    dtype=np.float64,
)
_F_CAL = 0.35
#: ``f_lambda`` at the 14 band nodes [dimensionless].
_F_LAMBDA = host_array((1.0 - _C_LAMBDA[: WAVE_AA.shape[0]]) / _F_CAL)

#: Grid boundaries [Angstrom] below / above which the attenuation is exactly 0.
_WAVE_MIN = 912.0
_WAVE_MAX = 50000.0
_TAU_MAX = 8.0


def _polyval_horner(coeff: jnp.ndarray, x: float) -> jnp.ndarray:
    """Evaluate sum_j a[..., j] * x**j (j = 0..5) by Horner's method.

    Uses only ``*`` and ``+`` so the gradient is finite at ``x = 0`` (unlike
    ``jnp.power(x, 0)``, whose analytic derivative ``0 * x**-1`` is NaN there).
    """
    result = coeff[..., 5]
    for j in range(4, -1, -1):
        result = result * x + coeff[..., j]
    return result


def tuffs04_delta_m(
    wave_aa: jnp.ndarray,
    tau_b_f: float,
    cos_i: float,
    f_clump: float,
    b_to_d: float,
    *,
    population: str,
) -> jnp.ndarray:
    r"""Inclination-dependent attenuation ``Delta m_lambda`` [mag].

    Parameters
    ----------
    wave_aa : array_like, shape (n_wave,)
        Wavelength grid. [Angstrom]
    tau_b_f : float
        Face-on B-band optical depth. Clamped to [0, 8]. [dimensionless]
    cos_i : float
        Cosine of the inclination, 1 = face-on, 0 = edge-on. [dimensionless]
    f_clump : float
        Clumpiness factor F in [0, 0.61]. Used only for ``population="young"``.
        [dimensionless]
    b_to_d : float
        Bulge-to-disk ratio. Used only for ``population="old"``.
        [dimensionless]
    population : {"young", "old"}
        Stellar population geometry.

    Returns
    -------
    delta_m : ndarray, shape (n_wave,)
        Attenuation ``Delta m_lambda`` [mag]. Zero for ``wave_aa < 912 A`` and
        ``wave_aa > 50000 A``.

    Raises
    ------
    ValueError
        If ``population`` is not ``"young"`` or ``"old"``.

    Notes
    -----
    **JIT-compatible**: yes — all operations are ``jnp`` primitives; no Python
    branching on traced values. ``tau_b_f``, ``cos_i``, ``f_clump`` and
    ``b_to_d`` may be JAX tracers.

    **Gradient-safe**: yes — ``log10`` of the transmission uses the
    double-where pattern so gradients stay finite at the domain edges
    (``f_clump=0.61``, ``cos_i=0``, ``tau_b_f=8``).

    **vmap-compatible**: yes over ``wave_aa``; the scalar parameters broadcast.

    **Approximation**: ionizing photons (``wave_aa < 912 A``) and photons
    longward of 50000 A are not attenuated by this law (``Delta m = 0``), as in
    Doore et al. (2021)'s implementation.

    On the node grid, for each component ``c`` in {disk, thin_disk, bulge}::

        dm_c[tau, band] = sum_{j=0}^{5} a_c[tau, band, j] * (1 - cos_i)**j

    with ``a_c`` the repackaged Popescu et al. (2011) coefficients. The
    transmission is then

    .. math::

        T_{\rm young} = (1 - F f_\lambda)\, 10^{-0.4\,{\rm dm}_{\rm thin\ disk}}

        T_{\rm old}   = r_{\rm disk}\, 10^{-0.4\,{\rm dm}_{\rm disk}}
                      + r_{\rm bulge}\, 10^{-0.4\,{\rm dm}_{\rm bulge}}

        r_{\rm disk}   = 1/(1 + B/D),  r_{\rm bulge} = (B/D)/(1 + B/D)

    and ``Delta m = -2.5 log10(T)``. The node grid is extended with a zero
    ``tau=0`` row and a zero 50000 A column, then interpolated bilinearly in
    ``(tau_b_f, wavelength)`` (both axes linear in the physical value).

    References
    ----------
    .. [1] R. J. Tuffs et al., "Modelling the spectral energy distribution of
       galaxies. III. Attenuation of stellar light in spiral galaxies," A&A,
       419, 821 (2004).
       https://doi.org/10.1051/0004-6361:20035689, arXiv:astro-ph/0401630
    .. [2] C. C. Popescu et al., "Modelling the spectral energy distribution of
       galaxies. V. The dust and PAH emission SEDs of disk galaxies," A&A,
       527, A109 (2011).
       https://doi.org/10.1051/0004-6361/201015217, arXiv:1011.2942
    .. [3] K. Doore et al., "On the impact of inclination-dependent attenuation
       on derived star formation histories: results from disk galaxies in the
       Great Observatories Origins Deep Survey Fields," ApJ, 923, 26 (2021).
       https://doi.org/10.3847/1538-4357/ac25f3, arXiv:2109.05039
    """
    if population not in ("young", "old"):
        raise ValueError(f"population must be 'young' or 'old', got {population!r}")

    wave_aa = jnp.asarray(wave_aa)

    # device copies in this trace's dtype (check_host_tables).
    disk = device_table(DISK)
    thin_disk = device_table(THIN_DISK)
    bulge = device_table(BULGE)
    f_lambda = device_table(_F_LAMBDA)
    tau_nodes = device_table(TAU_NODES)
    wave_nodes = device_table(WAVE_NODES)

    x = 1.0 - cos_i

    # Node-grid Delta m [mag] for each component: (7 tau, 14 band).
    # Evaluated by Horner's method (only * and +) so the gradient stays
    # finite at x = 0, where jnp.power(x, 0) differentiates to 0 * x**-1 = NaN.
    dm_disk = _polyval_horner(disk, x)
    dm_thin = _polyval_horner(thin_disk, x)
    dm_bulge = _polyval_horner(bulge, x)

    if population == "young":
        transmission = (1.0 - f_clump * f_lambda[None, :]) * jnp.power(10.0, -0.4 * dm_thin)
    else:
        r_disk = 1.0 / (1.0 + b_to_d)
        r_bulge = b_to_d / (1.0 + b_to_d)
        transmission = r_disk * jnp.power(10.0, -0.4 * dm_disk) + r_bulge * jnp.power(
            10.0, -0.4 * dm_bulge
        )

    safe_transmission = jnp.where(transmission > 0.0, transmission, 1.0)
    dm = jnp.where(transmission > 0.0, -2.5 * jnp.log10(safe_transmission), 0.0)  # (7, 14)

    # ── Extend the node grid: zero tau=0 row, zero 50000 A column ──────────
    dm_ext = jnp.concatenate(
        [jnp.zeros((1, dm.shape[1])), dm], axis=0
    )  # (8, 14): row 0 is tau = 0 -> 0 mag
    dm_ext = jnp.concatenate(
        [dm_ext, jnp.zeros((dm_ext.shape[0], 1))], axis=1
    )  # (8, 15): last col is 50000 A -> 0 mag

    # ── Bilinear interpolation on (tau, wave), both axes physical ──────────
    tau_c = jnp.clip(tau_b_f, 0.0, _TAU_MAX)
    wave_c = jnp.clip(wave_aa, _WAVE_MIN, _WAVE_MAX)

    # Interpolate in tau at every wave node (scalar tau -> basic slicing,
    # gather-free). tau_ext and wave_ext are linear in the physical value.
    i_tau = jnp.clip(
        jnp.searchsorted(tau_nodes, tau_c, side="right") - 1, 0, tau_nodes.shape[0] - 2
    )
    t_tau = (tau_c - tau_nodes[i_tau]) / (tau_nodes[i_tau + 1] - tau_nodes[i_tau])
    dm_tau = (1.0 - t_tau) * dm_ext[i_tau, :] + t_tau * dm_ext[i_tau + 1, :]  # (15,)

    # Interpolate in wavelength at the query points (jnp.interp, 1-D).
    out = jnp.interp(wave_c, wave_nodes, dm_tau)  # (n_wave,)

    # Only out-of-range wavelengths return exactly 0; no left/right cut-off
    # on the interpolation itself.
    out = jnp.where((wave_aa < _WAVE_MIN) | (wave_aa > _WAVE_MAX), 0.0, out)
    return out

# SPDX-License-Identifier: BSD-3-Clause
"""Non-LTE populations of the v = 0, J = 0 to 15 levels of H2.

Level data and collision rates come from ``tengri/data/h2_levels/h2_levels.h5``
(built by ``scripts/build_h2_level_data.py``; see its ``PROVENANCE.md``). The
level equations are solved in JAX for each H2 density and H/H2 ratio, so there
is no grid in density to interpolate.
"""

from __future__ import annotations

from importlib.resources import as_file, files
from typing import NamedTuple

import h5py
import jax
import jax.numpy as jnp
import numpy as np
from scipy.interpolate import CubicSpline

from tengri.config.exceptions import ConfigError, ParameterError

__all__ = ["H2_RATE_SETS", "H2Levels", "h2_departure_coefficients", "load_h2_levels"]

#: H2-H2 rate sets; the first is the default.
H2_RATE_SETS = ("wan2018", "flower_roueff1998")

#: Helium per hydrogen nucleus, by number.
HE_PER_H_NUCLEUS = 0.1

_PACKAGE = "tengri.data.h2_levels"
_LADDERS = np.array([np.arange(0, 16, 2), np.arange(1, 16, 2)])  # para, ortho


class H2Levels(NamedTuple):
    """Level data at fixed temperatures, split into the para and ortho ladders.

    The first axis of the ladder arrays is (para, ortho); level ``i`` of a ladder
    is J = 2i (para) or 2i + 1 (ortho).

    Attributes
    ----------
    ln_lte : jnp.ndarray, shape (2, n_t, 8)
        ln(g_J) - E_J / kT, unnormalized.
    decay : jnp.ndarray, shape (2, 8)
        Einstein A of J -> J - 2 [s^-1]; 0 for J < 2.
    k_h2, k_he, k_h : jnp.ndarray, shape (2, n_t, 8, 8)
        Downward collision rates, level i -> j < i [cm^3/s].
    """

    ln_lte: jnp.ndarray
    decay: jnp.ndarray
    k_h2: jnp.ndarray
    k_he: jnp.ndarray
    k_h: jnp.ndarray


def load_h2_levels(temperature, rates: str = "wan2018") -> H2Levels:
    """Load the level data of H2 at the given temperatures.

    Parameters
    ----------
    temperature : array_like, shape (n_t,)
        Kinetic temperatures [K], within 100 to 3981 K. Concrete values.
    rates : {'wan2018', 'flower_roueff1998'}, optional
        H2-H2 collision rates: Wan et al. 2018 [1]_ (default), or Flower &
        Roueff 1998, 1999 [2]_ [3]_.

    Returns
    -------
    H2Levels
        Level data for :func:`h2_departure_coefficients`.

    Raises
    ------
    ParameterError
        If ``rates`` is not in :data:`H2_RATE_SETS`.
    ConfigError
        If a temperature is not finite and positive, or is outside the range of the
        rates, or if the level file holds a non-finite or negative rate.

    Notes
    -----
    **JIT-compatible**: no. Call once at build time.

    The rates are stored on 33 temperatures and interpolated with a cubic spline
    of log k in log T. This changes them by less than 0.1%.

    H2 colliders have an ortho-to-para ratio of 3. The H2-He rates are from
    Flower et al. 1998 [4]_ and the H2-H rates from Lique 2015 [5]_. Energies are
    from Dabrowski 1984 [6]_ and Einstein A values from Wolniewicz et al. 1998 [7]_.

    References
    ----------
    .. [1] Wan et al., "Collisional Quenching of Highly Excited H2 due to H2
       Collisions," ApJ, 862, 132 (2018). https://doi.org/10.3847/1538-4357/aaccf8
    .. [2] Flower & Roueff, "Rovibrational relaxation in collisions between H2
       molecules: I. Transitions induced by ground state para-H2," J. Phys. B, 31,
       2935 (1998). https://doi.org/10.1088/0953-4075/31/13/012
    .. [3] Flower & Roueff, "Rovibrational relaxation in collisions between H2
       molecules: II. Influence of the rotational state of the perturber,"
       J. Phys. B, 32, 3399 (1999). https://doi.org/10.1088/0953-4075/32/14/310
    .. [4] Flower et al., "Rovibrational excitation of H2 molecules by He atoms,"
       J. Phys. B, 31, 1105 (1998). https://doi.org/10.1088/0953-4075/31/5/017
    .. [5] Lique, "Revisited study of the ro-vibrational excitation of H2 by H:
       towards a revision of the cooling of astrophysical media," MNRAS, 453, 810
       (2015). https://doi.org/10.1093/mnras/stv1683
    .. [6] Dabrowski, "The Lyman and Werner bands of H2," Can. J. Phys., 62, 1639
       (1984). https://doi.org/10.1139/p84-210
    .. [7] Wolniewicz et al., "Quadrupole Transition Probabilities for the Excited
       Rovibrational States of H2," ApJS, 115, 293 (1998).
       https://doi.org/10.1086/313091
    """
    if rates not in H2_RATE_SETS:
        raise ParameterError(
            f"Unknown H2-H2 rate set {rates!r}. Available: {', '.join(H2_RATE_SETS)}."
        )
    temperature = np.atleast_1d(np.asarray(temperature, dtype=float))
    if not np.all(np.isfinite(temperature) & (temperature > 0.0)):
        raise ConfigError(
            f"H2 level temperatures must be finite and positive [K]; got {temperature.tolist()}."
        )
    log_t = np.log10(temperature)
    with as_file(files(_PACKAGE) / "h2_levels.h5") as path, h5py.File(path) as f:
        grid = f["log_T"][()]
        names = ("E_K", "g", "A", f"k_H2/{rates}", "k_He", "k_H")
        energy, weight, decay, *tables = (f[name][()].astype(float) for name in names)
    if log_t.min() < grid[0] - 1e-9 or log_t.max() > grid[-1] + 1e-9:
        raise ConfigError(
            f"H2 level temperatures span {10 ** log_t.min():.0f} to {10 ** log_t.max():.0f} K; "
            f"the collision rates cover {10 ** grid[0]:.0f} to {10 ** grid[-1]:.0f} K."
        )

    def at_temperature(name, k):
        ladder = k[:, _LADDERS[:, :, None], _LADDERS[:, None, :]]  # (n_grid, 2, 8, 8)
        if not np.all(np.isfinite(ladder) & (ladder >= 0.0)):
            raise ConfigError(f"The H2 level file holds a non-finite or negative rate in {name}.")
        # A transition is open only if its rate is positive at every grid node; the
        # spline in log k cannot pass through zero.
        present = (ladder > 0).all(axis=0)
        log_k = np.log(np.where(ladder > 0, ladder, 1.0))
        values = np.exp(CubicSpline(grid, log_k)(log_t))
        return jnp.asarray(np.where(present, values, 0.0).swapaxes(0, 1))

    ln_lte = np.log(weight[_LADDERS])[:, None] - energy[_LADDERS][:, None] / 10 ** log_t[:, None]
    return H2Levels(
        jnp.asarray(ln_lte),
        jnp.asarray(decay[_LADDERS]),
        *(at_temperature(name, k) for name, k in zip(names[3:], tables, strict=True)),
    )


def h2_departure_coefficients(n_h2, h_to_h2, levels: H2Levels) -> jnp.ndarray:
    r"""Departure from LTE of each H2 level in steady state.

    Parameters
    ----------
    n_h2 : float
        H2 density [cm^-3].
    h_to_h2 : float
        Density of atomic hydrogen over that of H2, n(H)/n(H2).
    levels : H2Levels
        From :func:`load_h2_levels`, shape (n_t,) in temperature.

    Returns
    -------
    ndarray, shape (2, n_t, 8)
        b_J for the para and ortho ladders, as in :class:`H2Levels`.

    Notes
    -----
    **JIT-compatible**: yes. **Gradient-safe**: yes. Accurate in float32.

    .. math::

        b_J = \frac{n_J / n_\mathrm{s}}{(n_J / n_\mathrm{s})_\mathrm{LTE}}, \qquad
        \sum_{J'} n_{J'} R_{J'J} = n_J \sum_{J'} R_{JJ'}

    where :math:`n_J` is the density of level J [cm^-3], :math:`n_\mathrm{s}` that of
    its species, ortho or para, and :math:`R` the total rate [s^-1]: quadrupole decay
    plus collisions with H2, H and He. Upward rates follow from detailed balance.
    Helium is 0.1 per hydrogen nucleus.

    The system is solved by Grassmann-Taksar-Heyman elimination, which has no
    subtractions. Upward rates are scaled by the LTE populations, so that nothing
    underflows at 100 K, where those span 76 decades.

    Approximations: optically thin lines; no v > 0 levels, which changes J <= 9 by at
    most 2% at 2000 K and 8% at 3000 K (n = 1e6 cm^-3); no UV or formation pumping; no
    ortho-para conversion, although collisions with H cause it, so the ortho-to-para
    ratio must be given separately.
    """
    he_to_h2 = HE_PER_H_NUCLEUS * (2.0 + h_to_h2)
    coll = n_h2 * (levels.k_h2 + he_to_h2 * levels.k_he + h_to_h2 * levels.k_h)
    n = coll.shape[-1]
    # down[i][j], j < i: rate i -> j. up[i][j], j > i: rate i -> j times LTE_i / LTE_j.
    down = [[coll[..., i, j] for j in range(i)] for i in range(n)]
    up = [[coll[..., j, i] for j in range(n)] for i in range(n)]
    for i in range(1, n):
        down[i][i - 1] = down[i][i - 1] + levels.decay[:, i, None]
    for k in range(n - 1, 0, -1):
        total = sum(down[k])
        ratio = [jnp.exp(levels.ln_lte[..., k] - levels.ln_lte[..., i]) for i in range(k)]
        for i in range(k):
            up[i][k] = up[i][k] / total
            for j in range(i):
                down[i][j] = down[i][j] + up[i][k] * ratio[i] * down[k][j]
            for j in range(i + 1, k):
                up[i][j] = up[i][j] + up[i][k] * ratio[j] * down[k][j]
    b = [jnp.ones_like(coll[..., 0, 0])]
    for k in range(1, n):
        b.append(sum(b[i] * up[i][k] for i in range(k)))
    b = jnp.stack(b, axis=-1)
    return b / jnp.sum(jax.nn.softmax(levels.ln_lte, axis=-1) * b, axis=-1, keepdims=True)

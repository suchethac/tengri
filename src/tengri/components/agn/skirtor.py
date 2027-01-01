# SPDX-License-Identifier: BSD-3-Clause
"""SKIRTOR clumpy two-phase torus model (Stalevski et al. 2012, 2016).

Loads the full SKIRTOR SED library (``create_skirtor_from_grid``) and performs
5D node-exact PCHIP interpolation in JAX.  Passes through every tabulated node and
provides C¹-continuous gradients for inference (VI, MAP, NUTS).  Requires a prior
download of the template grid (~1 GB).

Supports two HDF5 layouts:

- **v2** (legacy): single ``spectra/torus_emission`` array (total only).
- **v3**: separate ``spectra/disk_emission``, ``spectra/dust_emission``, and
  ``spectra/torus_emission``.  Matches the CIGALE ``skirtor2016`` processing
  convention (disk = direct + scattered, both divided by wavelength, normalized
  so dust thermal integrates to 1 W).

All functions are pure JAX and JIT-compilable.

References
----------
.. [1] M. Stalevski et al., "3D radiative transfer modelling of the dusty
   tori around active galactic nuclei as a clumpy two-phase medium," MNRAS, 420, 2756 (2012).
   arXiv:1109.1286. https://doi.org/10.1111/j.1365-2966.2011.19775.x
.. [2] M. Stalevski, C. Ricci, Y. Ueda, P. Lira, J. Fritz, and M. Baes,
   "The dust covering factor in active galactic nuclei," MNRAS, 458,
   2288 (2016). arXiv:1602.06954. bibcode:2016MNRAS.458.2288S.
   https://doi.org/10.1093/mnras/stw444
"""

import functools
import warnings
from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from tengri._deprecated import deprecated_alias
from tengri.components.agn._params import (
    DEFAULT_AGN_COS_INC,
    DEFAULT_AGN_LOG_LBOL,
    DEFAULT_AGN_OA_SKIRTOR,
    DEFAULT_AGN_P_SKIRTOR,
    DEFAULT_AGN_Q_SKIRTOR,
    DEFAULT_AGN_RADIUS_RATIO,
    DEFAULT_AGN_TAU_SKIRTOR,
    DEFAULT_AGN_TORUS_FRAC,
)
from tengri.components.agn._phys import (
    L_SUN as _L_SUN,
    misses_torus,
    torus_edge_cos_inc,
)
from tengri.components.agn._torus_inclination import inclination_quadrature_in
from tengri.config.exceptions import ConfigError
from tengri.utils.grid_interp import (
    interp_nd_pchip,
    library_lookup,
    loglog_integral,
    resample_template,
)
from tengri.utils.host_array import device_table
from tengri.utils.interpolation import edges_for_grid

#: Speed of light in Å/s. Used for L_λ ↔ L_ν conversions on SKIRTOR's
#: Angstrom-grid templates. Matches the value used in
#: ``tengri.components.agn.blocks.runner.C_AA_PER_S``.
from tengri.utils.physics_constants import C_AA as _C_AA_PER_S
from tengri.utils.scale import representable_denominator


def _disc_anisotropy(mu):
    """Disc anisotropy law ``mu * (1 + 2 mu) / 3``; equals 1 at face-on (mu = 1)."""
    return mu * (1.0 + 2.0 * mu) / 3.0


def _disc_side(cos_inc, oa_deg):
    """The sightline's own side of the torus edge: which disc table to read, and its law.

    Every reader of the library's disc goes through here, so all of them step at the same
    angle and none interpolates across the edge.

    Parameters
    ----------
    cos_inc : float
        Cosine of the inclination from the polar axis [dimensionless].
    oa_deg : float
        Torus half-opening angle from the equator [deg].

    Returns
    -------
    pick : callable
        ``pick(clear, blocked)`` returns the values of the first cube of
        :func:`_split_at_torus_edge` on a dust-free sightline, of the second on an obscured one.
    law : ndarray, scalar
        Factor that turns the picked record into the disc relative to face-on: the anisotropy
        law on a dust-free sightline, 1 on an obscured one (that cube already carries it).
    """
    open_ = misses_torus(cos_inc, oa_deg)
    law = jnp.where(open_, _disc_anisotropy(jnp.asarray(cos_inc)), 1.0)
    return (lambda clear, blocked: jnp.where(open_, clear, blocked)), law


def _split_at_torus_edge(cube, axes):
    """Split a disc cube into its dust-free and its obscured sightlines.

    Parameters
    ----------
    cube : ndarray, shape (*axes_shape, n_wave)
        Disc records, or records relative to face-on; ``cos_inc`` ascends.
    axes : tuple of ndarray
        Parameter axes ``(tau, p, q, oa, [R], cos_inc)``.

    Returns
    -------
    clear : ndarray, shape (*axes_shape, n_wave)
        ``cube / law(mu)`` on dust-free nodes; on obscured nodes the value of the dust-free
        node nearest the edge, same opening angle.
    blocked : ndarray, shape (*axes_shape, n_wave)
        ``cube`` on obscured nodes; on dust-free nodes the value of the obscured node nearest
        the edge, same opening angle.
    """
    mu, oa = axes[-1], axes[3]
    # One row of cos_inc per opening angle, aligned with axis 3 of the cube; a grid with an R
    # axis has it between the two.
    dust_free = misses_torus(mu, oa[:, None])
    first = jnp.argmax(dust_free, axis=-1)
    lead, middle = (1, 1, 1, oa.shape[0]), (1,) * (cube.ndim - 6)
    dust_free = dust_free.reshape(*lead, *middle, mu.shape[0], 1)
    first = first.reshape(*lead, *middle, 1, 1)

    clear = cube / _disc_anisotropy(mu)[:, None]
    clear = jnp.where(dust_free, clear, jnp.take_along_axis(clear, first, axis=-2))
    edge = jnp.take_along_axis(cube, jnp.maximum(first - 1, 0), axis=-2)
    return clear, jnp.where(dust_free, edge, cube)


def _disc_transmission_cubes(disk, norm, axes):
    """Return the dust-free (``clear``) and obscured (``blocked``) disc transmission cubes.

    The SKIRTOR disc is dimmed between the library's last dust-free inclination node and the
    torus edge: one PCHIP in cos i would blend a dust-free record with an obscured one. The disc
    is therefore interpolated separately on dust-free sightlines (as a transmission relative to
    the anisotropy law) and on obscured ones, so it steps at i = 90 deg - oa, that is
    cos_inc = sin(oa). Values at library nodes are unchanged; the record at the edge node
    (cos_inc == sin(oa)) is obscured and stays obscured.

    Parameters
    ----------
    disk : ndarray, shape (*axes_shape, n_wave)
        Disc template cube (direct + scattered) on the native wavelength grid. cos_inc is the
        last axis and ascends; ``axes[3]`` is the opening angle in degrees (a legacy grid has
        no R axis).
    norm : ndarray, shape (*axes_shape), or None
        Physical scale factored out of ``disk``; None means unit norm.
    axes : tuple of ndarray
        Parameter axes ``(tau, p, q, oa, [R], cos_inc)``.

    Returns
    -------
    clear : ndarray, shape (*axes_shape, n_wave)
        ``disk(i)/disk(0) / law(mu)`` on dust-free nodes; on obscured nodes the value of the
        dust-free node with the smallest mu, same oa.
    blocked : ndarray, shape (*axes_shape, n_wave)
        ``disk(i)/disk(0)`` (not divided by law) on obscured nodes; on dust-free nodes the
        value of the obscured node with the largest mu, same oa.
    """
    phys = disk if norm is None else disk * norm[..., None]
    face_on = phys[..., -1:, :]

    # Where the face-on template is cut to zero (1e7 A), continue the ratio of the last
    # wavelength that has one.
    positive = face_on > 0
    ratio = phys / jnp.where(positive, face_on, 1.0)
    last = jnp.max(jnp.where(positive, jnp.arange(phys.shape[-1]), 0), axis=-1, keepdims=True)
    ratio = jnp.where(positive, ratio, jnp.take_along_axis(ratio, last, axis=-1))

    return _split_at_torus_edge(ratio, axes)


def disc_inclination_quadrature(cos_inc_nodes, opening_angle_deg, order: int):
    r"""Points and weights for :math:`\int_0^1 f(\mu)\,d\mu` across the disc's torus edge.

    Parameters
    ----------
    cos_inc_nodes : array_like, shape (n_inc,)
        The library's :math:`\cos i` nodes [dimensionless], ascending.
    opening_angle_deg : float
        Torus half-opening angle from the equator [deg]. May be traced.
    order : int
        Gauss-Legendre points per interval.

    Returns
    -------
    mu : ndarray, shape ((n_inc + 2) * order,)
        Quadrature points in :math:`\cos i` [dimensionless].
    weight : ndarray, shape ((n_inc + 2) * order,)
        Weights [dimensionless], summing to 1.

    Notes
    -----
    The disc steps at :math:`\cos i = \sin({\rm oa})`, so that angle is a panel edge beside
    the library's nodes and every panel is a smooth stretch of the integrand.
    **JIT/grad/vmap-safe**: yes; the panel count is static.
    """
    nodes = jnp.asarray(cos_inc_nodes)
    edge = torus_edge_cos_inc(opening_angle_deg)
    edges = jnp.sort(jnp.append(nodes, edge))
    return inclination_quadrature_in(edges, "cos_inc", order)


class SKIRTORComponents(NamedTuple):
    """Separate SKIRTOR spectral components.

    Attributes
    ----------
    disk : jnp.ndarray, shape (n_wave,)
        Accretion disk emission (direct + scattered) [erg/s/Hz].
    dust : jnp.ndarray, shape (n_wave,)
        Dust thermal emission from the torus [erg/s/Hz].
    total : jnp.ndarray, shape (n_wave,)
        Total emission (disk + dust) [erg/s/Hz].

    Notes
    -----
    This is a lightweight container for decomposed SKIRTOR output.
    All arrays are rest-frame rest-frame spectral luminosity densities.
    The ``total`` field is the sum of ``disk`` and ``dust``.
    """

    disk: jnp.ndarray
    dust: jnp.ndarray
    total: jnp.ndarray


class SkirtorDiscDustGrid(NamedTuple):
    r"""The CIGALE-lineage SKIRTOR disk/dust library, as one threadable pytree.

    Read from ``data/skirtor_templates_v3.h5`` (the full 6-axis grid), which
    is the only SKIRTOR file tengri ships that carries separate ``disk`` and
    ``dust`` components and the per-cell ``norm`` beside them. The
    AGNfitter-rX reductions (``skirtor_mean{1,2,3}p_torus_grid.h5``, behind
    the ``skirtor_agnfitter*`` blocks) are inclination-averaged
    dust-only libraries with no such split and no ``norm``; they are loaded
    by their own modules and never reach here.

    The field order is positional-compatible with the plain
    ``(disk, dust, wave_grid, axes)`` tuple this replaced, so ``grid[3]`` is
    still the axes.

    Attributes
    ----------
    disk : jnp.ndarray, shape (\*axes_shape, n_native)
        Accretion-disc (direct + scattered) template :math:`L_\lambda`,
        divided by the cell's ``norm``. [normalized]
    dust : jnp.ndarray, shape (\*axes_shape, n_native)
        Torus thermal template :math:`L_\lambda`, divided by the same
        ``norm``, hence of unit integral over the native grid (10 on the
        Angstrom axis). [normalized]
    wave_grid : jnp.ndarray, shape (n_native,)
        The templates' native wavelength grid [A].
    axes : tuple of jnp.ndarray
        Strictly-ascending parameter axes ``(tau, p, q, oa, R, cos_inc)``
        (a legacy 5-axis grid drops ``R``).
    norm : jnp.ndarray, shape (\*axes_shape), or None
        The physical scale divided out of ``disk`` and ``dust``, per
        parameter cell and with no wavelength axis: see
        :func:`_load_grid_arrays`. ``None`` for a grid that carries the
        component split without it, in which case
        :func:`skirtor_disc_dust_ratio` leaves the inclination
        normalization at 1.0 and says so.
    disc_clear : jnp.ndarray, shape (\*axes_shape, n_native), or None
        Dust-free disc transmission cube: ``disk(i)/disk(0) / law(mu)`` on dust-free
        sightlines (cos_inc > sin(oa)), the value of the dust-free node with the smallest mu
        on obscured ones. The disc follows the dust-free anisotropy trend up to the torus edge
        and steps there. Filled by :func:`_load_raw_disk_dust_grid_for` and by
        :func:`_as_disc_dust_grid` when absent.
    disc_blocked : jnp.ndarray, shape (\*axes_shape, n_native), or None
        Obscured disc transmission cube: ``disk(i)/disk(0)`` (not divided by the anisotropy
        law) on obscured sightlines, the value of the obscured node with the largest mu on
        dust-free ones. Steps at the torus edge opposite ``disc_clear``.
    """

    disk: jnp.ndarray
    dust: jnp.ndarray
    wave_grid: jnp.ndarray
    axes: tuple
    norm: jnp.ndarray | None
    disc_clear: jnp.ndarray | None = None
    disc_blocked: jnp.ndarray | None = None


def _as_disc_dust_grid(raw) -> SkirtorDiscDustGrid:
    """Accept a :class:`SkirtorDiscDustGrid` or the 4-field tuple it replaced.

    Parameters
    ----------
    raw : SkirtorDiscDustGrid or tuple
        Either the named grid, or ``(disk, dust, wave_grid, axes)`` from a
        caller that built the library before ``norm`` was read, in which case
        the inclination normalization is reported absent rather than assumed
        to be unity silently.

    Returns
    -------
    SkirtorDiscDustGrid

    Raises
    ------
    TypeError
        If *raw* is neither, so a mis-threaded template fails at the boundary
        instead of unpacking into the wrong fields.
    """
    if isinstance(raw, SkirtorDiscDustGrid):
        if raw.disc_clear is None or raw.disc_blocked is None:
            disc_clear, disc_blocked = _disc_transmission_cubes(raw.disk, raw.norm, raw.axes)
            return raw._replace(disc_clear=disc_clear, disc_blocked=disc_blocked)
        return raw
    if isinstance(raw, tuple) and len(raw) == 4:
        disk, dust, wave_grid, axes = raw
        disc_clear, disc_blocked = _disc_transmission_cubes(disk, None, axes)
        return SkirtorDiscDustGrid(
            disk=disk,
            dust=dust,
            wave_grid=wave_grid,
            axes=axes,
            norm=None,
            disc_clear=disc_clear,
            disc_blocked=disc_blocked,
        )
    raise TypeError(
        "SKIRTOR disk/dust library must be a SkirtorDiscDustGrid (or the "
        "4-field (disk, dust, wave_grid, axes) tuple it replaced); got "
        f"{type(raw).__name__}"
        + (f" of length {len(raw)}" if isinstance(raw, tuple) else "")
        + "."
    )


class SkirtorDiscTie(NamedTuple):
    r"""What the CIGALE-joint disc normalization reads off the SKIRTOR pair.

    Every field is measured on the SKIRTOR templates' **native** wavelength
    grid, which is the grid CIGALE integrates on
    (``skirtor2016.py`` uses ``x=AGN1.wl`` and ``x=self.SKIRTOR2016.wl``
    throughout, never the model's output grid) and the only grid on which the
    disk/dust integral ratio is undistorted -- resampling those templates onto
    a caller grid moves the ratio by ~10%.

    Attributes
    ----------
    R : jnp.ndarray, scalar
        Reddened, inclination-weighted disc/dust bolometric ratio
        :math:`\int \hat s\,\int{\rm disk}(0)\,{\rm disk}(i)/{\rm disk}(0)\,e^{-\tau}\,d\lambda
        / \int {\rm dust}(i)\,d\lambda`: what the disc *output* is normalized to via
        ``agn_power x R``. The library ratio ``disk(i)/disk(0)`` carries the disc
        anisotropy :math:`\eta(i)`, so no explicit :math:`\eta` enters.
    incl_ratio : jnp.ndarray, shape (n_wave,)
        ``disk(i)/disk(0)``, resampled onto the CALLER's grid (it multiplies
        the caller's disc spectrum, so it is the one field that belongs
        there).
    R_faceon : jnp.ndarray, scalar
        Face-on, UN-reddened ratio
        :math:`{\rm norm}(0)/{\rm norm}(i) \int disk(i=0)/\int dust(i)`: the
        scale CIGALE's polar ``l_ext`` proxy is referenced to. The
        ``norm(0)/norm(i)`` factor is the CIGALE-lineage grid's own stored
        inclination normalization (see :class:`SkirtorDiscDustGrid`), without
        which the face-on disc and the observer-inclination dust sit on
        different luminosity scales and this ratio comes out
        inclination-FLAT (R64).
    faceon_shape_native : jnp.ndarray, shape (n_native,)
        The analytic disc shape resampled onto ``wave_native`` and normalized
        to unit integral **there**, i.e. CIGALE's ``AGN1.disk / int_disk0``.
        Multiplying it by ``agn_power * R_faceon`` reproduces CIGALE's
        ``AGN1.disk`` on its own grid; unit-normalizing the same shape on a
        caller grid instead makes the polar share depend on that grid's
        extent (measured: 11.0% for the ``skirtor`` disc block between
        8-1e8 A and 500-1e8 A).
    wave_native : jnp.ndarray, shape (n_native,)
        The SKIRTOR template wavelength grid ``faceon_shape_native`` is
        defined and unit-normalized on [A].
    incl_native : jnp.ndarray, shape (n_native,)
        ``disk(i)/disk(0)`` on ``wave_native``: what ``incl_ratio`` is resampled
        from, so the disc's reweighted bolometric can be integrated on the
        library grid without touching the caller's.
    """

    R: jnp.ndarray
    incl_ratio: jnp.ndarray
    R_faceon: jnp.ndarray
    faceon_shape_native: jnp.ndarray
    wave_native: jnp.ndarray
    incl_native: jnp.ndarray | None = None


# ── Template grid interpolation ───────────────────────────────────


def _ascending_axes(result: dict) -> dict:
    """Return *result* with every descending parameter axis reversed.

    The v3 templates store ``cos_inclination`` descending (1 → 0, because the
    inclination nodes ascend in *angle*).  Every downstream interpolation
    helper requires strictly ascending nodes: :func:`~tengri.utils.interpolation.edges_for_grid`
    documents it, and ``compute_grid_weights`` relies on ``searchsorted``,
    which is silently wrong on descending input rather than raising.  A
    descending axis therefore produces a negative kernel bandwidth and
    collapses to a nearest-node lookup: dead gradients on a fittable
    parameter (#1911).

    Normalizing here, at the single point where the file is read, is what
    keeps the consumers consistent: the torus grid, the disk/dust components,
    the disc-attenuation bundle and the photometry precompute all build their
    axes from this dict.  Reversing in only some of them silently desynchronizes
    the runtime and precompute paths.

    Parameters
    ----------
    result : dict
        Raw arrays as read from the grid file (``axes`` plus any of
        ``total``, ``disk``, ``dust``, ``norm``).

    Returns
    -------
    dict
        A new dict with ascending axes and every cube flipped to match, each
        a C-contiguous array. Returned unchanged when all axes already ascend.

    Notes
    -----
    ``np.flip`` and ``[::-1]`` return *views* with a negative stride. XLA's
    CPU client copies such a host buffer silently; jax-mps refuses it
    (``Negative byte stride (-544) at dim 5 not supported``, then a misleading
    ``Failed to create Metal buffer. GPU memory may be exhausted``), which
    failed every torus seam of the #1206 float32 parity sweep on Apple GPU in
    1.5 s. The flipped arrays are therefore made contiguous here, once, at the
    single point where the file is read.
    """
    import numpy as np

    axes = [np.asarray(ax) for ax in result["axes"]]
    descending = [i for i, ax in enumerate(axes) if ax.size > 1 and ax[0] > ax[-1]]
    if not descending:
        return result

    out = dict(result)
    for i in descending:
        axes[i] = np.ascontiguousarray(axes[i][::-1])
    # The parameter axes are the leading dimensions of every cube (trailing
    # dimension is wavelength), so axis index i is the same in both.  ``norm``
    # is parameter-shaped with NO wavelength axis at all, which makes axis i
    # the same index there too -- so it flips with the same loop.  It MUST
    # flip: it is indexed by the very ``cos_inclination`` axis being reversed
    # here, and a norm left in file order would pair each model's spectra with
    # a different model's normalization (the ratio it is read for runs from
    # 1.0 face-on to 3.62 edge-on, so the mispairing is a factor-of-3.6 error,
    # not a rounding one).
    for key in ("total", "disk", "dust", "norm"):
        if key in out:
            cube = np.asarray(out[key])
            for i in descending:
                cube = np.flip(cube, axis=i)
            out[key] = np.ascontiguousarray(cube)
    out["axes"] = tuple(axes)
    return out


def _load_grid_arrays(grid_path: str):
    """Load raw numpy arrays from a SKIRTOR grid file.

    Parameters
    ----------
    grid_path : str
        Path to ``.npz`` or ``.h5`` file.

    Returns
    -------
    dict
        Keys: ``wave``, ``total``, ``axes`` (tau, p, q, oa, cos_inc, plus
        radius_ratio before cos_inc on v3 grids, see ``has_radius_ratio``),
        and optionally ``disk``, ``dust``, ``norm``.  Axes are always
        strictly ascending: see :func:`_ascending_axes`.

    Notes
    -----
    ``norm`` (present as ``spectra/norm`` on the CIGALE-lineage v3 grid,
    ``data/skirtor_templates_v3.h5``) is the **physical scale** that was
    divided out of every stored spectrum, one number per parameter cell and
    no wavelength axis: the grid is built by dividing both ``disk_emission``
    and ``dust_emission`` of each SKIRTOR model (Stalevski et al. 2012 [1]_,
    2016 [2]_) by that model's own dust integral
    :math:`\\int L_\\lambda^{\\rm dust}\\,{\\rm d}\\lambda`, so every stored
    ``dust_emission`` integrates to 1 (10 on the Angstrom axis, which is the
    nanometer axis scaled by 10) and ``norm`` carries the luminosity the
    normalization removed.  It is therefore required to compare records at
    DIFFERENT inclinations, which sit on different scales: an edge-on model
    radiates less dust emission per unit intrinsic AGN power, so its ``norm``
    is smaller (measured at the fiducial tau=7, p=q=1, oa=40, R=20:
    1.883e-11 face-on falling to 5.200e-12 edge-on).  The ratio
    ``norm(i=0)/norm(i)`` is exactly the factor CIGALE's ``skirtor2016``
    applies as ``AGN1.disk *= AGN1.norm / SKIRTOR2016.norm`` before using the
    face-on disc as the polar dust's absorbed-power reference.
    :func:`skirtor_disc_dust_ratio` is the one consumer.

    **JIT-compatible**: no, performs file I/O at module load time.

    References
    ----------
    .. [1] Stalevski, M., Fritz, J., Baes, M., Nakos, T., Popovic, L. C.
       2012, MNRAS, 420, 2756, "3D radiative transfer modelling of the dusty
       tori around active galactic nuclei as a clumpy two-phase medium".
    .. [2] Stalevski, M., Ricci, C., Ueda, Y., Lira, P., Fritz, J.,
       Baes, M. 2016, MNRAS, 458, 2288, "The dust covering factor in active
       galactic nuclei".
    """
    import numpy as np

    result = {}

    if grid_path.endswith(".npz"):
        data = np.load(grid_path)
        required_keys = {"grid", "wavelength", "tau", "p", "q", "oa", "cos_inc"}
        missing = required_keys - set(data.keys())
        if missing:
            raise KeyError(
                f"SKIRTOR grid file missing keys: {missing}. Available: {list(data.keys())}"
            )
        result["total"] = np.array(data["grid"])
        result["wave"] = np.array(data["wavelength"])
        result["axes"] = (
            np.array(data["tau"]),
            np.array(data["p"]),
            np.array(data["q"]),
            np.array(data["oa"]),
            np.array(data["cos_inc"]),
        )
    else:
        import h5py as _h5py

        with _h5py.File(grid_path, "r") as f:
            result["wave"] = np.array(f["wavelength"][:])
            if "grid" in f and isinstance(f["grid"], _h5py.Group):
                result["total"] = np.array(f["spectra/torus_emission"][:])
                has_R = "radius_ratio" in f["grid"]
                axes = [
                    np.array(f["grid/tau_97"][:]),
                    np.array(f["grid/p"][:]),
                    np.array(f["grid/q"][:]),
                    np.array(f["grid/opening_angle"][:]),
                ]
                if has_R:
                    axes.append(np.array(f["grid/radius_ratio"][:]))
                axes.append(np.array(f["grid/cos_inclination"][:]))
                result["axes"] = tuple(axes)
                result["has_radius_ratio"] = has_R
                if "spectra/disk_emission" in f:
                    result["disk"] = np.array(f["spectra/disk_emission"][:])
                if "spectra/dust_emission" in f:
                    result["dust"] = np.array(f["spectra/dust_emission"][:])
                # The per-cell physical scale factored out of both spectra
                # (see Notes). Parameter-shaped, no wavelength axis.
                if "spectra/norm" in f:
                    result["norm"] = np.array(f["spectra/norm"][:])
            else:
                result["total"] = np.array(f["grid"][:])
                result["axes"] = (
                    np.array(f["tau"][:]),
                    np.array(f["p"][:]),
                    np.array(f["q"][:]),
                    np.array(f["oa"][:]),
                    np.array(f["cos_inc"][:]),
                )
                result["has_radius_ratio"] = False

    # Six axes (tau, p, q, oa, radius_ratio, cos_inc), or five on a legacy grid
    # without radius_ratio: ``_match_point_to_axes`` fits the query point to either.
    return _ascending_axes(result)


def _cos_inc_extrapolate(axes: tuple) -> tuple:
    """Per-axis extrapolation flags: ``cos_inclination`` (the last axis) extends past its ends.

    The prior reaches ``cos_inc = 0`` but the stored axis starts at ``cos(90 deg) = 6e-17``.
    Clipping there returns an exactly-zero gradient on a fittable parameter (#1911);
    continuing the end cubic keeps it nonzero, and the cubic is node-exact (#2606).
    """
    return (False,) * (len(axes) - 1) + (True,)


#: Distance from the default R [dimensionless] within which a value counts as the default.
_RADIUS_RATIO_ATOL = 1e-4


def _match_point_to_axes(point: tuple, axes: tuple) -> tuple:
    """Fit the query point to the grid: a grid without an R axis takes only the default R.

    Interpolation points are built with the R coordinate at index 4 (after
    ``oa``). Legacy 5-axis grids (no ``radius_ratio``) need it removed so the
    point length matches the grid (#772).

    Such a grid holds one torus size, so any R other than the default is refused
    rather than ignored. A traced R cannot raise; there a non-default value turns
    the point, and the SED read at it, into NaN.

    Raises
    ------
    ConfigError
        If the grid has no R axis and ``R`` is a concrete non-default value.
    """
    if len(point) != len(axes) + 1:
        return point
    ratio = point[4]
    kept = point[:4] + point[5:]
    if isinstance(ratio, jax.core.Tracer):
        is_default = jnp.abs(ratio - DEFAULT_AGN_RADIUS_RATIO) < _RADIUS_RATIO_ATOL
        return (kept[0] + jnp.where(is_default, 0.0, jnp.nan), *kept[1:])
    if np.any(np.abs(np.asarray(ratio) - DEFAULT_AGN_RADIUS_RATIO) >= _RADIUS_RATIO_ATOL):
        raise ConfigError(
            f"agn_radius_ratio={ratio} needs a SKIRTOR grid with a radius_ratio axis; the "
            "grid that was found has none. Use skirtor_templates_v3.h5, or leave "
            f"agn_radius_ratio at its default ({DEFAULT_AGN_RADIUS_RATIO:g})."
        )
    return kept


def _interpolate_and_normalize(
    grid_jax: jnp.ndarray,
    wave_grid: jnp.ndarray,
    axes: tuple,
    wavelength: jnp.ndarray,
    point: tuple,
    l_scale: float,
) -> jnp.ndarray:
    r"""Interpolate a template grid and normalize to physical L_ν.

    SKIRTOR v3 templates are stored as L_λ-like (the download script does
    ``disk /= wl`` and normalizes by ``trapezoid(dust, wl)``: issue #459).
    The original implementation integrated the L_λ array against the
    frequency grid and treated the output as L_ν, leaving the returned
    array with L_λ shape: so νL_ν (the visible torus IR bump) peaked at
    ~5 µm instead of the SKIRTOR 30–50 µm thermal bump.

    Fix: normalize the bolometric integral in the wavelength variable
    (matching the convention used at template-build time) and convert
    L_λ → L_ν at the end via L_ν = L_λ × λ²/c.

    Parameters
    ----------
    grid_jax : ndarray, shape (n_tau, n_p, n_q, n_oa, n_inc, n_wave)
        L_λ-like template grid [erg/s/Å, normalized per unit bolometric].
    wave_grid : ndarray, shape (n_wave_grid,)
        Grid wavelength array [Angstrom].
    axes : tuple of ndarray
        Grid axis values (tau, p, q, oa, cos_inc).
    wavelength : ndarray, shape (n_wave,)
        Target wavelength array [Angstrom].
    point : tuple
        (tau, p, q, oa, cos_inc) query point.
    l_scale : float
        Bolometric luminosity scale factor [erg/s].

    Returns
    -------
    ndarray, shape (n_wave,)
        Specific luminosity L_ν [erg s^-1 Hz^-1].

    Notes
    -----
    **JIT-compatible**: yes, uses ``resample_template`` and ``jax.vmap``.

    The template is put on the user wavelength grid by
    :func:`~tengri.utils.grid_interp.resample_template`, which interpolates in
    log λ and log flux. The native SKIRTOR grid is coarse (136 points, R ~ 7),
    and its tails are power laws, which that form reproduces exactly.

    **Citation**: matches CIGALE skirtor2016 processing (see
    ``scripts/download_skirtor_templates.py``).

    **Non-uniform axis note**: The cos_inclination axis is non-uniform (cosines
    of uniform-in-angle nodes, spacing ratio 11.43) and is stored descending.
    Both are handled (#1911): :func:`_ascending_axes` reverses it at load time,
    and ``index_space_interp=True`` below puts it on the corrected index-space
    path. Before that, a 40-point sweep through this function gave 23/40
    distinct SEDs with 60% exactly-zero gradients; it now gives 40/40 and 0%.
    """
    # ``index_space_interp=True`` is applied per-axis by ``compute_grid_weights``
    # and only takes effect on axes it measures as non-uniform. On this grid
    # tau/p/q/oa/radius are uniform to floating-point, so the flag reaches only
    # cos_inclination (spacing ratio 11.43): see #1911.
    # Node-exact PCHIP, not the triweight smoother: the library is a tabulated
    # radiative-transfer result, so an exact node must return its own SED (#2606).
    template = interp_nd_pchip(
        grid_jax, axes, _match_point_to_axes(point, axes), extrapolate=_cos_inc_extrapolate(axes)
    )
    # Bolometric integral on the *template* wavelength grid (full UV–FIR
    # coverage). Using the user wave grid would clip the FIR tail and
    # over-normalize on truncated grids.
    #
    # The integral is the power-law (log-log) integral of the same interpolant
    # ``resample_template`` builds, not a trapezoid over the native nodes. A
    # trapezoid lays chords across the convex segments, so the resampled
    # template would lose 0.4-0.5% of ``l_scale`` (#2319); the log-log integral
    # is exact for the interpolant, so the resampled torus carries exactly
    # ``l_scale`` on any caller grid fine enough to resolve it.
    #
    # ``wave_grid`` is monotonically ascending (set at load time in
    # ``_load_grid_arrays``), so the integral is positive without an explicit
    # ``argsort``. Don't re-add a sort here.
    return _emit_normalized_lnu(
        template, wave_grid, wavelength, l_scale, loglog_integral(wave_grid, template)
    )


def _emit_normalized_lnu(
    template: jnp.ndarray,
    wave_grid: jnp.ndarray,
    wavelength: jnp.ndarray,
    l_scale: float,
    integral_lam: jnp.ndarray,
) -> jnp.ndarray:
    r"""Scale an interpolated template to ``l_scale`` and emit it as L_nu on ``wavelength``.

    The emission step of :func:`_interpolate_and_normalize`, shared with the photometry
    precompute so both emit the same SED:

    .. math::

        L_\nu(\lambda) = \frac{L_{\rm scale}}{P}\,\mathcal{R}[T](\lambda)\,\frac{\lambda^2}{c},

    with :math:`T` the L_lambda-like template on ``wave_grid``, :math:`P` its
    bolometric integral ``integral_lam``, :math:`\mathcal{R}` the log-log resampling of
    :func:`~tengri.utils.grid_interp.resample_template` (zero outside ``wave_grid``),
    :math:`\lambda` [Angstrom] and :math:`c` [Angstrom/s].

    Parameters
    ----------
    template : array_like, shape (n_native,)
        L_lambda-like template [arbitrary units per Angstrom].
    wave_grid : array_like, shape (n_native,)
        Template wavelengths [Angstrom], ascending.
    wavelength : array_like, shape (n_wave,)
        Output wavelengths [Angstrom].
    l_scale : float
        Luminosity the template is scaled to [erg/s].
    integral_lam : array_like, shape ()
        Bolometric integral of ``template`` [template units times Angstrom].

    Returns
    -------
    ndarray, shape (n_wave,)
        Specific luminosity L_nu [erg/s/Hz].

    Notes
    -----
    **JIT-compatible**: yes.
    """
    integral_safe = jnp.maximum(jnp.abs(integral_lam), representable_denominator(1e-100))
    template_lam = l_scale * template / integral_safe  # erg/s/Å
    sed_lam = resample_template(wavelength, wave_grid, template_lam, left=0.0, right=0.0)
    # L_λ → L_ν: L_ν = L_λ × λ²/c (c in Å/s).
    return sed_lam * wavelength**2 / _C_AA_PER_S


class SKIRTORGrid(NamedTuple):
    """Threadable SKIRTOR template arrays, a JAX pytree.

    Holds the interpolation grid as pure array data so it threads through
    ``jax.jit`` as a runtime input (small compile), instead of baking into the
    trace as a constant or (worse) being threaded as a Python closure, which
    JAX cannot treat as a traced argument (issue #1198).

    Attributes
    ----------
    grid : ndarray
        Template luminosity cube (dust-only for v3 grids, total for v2).
    wave_grid : ndarray, shape (n_wave,)
        Template rest-frame wavelength grid. [Å]
    axes : tuple of ndarray
        Parameter-axis node values (tau, p, q, oa, radius, inc).
    edges : tuple of ndarray
        Per-axis triweight-kernel bin edges.
    """

    grid: jnp.ndarray
    wave_grid: jnp.ndarray
    axes: tuple
    edges: tuple


def _torus_template_cube(raw: dict):
    """The template cube the torus SED is built from: v3 dust emission, else the v2 total.

    The v3 ``total`` is the escaping disc plus the dust; the torus component emits only
    the dust, so reading ``total`` would add the disc twice once a disc block is present.
    The runtime SED and the photometry precompute both take their cube from here.

    Parameters
    ----------
    raw : dict
        Output of :func:`_load_grid_arrays`.

    Returns
    -------
    ndarray, shape (*axes_shape, n_wave)
        L_lambda-like template cube [arbitrary units per Angstrom].
    """
    return raw["dust"] if "dust" in raw else raw["total"]


def _load_skirtor_grid_data(grid_path: str) -> SKIRTORGrid:
    """Load a SKIRTOR grid file into a threadable :class:`SKIRTORGrid` pytree.

    The cube is :func:`_torus_template_cube`: the v3 dust-only template when present
    (avoids disc/dust double-counting), else the v2 ``total`` cube.

    ``_load_grid_arrays`` has already put every axis in ascending order
    (#1911), so the axes reach ``edges_for_grid`` in the order it requires.
    """
    raw = _load_grid_arrays(grid_path)
    grid = _torus_template_cube(raw)

    # ``ensure_compile_time_eval`` so the concrete arrays are captured even if
    # the first call happens inside a jit trace (mirrors the legacy closure).
    with jax.ensure_compile_time_eval():
        grid_jax = jnp.array(grid)
        wave_grid = jnp.array(raw["wave"])
        axes = tuple(jnp.array(ax) for ax in raw["axes"])
        edges = tuple(edges_for_grid(ax) for ax in axes)
    return SKIRTORGrid(grid=grid_jax, wave_grid=wave_grid, axes=axes, edges=edges)


def _skirtor_grid_sed(
    wavelength: jnp.ndarray,
    grid_data: SKIRTORGrid,
    agn_log_lbol: float = DEFAULT_AGN_LOG_LBOL,
    agn_tau_skirtor: float = DEFAULT_AGN_TAU_SKIRTOR,
    agn_p_skirtor: float = DEFAULT_AGN_P_SKIRTOR,
    agn_q_skirtor: float = DEFAULT_AGN_Q_SKIRTOR,
    agn_oa_skirtor: float = DEFAULT_AGN_OA_SKIRTOR,
    agn_radius_ratio: float = DEFAULT_AGN_RADIUS_RATIO,
    agn_cos_inc: float = DEFAULT_AGN_COS_INC,
    agn_torus_frac: float = DEFAULT_AGN_TORUS_FRAC,
    **_kwargs,
) -> jnp.ndarray:
    r"""SKIRTOR torus :math:`L_\nu` interpolated from a threaded grid.

    Pure JAX: ``grid_data`` carries ordinary arrays, so this composes under
    ``jax.jit`` whether the grid is closed over (eager) or passed as a runtime
    argument (threaded). See :func:`create_skirtor_from_grid` for the physics
    of each parameter.

    Parameters
    ----------
    wavelength : array_like, shape (n_wave,)
        Rest-frame wavelength grid. [Å]
    grid_data : SKIRTORGrid
        Threadable template arrays.
    agn_log_lbol, agn_tau_skirtor, agn_p_skirtor, agn_q_skirtor, \
agn_oa_skirtor, agn_radius_ratio, agn_cos_inc, agn_torus_frac : float
        SKIRTOR grid coordinates and normalization (see
        :func:`create_skirtor_from_grid`).

    Returns
    -------
    ndarray, shape (n_wave,)
        Specific luminosity :math:`L_\nu`. [erg s⁻¹ Hz⁻¹]

    Notes
    -----
    **JIT/grad-safe**: yes, PCHIP interpolation over threaded arrays.
    """
    l_scale = 10.0**agn_log_lbol * _L_SUN * agn_torus_frac
    point = (
        agn_tau_skirtor,
        agn_p_skirtor,
        agn_q_skirtor,
        agn_oa_skirtor,
        agn_radius_ratio,
        agn_cos_inc,
    )
    return _interpolate_and_normalize(
        grid_data.grid,
        grid_data.wave_grid,
        grid_data.axes,
        wavelength,
        point,
        l_scale,
    )


def _fronts_cache(cached):
    """Decorator: give a dtype-keyed wrapper the ``cache_clear``/``cache_info`` surface of
    the ``functools.cache`` loader it fronts, so callers that reset a loader through its
    public name (tests, notebooks) keep working after the dtype keying (#2275)."""

    def _attach(wrapper):
        wrapper.cache_clear = cached.cache_clear
        wrapper.cache_info = cached.cache_info
        return wrapper

    return _attach


def _process_float_dtype_name() -> str:
    """Name of the canonical float dtype of the current process: ``'float64'`` under x64,
    ``'float32'`` otherwise.

    The SKIRTOR grid loaders below key their ``functools.cache`` on this string so that
    device arrays built under one x64 state are never handed to a forward running under
    the other (#2275; the same disease as #1392 and #2024).
    """
    return jax.dtypes.canonicalize_dtype(float).name


@functools.cache
def _load_skirtor_default_grid_for(float_dtype_name: str) -> SKIRTORGrid:
    """Cached default SKIRTOR grid arrays (first grid file found on disk).

    Mechanism: caches are keyed on process float dtype so a float32 arm
    never hands its arrays to a float64 arm (#2275; same disease as #1392, #2024).
    """
    return _load_skirtor_grid_data(_find_skirtor_grid())


@_fronts_cache(_load_skirtor_default_grid_for)
def _load_skirtor_default_grid() -> SKIRTORGrid:
    """Cached default SKIRTOR grid arrays, keyed on the process float dtype.

    Mechanism: caches are keyed on process float dtype so a float32 arm
    never hands its arrays to a float64 arm (#2275; same disease as #1392, #2024).
    """
    float_dtype = _process_float_dtype_name()
    return _load_skirtor_default_grid_for(float_dtype)


def create_skirtor_from_grid(grid_path: str) -> Callable:
    """Load SKIRTOR templates and return an interpolation function.

    The returned function has the same signature as ``skirtor_analytic``
    and can be used as a drop-in replacement.

    Grid dimensions: tau × p × q × oa × inc × wave.
    Interpolation: 5D node-exact PCHIP in JAX (JIT-compatible, C¹-continuous
    gradients).

    Parameters
    ----------
    grid_path : str
        Path to the SKIRTOR grid file (``.npz`` or ``.h5``).

    Returns
    -------
    callable
        Function with signature::

            fn(wavelength, agn_log_lbol, agn_tau_skirtor, agn_p_skirtor,
               agn_q_skirtor, agn_oa_skirtor, agn_cos_inc,
               agn_torus_frac, **kwargs) -> L_nu [erg s^-1 Hz^-1]

    Raises
    ------
    FileNotFoundError
        If ``grid_path`` does not exist.
    KeyError
        If the grid file is missing expected keys.

    Notes
    -----
    **JIT-compatible**: yes, the returned function is pure JAX.
    Grid loading is cached via ``@functools.cache``.

    **Gradient-safe**: yes, PCHIP interpolation is fully differentiable.

    Supports v2 (total-only) and v3 (separate disk/dust) HDF5 layouts.
    When v3 is available, use ``create_skirtor_components_from_grid``
    to access individual disk and dust spectra.

    References
    ----------
    .. [1] M. Stalevski et al., "3D radiative transfer modelling of the dusty
       tori around active galactic nuclei as a clumpy two-phase medium," MNRAS, 420, 2756
       (2012). arXiv:1109.1286.
       https://doi.org/10.1111/j.1365-2966.2011.19775.x
    .. [2] M. Stalevski, C. Ricci, Y. Ueda, P. Lira, J. Fritz, and M. Baes,
       "The dust covering factor in active galactic nuclei," MNRAS, 458,
       2288 (2016). arXiv:1602.06954. bibcode:2016MNRAS.458.2288S.
       https://doi.org/10.1093/mnras/stw444
    """
    # Single-sourced array loading (dust-preferred for v3, total for v2) so the
    # closure below and the threaded :func:`_skirtor_grid_sed` share one grid.
    grid_data = _load_skirtor_grid_data(grid_path)

    def skirtor_grid(
        wavelength: jnp.ndarray,
        agn_log_lbol: float = DEFAULT_AGN_LOG_LBOL,
        agn_tau_skirtor: float = DEFAULT_AGN_TAU_SKIRTOR,
        agn_p_skirtor: float = DEFAULT_AGN_P_SKIRTOR,
        agn_q_skirtor: float = DEFAULT_AGN_Q_SKIRTOR,
        agn_oa_skirtor: float = DEFAULT_AGN_OA_SKIRTOR,
        agn_radius_ratio: float = DEFAULT_AGN_RADIUS_RATIO,
        agn_cos_inc: float = DEFAULT_AGN_COS_INC,
        agn_torus_frac: float = DEFAULT_AGN_TORUS_FRAC,
        **_kwargs,
    ) -> jnp.ndarray:
        """SKIRTOR torus from template grid interpolation.

        Parameters
        ----------
        wavelength : ndarray, shape (n_wave,)
            Wavelength grid. [Å]
        agn_log_lbol : float
            log₁₀(L_bol / L_sun). [dimensionless]
        agn_tau_skirtor : float
            Edge-on optical depth at 9.7 μm. [dimensionless]
        agn_p_skirtor : float
            Radial dust density power-law index. [dimensionless]
        agn_q_skirtor : float
            Polar dust density gradient index. [dimensionless]
        agn_oa_skirtor : float
            Torus half-opening angle. [degrees]
        agn_cos_inc : float
            Cosine of inclination (1 = face-on, 0 = edge-on). [dimensionless]
        agn_torus_frac : float
            Fraction of L_bol reprocessed by the torus, integrated
            over the dust-emission spectrum. With the v3 grid (dust-
            only template), this is the true covering-factor × dust
            absorption efficiency. [dimensionless]

        Returns
        -------
        ndarray, shape (n_wave,)
            Specific luminosity L_ν. [erg s⁻¹ Hz⁻¹]
        """
        return _skirtor_grid_sed(
            wavelength,
            grid_data,
            agn_log_lbol=agn_log_lbol,
            agn_tau_skirtor=agn_tau_skirtor,
            agn_p_skirtor=agn_p_skirtor,
            agn_q_skirtor=agn_q_skirtor,
            agn_oa_skirtor=agn_oa_skirtor,
            agn_radius_ratio=agn_radius_ratio,
            agn_cos_inc=agn_cos_inc,
            agn_torus_frac=agn_torus_frac,
        )

    return skirtor_grid


def _physical_cubes(raw: dict) -> tuple[dict, bool]:
    """The tabulated cubes on SKIRTOR's own relative scale across inclination.

    Every stored spectrum was divided by its model's dust integral (``spectra/norm`` holds the
    divisor), which erases the flux ratio between inclinations. Multiplying the stored spectra
    by ``norm`` puts every record back on the single scale of the radiative-transfer run. The
    common factor ``max(norm)`` is divided out (a constant of the file, absorbed by the
    normalization of the caller) so the products stay inside the float32 range.

    Parameters
    ----------
    raw : dict
        Output of :func:`_load_grid_arrays`.

    Returns
    -------
    cubes : dict
        ``disk``, ``dust`` and ``total`` as float64 numpy arrays, shape
        ``(*axes_shape, n_native)``.
    has_norm : bool
        Whether the file carries ``norm``. Without it the cubes are the stored ones, each
        record on its own scale.
    """
    cubes = {k: np.asarray(raw[k], dtype=np.float64) for k in ("disk", "dust", "total")}
    norm = raw.get("norm")
    if norm is None:
        return cubes, False
    scale = np.asarray(norm, dtype=np.float64)
    scale = scale / scale.max()
    return {k: v * scale[..., None] for k, v in cubes.items()}, True


def create_skirtor_components_from_grid(grid_path: str) -> Callable:
    r"""Load SKIRTOR v3 templates and return a function giving separate components.

    Requires a v3 HDF5 grid with ``spectra/disk_emission`` and
    ``spectra/dust_emission`` datasets (produced by
    ``scripts/download_skirtor_templates.py``).

    Parameters
    ----------
    grid_path : str
        Path to a v3 SKIRTOR HDF5 file.

    Returns
    -------
    callable
        Function with signature::

            fn(wavelength, agn_log_lbol, ..., frac_agn, **kwargs)
                -> SKIRTORComponents(disk, dust, total)

        Each component is in [erg s^-1 Hz^-1].

    Raises
    ------
    KeyError
        If the grid lacks ``spectra/disk_emission`` or
        ``spectra/dust_emission``.

    Notes
    -----
    **JIT-compatible**: yes, the returned function is pure JAX.
    Grid loading is cached via ``@functools.cache``.

    **Gradient-safe**: yes, node-exact PCHIP interpolation is C1 in every coordinate on either
    side of the torus edge.

    **Interpolation.** Every parameter axis (tau, p, q, opening angle, radius ratio) and the
    inclination axis (:math:`\cos i`) is interpolated with the monotone piecewise cubic of
    Fritsch & Carlson [3]_ (:func:`~tengri.utils.grid_interp.interp_nd_pchip`), applied one
    axis at a time. It passes exactly through the tabulated records, so the component along a
    library inclination IS the stored record times the common scale below; an axis of two
    nodes is linear (the PCHIP of two nodes). A coordinate outside a parameter
    axis is clamped to its end node; the inclination axis alone continues its end cubic, so the
    prior's ``cos_inc = 0`` (the stored axis starts at 6e-17) keeps a nonzero gradient. That
    extension is a numerical gap of a few 1e-17, not physics; the normalization below does not
    depend on the sightline, so it cannot change that gradient.

    The disc is the exception on the inclination axis: it steps at the torus edge,
    :math:`i = 90^\circ - \mathrm{oa}`. Dust-free sightlines interpolate the disc relative to
    its anisotropy law :math:`\mu(1+2\mu)/3`, obscured ones interpolate the obscured records,
    and no sightline blends the two. The gradient of the disc with respect to the inclination
    is that of its own side.

    **Normalization.** The library stores every record divided by its own dust integral
    (``spectra/norm`` holds the divisor), which erases the flux ratio between inclinations.
    The components here are the stored spectra multiplied back by that factor, interpolated,
    and scaled by ONE factor per parameter point,
    :math:`s = L_{\rm scale} / (\bar P_{\rm disc} + \bar P_{\rm dust})`, with
    :math:`L_{\rm scale} = 10^{\log L_{\rm bol}} L_\odot f` (:math:`f` = ``frac_agn``) and

    .. math::

        \bar P_X = \int_0^1 P_X(\mu)\,d\mu, \qquad \mu = \cos i,

    the sphere mean of the power :math:`P_X(\mu) = \int L_\nu\,d\nu` that the template
    carries along inclination :math:`\mu`, over the template's own wavelength range (10 A to
    1e8 A): the escaping disc (direct plus scattered) and the dust re-emission. SKIRTOR's
    radiative transfer conserves energy, so these two add up to the intrinsic power of the
    central source, which is the accretion power :math:`10^{\log L_{\rm bol}} L_\odot` (the
    parameter, #2678). The disc is counted over its whole native range, including the part
    below 8 nm where the analytic disc that the component emits is zero: the template disc
    carries a further 9 to 58 % (median 14 %, sphere mean per cell) of its in-support power
    outside the support of the emitted disc, power which the torus absorbs and re-emits as
    dust when it is obscured and which leaves with the escaping rays otherwise.
    Counting only the part above 8 nm drops that power from the budget and trends the
    absolute scale with the opening angle (-4 % to +9 %). By symmetry about the equator
    :math:`\tfrac12\int_0^\pi P(\theta)\sin\theta\,d\theta = \int_0^1 P(\mu)\,d\mu`.
    The sphere-mean disc plus dust is then :math:`L_{\rm scale}`, and every inclination keeps
    SKIRTOR's own flux relative to the others: the same :math:`s` multiplies the disc and the
    torus dust, so their power ratio at each inclination is the radiative-transfer one. The
    integral over :math:`\mu` is Gauss-Legendre of order ``INCLINATION_GL_ORDER`` on each
    interval between the library's inclination nodes and the torus edge, so each panel is one
    smooth stretch of the interpolant. ``disk`` is the template disc over its whole native
    range (the emitting component cuts it at 8 nm), and ``total`` is ``disk + dust``.

    Measured on the v3 library, the records conserve energy to 1.7 % rms over the 1920
    parameter cells: the sphere-mean disc plus dust differs from cell to cell by -23 % to
    +10 %, and its mean at each opening angle stays within 1.7 % of the overall mean. Counting
    the disc only above 8 nm gives 4.7 % rms and a trend from -7 % to +6 % with the opening
    angle. The per-point scale absorbs the library's residual and nothing else.

    A grid without ``spectra/norm`` is normalized the same way from the stored records, each
    on its own scale, so its power carries no inclination dependence.

    The separate components enable:

    - Applying different extinction laws to disk vs. torus dust
    - Computing polar dust from the disk component alone
    - Anisotropy corrections on individual components

    References
    ----------
    .. [1] M. Stalevski et al., MNRAS, 420, 2756 (2012). arXiv:1109.1286.
    .. [2] M. Boquien et al., "CIGALE," A&A, 622, A103 (2019).
       arXiv:1811.03094. https://doi.org/10.1051/0004-6361/201834156
    .. [3] F. N. Fritsch & R. E. Carlson, "Monotone Piecewise Cubic Interpolation,"
       SIAM J. Numer. Anal. 17, 238 (1980). https://doi.org/10.1137/0717021
    """
    from tengri.components.agn import _publication
    from tengri.components.agn._template_grid import skirtor_bolometric_nu

    raw = _load_grid_arrays(grid_path)

    if "disk" not in raw or "dust" not in raw:
        raise KeyError(
            "SKIRTOR grid lacks separate disk/dust components. "
            "Use a v3 grid from scripts/download_skirtor_templates.py "
            "or use create_skirtor_from_grid() for total-only mode."
        )

    cubes, has_norm = _physical_cubes(raw)
    if not has_norm:
        warnings.warn(
            f"SKIRTOR grid {grid_path!r} carries no spectra/norm: every record is on its own "
            "scale, so the disc and torus powers do not vary with inclination as SKIRTOR's "
            "radiative transfer does.",
            UserWarning,
            stacklevel=2,
        )

    # See note in create_skirtor_from_grid: wrap conversion in
    # ensure_compile_time_eval to keep the cached closure trace-safe. ``total`` is not
    # interpolated: it is the sum of the two interpolated components (the stored one equals
    # disk + dust to 1e-7, and a nonlinear interpolant would not keep the sum).
    with jax.ensure_compile_time_eval():
        dust_jax = jnp.array(cubes["dust"])
        wave_grid = jnp.array(raw["wave"])
        axes = tuple(jnp.array(ax) for ax in raw["axes"])
        disc_clear, disc_blocked = _split_at_torus_edge(jnp.array(cubes["disk"]), axes)
    param_axes, inc_axis = axes[:-1], axes[-1]
    # Node-exact PCHIP on every axis; an axis of two nodes is linear (the PCHIP of two nodes).
    param_kinds = tuple("pchip" if ax.shape[0] >= 3 else "linear" for ax in param_axes)
    inc_kinds = ("pchip" if inc_axis.shape[0] >= 3 else "linear",)

    def _at_inclination(by_inc, cos_inc):
        """PCHIP in cos i of an ``(n_inc, n_native)`` record."""
        return interp_nd_pchip(
            by_inc,
            (inc_axis,),
            (cos_inc,),
            kinds=inc_kinds,
            extrapolate=_cos_inc_extrapolate((inc_axis,)) if inc_kinds[0] == "pchip" else None,
        )

    def _rows_at(by_inc, cos_inc, oa_deg):
        """Disc and dust along ``cos_inc``; the disc steps where the torus covers it."""
        pick, law = _disc_side(cos_inc, oa_deg)
        record = _at_inclination(pick(by_inc["clear"], by_inc["blocked"]), cos_inc)
        return {"disk": law * record, "dust": _at_inclination(by_inc["dust"], cos_inc)}

    def skirtor_components(
        wavelength: jnp.ndarray,
        agn_log_lbol: float = DEFAULT_AGN_LOG_LBOL,
        agn_tau_skirtor: float = DEFAULT_AGN_TAU_SKIRTOR,
        agn_p_skirtor: float = DEFAULT_AGN_P_SKIRTOR,
        agn_q_skirtor: float = DEFAULT_AGN_Q_SKIRTOR,
        agn_oa_skirtor: float = DEFAULT_AGN_OA_SKIRTOR,
        agn_radius_ratio: float = DEFAULT_AGN_RADIUS_RATIO,
        agn_cos_inc: float = DEFAULT_AGN_COS_INC,
        frac_agn: float = 0.5,
        agn_torus_frac: float | None = None,  # deprecated; falls back to frac_agn
        **_kwargs,
    ) -> SKIRTORComponents:
        """SKIRTOR torus with separate disk and dust components.

        Parameters
        ----------
        wavelength : ndarray, shape (n_wave,)
            Wavelength grid. [Å]
        agn_log_lbol : float
            log₁₀(L_bol / L_sun). [dimensionless]
        agn_tau_skirtor : float
            Edge-on optical depth at 9.7 μm. [dimensionless]
        agn_p_skirtor : float
            Radial dust density power-law index. [dimensionless]
        agn_q_skirtor : float
            Polar dust density gradient index. [dimensionless]
        agn_oa_skirtor : float
            Torus half-opening angle. [degrees]
        agn_cos_inc : float
            Cosine of inclination. [dimensionless]
        frac_agn : float
            CIGALE-style AGN fraction (L_AGN / L_total) in a configurable band.
            [dimensionless, 0–1]
        agn_torus_frac : float, optional
            **Deprecated**: use frac_agn instead.

        Returns
        -------
        SKIRTORComponents
            Named tuple with ``disk``, ``dust``, ``total`` arrays,
            each shape (n_wave,) in [erg s⁻¹ Hz⁻¹].
        """
        # Handle deprecated parameter
        if agn_torus_frac is not None:
            luminosity_frac = agn_torus_frac
        else:
            luminosity_frac = frac_agn

        l_scale = 10.0**agn_log_lbol * _L_SUN * luminosity_frac
        point = _match_point_to_axes(
            (
                agn_tau_skirtor,
                agn_p_skirtor,
                agn_q_skirtor,
                agn_oa_skirtor,
                agn_radius_ratio,
                agn_cos_inc,
            ),
            axes,
        )
        # (n_inc, n_native): each cube interpolated over the five parameter axes, inclination
        # axis kept, so the sphere mean and the sightline value share one interpolation.
        by_inc = {
            key: interp_nd_pchip(cube, param_axes, point[:-1], kinds=param_kinds)
            for key, cube in (
                ("clear", disc_clear),
                ("blocked", disc_blocked),
                ("dust", dust_jax),
            )
        }

        # Sphere-mean power of the escaping disc plus the dust, in the cube's own units: the
        # quadrature of the powers at the Gauss-Legendre points of every inclination interval.
        mu_nodes, weight = disc_inclination_quadrature(
            inc_axis, agn_oa_skirtor, _publication.INCLINATION_GL_ORDER
        )

        def _power_at(mu):
            rows = {
                k: lam * wave_grid**2 / _C_AA_PER_S
                for k, lam in _rows_at(by_inc, mu, agn_oa_skirtor).items()
            }
            return skirtor_bolometric_nu(
                rows["disk"], wave_grid, floor=0.0
            ) + skirtor_bolometric_nu(rows["dust"], wave_grid, floor=0.0)

        mean_power = jnp.sum(weight * jax.vmap(_power_at)(mu_nodes))
        scale = l_scale / jnp.where(mean_power > 0.0, mean_power, 1.0)

        out = []
        # L_lambda-like, cube units.
        for lam in _rows_at(by_inc, point[-1], agn_oa_skirtor).values():
            sed_lam = resample_template(wavelength, wave_grid, lam, left=0.0, right=0.0)
            out.append(sed_lam * wavelength**2 / _C_AA_PER_S * scale)
        return SKIRTORComponents(disk=out[0], dust=out[1], total=out[0] + out[1])

    # The template's own wavelength nodes: a publication grid built on them integrates the
    # emitted (log-log interpolated) SED exactly, see ``_template_grid.native_bolometric_nu``.
    skirtor_components.native_wave = wave_grid
    # The template's own cos(inclination) nodes, ascending: the angle-integrated powers are
    # quadratures over this axis.
    skirtor_components.native_cos_inc = np.asarray(axes[-1], dtype=np.float64)
    return skirtor_components


def skirtor_disc_dust_ratio(
    wave: jnp.ndarray,
    disc_lambda_unreddened: jnp.ndarray,
    disc_ext_fac: jnp.ndarray,
    *,
    agn_tau_skirtor: float = DEFAULT_AGN_TAU_SKIRTOR,
    agn_p_skirtor: float = DEFAULT_AGN_P_SKIRTOR,
    agn_q_skirtor: float = DEFAULT_AGN_Q_SKIRTOR,
    agn_oa_skirtor: float = DEFAULT_AGN_OA_SKIRTOR,
    agn_radius_ratio: float = DEFAULT_AGN_RADIUS_RATIO,
    agn_cos_inc: float = DEFAULT_AGN_COS_INC,
    incl_wave: jnp.ndarray | None = None,
    _template=None,
) -> SkirtorDiscTie:
    r"""CIGALE disc/dust bolometric ratio ``R = lumin_disk / lumin_dust``.

    Replicates CIGALE ``skirtor2016.py`` so the composable AGN can tie the
    disc to the single ``agn_power`` reference (energy-conserving). The
    analytic disc shape is renormalized to the **face-on** SKIRTOR disc
    integral :math:`\int{\rm disk}(0)\,d\lambda`, reweighted by the library
    inclination ratio :math:`{\rm disk}(i)/{\rm disk}(0)`, reddened, and divided by
    the SKIRTOR dust integral:

    .. math::

        R = \frac{\int \hat s(\lambda)\,I_0\,
            \frac{D_i(\lambda)}{D_0(\lambda)}\,e(\lambda)\,d\lambda}
            {\int U_i(\lambda)\,d\lambda},
        \qquad I_0 = \int D_0(\lambda)\,d\lambda,

    where :math:`\hat s` is the unit-area analytic disc shape [1/Å],
    :math:`D_i` and :math:`D_0` are the library disc spectra at inclination
    :math:`i` and face-on [erg/s/Å, each on its stored scale], :math:`U_i` is the
    library dust spectrum [erg/s/Å] and :math:`e = 10^{-0.4 k E(B-V)}` the
    line-of-sight reddening (1 without it). At the §9 fiducial this yields
    R = 4.42 at i = 0 and 3.61 at i = 30 deg, CIGALE's ``lumin_disk/lumin_dust``
    to 0.2 % on the coarser library axis.

    The anisotropy of the accretion disc,
    :math:`L(\theta) \propto \cos\theta\,(1 + 2\cos\theta)` (quoted in the CIGALE
    ``skirtor2016`` source, Boquien et al. 2019), is in the library
    spectra: :math:`\int D_i/\int D_0 = \eta(i) = \cos i\,(1 + 2\cos i)/3` to 0.6 %
    for i <= 40 deg. :math:`R` therefore carries :math:`\eta` once, through
    :math:`D_i/D_0`, and no explicit factor enters. For sightlines through the torus
    (:math:`i > 90^\circ - {\rm oa}`) :math:`D_i/D_0` also carries the torus
    extinction of the disc.

    Parameters
    ----------
    wave : ndarray, shape (n_wave,)
        Rest-frame wavelength grid [Å].
    disc_lambda_unreddened : ndarray, shape (n_wave,)
        Analytic disc spectrum *before* reddening, any normalization
        (shape only is used). [erg/s/Å]
    disc_ext_fac : ndarray, shape (n_wave,)
        Line-of-sight reddening factor ``10^(-0.4·k·E(B-V))`` (1.0 = no
        reddening). [dimensionless]
    agn_tau_skirtor, agn_p_skirtor, agn_q_skirtor, agn_oa_skirtor, agn_cos_inc
        SKIRTOR grid parameters (edge-on τ_9.7, radial/polar density
        indices, half-opening angle, cos inclination).
    incl_wave : ndarray, shape (n_out,), optional
        Grid ``incl_ratio`` is returned on [Å]. Defaults to ``wave``. A caller
        that evaluates the disc on the library's own axis (so that ``R`` does not
        depend on its output grid) passes that axis as ``wave`` and its output
        grid here.

    Returns
    -------
    tie : SkirtorDiscTie
        ``(R, incl_ratio, R_faceon, faceon_shape_native, wave_native)`` -- see
        :class:`SkirtorDiscTie` for each field. ``R`` and ``R_faceon`` are the
        disc/dust bolometric ratios (reddened+inclination-weighted, and
        face-on un-reddened, respectively), ``incl_ratio`` is
        ``disk(i)/disk(0)`` on the CALLER's grid, and the last two fields
        carry the unit-integral face-on disc shape together with the native
        template grid it is normalized on. When the v3 grid (separate
        disk/dust components) is unavailable the ratios are 1.0,
        ``incl_ratio`` is ones, and the native pair degrades to the caller's
        own grid and shape.

    Raises
    ------
    TypeError
        If ``_template`` is neither a :class:`SkirtorDiscDustGrid` nor the
        4-field tuple it replaced.

    Notes
    -----
    **JIT-compatible**: yes, grid interpolation is pure JAX.

    The accretion disc is interpolated separately on dust-free sightlines
    (cos_inc > sin(oa), i.e. i < 90 deg - oa) and on obscured ones. On dust-free
    nodes the disc follows the anisotropy trend ``law(mu) = mu * (1 + 2 mu) / 3``
    as a transmission close to one; on obscured nodes it carries the torus
    extinction directly. The two transmissions are joined at the torus edge
    cos_inc = sin(oa), so the disc steps there rather than one PCHIP in cos i
    blending a dust-free record with an obscured one. The step has zero gradient
    contribution in inclination and opening angle. Values at library nodes are
    unchanged; values between nodes are an interpolation of the library
    transmissions, not SKIRTOR output. The record at the edge node
    (cos_inc == sin(oa)) is obscured and stays obscured.

    ``R_faceon`` carries the CIGALE-lineage grid's stored inclination
    normalization ``norm(0)/norm(i)`` (R64): the face-on disc integral and the
    observer-inclination dust integral are read from records stored on
    different luminosity scales, and this is the factor that puts them on one.
    The AGNfitter-rX SKIRTOR reductions behind ``skirtor_agnfitter*`` are
    dust-only, inclination-averaged libraries with no such normalization and
    do not reach this function.

    **The polar reference's remaining 2.8% is the SMC extinction curve.**
    Writing the polar share as ``x/(1 + x)`` with
    ``x = g(oa) . R_faceon . J``, where ``J = int(disc.(1 - e^-tau)) /
    int(disc)`` is the disc-shape-weighted absorbed fraction, the CIGALE
    comparison factors into ``R_faceon``'s own per-inclination quadrature
    times a constant **1.02809**, identical at i = 0, 30, 60 and 80. The
    cone factor ``g(40 deg) = 0.261007`` is common to both sides, so the
    constant is in ``J`` -- and ``J`` differs only through the extinction
    curve the polar screen applies.

    Measured at the fiducial (``disc='schartmann2005'``, ``E(B-V) = 0.03``,
    on the native grid): ``J`` = 0.216753119 with tengri's SMC curve against
    0.222831745 with CIGALE's, a factor **1.028044** -- so the SMC curve
    accounts for 2.80 of the 2.81 percentage points and leaves 0.004%.
    Decomposed by decade, 71.8% of the difference comes from 100 - 1000 A,
    14.7% from 1 - 10 um and 7.5% from 1000 - 3000 A.

    The two curves are two different published SMC parameterizations, not an
    error on either side. tengri's is Pei (1992, ApJ 395, 130) Table 4 SMC
    Bar, the six-component generalized Drude sum, normalized to
    ``k(5500 A) = 1`` and scaled by that table's own ``R_V = 2.93``;
    ``components.dust.attenuation.smc`` reproduces the paper's ``xi(lambda)``
    to a constant factor of 1.03445291 at every wavelength, the factor being
    exactly that normalization choice (Pei's analytic sum by itself implies
    ``A(V)/E(B-V) = 2.5806``). CIGALE's ``skirtor2016.k_ext`` instead uses the
    SMC power law ``k = 1.39 (lambda/um)^-1.2`` (Bongiorno et al. 2012, in the
    Prevot et al. 1984 family), which implies ``A(V)/E(B-V) = 2.848``, and
    below 100 nm swaps in a tabulated curve rescaled to match at that
    boundary -- which is why the EUV decade carries most of the difference.
    Per-wavelength ``k_CIGALE/k_tengri``: 1.0759 (912 A), 0.9897 (1216),
    1.0235 (2000), 0.9961 (3000), 0.9721 (5500), 1.2073 (1e4), 2.4317 (3e4),
    0.1073 (1e5).

    **Reference**: Implements CIGALE ``skirtor2016.py`` (Boquien+2019).

    References
    ----------
    - Stalevski et al. 2016, MNRAS, 458, 2288 (SKIRTOR)
    - Boquien et al. 2019, A&A, 622, A103 (CIGALE ``skirtor2016``; arXiv:1811.03094)
    - Pei 1992, ApJ, 395, 130 (the SMC Bar extinction curve tengri applies)
    - Prevot et al. 1984, A&A, 132, 389 (the SMC power-law family)
    - Bongiorno et al. 2012, MNRAS, 427, 3103 (the ``1.39 lambda^-1.2`` form)
    """
    # ``_template`` carries the disk/dust grid as a traced argument when the
    # forward model threaded it; loading it here instead bakes ~20 MB of
    # templates into the graph as constants.
    raw = _template if _template is not None else _load_raw_disk_dust_grid()
    if raw is None:
        # No native grid to normalize on, so the native pair degrades to the
        # caller's grid and its own unit-integral shape: the ratios are 1.0,
        # so nothing downstream is scaled by a number this fallback invented.
        #
        # Degenerate case: the disc integrates to zero on the caller's grid (a
        # disc block whose support lies entirely outside it, or a zeroed disc).
        # There is no shape to unit-normalize, so the documented value is a
        # zero shape -- the polar reference is then zero rather than the ~1e30
        # spike a 1e-30 floor would have produced. The denominator is selected
        # before the divide, not floored: both branches of a jnp.where are
        # differentiated and division's VJP carries -num/den**2, so a floored
        # denominator squares to 0.0 in float32 and poisons the live branch.
        _faceon_integral = jnp.trapezoid(disc_lambda_unreddened, wave)
        _faceon_live = _faceon_integral > 0.0
        return SkirtorDiscTie(
            R=jnp.asarray(1.0),
            incl_ratio=jnp.ones_like(wave),
            R_faceon=jnp.asarray(1.0),
            faceon_shape_native=jnp.where(
                _faceon_live,
                disc_lambda_unreddened / jnp.where(_faceon_live, _faceon_integral, 1.0),
                0.0,
            ),
            wave_native=jnp.asarray(wave),
            incl_native=jnp.ones_like(wave),
        )
    disk_jax, dust_jax, wave_grid, axes, norm_jax, disc_clear_jax, disc_blocked_jax = (
        _as_disc_dust_grid(raw)
    )

    def _native_point(cos_inc):
        return _match_point_to_axes(
            (
                jnp.asarray(agn_tau_skirtor),
                jnp.asarray(agn_p_skirtor),
                jnp.asarray(agn_q_skirtor),
                jnp.asarray(agn_oa_skirtor),
                jnp.asarray(agn_radius_ratio),
                jnp.asarray(cos_inc),
            ),
            axes,
        )

    # RAW interpolated L_λ templates on the NATIVE grid; NO per-component normalization
    # (preserves the disk/dust ratio) and NO wave resampling (CIGALE integrates
    # lumin_disk/lumin_dust on the SKIRTOR template grid; resampling onto the user grid
    # distorts the integrals → R ~10% off). PCHIP (node-EXACT) not triweight (a smoother):
    # the triweight kernel does not pass through grid nodes, distorting the disk/dust
    # *integral ratio* by ~10% even at exact-node params (R 2.45 vs CIGALE 2.22).
    # One read per inclination (#3884). The tables are joined on the nodes the read gathers,
    # so no whole cube is copied; norm has no wavelength axis and gets a unit one.
    norm_tables = () if norm_jax is None else (norm_jax[..., None],)
    pick, law_i = _disc_side(agn_cos_inc, agn_oa_skirtor)

    def _read(tables, cos_inc, join):
        values = interp_nd_pchip(
            (*tables, *norm_tables),
            axes,
            _native_point(cos_inc),
            extrapolate=_cos_inc_extrapolate(axes),
            window_map=lambda *windows: jnp.concatenate(join(*windows), axis=-1),
        )
        n_native = wave_grid.shape[0]
        return [values[start : start + n_native] for start in range(0, values.size, n_native)]

    dust_i_n, disc_i_n, *norm_i = _read(
        (dust_jax, disc_clear_jax, disc_blocked_jax),
        agn_cos_inc,
        lambda dust, clear, blocked, *norm: (dust, pick(clear, blocked), *norm),
    )
    disk_0_n, *norm_0 = _read((disk_jax,), 1.0, lambda *windows: windows)  # face-on

    # --- R on the native template grid (CIGALE convention) ---
    # Bring the analytic disc shape + reddening onto the native grid.
    disc_n = resample_template(wave_grid, wave, disc_lambda_unreddened, left=0.0, right=0.0)
    ext_n = resample_template(wave_grid, wave, disc_ext_fac, left=1.0, right=1.0)
    # The bolometric integrals of the polar reference are the power-law integrals of the
    # same interpolant ``resample_template`` builds, not a trapezoid over the 136 native
    # nodes (#2322). That is the converged value: a 4000-node trapezoid of the resampled
    # templates sits 1.5e-6 from it, and a trapezoid over the native nodes 6e-5.
    int_disk0 = loglog_integral(wave_grid, disk_0_n)
    # The shape is unit-normalized with the same log-log integral it is integrated with.
    # A trapezoid normalization here left ``loglog(shape_n)`` 0.39 % off unity, so R at
    # i = 0 read 4.40727 against R_faceon 4.42464 (#2319, #2322).
    shape_n = disc_n / jnp.maximum(
        loglog_integral(wave_grid, disc_n, nonpositive="trapezoid"),
        representable_denominator(1e-30),
    )
    disk_analytic = shape_n * int_disk0
    # Physical disc ratio disc(i)/disc(0). It follows the dust-free trend up to the torus edge
    # and drops only there. Beyond the template's 1e7 A cut the cubes carry the last ratio (#1512).
    phys_i = law_i * disc_i_n

    # Inclination normalization ``norm(0)/norm(i)``: the two records sit on different stored
    # scales (R64). Computed once and reused for incl_n and R_faceon below; 1.0 when norm is
    # absent.
    if norm_jax is None:
        incl_norm_ratio = jnp.asarray(1.0)
    else:
        # A non-positive interpolated norm can only come from an incompletely covered
        # regenerated grid (``norm = 0`` marks a cell with no template); degrade to 1.0
        # there rather than push an inf through every AGN component.
        (norm_i,), (norm_0,) = norm_i[0], norm_0[0]
        incl_norm_ratio = jnp.where(
            norm_i > 0.0,
            norm_0 / jnp.where(norm_i > 0.0, norm_i, 1.0),
            1.0,
        )
    # The inclination ratio is defined on the stored scale of each record, so convert the
    # physical ratio with the norm factor.
    incl_n = phys_i * incl_norm_ratio
    sk_disk_reddened = disk_analytic * incl_n * ext_n

    int_dust = jnp.maximum(loglog_integral(wave_grid, dust_i_n), 1e-30)
    # pcigale's rule on the truncated disc nodes (zeros): R keeps the trapezoid there.
    R = loglog_integral(wave_grid, sk_disk_reddened, nonpositive="trapezoid") / int_dust
    # ``R_faceon`` = ∫AGN1.disk(face-on, UN-reddened) / ∫dust, the ratio the
    # polar ``l_ext`` proxy needs (CIGALE l_ext = geom·∫AGN1.disk·(1-ext_fac)),
    # distinct from ``R`` (the reddened, inclination-weighted *observed* disc
    # used for the disc output bolometric).
    #
    # R64: the two integrals come from records at DIFFERENT inclinations, and
    # on the CIGALE-lineage grid each record is stored divided by its OWN
    # physical scale (``spectra/norm``, see :class:`SkirtorDiscDustGrid`), so
    # the quotient is meaningless until the face-on numerator is brought onto
    # the observer-inclination record's scale. That is exactly what CIGALE's
    # ``skirtor2016`` does one line before it uses the face-on disc:
    #
    #     AGN1.disk *= AGN1.norm / self.SKIRTOR2016.norm
    #
    # ``AGN1`` being the i=0 record and ``SKIRTOR2016`` the observer's, that
    # factor is ``norm(0)/norm(i)``: 1.0 face-on rising to 3.62 edge-on at
    # this grid's fiducial. It reaches ONE quantity and no other: the observed
    # disc ``SKIRTOR2016.disk = disk·SKIRTOR2016.disk/AGN1.disk`` divides it
    # straight back out, so ``R`` above is untouched, while the polar dust's
    # absorbed-power reference carries it in full. Without it ``R_faceon`` was
    # 4.4246 at every inclination (measured at i = 0, 30, 50, 60, 80, 90)
    # against CIGALE's 4.4331 → 16.103 rise, and the polar dust's share of the
    # AGN dust budget came out inclination-flat at 0.200035 against CIGALE's
    # 0.204988 (i=0) → 0.450589 (i=80): 2.4% low face-on, 2.25x low edge-on,
    # and invisible at the i=30 fiducial everything else is measured at.
    #
    # ``norm`` is parameter-shaped with no trailing wavelength axis, so the
    # same node-exact PCHIP interpolant returns it as a scalar. The factor was
    # computed above (before incl_n) and is reused here.
    R_faceon = int_disk0 * incl_norm_ratio / int_dust
    # ``incl_ratio`` on the *user* grid for the disc-shape reweighting.
    # Carry the last finite ratio outward so the inclination ratio
    # (disk(i)/disk(0)) continues smoothly beyond the template boundary rather
    # than collapsing to zero. The template extends to 1e8 A with an exact node
    # at 1e7 A (node 131/136), but the composable disc path resamples this onto
    # the model's panchromatic grid. Boundary zero-fill zeroed the disc component
    # at exactly the 1e7 A node and caused sed_agn_disc to collapse catastrophically
    # while sed_agn_torus remained smooth (#1512). The inclination ratio is
    # wavelength-independent inside the template (SKIRTOR scales one disc shape
    # by an inclination-dependent factor), so the last native value carries
    # smoothly beyond the boundary.
    incl_ratio = resample_template(
        wave if incl_wave is None else jnp.asarray(incl_wave),
        wave_grid,
        incl_n,
        left=0.0,
        right=incl_n[-1],
    )
    # ``incl_ratio`` = disk(i)/disk(0) is the wavelength-dependent SKIRTOR
    # inclination attenuation of the disc continuum (CIGALE
    # ``SKIRTOR.disk(i)/AGN1.disk(0)``); the caller applies it to the disc
    # output *shape* so the disc spectrum (not just its bolometric R) is
    # inclination-correct.
    #
    # ``shape_n`` and ``wave_grid`` travel out with the ratios because
    # ``R_faceon`` is only meaningful against a shape normalized on the SAME
    # grid: ``shape_n * (agn_power * R_faceon)`` is CIGALE's ``AGN1.disk``
    # rescaled to the joint budget, and CIGALE integrates the polar ``l_ext``
    # proxy over exactly this grid (``x=AGN1.wl``). Re-normalizing the shape
    # on a caller grid pairs a native-grid ratio with a caller-grid integral.
    return SkirtorDiscTie(
        R=R,
        incl_ratio=incl_ratio,
        R_faceon=R_faceon,
        faceon_shape_native=shape_n,
        wave_native=wave_grid,
        incl_native=incl_n,
    )


def skirtor_disc_dust_wave(template=None):
    """Wavelength axis of the SKIRTOR disk/dust library [Å], or ``None`` if unavailable.

    The grid :func:`skirtor_disc_dust_ratio` integrates on. A caller that
    evaluates the disc here, rather than on its own output grid, gets a tie
    (``R``, the face-on reference) that does not move with that grid.

    Parameters
    ----------
    template : SkirtorDiscDustGrid or tuple, optional
        The threaded library; loaded from disk when omitted.

    Returns
    -------
    ndarray, shape (n_native,) or None
    """
    raw = template if template is not None else _load_raw_disk_dust_grid()
    return None if raw is None else _as_disc_dust_grid(raw).wave_grid


@functools.cache
def _load_raw_disk_dust_grid_for(float_dtype_name: str) -> SkirtorDiscDustGrid | None:
    """Load the CIGALE-lineage SKIRTOR disk/dust template grids for R.

    Returns a :class:`SkirtorDiscDustGrid`, or ``None`` if the v3 grid
    (separate disk/dust components) is unavailable. ``_load_grid_arrays``
    has already reversed the descending ``cos_inclination`` axis (#1911), so
    the node-exact PCHIP interpolant used for R sees strictly-ascending
    coordinates -- and, since R64, has reversed ``norm`` along the same axis
    with them.

    Mechanism: caches are keyed on process float dtype so a float32 arm
    never hands its arrays to a float64 arm (#2275; same disease as #1392, #2024).
    """
    raw = _load_grid_arrays(_find_skirtor_grid())
    if "disk" not in raw or "dust" not in raw:
        return None
    with jax.ensure_compile_time_eval():
        disk_jax = jnp.array(raw["disk"])
        dust_jax = jnp.array(raw["dust"])
        wave_grid = jnp.array(raw["wave"])
        axes = tuple(jnp.array(ax) for ax in raw["axes"])
        norm_jax = jnp.array(raw["norm"]) if "norm" in raw else None
        disc_clear, disc_blocked = _disc_transmission_cubes(disk_jax, norm_jax, axes)
    return SkirtorDiscDustGrid(
        disk=disk_jax,
        dust=dust_jax,
        wave_grid=wave_grid,
        axes=axes,
        norm=norm_jax,
        disc_clear=disc_clear,
        disc_blocked=disc_blocked,
    )


@_fronts_cache(_load_raw_disk_dust_grid_for)
def _load_raw_disk_dust_grid() -> SkirtorDiscDustGrid | None:
    """Cached SKIRTOR disk/dust grids, keyed on the process float dtype.

    Mechanism: caches are keyed on process float dtype so a float32 arm
    never hands its arrays to a float64 arm (#2275; same disease as #1392, #2024).
    """
    float_dtype = _process_float_dtype_name()
    return _load_raw_disk_dust_grid_for(float_dtype)


class SKIRTORBundle(NamedTuple):
    """Both SKIRTOR libraries the composable AGN path needs, as one pytree.

    The torus block interpolates the dust cube, while the runner's
    CIGALE-joint normalization separately needs the raw disk/dust pair to
    form the ratio :math:`R`. Both are template libraries and both must
    thread, so one loader returns both rather than leaving the second to
    load itself mid-trace and bake ~20 MB in.

    Attributes
    ----------
    torus : SKIRTORGrid
        Dust-cube grid consumed by :func:`skirtor_sed`.
    disc_dust : SkirtorDiscDustGrid or None
        ``(disk, dust, wave_grid, axes, norm)`` for
        :func:`skirtor_disc_dust_ratio`; ``None`` when the on-disk grid
        predates the v3 split and carries no separate disk component.
    """

    torus: SKIRTORGrid
    disc_dust: SkirtorDiscDustGrid | None


def load_skirtor_grid(grid_path: str | None = None) -> SKIRTORGrid:
    """Load a SKIRTOR grid file into a threadable SKIRTORGrid pytree.

    Parameters
    ----------
    grid_path : str, optional
        Path to a SKIRTOR grid file. If None, auto-discovers the best available.

    Returns
    -------
    SKIRTORGrid
        Threadable template arrays (grid, wave_grid, axes, edges).

    Notes
    -----
    Public API for tests and research code. For production model loading,
    use ``load_skirtor_bundle()`` which loads both torus and disc_dust grids.
    """
    if grid_path is None:
        grid_path = _find_skirtor_grid()
    return _load_skirtor_grid_data(grid_path)


def load_skirtor_bundle() -> SKIRTORBundle:
    """Load both packaged SKIRTOR libraries (discovery + cache).

    This is the ``template_loader`` the SKIRTOR torus block registers.

    Returns
    -------
    SKIRTORBundle

    Raises
    ------
    FileNotFoundError
        If no SKIRTOR grid is present on disk.
    """
    return SKIRTORBundle(
        torus=_load_skirtor_default_grid(),
        disc_dust=_load_raw_disk_dust_grid(),
    )


# ── Auto-load tabulated SKIRTOR as the default ────────────────────


_GRID_SEARCH_PATHS = [
    "data/skirtor_templates_v3.h5",
    "data/skirtor_templates_v2.h5",
    "data/skirtor_templates.npz",
]

_NOT_FOUND_MSG = (
    "SKIRTOR templates not found (skirtor_templates_v3.h5, _v2.h5, or .npz). "
    "The analytic fallback has been removed because it produced scientifically "
    "incorrect results (3-temperature MBB, not radiative transfer). "
    "Download from: https://sites.google.com/site/skirtorus/sed-library "
    "or run: python scripts/download_skirtor_templates.py"
)


def _find_skirtor_grid() -> str:
    """Locate the best available SKIRTOR grid file on disk."""
    from tengri._data_setup import find_data

    # find_data searches every directory the old parents[4] walk reached, plus
    # $TENGRI_DATA_DIR (#1431), and keeps the v3 > v2 > npz preference order.
    found = find_data(*_GRID_SEARCH_PATHS)
    if found is not None:
        return str(found)
    raise FileNotFoundError(_NOT_FOUND_MSG)


def skirtor_radius_ratio_support(*, prefer_raw: bool = False) -> dict[str, tuple[float, float]]:
    """Range of ``agn_radius_ratio`` [dimensionless] the installed SKIRTOR grid covers.

    Parameters
    ----------
    prefer_raw : bool
        Read ``skirtor_raw_v4.h5`` when it is installed, as ``skirtor_stalevski`` does.

    Returns
    -------
    support : dict[str, tuple[float, float]]
        ``{"agn_radius_ratio": (lo, hi)}``, the extent of the stored axis. A grid
        without that axis holds one torus size, so both ends are the default.

    Raises
    ------
    FileNotFoundError
        If no SKIRTOR grid is installed.

    Notes
    -----
    **JIT-compatible**: not applicable -- composition-time only.
    """
    path = (_find_skirtor_raw_grid() if prefer_raw else None) or _find_skirtor_grid()
    if path.endswith(".h5"):
        import h5py

        with h5py.File(path, "r") as f:
            if "grid/radius_ratio" in f:
                axis = np.asarray(f["grid/radius_ratio"][:], dtype=np.float64)
                return {"agn_radius_ratio": (float(axis.min()), float(axis.max()))}
    return {"agn_radius_ratio": (DEFAULT_AGN_RADIUS_RATIO, DEFAULT_AGN_RADIUS_RATIO)}


def _find_skirtor_raw_grid() -> str | None:
    """Locate the faithful full-coverage SKIRTOR v4 grid, or None if absent.

    Built by ``scripts/build_skirtor_raw_grid.py``; carries the full
    ``ta,p,q,oa,R,i`` axes and the published radiative-transfer total.
    """
    from tengri._data_setup import find_data

    found = find_data("skirtor_raw_v4.h5")
    return str(found) if found is not None else None


def create_skirtor_raw_total_from_grid(grid_path: str) -> Callable:
    r"""Loader for the faithful v4 SKIRTOR grid: the published RT total SED.

    The v4 grid (``scripts/build_skirtor_raw_grid.py``) carries the full
    ``(tau_97, p, q, opening_angle, radius_ratio, inclination)`` axes and stores
    the **radiative-transfer total** (``.dat`` column 2), the disc + torus as
    Stalevski (2016) computed them, with no analytic-disc substitution. The
    returned function interpolates that total at any point (so a fixed parameter
    is just a slice) and scales it to the requested bolometric luminosity.

    Parameters
    ----------
    grid_path : str
        Path to a v4 SKIRTOR HDF5 grid.

    Returns
    -------
    callable
        ``fn(wavelength, agn_log_lbol, agn_tau_skirtor, agn_p_skirtor,
        agn_q_skirtor, agn_oa_skirtor, agn_radius_ratio, agn_cos_inc,
        frac_agn) -> L_nu [erg/s/Hz]``.

    Notes
    -----
    **JIT-compatible**: yes, node-exact PCHIP interpolation; grid load cached.
    """
    import h5py

    with h5py.File(grid_path, "r") as f:
        ta = f["grid/tau_97"][:]
        p = f["grid/p"][:]
        q = f["grid/q"][:]
        oa = f["grid/opening_angle"][:]
        rr = f["grid/radius_ratio"][:]
        ideg = f["grid/inclination_deg"][:]
        total = f["spectra/total_emission"][:]
        wave = f["wavelength"][:]

    with jax.ensure_compile_time_eval():
        total_j = jnp.array(total)
        wave_g = jnp.array(wave)
        axes = tuple(jnp.array(a) for a in (ta, p, q, oa, rr, ideg))
        nu_g = _C_AA_PER_S / wave_g
        order = jnp.argsort(nu_g)

    def fn(
        wavelength,
        agn_log_lbol,
        agn_tau_skirtor=DEFAULT_AGN_TAU_SKIRTOR,
        agn_p_skirtor=DEFAULT_AGN_P_SKIRTOR,
        agn_q_skirtor=DEFAULT_AGN_Q_SKIRTOR,
        agn_oa_skirtor=DEFAULT_AGN_OA_SKIRTOR,
        agn_radius_ratio=DEFAULT_AGN_RADIUS_RATIO,
        agn_cos_inc=DEFAULT_AGN_COS_INC,
        frac_agn=1.0,
        **_kwargs,
    ):
        i_deg = jnp.degrees(jnp.arccos(jnp.clip(agn_cos_inc, 0.0, 1.0)))
        point = (
            agn_tau_skirtor,
            agn_p_skirtor,
            agn_q_skirtor,
            agn_oa_skirtor,
            agn_radius_ratio,
            i_deg,
        )
        spec = library_lookup(total_j, axes, point)  # L_nu shape on wave_g
        l_scale = 10.0**agn_log_lbol * _L_SUN * frac_agn
        bolo = jnp.trapezoid(spec[order], nu_g[order])
        spec_n = spec * (l_scale / jnp.maximum(jnp.abs(bolo), representable_denominator(1e-100)))
        return resample_template(wavelength, wave_g, spec_n, left=0.0, right=0.0)

    return fn


@functools.cache
def _load_skirtor_default_for(float_dtype_name: str):
    """Load SKIRTOR template grid from file (total-only).

    Mechanism: caches are keyed on process float dtype so a float32 arm
    never hands its arrays to a float64 arm (#2275; same disease as #1392, #2024).
    """
    return create_skirtor_from_grid(_find_skirtor_grid())


@_fronts_cache(_load_skirtor_default_for)
def _load_skirtor_default():
    """Load SKIRTOR template grid, keyed on the process float dtype.

    Mechanism: caches are keyed on process float dtype so a float32 arm
    never hands its arrays to a float64 arm (#2275; same disease as #1392, #2024).
    """
    float_dtype = _process_float_dtype_name()
    return _load_skirtor_default_for(float_dtype)


@functools.cache
def _load_skirtor_components_for(float_dtype_name: str):
    """Load SKIRTOR template grid with separate components.

    Falls back to total-only if v3 grid is not available.

    Mechanism: caches are keyed on process float dtype so a float32 arm
    never hands its arrays to a float64 arm (#2275; same disease as #1392, #2024).
    """
    path = _find_skirtor_grid()
    try:
        return create_skirtor_components_from_grid(path)
    except KeyError:
        return None


@_fronts_cache(_load_skirtor_components_for)
def _load_skirtor_components():
    """Load SKIRTOR template grid, keyed on the process float dtype.

    Mechanism: caches are keyed on process float dtype so a float32 arm
    never hands its arrays to a float64 arm (#2275; same disease as #1392, #2024).
    """
    float_dtype = _process_float_dtype_name()
    return _load_skirtor_components_for(float_dtype)


def create_skirtor_disc_attenuation_from_grid(grid_path: str) -> Callable:
    r"""Build the SKIRTOR inclination-dependent disc-attenuation factor.

    Returns a callable that produces the wavelength-dependent ratio
    :math:`\rm SKIRTOR.disk(\lambda; i, \tau, p, q, oa) /
    SKIRTOR.disk(\lambda; i=0, \tau, p, q, oa)` (face-on baseline).
    Multiplied with the analytic Schartmann-2005 disc shape, this
    reproduces CIGALE ``skirtor2016.py:336`` (Boquien+2019)::

        SKIRTOR2016.disk = analytic × SKIRTOR.disk_at_i / AGN1.disk_at_face

    For face-on type-1 (i ≲ 90°−oa, e.g. i=30° with oa=40°), the
    ratio is near unity at most wavelengths; for type-2 sightlines it
    captures the clumpy self-attenuation through the equatorial torus
    that CIGALE's analytic-disc replacement is supposed to preserve.

    Parameters
    ----------
    grid_path : str
        Path to a v3 SKIRTOR HDF5 file with ``spectra/disk_emission``.

    Returns
    -------
    callable
        ``att_fn(wavelength, agn_tau_skirtor, agn_p_skirtor, agn_q_skirtor,
        agn_oa_skirtor, agn_cos_inc) -> ndarray`` of shape ``(n_wave,)``,
        dimensionless attenuation factor. Returns 1.0 everywhere when
        the disk grid is unavailable (v2 fallback).

    Notes
    -----
    **JIT-compatible**: yes, triweight interpolation in JAX.

    **Gradient-safe**: yes.
    """
    raw = _load_grid_arrays(grid_path)

    if "disk" not in raw:
        # v2 grid: no separate disc column, return identity attenuation
        def _identity_att(wavelength, *_, **__):
            return jnp.ones_like(jnp.asarray(wavelength))

        return _identity_att

    return functools.partial(skirtor_disc_attenuation_from_grid, _disc_atten_bundle(raw))


class SKIRTORDiscAttenGrid(NamedTuple):
    """SKIRTOR disc-column arrays for the inclination attenuation ratio.

    Carried as a pytree so the forward model can thread the ~10 MB disc cube
    into ``jax.jit`` as an argument instead of closing over it, which would
    freeze it into the graph as ``Constant`` ops (#1383).

    Attributes
    ----------
    disk : ndarray
        SKIRTOR disc template cube.
    wave_grid : ndarray, shape (n_wave,)
        Template rest-frame wavelength grid [Angstrom].
    axes : tuple of ndarray
        The SKIRTOR parameter axes.
    edges : tuple of ndarray
        Triweight bin edges derived from ``axes``.
    norm : ndarray, shape ``(*axes_shape)``, or None
        The per-record scale divided out of ``disk`` (no wavelength axis), so that
        ``disk * norm`` is comparable between inclinations. ``None`` for a file that
        carries no ``norm`` dataset.
    disc_clear, disc_blocked : ndarray, shape of ``disk``
        The disc relative to face-on, split at the torus edge; see
        :class:`SkirtorDiscDustGrid`, whose fields of the same name these are.
    """

    disk: jnp.ndarray
    wave_grid: jnp.ndarray
    axes: tuple[jnp.ndarray, ...]
    edges: tuple[jnp.ndarray, ...]
    norm: jnp.ndarray | None
    disc_clear: jnp.ndarray
    disc_blocked: jnp.ndarray


def _disc_atten_bundle(raw: dict) -> SKIRTORDiscAttenGrid:
    """Pack raw SKIRTOR arrays into a :class:`SKIRTORDiscAttenGrid`."""
    with jax.ensure_compile_time_eval():
        axes = tuple(jnp.array(ax) for ax in raw["axes"])
        disk = jnp.array(raw["disk"])
        norm = jnp.array(raw["norm"]) if "norm" in raw else None
        disc_clear, disc_blocked = _disc_transmission_cubes(disk, norm, axes)
        return SKIRTORDiscAttenGrid(
            disk=disk,
            wave_grid=jnp.array(raw["wave"]),
            axes=axes,
            edges=tuple(edges_for_grid(ax) for ax in axes),
            norm=norm,
            disc_clear=disc_clear,
            disc_blocked=disc_blocked,
        )


def skirtor_disc_attenuation_from_grid(
    grid: SKIRTORDiscAttenGrid | None,
    wavelength: jnp.ndarray,
    agn_tau_skirtor: float = DEFAULT_AGN_TAU_SKIRTOR,
    agn_p_skirtor: float = DEFAULT_AGN_P_SKIRTOR,
    agn_q_skirtor: float = DEFAULT_AGN_Q_SKIRTOR,
    agn_oa_skirtor: float = DEFAULT_AGN_OA_SKIRTOR,
    agn_radius_ratio: float = DEFAULT_AGN_RADIUS_RATIO,
    agn_cos_inc: float = DEFAULT_AGN_COS_INC,  # cos(30 deg)
    **_kwargs,
) -> jnp.ndarray:
    r"""Wavelength-dependent disc attenuation factor at a chosen inclination.

    Returns ``SKIRTOR.disk(i) / SKIRTOR.disk(i=0)`` interpolated onto the
    requested wavelength grid.

    Parameters
    ----------
    grid : SKIRTORDiscAttenGrid or None
        Disc-column template arrays, passed as an **argument** so they thread
        through JIT. ``None`` (a v2 grid, which carries no separate disc
        column) yields identity attenuation.
    wavelength : array_like, shape (n_wave,)
        Rest-frame wavelength [Angstrom].
    agn_tau_skirtor, agn_p_skirtor, agn_q_skirtor, agn_oa_skirtor : float, optional
        SKIRTOR grid coordinates.
    agn_radius_ratio, agn_cos_inc : float, optional
        SKIRTOR grid coordinates.

    Returns
    -------
    ndarray, shape (n_wave,)
        Attenuation factor, clipped to ``[0, 1.5]`` [dimensionless].

    Notes
    -----
    The disc is interpolated separately on dust-free and on obscured sightlines
    (:func:`_disc_side`), so it steps at the torus edge, i = 90 deg - oa.

    **JIT-compatible**: yes. **Gradient-safe**: yes, node-exact PCHIP on each side of the
    torus edge; the position of the step gives no gradient.
    """
    if grid is None:
        return jnp.ones_like(jnp.asarray(wavelength))

    wave_grid = device_table(grid.wave_grid)
    axes = tuple(device_table(a) for a in grid.axes)
    geometry = (
        agn_tau_skirtor,
        agn_p_skirtor,
        agn_q_skirtor,
        agn_oa_skirtor,
        agn_radius_ratio,
    )

    # One lookup per table: stacking them would copy whole cubes on every call.
    def _read(table, cos_inc, window_map=None):
        point = _match_point_to_axes((*geometry, cos_inc), axes)
        return library_lookup(table, axes, point, window_map=window_map)

    pick, law = _disc_side(agn_cos_inc, agn_oa_skirtor)
    record = _read(
        (device_table(grid.disc_clear), device_table(grid.disc_blocked)), agn_cos_inc, pick
    )
    # The cubes hold the disc relative to face-on on one scale; this factor returns the ratio
    # on the scale each record is stored on, as in ``skirtor_disc_dust_ratio``. A
    # non-positive ``norm`` marks a cell without a template.
    scale = 1.0
    if grid.norm is not None:
        norm = device_table(grid.norm)
        norm_i, norm_0 = _read(norm, agn_cos_inc), _read(norm, 1.0)
        scale = jnp.where(norm_i > 0.0, norm_0 / jnp.where(norm_i > 0.0, norm_i, 1.0), 1.0)
    # No face-on disc at this wavelength: no contribution.
    face_on = _read(device_table(grid.disk), 1.0)
    ratio_template = jnp.where(face_on > 1e-30, law * record * scale, 0.0)
    # Interpolate to user wave grid; clip to [0, 1.5] so numerical noise can't
    # introduce un-physically large amplifications (face-on baseline is the
    # maximum disc visibility).
    ratio = resample_template(wavelength, wave_grid, ratio_template, left=1.0, right=1.0)
    return jnp.clip(ratio, 0.0, 1.5)


@functools.cache
def _load_skirtor_disc_attenuation_for(float_dtype_name: str):
    """Build SKIRTOR disc attenuation pattern, cached.

    Returns an identity function when the v2 grid is used (no disc grid).

    Mechanism: caches are keyed on process float dtype so a float32 arm
    never hands its arrays to a float64 arm (#2275; same disease as #1392, #2024).
    """
    path = _find_skirtor_grid()
    return create_skirtor_disc_attenuation_from_grid(path)


@_fronts_cache(_load_skirtor_disc_attenuation_for)
def _load_skirtor_disc_attenuation():
    """Build SKIRTOR disc attenuation pattern, keyed on the process float dtype.

    Returns an identity function when the v2 grid is used (no disc grid).

    Mechanism: caches are keyed on process float dtype so a float32 arm
    never hands its arrays to a float64 arm (#2275; same disease as #1392, #2024).
    """
    float_dtype = _process_float_dtype_name()
    return _load_skirtor_disc_attenuation_for(float_dtype)


@functools.cache
def load_skirtor_disc_atten_grid_for(float_dtype_name: str) -> SKIRTORDiscAttenGrid | None:
    """Load the packaged SKIRTOR disc-column arrays (discovery + cache).

    This is the ``template_loader`` the SKIRTOR-attenuated disc block
    registers, so the forward model can hoist the ~10 MB disc cube out of
    the JIT trace.

    Returns
    -------
    SKIRTORDiscAttenGrid or None
        ``None`` for a v2 grid, which carries no separate disc column;
        the attenuation is then identity.

    Raises
    ------
    FileNotFoundError
        If no SKIRTOR grid is present on disk.

    Mechanism: caches are keyed on process float dtype so a float32 arm
    never hands its arrays to a float64 arm (#2275; same disease as #1392, #2024).
    """
    raw = _load_grid_arrays(_find_skirtor_grid())
    if "disk" not in raw:
        return None
    return _disc_atten_bundle(raw)


@_fronts_cache(load_skirtor_disc_atten_grid_for)
def load_skirtor_disc_atten_grid() -> SKIRTORDiscAttenGrid | None:
    """Load the packaged SKIRTOR disc-column arrays, keyed on the process float dtype.

    This is the ``template_loader`` the SKIRTOR-attenuated disc block
    registers, so the forward model can hoist the ~10 MB disc cube out of
    the JIT trace.

    Returns
    -------
    SKIRTORDiscAttenGrid or None
        ``None`` for a v2 grid, which carries no separate disc column;
        the attenuation is then identity.

    Raises
    ------
    FileNotFoundError
        If no SKIRTOR grid is present on disk.

    Mechanism: caches are keyed on process float dtype so a float32 arm
    never hands its arrays to a float64 arm (#2275; same disease as #1392, #2024).
    """
    float_dtype = _process_float_dtype_name()
    return load_skirtor_disc_atten_grid_for(float_dtype)


def skirtor_disc_attenuation(*args, _template: SKIRTORDiscAttenGrid | None = None, **kwargs):
    r"""SKIRTOR inclination-dependent disc attenuation factor (auto-loaded).

    Identity-1.0 when the v3 disc grid is unavailable (v2 fallback). See
    :func:`skirtor_disc_attenuation_from_grid` for the signature and physics.

    Parameters
    ----------
    _template : SKIRTORDiscAttenGrid, optional
        Pre-loaded disc arrays, threaded in as a JIT argument by the forward
        model. When ``None`` (default) the grid is loaded from disk and: if
        this call happens under trace: baked into the graph as constants.
    """
    if _template is not None:
        return skirtor_disc_attenuation_from_grid(_template, *args, **kwargs)
    return _load_skirtor_disc_attenuation()(*args, **kwargs)


def skirtor_sed(*args, **kwargs):
    """SKIRTOR torus SED (auto-loaded from tabulated templates).

    This function uses the tabulated Stalevski+2016 template grid
    with 5D triweight interpolation.

    Parameters
    ----------
    wavelength : array_like, shape (n_wave,)
        Rest-frame wavelength grid [Angstrom].
    agn_log_lbol : float, optional
        AGN bolometric luminosity [log10(L_sun)]. Default: 10.0.
    agn_tau_skirtor : float, optional
        V-band optical depth of torus [dimensionless]. Default: 7.0.
        Range: ~1–15 (grid-dependent).
    agn_p_skirtor : float, optional
        Radial dust distribution power-law index [dimensionless].
        Default: 1.0. Range: ~0–2 (grid-dependent).
    agn_q_skirtor : float, optional
        Radial dust distribution power-law index (temperature profile)
        [dimensionless]. Default: 1.0. Range: ~0–2 (grid-dependent).
    agn_oa_skirtor : float, optional
        Half-opening angle of the torus [degrees]. Default: 40.0.
        Range: ~10–80° (grid-dependent).
    agn_cos_inc : float, optional
        Cosine of inclination angle [dimensionless, 0–1].
        Default: 0.5 (60°).
    agn_torus_frac : float, optional
        Fraction of bolometric luminosity from torus [dimensionless, 0–1].
        Default: 0.5.
    _template : callable, optional
        Pre-loaded template function (for JIT threading). When provided,
        uses this instead of the module-level cached loader. Internal use.
    **kwargs
        Additional keyword arguments (ignored for compatibility).

    Returns
    -------
    ndarray, shape (n_wave,)
        Spectral luminosity density L_ν [erg/s/Hz].

    Notes
    -----
    **JIT-compatible**: yes, delegates to cached grid function or
    pre-loaded template (when _template is threaded).

    See ``create_skirtor_from_grid`` for full parameter documentation and
    grid-dependent ranges.
    """
    # Allow the template to be threaded as a JIT runtime input. Preferred form
    # is a SKIRTORGrid pytree of arrays (threads as a runtime arg, small
    # compile); a legacy closure is still accepted (#1198).
    _template = kwargs.pop("_template", None)

    # Resolve wavelength from positional or keyword argument
    if args:
        wavelength = args[0]
        rest_args = args[1:]
    else:
        try:
            wavelength = kwargs.pop("wavelength")
        except KeyError as e:
            msg = "skirtor_sed() missing required argument 'wavelength'"
            raise TypeError(msg) from e
        rest_args = ()

    if isinstance(_template, SKIRTORGrid):
        return _skirtor_grid_sed(wavelength, _template, *rest_args, **kwargs)
    if _template is not None:
        return _template(wavelength, *rest_args, **kwargs)
    return _skirtor_grid_sed(wavelength, _load_skirtor_default_grid(), *rest_args, **kwargs)


def skirtor_components(*args, **kwargs) -> SKIRTORComponents:
    """SKIRTOR torus with separate disk/dust (auto-loaded).

    Requires a v3 grid file. See ``create_skirtor_components_from_grid``.

    Parameters
    ----------
    wavelength : array_like, shape (n_wave,)
        Rest-frame wavelength grid [Angstrom].
    agn_log_lbol : float, optional
        AGN bolometric luminosity [log10(L_sun)]. Default: 10.0.
    agn_tau_skirtor : float, optional
        V-band optical depth of torus [dimensionless]. Default: 7.0.
    agn_p_skirtor : float, optional
        Radial dust distribution power-law index [dimensionless].
        Default: 1.0.
    agn_q_skirtor : float, optional
        Temperature profile power-law index [dimensionless]. Default: 1.0.
    agn_oa_skirtor : float, optional
        Half-opening angle of the torus [degrees]. Default: 40.0.
    agn_cos_inc : float, optional
        Cosine of inclination angle [dimensionless, 0–1].
        Default: 0.5 (60°).
    frac_agn : float, optional
        AGN fraction (CIGALE-style). Preferred parameter. Default: 0.5.
    agn_torus_frac : float, optional
        **Deprecated**: use frac_agn instead. Falls back to this if
        frac_agn is not provided.
    _template : callable, optional
        Pre-loaded template function (for JIT threading). When provided,
        uses this instead of the module-level cached loader. Internal use.
    **kwargs
        Additional keyword arguments (ignored for compatibility).

    Returns
    -------
    SKIRTORComponents
        Named tuple with ``disk``, ``dust``, ``total`` arrays, each
        shape (n_wave,) with units [erg/s/Hz].

    Raises
    ------
    RuntimeError
        If no v3 grid with separate components is available.

    Notes
    -----
    **JIT-compatible**: yes, delegates to cached grid function or
    pre-loaded template (when _template is threaded).
    """
    # Allow the template to be threaded as a JIT runtime input
    _template = kwargs.pop("_template", None)

    # Handle deprecated agn_torus_frac → frac_agn migration
    if "frac_agn" not in kwargs and "agn_torus_frac" in kwargs:
        kwargs["frac_agn"] = kwargs.pop("agn_torus_frac")

    if _template is not None:
        fn = _template
    else:
        fn = _load_skirtor_components()
    if fn is None:
        raise RuntimeError(
            "Separate SKIRTOR components require a v3 grid file. "
            "Run: python scripts/download_skirtor_templates.py --input-dir <raw-files>"
        )
    return fn(*args, **kwargs)


# Deprecated: "_analytic" was a misnomer; SKIRTOR is a template-grid
# interpolation, not a closed-form model. Use skirtor_sed. Removed in v1.0.
skirtor_analytic = deprecated_alias(
    skirtor_sed, old_name="skirtor_analytic", new_name="skirtor_sed"
)

# SPDX-License-Identifier: BSD-3-Clause
r"""Spectrum-weighted IGM transmission for the non-stellar LUT photometry.

Under ``WavePrecomp`` the stellar continuum carries the IGM inside its sub-band
quadrature. Every other contributor arrives at :meth:`Observation.predict_via_precomp`
as a band flux and used to be multiplied by the filter-averaged transmission

.. math::

   \langle T\rangle_b = \frac{\int T\,R_b\,w\,d\lambda}{\int R_b\,w\,d\lambda},

which forms :math:`\langle S\rangle\langle T\rangle` where the flux needs
:math:`\langle S T\rangle`. For nebular emission near Ly-alpha that is the
dominant error of the LUT at high redshift: a Cue model at z = 7.3 read F115W
+10.3 % against the exact path, its Ly-alpha line sitting on the break.

Where the component's own dense spectrum :math:`S_c` exists at runtime (it is
what its band flux was integrated from), its band transmission is instead

.. math::

   T_{c,b} = \frac{\int S_c\,T\,R_b\,w\,d\lambda}{\int S_c\,R_b\,w\,d\lambda},

and the band flux :math:`F_{c,b}` enters as :math:`F_{c,b} T_{c,b}`. This is
the exact path's integral whenever :math:`S_c` is the spectrum :math:`F_{c,b}`
came from, including its dust screen. Where it is not (the nebular grid of
``FeaturePrecomp`` publishes no dense spectrum; a single-screen dust model
screens the nebular bucket at the effective wavelength), the weight is the
closest spectrum available and a zero spectrum falls back to
:math:`\langle T\rangle_b`, i.e. to the behavior before this module.

JIT-compatible: pure ``jnp``; the reachable-filter indices are build-time
constants.
"""

from __future__ import annotations

import jax.numpy as jnp

from tengri.observation.line_projection import (
    line_band_lnu,
    line_screen,
    nebular_line_split,
    shock_line_split,
)
from tengri.utils.band_projection import project_bands

__all__ = [
    "igm_weighted_parts",
    "line_igm_correction",
    "spectral_igm_correction",
    "subband_igm_correction",
]


def _sum_seds(*seds):
    live = [s for s in seds if s is not None]
    if not live:
        return None
    out = live[0]
    for s in live[1:]:
        out = out + s
    return out


def igm_weighted_parts(derived, dust_mode: str, line_splits: tuple, wave) -> list[tuple]:
    """Each non-stellar band contribution to the LUT total, with its dense spectrum.

    Mirrors how :meth:`Observation.predict_via_precomp` assembles the total in
    each dust branch, so every band flux listed here is exactly the term that
    reached ``total_lnu``.

    Parameters
    ----------
    derived : DerivedState
        The forward state's derived keys.
    dust_mode : {"two_component", "single", "none"}
        Which dust branch the projector took.
    line_splits : tuple
        Nebular and shock LineSplits for the dust-free case, in that order.
    wave : ndarray, shape (n_wave,)
        Rest wavelength grid [Angstrom].

    Returns
    -------
    list of (ndarray, ndarray or None, LineSplit or None)
        ``(band flux, shape (n_filters,) [erg/s/Hz], dense rest spectrum,
        shape (n_wave,) [erg/s/Hz], LineSplit)`` triples. Bands carried by a
        component with no spectrum here keep the filter-averaged transmission.
    """
    get = derived.get
    parts = []
    neb, shock = get("nebular_phot_lnu_precomp"), get("shock_phot_lnu_precomp")
    # A nebular band served as screened sub-band chunks is weighted chunk by chunk (and line
    # by line) by the caller: listing it here too would apply its IGM correction twice.
    neb_chunked = get("nebular_phot_lnu_subband_screened_precomp") is not None
    sed_neb, sed_shock = get("sed_nebular"), get("sed_shock")

    if dust_mode == "two_component":
        neb_att = get("nebular_phot_lnu_attenuated_precomp")
        sed_neb_att = get("sed_nebular_attenuated_precomp")
        sed_neb_int = get("sed_nebular_intrinsic")
        if neb_chunked:
            pass
        elif neb_att is not None and sed_neb_att is not None and sed_neb_int is not None:
            split = nebular_line_split(derived, sed_neb_att, wave, intrinsic=sed_neb_int)
            parts.append((neb_att, sed_neb_att, split))
        elif neb is not None:
            screen = get("dust_diff_attenuation_precomp") * get("dust_bc_attenuation_precomp")
            parts.append((screen * neb, sed_neb, None))
        shock_att = get("shock_phot_lnu_attenuated_precomp")
        sed_shock_att = get("sed_shock_attenuated_precomp")
        if shock_att is not None and sed_shock_att is not None:
            split = shock_line_split(derived, sed_shock_att, wave, intrinsic=sed_shock)
            parts.append((shock_att, sed_shock_att, split))
    elif dust_mode == "single":
        # The dust component screens the nebular and the shock band flux at their emission
        # (``*_phot_lnu_attenuated_precomp``); it republishes the attenuated dense nebular
        # spectrum as ``sed_nebular``.
        screen = get("dust_attenuation_precomp")
        neb_att = get("nebular_phot_lnu_attenuated_precomp")
        sed_neb_int = get("sed_nebular_intrinsic")
        if neb_chunked:
            pass
        elif neb_att is not None and sed_neb is not None and sed_neb_int is not None:
            split = nebular_line_split(derived, sed_neb, wave, intrinsic=sed_neb_int)
            parts.append((neb_att, sed_neb, split))
        elif neb is not None:
            parts.append((screen * neb, sed_neb, None))
        shock_att = get("shock_phot_lnu_attenuated_precomp")
        sed_shock_att = get("sed_shock_attenuated_precomp")
        if shock_att is not None and sed_shock_att is not None:
            split = shock_line_split(derived, sed_shock_att, wave, intrinsic=sed_shock)
            parts.append((shock_att, sed_shock_att, split))
    else:
        # The nebular grid serves its band flux as sub-band chunks instead, which
        # :func:`subband_igm_correction` weights.
        if neb is not None and get("nebular_phot_lnu_subband_precomp") is None:
            split = line_splits[0] if len(line_splits) > 0 else None
            parts.append((neb, sed_neb, split))
        if shock is not None:
            split = line_splits[1] if len(line_splits) > 1 else None
            parts.append((shock, sed_shock, split))

    agn_att = get("agn_phot_lnu_attenuated_precomp")
    if agn_att is not None:
        parts.append((agn_att, get("sed_agn_attenuated_precomp"), None))
    elif get("agn_phot_lnu_precomp") is not None:
        parts.append((get("agn_phot_lnu_precomp"), get("sed_agn"), None))
    return parts


def spectral_igm_correction(
    parts, transmission, reach, wave, bands, z, band_factor, foreground=None
):
    r"""Correction from the band-averaged transmission to each spectrum's own :math:`T_{c,b}`.

    Parameters
    ----------
    parts : list of (ndarray, ndarray or None, LineSplit or None)
        From :func:`igm_weighted_parts`.
    transmission : ndarray, shape (n_wave,)
        IGM transmission on the rest grid at ``z`` [dimensionless].
    reach : ndarray of int, shape (n_reach,)
        Filters the IGM can reach; every other band is left untouched.
    wave : ndarray, shape (n_wave,)
        Rest wavelength grid [Angstrom].
    bands : BandSpec
        The observation's band spec, the one the band fluxes were integrated with.
    z : float
        Redshift.
    band_factor : ndarray, shape (n_filters,)
        :math:`\langle T\rangle_b`, which the caller has already applied.
    foreground : ndarray, shape (n_wave,), optional
        Foreground transmission on ``wave``, for the lines that left the node grid.

    Returns
    -------
    ndarray, shape (n_filters,)
        :math:`\sum_c F_{c,b}\,(T_{c,b} - \langle T\rangle_b)` [erg/s/Hz], zero
        outside ``reach`` and wherever a spectrum is absent or zero in the band.

    Notes
    -----
    **JIT-compatible**: yes.
    """
    n_filters = band_factor.shape[0]
    t_avg = band_factor[reach]
    correction = jnp.zeros(n_filters, dtype=band_factor.dtype)
    for band_flux, sed, split in parts:
        if sed is None:
            continue
        if split is not None:
            S_c = sed - split.nodes
            num = (
                project_bands(S_c, wave, bands, z, node_transmission=transmission, select=reach)
                + line_band_lnu(
                    split,
                    bands.padded()[0],
                    bands.padded()[1],
                    z,
                    bands.convention,
                    transmission_at_lines=line_screen(split.igm, split.waves, wave, foreground),
                )[reach]
            )
            den = (
                project_bands(S_c, wave, bands, z, select=reach)
                + line_band_lnu(
                    split,
                    bands.padded()[0],
                    bands.padded()[1],
                    z,
                    bands.convention,
                    transmission_at_lines=1.0,
                )[reach]
            )
            live = den != 0.0
            t_own = jnp.where(live, num / jnp.where(live, den, 1.0), t_avg)
        else:
            num = project_bands(sed, wave, bands, z, node_transmission=transmission, select=reach)
            den = project_bands(sed, wave, bands, z, select=reach)
            live = den != 0.0
            t_own = jnp.where(live, num / jnp.where(live, den, 1.0), t_avg)
        correction = correction.at[reach].add(band_flux[reach] * (t_own - t_avg))
    return correction


def subband_igm_correction(
    chunks,
    nodes_rest,
    transmission,
    wave,
    reach,
    band_factor,
    t_at_nodes=None,
    continuum=None,
):
    r"""Correction for a band flux served as sub-band chunks, with no dense spectrum.

    The nebular grid serves a dusty model's nebular band flux as screened chunks
    :math:`\Phi_k` at flux-weighted rest nodes :math:`\lambda_k` (#2570) and never
    materializes the spectrum :func:`spectral_igm_correction` would weight by.
    Each chunk instead takes :math:`T` at its own node, the K-point form the
    stellar continuum used before the exact fold (#1135), so the band moves from
    :math:`\langle T\rangle_b\sum_k\Phi_k` to :math:`\sum_k\Phi_k T(\lambda_k)` (#2679).

    Parameters
    ----------
    chunks : ndarray, shape (n_filters, n_subbands)
        Screened sub-band band fluxes [erg/s/Hz].
    nodes_rest : ndarray, shape (n_filters, n_subbands)
        Their rest-frame nodes [Angstrom]. Unused when ``t_at_nodes`` is given.
    transmission : ndarray, shape (n_wave,)
        IGM transmission on the rest grid at the runtime redshift. Unused when
        ``t_at_nodes`` is given.
    wave : ndarray, shape (n_wave,)
        Rest wavelength grid [Angstrom]. Unused when ``t_at_nodes`` is given.
    reach : ndarray of int, shape (n_reach,)
        Filters the IGM can reach.
    band_factor : ndarray, shape (n_filters,)
        The band-averaged transmission the caller already applied.
    t_at_nodes : ndarray, shape (n_filters, n_subbands) or None
        Per-chunk transmission already evaluated where it lives, used in place of
        interpolating ``transmission`` at ``nodes_rest``. The line rows of a
        dust-free nebular grid carry the transmission averaged over each rendered
        line profile; only the continuum chunks read ``T`` off the coarse rest
        grid at their nodes.
    continuum : tuple ``(n_cont, shape, shape_waves, bands, z)`` or None
        When given, the last ``n_cont`` chunks read the transmission averaged over the
        nebular continuum (:func:`nebular_continuum_transmission`) in place of the one at
        their nodes: a few nodes per band do not resolve the Lyman-alpha step (#4568).
        ``shape``, shape (n_shape,), is the continuum after the dust screen, up to a
        constant factor [dimensionless]; ``shape_waves`` its rest wavelengths [Angstrom];
        ``bands`` the observation's ``BandSpec``; ``z`` the redshift [dimensionless].

    Returns
    -------
    ndarray, shape (n_filters,)
        :math:`\sum_k \Phi_k (T(\lambda_k) - \langle T\rangle_b)` [erg/s/Hz], zero
        outside ``reach``.

    Notes
    -----
    **JIT-compatible**: yes.
    """
    if t_at_nodes is None:
        t_at_nodes = jnp.interp(nodes_rest[reach], wave, transmission)
    else:
        t_at_nodes = t_at_nodes[reach]
    if continuum is not None:
        n_cont, shape, shape_waves, bands, z = continuum
        t_cont, holds = nebular_continuum_transmission(
            shape, shape_waves, bands, z, reach, jnp.interp(shape_waves, wave, transmission)
        )
        t_at_nodes = t_at_nodes.at[:, -n_cont:].set(
            jnp.where(holds[:, None], t_cont[:, None], t_at_nodes[:, -n_cont:])
        )
    delta = jnp.sum(chunks[reach] * (t_at_nodes - band_factor[reach][:, None]), axis=-1)
    return jnp.zeros_like(band_factor).at[reach].add(delta)


def nebular_continuum_transmission(cont_shape, wave, bands, z, reach, rest_t):
    r"""Band transmission of the IGM weighted by the nebular continuum, and where it holds.

    .. math::

       T_b = \frac{\int S_\nu\,T\,T_b^{\rm filt}\,w\,d\lambda}
                  {\int S_\nu\,T_b^{\rm filt}\,w\,d\lambda}

    with :math:`S_\nu` the continuum after the dust screen [dimensionless], :math:`T` the
    transmission [dimensionless], :math:`T_b^{\rm filt}` the filter curve and :math:`w` the
    bandpass weight.

    Parameters
    ----------
    cont_shape : ndarray, shape (n_shape,)
        Continuum spectrum up to a constant factor [dimensionless], dust screen included.
    wave : ndarray, shape (n_shape,)
        Its rest wavelengths [Angstrom].
    bands : BandSpec
        The observation's bands.
    z : float
        Redshift [dimensionless].
    reach : ndarray of int, shape (n_reach,)
        Filters the IGM can reach.
    rest_t : ndarray, shape (n_shape,)
        IGM transmission at ``wave`` [dimensionless].

    Returns
    -------
    transmission : ndarray, shape (n_reach,)
        :math:`T_b` [dimensionless]; zero where the shape has no light in the band.
    holds : ndarray of bool, shape (n_reach,)
        Whether the shape has light in the band and covers it to the red end. A band that
        reaches past ``wave`` starts above Lyman-alpha.

    Notes
    -----
    **JIT-compatible**: yes.

    Approximation: the shape is the one at the center of the table's axes, and exact for it.
    Measured on the ``prsc`` CLOUDY grid for a 3 Myr population, log U from -3.9 to -1.1 and
    log Z from -1.4 to 0.15: the continuum moves by at most 1.7 % in sdss_z and hsc_z at z = 6
    and in jwst_f115w at z = 8, and by 5.8 % in hsc_y at z = 8. In hsc_i at z = 6, which is
    nearly dark and where the continuum is 0.2 % of the light, it moves by up to 19 %.
    In jwst_f090w at z = 7 the error of the continuum grows from 4 % to 19 % at log U = -3.9,
    log Z = -1.3, and is at most 23 % anywhere in that range (47 % with one factor for the
    whole band); the band flux stays within 0.17 %.
    """
    both = jnp.stack([cont_shape * rest_t, cont_shape])  # one filter interpolation for the two
    num, den = project_bands(both, wave, bands, z, select=reach).T
    lit = den > 0.0
    covered = jnp.asarray(bands.padded()[0].max(axis=1))[reach] <= wave[-1] * (1.0 + z)
    return jnp.where(lit, num / jnp.where(lit, den, 1.0), 0.0), lit & covered


def line_igm_correction(line_bands, line_transmission, reach, band_factor):
    r"""Correction for the grid's emission lines, each read at its profile-averaged transmission.

    The nebular grid serves one band flux :math:`F_{jb}` per SED line (a Gaussian profile through
    the filter, no IGM). The band factor :math:`\langle T\rangle_b` has already multiplied the
    whole nebular flux, so each line adds :math:`F_{jb}(T_j - \langle T\rangle_b)`.

    Parameters
    ----------
    line_bands : ndarray, shape (n_lines, n_filters)
        Per-line band flux without the IGM [erg/s/Hz].
    line_transmission : ndarray, shape (n_lines,)
        IGM transmission averaged over each line's Gaussian profile [dimensionless].
    reach : ndarray of int, shape (n_reach,)
        Filters the IGM can reach.
    band_factor : ndarray, shape (n_filters,)
        The band-averaged transmission the caller already applied.

    Returns
    -------
    ndarray, shape (n_filters,)
        :math:`\sum_j F_{jb}(T_j - \langle T\rangle_b)` [erg/s/Hz], zero outside ``reach``.

    Notes
    -----
    **JIT-compatible**: yes.
    """
    diff = line_transmission[:, None] - band_factor[reach][None, :]
    delta = jnp.sum(line_bands[:, reach] * diff, axis=0)
    return jnp.zeros_like(band_factor).at[reach].add(delta)

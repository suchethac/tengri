# SPDX-License-Identifier: BSD-3-Clause
r"""Emission lines in the exact band projection: the line, not its node spike (#4255).

A line is rendered onto the rest wavelength grid as a spike on one or two nodes
(``render_nebular_lines``). Integrating that spectrum
through a filter reads the spike through the transmission interpolated between nodes, so a
line near a sharp filter edge contributes whatever the node spacing puts inside the edge: a
line 2.4 A outside a band leaked 20% of the shock light of GALEX FUV.

The projection therefore takes the lines out of the grid integral and adds them back
analytically:

.. math::

    \langle L_\nu\rangle_b = \langle L_\nu^{\rm cont}\rangle_b
        + \sum_j L_j\,T_{\rm IGM}(\lambda_j)\,r_{jb},

where :math:`L_\nu^{\rm cont}` is the SED with the (attenuated, IGM-weighted) line deposit
subtracted, :math:`L_j` the attenuated line luminosity [erg/s] and :math:`r_{jb}` the Gaussian
band response of :func:`~tengri.utils.band_projection.line_band_weights_padded`, smooth in the
redshift, the width and the center. The spectrum itself is unchanged.

The emitters publish the pieces in ``state.derived``: ``line_band_waves`` and
``line_sigma_kms`` (the rendered centers and widths), the line luminosities as
``log_line_band_lums`` and ``line_band_amp``, ``line_band_deposit`` (the rendered line light
node by node) and, from the dust component that ran, the screens ``sed_nebular_screen`` and
``sed_shock_screen``. Dust multiplies ``sed_nebular`` node by node, so the deposit times the
node's transmission is the attenuated deposit exactly.

A luminosity is carried as ``amp * 10**log_lum`` (:func:`split_amplitude`): for a lit line
``amp`` is 1 and ``log_lum`` its log10, for a dark one ``amp`` is the luminosity itself (0)
and ``log_lum`` a nonzero reference, so the band stays linear in the line amplitude through
zero and no erg/s value is formed (float32).
"""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp

from tengri.utils.band_projection import line_band_weights_padded
from tengri.utils.gaussian_segments import gaussian_cell_fractions
from tengri.utils.physics_constants import C_KM_S
from tengri.utils.scale import pow10

__all__ = [
    "LineSplit",
    "exact_line_splits",
    "grid_share",
    "line_band_lnu",
    "lines_band_lnu",
    "nebular_line_split",
    "shock_line_split",
    "spec_line_response",
    "split_amplitude",
]


def split_amplitude(lums, log_scale=0.0):
    r"""Line luminosities as a log10 reference and a linear amplitude.

    Parameters
    ----------
    lums : array_like
        Line luminosities in units of ``10**log_scale`` erg/s, non-negative.
    log_scale : float, optional
        log10 of the unit of ``lums`` [dex, erg/s].

    Returns
    -------
    log_ref : ndarray
        ``log10(lums) + log_scale`` for a lit line, ``log_scale`` for a dark one [dex, erg/s].
    amp : ndarray
        1 for a lit line, ``lums`` otherwise [dimensionless]; ``amp * 10**log_ref`` is the
        luminosity, with a finite derivative through 0.

    Notes
    -----
    **JIT-compatible**: yes.
    """
    lums = jnp.asarray(lums)
    lit = lums > 0.0
    safe = jnp.where(lit, lums, 1.0)
    return jnp.log10(safe) + log_scale, jnp.where(lit, 1.0, lums)


class LineSplit(NamedTuple):
    """The pieces that move lines from the node grid to the analytic band response.

    Attributes
    ----------
    nodes : ndarray, shape (n_wave,)
        Attenuated rendered line light on the rest grid [erg/s/Hz], pre-IGM.
    waves : ndarray, shape (n_lines,)
        Rendered rest-frame line centers [Angstrom].
    sigma_kms : ndarray, shape (n_lines,)
        Velocity dispersion of each line [km/s].
    log_lums : ndarray, shape (n_lines,)
        log10 of the attenuated line luminosities [dex, erg/s], per unit ``amp``.
    igm : ndarray, shape (n_lines,) or None
        IGM transmission averaged over each line's profile, when the IGM component
        published it. None: the exact path reads its node-grid curve at the line
        center, and the fast path applies no IGM factor to the line.
    amp : ndarray, shape (n_lines,) or None
        Linear amplitude [dimensionless] multiplying ``10**log_lums``
        (:func:`split_amplitude`); None is 1.
    """

    nodes: jnp.ndarray
    waves: jnp.ndarray
    sigma_kms: jnp.ndarray
    log_lums: jnp.ndarray
    igm: jnp.ndarray | None = None
    amp: jnp.ndarray | None = None


def _node_screen(attenuated, intrinsic, screen):
    """``attenuated / intrinsic`` node by node; ``screen`` (1 if None) where the light is 0."""
    safe = jnp.where(intrinsic > 0.0, intrinsic, 1.0)
    fill = 1.0 if screen is None else screen
    return jnp.where(intrinsic > 0.0, attenuated / safe, fill)


def _screen_at_lines(attenuated, intrinsic, wave, line_waves, screen=None):
    """Transmission of a screen read at the lines: node-by-node ratio, interpolated.

    ``attenuated / intrinsic`` is exactly the factor the dust component multiplied into the
    light node by node; where the intrinsic light is 0 the ratio is undefined and reads the
    published ``screen``, so a line that is exactly dark keeps its attenuated slope.
    """
    return jnp.interp(line_waves, wave, _node_screen(attenuated, intrinsic, screen))


def grid_share(wave, line_waves, sigma_kms):
    """Share of each line's Gaussian that lies on the rest grid, where the renderer put it.

    The renderer drops the part of a line beyond the end nodes (and the whole of a line
    centered outside the grid), so the analytic projection must not add it back. Every
    photometry path applies it, once: the exact one in the line splits, the tables where
    their line coefficients or luminosities are built.

    Parameters
    ----------
    wave : array_like, shape (n_wave,)
        Rest wavelength grid of the SED [Angstrom].
    line_waves : array_like, shape (n_lines,)
        Rendered rest-frame line centers [Angstrom].
    sigma_kms : array_like, shape (n_lines,)
        Velocity dispersion [km/s].

    Returns
    -------
    ndarray, shape (n_lines,)
        The share [dimensionless], 1 for a line well inside the grid.

    Notes
    -----
    **JIT-compatible**: yes.
    """
    width = jnp.asarray(sigma_kms) / C_KM_S
    return gaussian_cell_fractions(wave[0], wave[-1], line_waves, width)


def line_screen(igm_at_lines, line_waves, wave, foreground):
    """Observed-frame screen of lines that have left the node grid: IGM times foreground.

    Parameters
    ----------
    igm_at_lines : ndarray, shape (n_lines,) or None
        IGM transmission averaged over each line's profile; None is 1.
    line_waves : ndarray, shape (n_lines,)
        Rendered rest-frame line centers [Angstrom].
    wave : ndarray, shape (n_wave,)
        Rest wavelength grid [Angstrom].
    foreground : ndarray, shape (n_wave,) or None
        Foreground (Milky Way) transmission on ``wave``; None when not configured.

    Returns
    -------
    ndarray, shape (n_lines,), or None
        None when neither screen applies.

    Notes
    -----
    **JIT-compatible**: yes.
    """
    if foreground is None:
        return igm_at_lines
    at_lines = jnp.interp(line_waves, wave, foreground)
    return at_lines if igm_at_lines is None else igm_at_lines * at_lines


def _log_with_transmission(log_lums, transmission):
    """``log10(L T)``: a fully opaque screen gives the catalog's dark-line ``-inf``."""
    lit = transmission > 0.0
    return jnp.where(lit, log_lums + jnp.log10(jnp.where(lit, transmission, 1.0)), -jnp.inf)


def nebular_line_split(derived, attenuated, wave, intrinsic=None, screen=None):
    """The nebular lines as a :class:`LineSplit`, read through ``attenuated``.

    Parameters
    ----------
    derived : DerivedState
        Carries the rendered line pieces the nebular component published.
    attenuated : ndarray, shape (n_wave,) or None
        The nebular SED after the dust screen [erg/s/Hz]; the intrinsic SED when no screen
        ran. ``None`` returns None.
    wave : ndarray, shape (n_wave,)
        Rest wavelength grid [Angstrom].
    intrinsic : ndarray, shape (n_wave,), optional
        The SED before the screen; defaults to ``derived["sed_nebular_intrinsic"]``.
    screen : ndarray, shape (n_wave,), optional
        The screen's transmission, read where ``intrinsic`` is 0; defaults to
        ``derived["sed_nebular_screen"]`` (1 when no screen ran).

    Returns
    -------
    LineSplit or None
        None when the line pieces were not published or carry a per-age axis.
    """
    waves, sigma, deposit = (
        derived.get(k) for k in ("line_band_waves", "line_sigma_kms", "line_band_deposit")
    )
    if intrinsic is None:
        intrinsic = derived.get("sed_nebular_intrinsic")
    if screen is None:
        screen = derived.get("sed_nebular_screen")
    log_lums, amp = (derived.get(k) for k in ("log_line_band_lums", "line_band_amp"))
    if any(v is None for v in (waves, sigma, deposit, attenuated, intrinsic, log_lums, amp)):
        return None
    attenuated = jnp.asarray(attenuated)
    if attenuated.ndim != 1:  # the per-age build axis of a published SED: the tables own that
        return None
    intrinsic = jnp.asarray(intrinsic)
    deposit = jnp.asarray(deposit)
    waves = jnp.asarray(waves)
    # With a kept per-age axis the screen is the same for every age, so it is read off the
    # age sums, and the line luminosities keep their ages.
    summed = intrinsic if intrinsic.ndim == 1 else jnp.sum(intrinsic, axis=0)
    deposit = deposit if deposit.ndim == 1 else jnp.sum(deposit, axis=0)
    node_screen = _node_screen(attenuated, summed, screen)
    t_lines = _screen_at_lines(attenuated, summed, wave, waves, screen)
    t_lines = t_lines * grid_share(wave, waves, sigma)
    return LineSplit(
        deposit * node_screen,
        waves,
        jnp.asarray(sigma),
        _log_with_transmission(jnp.asarray(log_lums), t_lines),
        derived.get("line_igm_transmission"),
        jnp.asarray(amp),
    )


def shock_line_split(derived, attenuated, wave, intrinsic=None, screen=None):
    """The shock lines as a :class:`LineSplit`, read through ``attenuated`` (see above).

    ``attenuated=None`` reads ``derived["sed_shock_attenuated"]``, or the intrinsic shock SED
    when no screen ran; ``intrinsic`` defaults to ``derived["sed_shock"]`` and ``screen``
    to ``derived["sed_shock_screen"]``.
    """
    waves = derived.get("shock_line_band_waves")
    sigma = derived.get("shock_line_sigma_kms")
    log_lums, amp = (derived.get(k) for k in ("log_shock_line_lums_all", "shock_line_band_amp"))
    if intrinsic is None:
        intrinsic = derived.get("sed_shock")
    if screen is None:
        screen = derived.get("sed_shock_screen")
    if any(v is None for v in (waves, sigma, log_lums, amp, intrinsic)):
        return None
    intrinsic = jnp.asarray(intrinsic)
    if attenuated is None:
        attenuated = derived.get("sed_shock_attenuated")
    attenuated = intrinsic if attenuated is None else jnp.asarray(attenuated)
    waves = jnp.asarray(waves)
    t_lines = _screen_at_lines(attenuated, intrinsic, wave, waves, screen)
    t_lines = t_lines * grid_share(wave, waves, sigma)
    return LineSplit(
        attenuated,
        waves,
        jnp.asarray(sigma),
        _log_with_transmission(jnp.asarray(log_lums), t_lines),
        derived.get("shock_line_igm_transmission"),
        jnp.asarray(amp),
    )


def exact_line_splits(state) -> tuple[LineSplit, ...]:
    """The line pieces of ``state``, one per emitter that published them.

    Parameters
    ----------
    state : ForwardState
        Orchestrator output.

    Returns
    -------
    tuple of LineSplit
        Empty when no emitter published a discrete line list with its rendered widths (a
        baked-in nebular model, ``neb={"type": "none"}``): the SED then holds no line the
        projection can place, and ordinary quadrature stands.
    """
    derived = state.derived
    if derived is None:
        return ()
    wave = jnp.asarray(state.wave)
    parts = (
        nebular_line_split(derived, derived.get("sed_nebular"), wave),
        shock_line_split(derived, None, wave),
    )
    return tuple(part for part in parts if part is not None)


def spec_line_response(spec, waves, z, sigma_kms):
    r"""Band response of lines through the filters of a ``BandSpec``.

    The windowed :func:`~tengri.utils.band_projection.line_band_weights_padded` read through
    the spec's padded filter stack: the same response as ``line_band_weights`` with
    ``per_hz=True``, at the cost of a few filter segments per line.

    Parameters
    ----------
    spec : BandSpec
        Filters and convention.
    waves : array_like, shape (n_lines,)
        Rendered rest-frame line centers [Angstrom].
    z : float or jax.Array
        Redshift.
    sigma_kms : array_like, shape (n_lines,)
        Velocity dispersion [km/s].

    Returns
    -------
    ndarray, shape (n_lines, n_filters)
        Response of a unit line luminosity [erg/s] to the band-averaged :math:`L_\nu` [1/Hz].
    """
    fw_pad, ft_pad = spec.padded()
    return line_band_weights_padded(waves, fw_pad, ft_pad, z, spec.convention, sigma_kms=sigma_kms)


def lines_band_lnu(log_lums, resp, amp=None) -> jnp.ndarray:
    r"""Band-averaged :math:`L_\nu` of lines from their log luminosities and band responses.

    Parameters
    ----------
    log_lums : array_like, shape (..., n_lines)
        log10 of the line luminosities [dex, erg/s], with an optional leading per-age axis;
        ``-inf`` is a dark line.
    resp : array_like, shape (n_lines, n_filters)
        Band response of a unit line luminosity [1/Hz].
    amp : array_like, shape (..., n_lines), optional
        Linear amplitude [dimensionless] multiplying ``10**log_lums``
        (:func:`split_amplitude`); None is 1.

    Returns
    -------
    ndarray, shape (..., n_filters)
        :math:`\sum_j L_j r_{jb}` [erg/s/Hz], summed in log space so a float32 line
        luminosity (1e41 erg/s, past the dtype's range) never forms.
    """
    resp = jnp.asarray(resp)
    positive = resp > 0.0
    log_resp = jnp.log10(jnp.where(positive, resp, 1.0))
    log_lum = jnp.asarray(log_lums)[..., :, None]
    live = positive & jnp.isfinite(log_lum)
    term = jnp.where(live, pow10(jnp.where(live, log_lum + log_resp, 0.0)), 0.0)
    if amp is not None:
        term = term * jnp.asarray(amp)[..., :, None]
    return jnp.sum(term, axis=-2)


def nebular_lines_band_rows(state_derived, nebular_sed, band_spec, z, wave):
    r"""Line part of the nebular band rows for the per-call WavePrecomp path, both frames.

    Parameters
    ----------
    state_derived : DerivedState
        Carries the line pieces the nebular component published.
    nebular_sed : array_like, shape (n_wave,)
        Unattenuated nebular SED [erg/s/Hz].
    band_spec : BandSpec
        Filters and convention of the photometry.
    z : float or jax.Array
        Observed-frame redshift (the rest frame is read at 0).
    wave : array_like, shape (n_wave,)
        Rest wavelength grid of ``nebular_sed`` [Angstrom].

    Returns
    -------
    continuum, lines_obs, lines_rest : tuple
        ``continuum`` [erg/s/Hz, shape (n_wave,)] is ``nebular_sed`` with the rendered lines
        removed; ``lines_obs`` and ``lines_rest`` [erg/s/Hz, shape (n_filters,)] are the
        analytic line bands at ``z`` and 0. None when the lines were not published.
    """
    keys = ("line_band_waves", "line_sigma_kms", "line_band_deposit")
    waves, sigma, deposit = (state_derived.get(k) for k in keys)
    log_lums, amp = (state_derived.get(k) for k in ("log_line_band_lums", "line_band_amp"))
    if any(v is None for v in (waves, sigma, deposit, log_lums, amp)):
        return None
    continuum = nebular_sed - deposit
    log_lums = _log_with_transmission(log_lums, grid_share(wave, waves, sigma))
    rows = [
        lines_band_lnu(log_lums, spec_line_response(band_spec, waves, frame_z, sigma), amp)
        for frame_z in (z, 0.0)
    ]
    return continuum, rows[0], rows[1]


def line_band_lnu(
    split: LineSplit,
    fw_padded,
    ft_padded,
    z,
    convention,
    *,
    transmission_at_lines=None,
) -> jnp.ndarray:
    r"""Band-averaged :math:`L_\nu` of the lines through every filter [erg/s/Hz].

    Parameters
    ----------
    split : LineSplit
        From :func:`exact_line_splits`.
    fw_padded, ft_padded : array_like, shape (n_filters, max_len)
        Zero-padded filter stack (observed frame).
    z : float or jax.Array
        Redshift.
    convention : FilterConvention
        Bandpass weight (static).
    transmission_at_lines : array_like, shape (n_lines,), optional
        Multiplicative factor at each line center (the IGM and foreground transmission,
        interpolated from the rest grid), applied to the luminosities.

    Returns
    -------
    ndarray, shape (n_filters,)
        :math:`\sum_j L_j T_j r_{jb}`, summed in log space so a float32 line luminosity
        (1e41 erg/s, past the dtype's range) never forms.
    """
    resp = line_band_weights_padded(
        split.waves, fw_padded, ft_padded, z, convention, sigma_kms=split.sigma_kms
    )
    log_lum = split.log_lums
    if transmission_at_lines is not None:
        t = jnp.asarray(transmission_at_lines)
        log_lum = log_lum + jnp.log10(jnp.where(t > 0.0, t, 1.0))
        log_lum = jnp.where(t > 0.0, log_lum, -jnp.inf)
    return lines_band_lnu(log_lum, resp, split.amp)

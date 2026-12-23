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
``line_sigma_kms`` (the rendered centers and widths), ``log_line_lums`` (and the dust
components' ``log_line_lums_attenuated``), and ``line_band_frac`` (the line share of
``sed_nebular`` node by node). Dust multiplies ``sed_nebular`` node by node, so
``sed_nebular * line_band_frac`` is the attenuated deposit exactly.
"""

from __future__ import annotations

import contextlib
import contextvars
from typing import NamedTuple

import jax.numpy as jnp

from tengri.utils.band_projection import line_band_weights_padded
from tengri.utils.gaussian_segments import gaussian_cell_fractions
from tengri.utils.physics_constants import C_KM_S
from tengri.utils.scale import pow10

__all__ = [
    "LineSplit",
    "exact_line_splits",
    "line_band_lnu",
    "lines_are_analytic",
    "lines_as_node_spikes",
    "lines_band_lnu",
    "nebular_line_split",
    "shock_line_split",
    "spec_line_response",
]


_ANALYTIC = contextvars.ContextVar("tengri_analytic_band_lines", default=True)


@contextlib.contextmanager
def lines_as_node_spikes():
    """Read lines through their rendered node spikes inside this block.

    The per-Q_H nebular grid builder factors the whole nebular SED, spikes included, into
    dust sub-band chunks that must sum to the whole band; it captures its whole-band
    channel inside this block so the two agree. The flag is read at trace time.
    """
    token = _ANALYTIC.set(False)
    try:
        yield
    finally:
        _ANALYTIC.reset(token)


def lines_are_analytic() -> bool:
    """Whether per-call band projections add lines analytically (the default)."""
    return _ANALYTIC.get()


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
        log10 of the attenuated line luminosities [dex, erg/s].
    igm : ndarray, shape (n_lines,) or None
        IGM transmission averaged over each line's profile, when the IGM component
        published it; None reads the node-grid curve at the line center.
    """

    nodes: jnp.ndarray
    waves: jnp.ndarray
    sigma_kms: jnp.ndarray
    log_lums: jnp.ndarray
    igm: jnp.ndarray | None = None


def _screen_at_lines(attenuated, intrinsic, wave, line_waves):
    """Transmission of a screen read at the lines: node-by-node ratio, interpolated.

    ``attenuated / intrinsic`` is exactly the factor the dust component multiplied into the
    light node by node; where the intrinsic light is 0 the ratio is undefined and reads 1.
    """
    safe = jnp.where(intrinsic > 0.0, intrinsic, 1.0)
    ratio = jnp.where(intrinsic > 0.0, attenuated / safe, 1.0)
    return jnp.interp(line_waves, wave, ratio)


def _grid_share(wave, line_waves, sigma_kms):
    """Share of each line's Gaussian that lies on the rest grid, where the renderer put it.

    The renderer drops the part of a line beyond the end nodes (and the whole of a line
    centered outside the grid), so the analytic projection must not add it back.
    """
    width = jnp.asarray(sigma_kms) / C_KM_S
    return gaussian_cell_fractions(wave[0], wave[-1], line_waves, width)


def _log_with_transmission(log_lums, transmission):
    """``log10(L T)``: a fully opaque screen gives the catalog's dark-line ``-inf``."""
    lit = transmission > 0.0
    return jnp.where(lit, log_lums + jnp.log10(jnp.where(lit, transmission, 1.0)), -jnp.inf)


def nebular_line_split(derived, attenuated, wave, intrinsic=None):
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

    Returns
    -------
    LineSplit or None
        None when the line pieces were not published or carry a per-age axis.
    """
    waves, sigma, frac = (
        derived.get(k) for k in ("line_band_waves", "line_sigma_kms", "line_band_frac")
    )
    if intrinsic is None:
        intrinsic = derived.get("sed_nebular_intrinsic")
    log_lums = derived.get("log_line_band_lums")
    if any(v is None for v in (waves, sigma, frac, attenuated, intrinsic, log_lums)):
        return None
    attenuated = jnp.asarray(attenuated)
    if attenuated.ndim != 1:  # the per-age build axis of a published SED: the tables own that
        return None
    intrinsic = jnp.asarray(intrinsic)
    frac = jnp.asarray(frac)
    waves = jnp.asarray(waves)
    # With a kept per-age axis the screen is the same for every age, so it is read off the
    # age sums, and the deposit and the line luminosities keep their ages.
    summed = intrinsic if intrinsic.ndim == 1 else jnp.sum(intrinsic, axis=0)
    deposit = intrinsic * frac if intrinsic.ndim == 1 else jnp.sum(intrinsic * frac, axis=0)
    live = summed > 0.0
    node_screen = jnp.where(live, attenuated / jnp.where(live, summed, 1.0), 1.0)
    t_lines = _screen_at_lines(attenuated, summed, wave, waves)
    t_lines = t_lines * _grid_share(wave, waves, sigma)
    return LineSplit(
        deposit * node_screen,
        waves,
        jnp.asarray(sigma),
        _log_with_transmission(jnp.asarray(log_lums), t_lines),
        derived.get("line_igm_transmission"),
    )


def shock_line_split(derived, attenuated, wave, intrinsic=None):
    """The shock lines as a :class:`LineSplit`, read through ``attenuated`` (see above).

    ``attenuated=None`` reads ``derived["sed_shock_attenuated"]``, or the intrinsic shock SED
    when no screen ran; ``intrinsic`` defaults to ``derived["sed_shock"]``.
    """
    waves = derived.get("shock_line_band_waves")
    sigma = derived.get("shock_line_sigma_kms")
    log_lums = derived.get("log_shock_line_lums_all")
    if intrinsic is None:
        intrinsic = derived.get("sed_shock")
    if any(v is None for v in (waves, sigma, log_lums, intrinsic)):
        return None
    intrinsic = jnp.asarray(intrinsic)
    if attenuated is None:
        attenuated = derived.get("sed_shock_attenuated")
    attenuated = intrinsic if attenuated is None else jnp.asarray(attenuated)
    waves = jnp.asarray(waves)
    t_lines = _screen_at_lines(attenuated, intrinsic, wave, waves)
    t_lines = t_lines * _grid_share(wave, waves, sigma)
    return LineSplit(
        attenuated,
        waves,
        jnp.asarray(sigma),
        _log_with_transmission(jnp.asarray(log_lums), t_lines),
        derived.get("shock_line_igm_transmission"),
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


def lines_band_lnu(log_lums, resp) -> jnp.ndarray:
    r"""Band-averaged :math:`L_\nu` of lines from their log luminosities and band responses.

    Parameters
    ----------
    log_lums : array_like, shape (..., n_lines)
        log10 of the line luminosities [dex, erg/s], with an optional leading per-age axis;
        ``-inf`` is a dark line.
    resp : array_like, shape (n_lines, n_filters)
        Band response of a unit line luminosity [1/Hz].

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
    return jnp.sum(term, axis=-2)


def nebular_lines_band_rows(state_derived, nebular_sed, band_spec, z):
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

    Returns
    -------
    continuum, lines_obs, lines_rest : tuple
        ``continuum`` [erg/s/Hz, shape (n_wave,)] is ``nebular_sed`` with the rendered lines
        removed; ``lines_obs`` and ``lines_rest`` [erg/s/Hz, shape (n_filters,)] are the
        analytic line bands at ``z`` and 0. None when the lines were not published.
    """
    waves = state_derived.get("line_band_waves")
    sigma = state_derived.get("line_sigma_kms")
    frac = state_derived.get("line_band_frac")
    log_lums = state_derived.get("log_line_band_lums")
    if any(v is None for v in (waves, sigma, frac, log_lums)):
        return None
    continuum = nebular_sed - nebular_sed * frac
    rows = [
        lines_band_lnu(log_lums, spec_line_response(band_spec, waves, frame_z, sigma))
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
    return lines_band_lnu(log_lum, resp)

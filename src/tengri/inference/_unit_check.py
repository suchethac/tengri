# SPDX-License-Identifier: BSD-3-Clause
"""Refuse a fit whose data and errors share a wrong flux unit (#4356).

Such a fit has an ordinary chi-squared, about (S/N)^2 per datum, from which the model is
absent: nothing in the objective shows the mistake.
"""

from __future__ import annotations

import numpy as np

from tengri.config.exceptions import ParameterError

#: Data and errors this many times brighter than the model are in another unit. Janskys to
#: nanojanskys passed as erg/s/cm^2/Hz are 1e23 to 1e32 too large; the margin covers S/N 1e4
#: with a reference model 1e3 brighter than the galaxy.
_OTHER_UNIT = 1e16
#: Tables list line fluxes in 1e-17 erg/s/cm^2: passed as they are, 1e17 too large.
_OTHER_UNIT_LINE = 1e10

#: Errors below these are compatible with cgs fluxes and cost no model evaluation:
#: 1e-20 erg/s/cm^2/Hz is 1000 Jy.
_CGS_FNU = 1e-20
_CGS_LINE = 1e-8


def refuse_other_units(
    model, data, noise, data_type, *, presence=None, lines=None, redshift=None, who=""
):
    """Raise when all data and errors of a flux channel dwarf the model.

    The limit is 1e16 for photometry and spectra and 1e10 for line fluxes.

    Large errors on data in the right unit (a muted channel) and data the fit does not
    read (``presence`` 0) are not unit mistakes and pass.

    Parameters
    ----------
    model : SEDModel or ForwardModel
        The fitted model, evaluated at its prior medians only when the errors look large.
    data, noise : array_like, shape (n_data,) or (n_galaxies, n_data)
        Fluxes and 1-sigma errors [erg/s/cm^2/Hz]; photometry before spectrum if joint.
        One error for every datum is accepted.
    data_type : {"photometry", "spectroscopy", "joint"}
        What ``data`` holds.
    presence : array_like, shape (n_phot,) or (n_data,), optional
        0 marks an absent datum; data past its end are present.
    lines : tuple of array_like, optional
        Line wavelengths [Angstrom], fluxes and errors [erg/s/cm^2].
    redshift : float, optional
        Redshift of this object, when the model reads it at run time.
    who : str, optional
        Prefix of the message, such as ``"galaxy 3: "``.

    Raises
    ------
    ParameterError
        Names the channel and the unit to convert to.
    """
    from tengri.inference.fitter import _central_params, _one_galaxy_model

    model = _one_galaxy_model(model)  # a population's galaxies share one template

    def params():
        central = _central_params(model.spec)
        return central if redshift is None else {**central, "redshift": redshift}

    data = np.asarray(data, dtype=float)
    noise = np.broadcast_to(np.asarray(noise, dtype=float), data.shape)  # one error for all
    used = np.ones(data.shape, dtype=bool)
    if presence is not None:
        given = np.asarray(presence) > 0
        used[..., : given.shape[-1]] = given
    n_phot = {"photometry": data.shape[-1], "spectroscopy": 0}.get(data_type)
    if n_phot is None:
        n_phot = model.observation.n_data_phot

    fnu = "erg/s/cm^2/Hz"
    phot, spec = np.s_[..., :n_phot], np.s_[..., n_phot:]
    channels = [
        ("photometry", data[phot], noise[phot], used[phot], model.predict_photometry, fnu),
        ("spectrum", data[spec], noise[spec], used[spec], model.predict_spectrum, fnu),
    ]
    if lines is not None:
        wave, flux, err = (np.asarray(x, dtype=float) for x in lines)
        channels.append(
            (
                "line fluxes",
                flux,
                np.broadcast_to(err, flux.shape),
                np.ones(flux.shape, dtype=bool),
                lambda p: model.predict_line_fluxes(p, wave),
                "erg/s/cm^2",
            )
        )

    for name, flux, err, keep, predict, unit in channels:
        keep = keep & np.isfinite(flux) & np.isfinite(err) & (err > 0.0)
        if not keep.any():
            continue
        smallest = min(float(err[keep].min()), float(np.abs(flux[keep]).max()))
        cgs, factor = (_CGS_FNU, _OTHER_UNIT) if unit == fnu else (_CGS_LINE, _OTHER_UNIT_LINE)
        if smallest < cgs:
            continue
        peak = float(np.max(np.abs(np.asarray(predict(params()))), initial=0.0))
        # A model flux of exactly zero (every band below the Lyman break) is no unit mistake.
        if 0.0 < peak < smallest / factor:
            raise ParameterError(
                f"{who}The {name} and their errors are not in the model's units: the smallest "
                f"error is {err[keep].min():.3e} and the brightest datum "
                f"{np.abs(flux[keep]).max():.3e}, but the brightest model flux at the prior "
                f"medians is {peak:.3e} {unit}. Convert the {name} and their errors to {unit}."
            )


def refuse_other_units_per_galaxy(model, galaxies, data_type):
    """Run :func:`refuse_other_units` on every galaxy of a catalog and name the one refused.

    Parameters
    ----------
    model : SEDModel or ForwardModel
        The model all galaxies share.
    galaxies : sequence of dict
        Per-galaxy ``flux_obs`` and ``noise`` [erg/s/cm^2/Hz], and optionally ``presence``,
        ``redshift``, ``line_flux_obs`` and ``line_flux_err`` [erg/s/cm^2].
    data_type : {"photometry", "spectroscopy", "joint"}
        What ``flux_obs`` holds.
    """
    line_schema = getattr(getattr(model, "observation", None), "line_fluxes", None)
    for i, g in enumerate(galaxies):
        lines = None
        if line_schema is not None and "line_flux_obs" in g:
            lines = (line_schema.wavelengths, g["line_flux_obs"], g["line_flux_err"])
        refuse_other_units(
            model,
            g["flux_obs"],
            g["noise"],
            data_type,
            presence=g.get("presence"),
            lines=lines,
            redshift=g.get("redshift"),
            who=f"galaxy {i}: ",
        )

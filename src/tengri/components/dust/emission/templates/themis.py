# SPDX-License-Identifier: BSD-3-Clause
"""Jones et al. THEMIS dust emission template as SEDModelComponent.

Wraps the pure closure from :mod:`tengri.components.dust.emission`.
"""

from __future__ import annotations

from typing import ClassVar

import jax.numpy as jnp

from tengri.components.dust._params import (
    DEFAULT_DUST_ALPHA,
    DEFAULT_DUST_GAMMA_DL,
    DEFAULT_DUST_QHAC,
    DEFAULT_DUST_UMIN,
)
from tengri.components.dust.emission._component_base import EmissionComponent
from tengri.config.exceptions import ConfigError
from tengri.parameters.priors import Fixed
from tengri.utils.physics_constants import M_PROTON, M_SUN

__all__ = ["MD_OVER_MH_MODELS", "ThemisIRSEDComponent"]

#: Upper end of the THEMIS power-law radiation field [dimensionless], as in the
#: DustEM grids the templates come from (CIGALE ``themis``: ``U..._1e7``).
_THEMIS_UMAX_POWERLAW = 1.0e7

#: Dust-to-H mass ratios the template file records, by the user-facing name.
MD_OVER_MH_CHOICES = ("jones2017", "hensley_draine2023")
#: Dust-emission types that read ``dust_ir_md_over_mh``. Only they key it into a model's
#: cache key and compile signature, so every other model keeps its signature (#4243).
MD_OVER_MH_MODELS = frozenset({"themis"})


class ThemisIRSEDComponent(EmissionComponent):
    """Jones et al. (2017) THEMIS/DustEM dust IR emission template.

    Wraps the pure closure from the tabulated THEMIS/DustEM template library.
    Uses the same Draine & Li (2007) mixing formula but with the THEMIS grain
    composition.

    The model mixes single-U (diffuse) and power-law (PDR) components via
    the power-law fraction, with aromatic carbon fraction (qhac) controlling
    PAH-like features. Supports both bilinear interpolation (2D: qhac, umin)
    and trilinear interpolation (3D: qhac, umin, alpha) depending on template
    availability.

    Notes
    -----
    **JIT-compatible**: yes, all operations are ``jnp`` primitives.

    **Gradient-safe**: yes, differentiable everywhere.

    **Template auto-loading**: the closure lazy-loads HDF5 templates on
    first call (at trace time). After lazy loading, all subsequent calls
    are pure JAX.

    References
    ----------
    .. [1] Jones, A. P., Ysard, N., Köhler, M., et al., 2017,
       "The global dust modelling framework THEMIS", A&A, 602, A46.
       https://doi.org/10.1051/0004-6361/201630225

    """

    cmb_supported: ClassVar[bool] = True
    name: str = "themis"

    # Free parameters (user-facing names, prefix-stripped)
    umin = Fixed(DEFAULT_DUST_UMIN)
    gamma_dl = Fixed(DEFAULT_DUST_GAMMA_DL)
    qhac = Fixed(DEFAULT_DUST_QHAC)
    alpha = Fixed(DEFAULT_DUST_ALPHA)

    _citations_tuple: ClassVar[tuple[str, ...]] = ("jones2017",)

    #: Cross-component outputs: the base pair, the mean radiation field and the
    #: dust mass.
    outputs: ClassVar[dict[str, str]] = {
        "sed_dust_ir": "erg/s/Hz",
        "log_L_ir_emergent": "dex",
        "dust_umean": "",
        "log_dust_mass": "dex",
    }

    #: ``L_ir`` [erg/s] and its float32-safe log form [dex]; the mass uses the log
    #: form when it is present (#1206).
    optional_inputs: ClassVar[dict[str, str]] = {"L_ir": "erg/s", "log_L_ir": "dex"}

    #: Which dust-to-H mass ratio converts the power per H into a dust mass:
    #: ``"jones2017"`` (7.4e-3, the published THEMIS model, default) or
    #: ``"hensley_draine2023"`` (6.6e-3). Set by the component factory.
    md_over_mh: str = "jones2017"

    accepts_threaded_templates: ClassVar[bool] = True

    def load(self, wave: jnp.ndarray | None = None):
        """Load the THEMIS template dict so it can be threaded, not baked.

        Returns
        -------
        dict or None
            Template arrays with the two non-traceable preparation steps
            already applied, or ``None`` when unavailable: the backend then
            falls back to its module-level load, which bakes 39.4 MB.

        Notes
        -----
        **JIT-compatible**: no, deliberately; runs at build time so the arrays
        reach ``predict`` as a traced argument (#1649).
        """
        del wave
        from tengri._data_setup import find_data_str
        from tengri.components.dust.emission_templates import (
            _normalize_dl07_like_grid,
            _qhac_axis_to_cigale,
            load_themis_templates,
        )

        for fname in ("themis_templates_v2.h5", "themis_templates.h5"):
            path = find_data_str(fname)
            if path is None:
                continue
            grid = dict(load_themis_templates(path))
            # Both preparation steps read concrete values: a key census, then
            # a concrete max to pick the qhac unit convention: so neither can
            # run once these arrays are traced. Do them here, eagerly.
            if "spectra_single" in grid and "single_u" not in grid:
                grid = _normalize_dl07_like_grid(grid, q_key="qhac_grid")
            grid["qhac_grid_cigale"] = _qhac_axis_to_cigale(grid["qhac_grid"])
            grid.update(_mass_scale(path))
            return grid
        return None

    def predict(
        self,
        p: dict[str, jnp.ndarray],
        sed_in: jnp.ndarray,
        wave: jnp.ndarray,
        *,
        L_ir: float,
        log_L_ir: float | None = None,
        templates=None,
    ) -> tuple[jnp.ndarray, dict[str, jnp.ndarray]]:
        """Compute THEMIS dust emission.

        Parameters
        ----------
        p : dict
            Parameters with prefix stripped: keys are "umin", "gamma_dl", "qhac",
            "alpha" (or subset if some are Fixed).
        sed_in : ndarray, shape (n_wave,)
            Input SED in erg/s/Hz (typically zeros for a dust emission component).
        wave : ndarray, shape (n_wave,)
            Rest-frame wavelength grid in Angstrom.
        L_ir : float
            Total absorbed luminosity in erg/s.
        log_L_ir : float, optional
            The same luminosity as log10 [dex re erg/s]; the mass uses it when given.

        Returns
        -------
        tuple[ndarray, dict]
            (sed_out, published) where sed_out is the updated SED and published
            contains {"sed_dust_ir": emission SED in erg/s/Hz, "dust_umean": <U>
            (dimensionless), "log_dust_mass": log10 dust mass [dex re Msun]}.

        Notes
        -----
        The dust mass is

        .. math::

            \\log_{10} M_d = \\log_{10} L - \\log_{10} P_0(q_{\\rm hAC})
                - \\log_{10} \\langle U\\rangle,
            \\qquad
            P_0 = \\frac{P_H}{(M_d/M_H)\\, m_H},

        with :math:`L` [erg/s] the luminosity the SED is normalized to,
        :math:`P_H` [erg/s] the power one H nucleon radiates at U = 1 (the template
        file's ``power_per_h_u1``, from the per-H DustEM spectra), interpolated
        linearly in qhac and clipped to the grid as the spectrum is,
        :math:`M_d/M_H` the dust-to-H mass ratio chosen by ``md_over_mh``
        (Jones et al. 2017 Table 1, 7.4e-3, default; Hensley & Draine 2023,
        6.6e-3), :math:`m_H` the proton mass and :math:`\\langle U\\rangle` the
        mass-weighted mean radiation field (``dust_umean``, the Draine & Li
        mixing with :math:`U_{\\max} = 10^7`). Absorbed and emitted power scale
        linearly with U, so :math:`P_0 \\langle U\\rangle` is the power per unit
        dust mass of the whole mixture.
        """
        kwargs = dict(
            dust_umin=p["umin"],
            dust_gamma_dl=p["gamma_dl"],
            dust_qhac=p["qhac"],
            dust_alpha=p["alpha"],
        )
        if templates is not None:
            # Build the interpolation closure over the THREADED arrays. Closing
            # over tracers inside the current trace is fine; what bakes is a
            # closure over *concrete* arrays, which is what the module-level
            # lazy loader gives here (#1649).
            from tengri.components.dust.emission_templates import create_themis_from_grid

            sed = create_themis_from_grid(templates)(wave, L_ir, **kwargs)
        else:
            from tengri.components.dust.emission import themis as themis_fn

            sed = themis_fn(wave, L_ir, **kwargs)
        from tengri.components.dust.emission.templates.draine_li import _dl_umean

        umean = _dl_umean(p["umin"], p["gamma_dl"], _THEMIS_UMAX_POWERLAW, p["alpha"])
        published = {"sed_dust_ir": sed, "dust_umean": umean}
        if templates is not None and "p_h_u1" in templates:
            log_l = jnp.asarray(log_L_ir) if log_L_ir is not None else jnp.log10(L_ir)
            log_p_h = jnp.log10(
                jnp.interp(p["qhac"], templates["qhac_grid_cigale"], templates["p_h_u1"])
            )
            log_md_mh = templates[f"log_md_over_mh_{_choice(self.md_over_mh)}"]
            log_p0 = log_p_h - log_md_mh - jnp.log10(M_PROTON) + jnp.log10(M_SUN)
            published["log_dust_mass"] = log_l - log_p0 - jnp.log10(umean)
        return sed_in + sed, published


def _choice(name: str) -> str:
    if name not in MD_OVER_MH_CHOICES:
        raise ConfigError(
            f"THEMIS md_over_mh {name!r} is not one of {', '.join(MD_OVER_MH_CHOICES)}."
        )
    return name


def _mass_scale(path: str) -> dict:
    """log10 power per H at U = 1 [erg/s] and the two log10 dust-to-H ratios, or {}.

    Read from the template file's ``power_per_h_u1`` dataset and
    ``md_over_mh_*`` attributes (``scripts/add_themis_mass_scale.py``). A file
    without them gives an empty dict, and the component then publishes no mass.
    """
    import h5py
    import numpy as np

    with h5py.File(path, "r") as f:
        if "power_per_h_u1" not in f:
            return {}
        missing = [
            f"md_over_mh_{n}" for n in MD_OVER_MH_CHOICES if f"md_over_mh_{n}" not in f.attrs
        ]
        if missing:
            raise ConfigError(
                f"{path} has power_per_h_u1 but no {', '.join(missing)} attribute; rebuild it "
                "with scripts/add_themis_mass_scale.py."
            )
        return {
            "p_h_u1": jnp.asarray(f["power_per_h_u1"][()]),
            **{
                f"log_md_over_mh_{name}": jnp.asarray(
                    np.log10(float(f.attrs[f"md_over_mh_{name}"]))
                )
                for name in MD_OVER_MH_CHOICES
            },
        }

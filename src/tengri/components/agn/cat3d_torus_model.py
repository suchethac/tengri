# SPDX-License-Identifier: BSD-3-Clause
"""CAT3D-Wind clumpy-disc-plus-polar-wind torus (Hönig & Kishimoto 2017)
SEDModelComponent.

Implements the CAT3D-Wind torus model on the SEDModelComponent contract,
enabling use of three-parameter clumpy torus templates in the model-building
API.

This is an opt-in adapter, the existing AGNSEDComponent continues to
support CAT3D through the unified AGN registry.

References
----------
.. [1] S. F. Hönig & M. Kishimoto, "Dusty winds in active galactic nuclei: reconciling
   observations with models," ApJL 838,
   L20 (2017). arXiv:1703.07781.
.. [2] L. N. Martínez-Ramírez, G. Calistro Rivera, E. Lusso, et al.,
   "AGNfitter-rx: Modeling the radio-to-X-ray spectral energy
   distributions of AGNs," A&A 688, A46 (2024). arXiv:2405.12111.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, ClassVar

import jax.numpy as jnp

from tengri.components.agn._params import PARAMS as _AGN_PARAMS
from tengri.components.agn._publication import (
    template_sed_and_log_power,
    with_lsun_outputs,
)
from tengri.components.agn._torus_inclination import (
    TORUS_LEDGER_KEYS,
    torus_ledger,
)
from tengri.components.agn.cat3d_wind import create_cat3d_wind_from_grid
from tengri.components.sed_model_component import SEDModelComponent
from tengri.config.exceptions import ConfigError
from tengri.parameters.priors import Uniform
from tengri.protocols.component import SEDComponentConfig, SEDComponentState, declared_prior

__all__ = ["CAT3DTorus"]

#: Single source of truth for ``a_cat3d``/``fwd_cat3d``/``cos_inc``'s bounds
#: and defaults: the shared ``agn_a_cat3d`` / ``agn_fwd_cat3d`` /
#: ``agn_cos_inc`` declarations in ``_params.py``. Read once at class-
#: definition time so the class attributes below cannot drift from them the
#: way they did before Task 1 (this class restated stale ``Uniform(-2.5,
#: -0.5)`` / ``Uniform(0.0, 1.0)`` literals for ``a_cat3d`` / ``fwd_cat3d``
#: while the canonical declarations, and the vendored
#: ``data/cat3d_wind_torus_grid.h5`` axes, had long since moved to
#: ``[-3.0, -1.5]`` / ``[1.0, 2.25]``).
_A_CAT3D_PRIOR = declared_prior(_AGN_PARAMS, "agn_a_cat3d")
_FWD_CAT3D_PRIOR = declared_prior(_AGN_PARAMS, "agn_fwd_cat3d")
_COS_INC_PRIOR = declared_prior(_AGN_PARAMS, "agn_cos_inc")
#: ``log_lbol``/``torus_frac`` restated stale literals (default 11.0 vs the
#: canonical 10.0) -- the same mechanism as the three priors above, found by
#: ``tools/check_param_restatements.py`` (Task 11 item 5 / fix round 1, R25).
_LOG_LBOL_PRIOR = declared_prior(_AGN_PARAMS, "agn_log_lbol")
_TORUS_FRAC_PRIOR = declared_prior(_AGN_PARAMS, "agn_torus_frac")


@dataclass(frozen=True)
class CAT3DTorusConfig(SEDComponentConfig):
    """Configuration for CAT3D-Wind torus templates.

    Parameters
    ----------
    grid_path : str or None
        Path to CAT3D-Wind template grid (HDF5). If None, templates
        are not pre-loaded (deferred to first use in predict).
    """

    grid_path: str | None = None


@dataclass(frozen=True)
class CAT3DTorusState(SEDComponentState):
    """Cached CAT3D template data.

    Attributes
    ----------
    name : str
        Component identifier.
    cat3d_fn : callable
        Compiled interpolation function from create_cat3d_wind_from_grid
        (raises ConfigError, not None, when the grid is missing).
    """

    name: str = "cat3d_wind"
    cat3d_fn: Any | None = None


@dataclass(frozen=True)
class CAT3DTorus(SEDModelComponent):
    """CAT3D-Wind clumpy-disc-plus-polar-wind AGN torus.

    Three-parameter torus model with inclination, clump distribution,
    and polar-wind mass fraction. Provides C¹-continuous gradients via
    node-exact PCHIP interpolation over the 3D parameter space.

    Attributes
    ----------
    name : str
        Component registry key: ``"cat3d_wind"``.
    parameter_prefix : str
        Parameter namespace: ``"agn_"``.
    config : CAT3DTorusConfig
        Frozen configuration (grid path).

    Free parameters (class-level declarations, auto-discovered)
    -----------------------------------------------------------
    log_lbol : Uniform
        log₁₀(L_bol / L_sun). [dex, 8–14]
    cos_inc : Uniform
        Cosine of inclination (1 = face-on, 0 = edge-on). [dimensionless, 0–1]
    a_cat3d : Uniform
        Radial power-law index of clump distribution. [dimensionless, -3.0–-1.5]
    fwd_cat3d : Uniform
        Polar-wind mass fraction. [dimensionless, 1.0–2.25]
    torus_frac : Uniform
        Fraction of L_bol reprocessed by torus. [dimensionless, 0–1]

    Cross-component outputs
    -----------------------
    log_L_agn_torus, log_L_agn_torus_los, log_L_agn_disc_unemitted : dex
        The torus-only energy ledger [dex re erg/s] (NAMING_CONTRACT section 4c,
        "Template tori"): the angle-integrated torus power ``f L_bol``
        (``f = torus_frac``), the frequency integral of the torus SED emitted along
        the sightline, and the disc share ``(1 - f) L_bol`` this component does not
        emit, so the first and last add up to ``10**log_lbol L_sun``. Here the first
        two are equal: the AGNfitter-rX ``CAT3D_mean_3p`` records do not carry a documented
        common scale across inclination (neither Martinez-Ramirez et al. 2024, Sect. 3.3,
        nor the upstream pickle states one, and the stored powers are not monotonic in
        inclination), so each sightline is normalized on its own. Each has an
        ``L_agn_*_lsun`` [Lsun] sibling; ``-inf``
        is an absent piece.

    Notes
    -----
    **JIT-compatible**: yes, predict() is pure JAX.

    **Gradient-safe**: yes, PCHIP interpolation is C¹ and differentiable
    across the three parameter axes.

    **Requires template grid**: The CAT3D-Wind template library must be
    downloaded separately and pointed to via ``grid_path`` in config.
    A torus without its template grid raises at ``load``;
    it never emits zero silently (#1738). Remove the component to run without a torus.

    **Inclination parameterization**: Uses cosine of inclination (not degrees)
    to align with SKIRTOR and other components.

    Examples
    --------
    Minimal model with CAT3D-Wind torus::

        from tengri import SEDModel, Fixed, DEFAULT, Uniform, builders
        from tengri.components.agn.cat3d_torus_model import CAT3DTorus, CAT3DTorusConfig

        model = SEDModel.build(
            ssp_data=ssp,
            observation=obs,
            sfh=builders.sfh.dpl(alpha=Fixed(1.5), beta=Fixed(1.0)),
            dust_attenuation={"type": "two_component", "all_params": Fixed(DEFAULT)},
            agn=CAT3DTorus(config=CAT3DTorusConfig(grid_path="path/to/grid.h5")),
        )

    See Also
    --------
    tengri.components.agn.cat3d_wind : template loader and interpolation.
    """

    name = "cat3d_wind"
    parameter_prefix = "agn_"
    config: CAT3DTorusConfig = field(default_factory=CAT3DTorusConfig)

    # Free parameters: auto-discovered
    log_lbol = Uniform(
        _LOG_LBOL_PRIOR.lo,
        _LOG_LBOL_PRIOR.hi,
        description="AGN bolometric luminosity",
        units="dex (L_sun)",
        default=_LOG_LBOL_PRIOR.default,
    )
    cos_inc = Uniform(
        _COS_INC_PRIOR.lo,
        _COS_INC_PRIOR.hi,
        description="Cosine of inclination",
        units="dimensionless",
        default=_COS_INC_PRIOR.default,
    )
    a_cat3d = Uniform(
        _A_CAT3D_PRIOR.lo,
        _A_CAT3D_PRIOR.hi,
        description="Radial power-law index of clump distribution",
        units="dimensionless",
        default=_A_CAT3D_PRIOR.default,
    )
    fwd_cat3d = Uniform(
        _FWD_CAT3D_PRIOR.lo,
        _FWD_CAT3D_PRIOR.hi,
        description="Polar-wind mass fraction",
        units="dimensionless",
        default=_FWD_CAT3D_PRIOR.default,
    )
    torus_frac = Uniform(
        _TORUS_FRAC_PRIOR.lo,
        _TORUS_FRAC_PRIOR.hi,
        description="Torus luminosity fraction of L_bol",
        units="dimensionless",
        default=_TORUS_FRAC_PRIOR.default,
    )

    # Cross-component output
    outputs: ClassVar[dict[str, str]] = with_lsun_outputs(dict.fromkeys(TORUS_LEDGER_KEYS, "dex"))

    def load(self, wave: jnp.ndarray | None = None) -> Any | None:
        """Load CAT3D-Wind template grid if available.

        Parameters
        ----------
        wave : ndarray, optional
            Rest-frame wavelength grid (not used by CAT3D; templates
            interpolate to any target grid).

        Returns
        -------
        callable
            Interpolation function from create_cat3d_wind_from_grid.
            (``load`` raises ``ConfigError`` when ``grid_path`` is unset or unreadable).
        """
        if not self.config.grid_path:
            raise ConfigError(
                "CAT3D-WIND torus: no template grid. Set grid_path, or remove the torus "
                "component to run without a torus (#1738)."
            )

        try:
            return create_cat3d_wind_from_grid(self.config.grid_path)
        except (FileNotFoundError, OSError, KeyError) as exc:
            raise ConfigError(
                f"CAT3D-WIND torus: cannot load the template grid {self.config.grid_path!r} "
                f"({type(exc).__name__}: {exc}). A torus without templates would emit zero "
                "silently (#1738)."
            ) from exc

    def predict(
        self,
        p: Mapping[str, jnp.ndarray],
        sed_in: jnp.ndarray,
        wave: jnp.ndarray,
        **inputs: Any,
    ) -> tuple[jnp.ndarray, Mapping[str, jnp.ndarray]]:
        """Pure JAX CAT3D-Wind torus prediction.

        Interpolates the CAT3D-Wind template grid to the requested inclination,
        clump distribution, and wind fraction; normalizes to the user's
        luminosity scale; and returns the torus SED contribution.

        Parameters
        ----------
        p : mapping[str, ndarray]
            Parameters with prefix already stripped:

            - log_lbol: log₁₀(L_bol / L_sun)
            - cos_inc: cosine of inclination
            - a_cat3d: radial power-law index
            - fwd_cat3d: polar-wind mass fraction
            - torus_frac: torus luminosity fraction

        sed_in : ndarray, shape (n_wave,)
            Input SED in erg/s/Hz.
        wave : ndarray, shape (n_wave,)
            Rest-frame wavelength grid in Angstrom.
        **inputs : ndarray
            Unused (AGN torus is self-contained).

        Returns
        -------
        tuple[ndarray, dict]
            (sed_out, published) where:

            - sed_out: Updated SED (sed_in + torus contribution).
            - published: ``log_L_agn_torus``, ``log_L_agn_torus_los`` and
              ``log_L_agn_disc_unemitted`` [dex re erg/s] with their ``_lsun`` siblings
              (see Cross-component outputs).

        """
        # No template data: precompute() has not run (or found no grid). Emitting zero here would
        # be a torus that silently contributes nothing (#1738).
        if not hasattr(self, "data") or self.data is None:
            raise ConfigError(
                "CAT3D-WIND torus: no template data. Call precompute() first (SEDModel does this "
                "at build) with a config whose grid_path names a readable template grid."
            )

        cat3d_fn = self.data

        def _torus(wave_eval, log_lbol_eval):
            return cat3d_fn(
                wavelength=wave_eval,
                agn_log_lbol=log_lbol_eval,
                agn_cos_inc=p["cos_inc"],
                agn_a_cat3d=p["a_cat3d"],
                agn_fwd_cat3d=p["fwd_cat3d"],
                agn_torus_frac=p["torus_frac"],
            )

        # Published log_L_agn_torus: the exact integral of the emitted torus SED, in log space.
        # The template is a log-log power law between its native nodes, so the integral is
        # closed form on them.
        torus, log_L_torus = template_sed_and_log_power(
            _torus, cat3d_fn.native_wave, wave, p["log_lbol"]
        )

        return sed_in + torus, torus_ledger(p["log_lbol"], p["torus_frac"], log_L_torus)

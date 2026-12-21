# SPDX-License-Identifier: BSD-3-Clause
"""Silva+04 semi-empirical smooth torus library (Silva et al. 2004)
SEDModelComponent.

Implements the Silva+04 torus model on the SEDModelComponent contract,
enabling use of column-density-parameterized templates in the model-building
API.

This is an opt-in adapter, the existing AGNSEDComponent continues to
support Silva+04 through the unified AGN registry.

References
----------
.. [1] L. Silva, R. Maiolino & G. L. Granato, "The nature of the
   Compton-thick AGN in NGC 1068 and implications for the cosmic
   X-ray background," MNRAS 355, 973 (2004). arXiv:astro-ph/0403425.
.. [2] G. Calistro Rivera et al., "AGNfitter: a Bayesian MCMC approach to
   fitting spectral energy distributions of AGNs," ApJ 833, 98 (2016).
   arXiv:1606.05648.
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
from tengri.components.agn.silva04 import create_silva04_from_grid
from tengri.components.sed_model_component import SEDModelComponent
from tengri.config.exceptions import ConfigError
from tengri.parameters.priors import Uniform
from tengri.protocols.component import SEDComponentConfig, SEDComponentState, declared_prior

__all__ = ["Silva04Torus"]

#: Single source of truth for ``log_nh_silva``'s bounds and default: the
#: shared ``agn_log_nh_silva`` declaration in ``_params.py``, whose range is
#: the ``data/silva04_torus_grid.h5`` axis extent. Read once at class-
#: definition time so the class attribute below cannot drift from it the way
#: it did before Task 1 (declared [22, 25] here while the grid was [21.5,
#: 24.45]).
_LOG_NH_SILVA_PRIOR = declared_prior(_AGN_PARAMS, "agn_log_nh_silva")
#: ``log_lbol``/``torus_frac`` restated stale literals (default 11.0 vs the
#: canonical 10.0) -- found by ``tools/check_param_restatements.py``
#: (Task 11 item 5 / fix round 1, R25).
_LOG_LBOL_PRIOR = declared_prior(_AGN_PARAMS, "agn_log_lbol")
_TORUS_FRAC_PRIOR = declared_prior(_AGN_PARAMS, "agn_torus_frac")


@dataclass(frozen=True)
class Silva04TorusConfig(SEDComponentConfig):
    """Configuration for Silva+04 torus templates.

    Parameters
    ----------
    grid_path : str or None
        Path to Silva+04 template grid (HDF5). If None, templates
        are not pre-loaded (deferred to first use in predict).
    """

    grid_path: str | None = None


@dataclass(frozen=True)
class Silva04TorusState(SEDComponentState):
    """Cached Silva+04 template data.

    Attributes
    ----------
    name : str
        Component identifier.
    silva04_fn : callable
        Compiled interpolation function from create_silva04_from_grid
        (raises ConfigError, not None, when the grid is missing).
    """

    name: str = "silva04"
    silva04_fn: Any | None = None


@dataclass(frozen=True)
class Silva04Torus(SEDModelComponent):
    """Silva, Maiolino & Granato (2004) smooth AGN torus.

    One-parameter semi-empirical torus library keyed on hydrogen column
    density. Provides node-exact PCHIP (monotone-cubic) interpolation with
    C¹-continuous gradients. Requires a prior download of the template grid.

    Attributes
    ----------
    name : str
        Component registry key: ``"silva04"``.
    parameter_prefix : str
        Parameter namespace: ``"agn_"``.
    config : Silva04TorusConfig
        Frozen configuration (grid path).

    Free parameters (class-level declarations, auto-discovered)
    -----------------------------------------------------------
    log_lbol : Uniform
        log₁₀(L_bol / L_sun). [dex, 8–14]
    log_nh_silva : Uniform
        log₁₀(N_H / cm^-2), hydrogen column density. [dex, 21.5–24.45]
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
        two are equal: the Silva et al. (2004) templates have no inclination axis. Each has
        an ``L_agn_*_lsun`` [Lsun] sibling; ``-inf``
        is an absent piece.

    Notes
    -----
    **JIT-compatible**: yes, predict() is pure JAX.

    **Gradient-safe**: yes, PCHIP (monotone-cubic) interpolation is fully
    differentiable and reproduces the tabulated grid nodes exactly.

    **Requires template grid**: The Silva+04 template library must be
    downloaded separately and pointed to via ``grid_path`` in config.
    A torus without its template grid raises at ``load``;
    it never emits zero silently (#1738). Remove the component to run without a torus.

    **References**: Uses template data from AGNfitter (Calistro Rivera et al. 2016)
    via scripts/build_silva04_grid.py. Original templates from
    Silva, Maiolino & Granato (2004).

    Examples
    --------
    Minimal model with Silva+04 torus::

        from tengri import SEDModel, Fixed, DEFAULT, Uniform, builders
        from tengri.components.agn.silva04_model import Silva04Torus, Silva04TorusConfig

        model = SEDModel.build(
            ssp_data=ssp,
            observation=obs,
            sfh=builders.sfh.dpl(alpha=Fixed(1.5), beta=Fixed(1.0)),
            dust_attenuation={"type": "two_component", "all_params": Fixed(DEFAULT)},
            agn=Silva04Torus(config=Silva04TorusConfig(grid_path="path/to/grid.h5")),
        )

    See Also
    --------
    tengri.components.agn.silva04 : template loader and interpolation.
    """

    name = "silva04"
    parameter_prefix = "agn_"
    config: Silva04TorusConfig = field(default_factory=Silva04TorusConfig)

    # Free parameters: auto-discovered
    log_lbol = Uniform(
        _LOG_LBOL_PRIOR.lo,
        _LOG_LBOL_PRIOR.hi,
        description="AGN bolometric luminosity",
        units="dex (L_sun)",
        default=_LOG_LBOL_PRIOR.default,
    )
    log_nh_silva = Uniform(
        _LOG_NH_SILVA_PRIOR.lo,
        _LOG_NH_SILVA_PRIOR.hi,
        description="Hydrogen column density (Silva et al.)",
        units="dex (cm^-2)",
        default=_LOG_NH_SILVA_PRIOR.default,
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
        """Load Silva+04 template grid if available.

        Parameters
        ----------
        wave : ndarray, optional
            Rest-frame wavelength grid (not used by Silva+04; templates
            interpolate to any target grid).

        Returns
        -------
        callable
            Interpolation function from create_silva04_from_grid.
            (``load`` raises ``ConfigError`` when ``grid_path`` is unset or unreadable).
        """
        if not self.config.grid_path:
            raise ConfigError(
                "Silva+04 torus: no template grid. Set grid_path, or remove the torus "
                "component to run without a torus (#1738)."
            )

        try:
            return create_silva04_from_grid(self.config.grid_path)
        except (FileNotFoundError, OSError, KeyError) as exc:
            raise ConfigError(
                f"Silva+04 torus: cannot load the template grid {self.config.grid_path!r} "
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
        """Pure JAX Silva+04 torus prediction.

        Interpolates the Silva+04 template grid to the requested column
        density, normalizes to the user's luminosity scale, and returns
        the torus SED contribution.

        Parameters
        ----------
        p : mapping[str, ndarray]
            Parameters with prefix already stripped:

            - log_lbol: log₁₀(L_bol / L_sun)
            - log_nh_silva: log₁₀(N_H / cm^-2)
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
                "Silva+04 torus: no template data. Call precompute() first (SEDModel does this "
                "at build) with a config whose grid_path names a readable template grid."
            )

        silva04_fn = self.data

        def _torus(wave_eval, log_lbol_eval):
            return silva04_fn(
                wavelength=wave_eval,
                agn_log_lbol=log_lbol_eval,
                agn_log_nh_silva=p["log_nh_silva"],
                agn_torus_frac=p["torus_frac"],
            )

        # Published log_L_agn_torus: the exact integral of the emitted torus SED, in log space.
        # The template is a log-log power law between its native nodes, so the integral is
        # closed form on them.
        torus, log_L_torus = template_sed_and_log_power(
            _torus, silva04_fn.native_wave, wave, p["log_lbol"]
        )

        return sed_in + torus, torus_ledger(p["log_lbol"], p["torus_frac"], log_L_torus)

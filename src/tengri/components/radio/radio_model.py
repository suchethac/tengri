# SPDX-License-Identifier: BSD-3-Clause
"""Radio power-law model (single-power-law AGN + star-formation synchrotron)
SEDModelComponent.

Implements the radio power-law model on the SEDModelComponent contract.
Provides differentiable radio SED prediction.

Physical pipeline
-----------------
1. L_IR (dust emission) → SFR via FIR-radio correlation
2. SFR + L_AGN → radio spectral energy distribution
3. Power-law synchrotron + free-free thermal emission
4. Add to full SED

Cross-component contract
------------------------
Inputs: L_ir (dust IR luminosity), L_agn_bol (AGN bolometric), log_mstar
(stellar mass) from upstream components with fallbacks.
Outputs: sed_radio (radio continuum on pipeline wavelength grid).

Notes
-----
**JIT-compatible**: yes.

**Model**: single power-law (AGN + star-formation driven). Double
power-law with aging cutoff (DPL mode) is a follow-up PR.

**Fallbacks**: radio is fully functional even without dust/AGN/stellar
components (uses sensible defaults).

References
----------
.. [1] Bell 2003, ApJ, 586, 794 (FIR-radio correlation)
.. [2] Condon 1992, ARA&A, 30, 575 (Radio SED theory)
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, ClassVar

import jax.numpy as jnp

from tengri.components.radio._params import PARAMS as _RADIO_PARAMS
from tengri.components.radio.radio import radio_total
from tengri.components.sed_model_component import SEDModelComponent
from tengri.parameters.priors import Fixed, Uniform
from tengri.parameters.resolve import require_redshift
from tengri.protocols.component import (
    ParamDeclaration,
    SEDComponentConfig,
    declared_default,
)

__all__ = ["RadioPowerLawSEDComponent", "RadioPowerLawSEDComponentConfig"]


def _published_log_or_linear(log_lum, linear_lum):
    r"""The log companion when published, else the log of a finite linear luminosity.

    The component base class injects ``-inf`` for a missing ``log_L_*`` key: that is
    its "source absent" sentinel, not a published log. When a finite positive linear
    luminosity *is* present, fall back to its ``log10`` instead; an overflowed
    linear value keeps the sentinel so float32 never materializes ``inf``.
    """
    if log_lum is None:
        return None
    linear = jnp.asarray(linear_lum)
    usable_linear = jnp.isfinite(linear) & (linear > 0.0)
    return jnp.where(
        (jnp.asarray(log_lum) == -jnp.inf) & usable_linear,
        jnp.log10(jnp.where(usable_linear, linear, 1.0)),
        jnp.asarray(log_lum),
    )


def _declared_free_prior(params: tuple[ParamDeclaration, ...], name: str) -> Uniform:
    """Read a parameter's ``free_prior`` Uniform out of its declaration.

    Companion to :func:`tengri.protocols.component.declared_default`/
    ``declared_prior``: ``radio_alpha_sf``'s registry ``prior`` is
    ``Fixed(0.8)`` (the pinned-unless-wildcarded value), so ``declared_prior``
    returns that ``Fixed`` scalar and cannot supply bounds. This component
    treats ``alpha_sf`` as genuinely free, so it needs the accompanying
    ``Uniform`` ``free_prior`` instead -- reading it directly (rather than
    restating its bounds as a second literal) is what stops the class
    attribute from drifting to a stale or sign-flipped copy again (round-2
    fix: ``default=-declared_default(...)`` fed a negative ``alpha_sf`` into
    the shared ``L_nu = L_ref * (nu/nu_ref)**(-alpha_sf)`` formula and
    produced a spectrum RISING with frequency).

    Parameters
    ----------
    params : tuple of ParamDeclaration
        The declaring component's ``PARAMS`` tuple.
    name : str
        Parameter name to look up, e.g. ``"radio_alpha_sf"``.

    Returns
    -------
    Uniform
        The declared ``free_prior`` distribution.

    Raises
    ------
    KeyError
        If ``name`` is not declared in ``params``.
    ValueError
        If the declaration carries no ``free_prior``.
    """
    for declaration in params:
        if declaration.name == name:
            if declaration.free_prior is None:
                raise ValueError(f"{name!r} has no free_prior declared.")
            return declaration.free_prior
    raise KeyError(f"{name!r} is not declared in the supplied PARAMS tuple.")


#: Single source of truth for the class-level ``alpha_sf`` attribute below:
#: the canonical ``radio_alpha_sf`` free-parameter declaration in
#: ``_params.py`` (``Uniform(0.5, 1.2, default=0.8)``, positive slope).
_ALPHA_SF_FREE_PRIOR = _declared_free_prior(_RADIO_PARAMS, "radio_alpha_sf")


@dataclass(frozen=True)
class RadioPowerLawSEDComponentConfig(SEDComponentConfig):
    """Frozen knobs for RadioPowerLawSEDComponent.

    Attributes
    ----------
    name : str
        Diagnostic identifier. Default ``"radio_powerlaw"``.
    sfr_mode : str
        FIR-radio correlation mode: ``"bell2003"``, ``"delvecchio2021"``,
        or ``"mccheyne2022"``. Default ``"bell2003"``.
    include_freefree : bool
        Include Murphy+2011 thermal free-free component. Default ``True``.
    """

    name: str = "radio_powerlaw"
    sfr_mode: str = "bell2003"
    include_freefree: bool = True


class RadioPowerLawSEDComponent(SEDModelComponent):
    """SEDComponent for radio synchrotron (power-law) + thermal emission.

    Computes radio continuum from star-formation rate (via FIR-radio
    correlation) and AGN luminosity. Single power-law model.

    Free parameters (7):

    - radio_q_ir: FIR-radio correlation parameter
    - radio_alpha_sf: SFR-driven radio slope
    - radio_loudness: AGN radio loudness parameter
    - radio_alpha_agn: AGN radio spectral index
    - radio_T_e: electron temperature [K]
    - radio_alpha_ff: free-free spectral index

    Notes
    -----
    **JIT-compatible**: yes.
    **Optional inputs**: reads L_ir, L_agn_bol, log_mstar with fallbacks.
    Component is fully functional without dust/AGN/stellar upstream.
    """

    def __init__(self) -> None:
        """Initialize component with radio_powerlaw config."""
        self.config = RadioPowerLawSEDComponentConfig()

    name: str = "radio_powerlaw"
    parameter_prefix: str = "radio_"
    requires_template_data: ClassVar[bool] = False
    #: Forms its luminosity in the state's SED unit (#1388): reads ``sed_unit_log10``.
    supports_sed_unit: ClassVar[bool] = True

    # Free parameters
    q_ir = _declared_free_prior(_RADIO_PARAMS, "radio_q_ir")
    alpha_sf = Uniform(
        _ALPHA_SF_FREE_PRIOR.lo,
        _ALPHA_SF_FREE_PRIOR.hi,
        description=(
            "SFR-driven radio spectral index; sign convention "
            "L_nu ∝ nu^(-alpha_sf) (shared with radio_sfr_bell2003), so "
            "alpha_sf > 0 gives the standard falling optically-thin "
            "synchrotron spectrum"
        ),
        units="dimensionless",
        default=_ALPHA_SF_FREE_PRIOR.default,
    )
    loudness = Fixed(
        declared_default(_RADIO_PARAMS, "radio_loudness"),
        description="AGN radio loudness",
        units="dex",
    )
    alpha_agn = _declared_free_prior(_RADIO_PARAMS, "radio_alpha_agn")
    T_e = Fixed(
        declared_default(_RADIO_PARAMS, "radio_T_e"),
        description="Electron temperature (free-free)",
        units="K",
    )
    alpha_ff = Fixed(-0.1, description="Free-free spectral index", units="dimensionless")

    # No required cross-component inputs: radio reads opportunistically
    # with documented fallbacks (zero for missing).
    inputs: ClassVar[dict[str, str]] = {}
    optional_inputs: ClassVar[dict[str, str]] = {
        "L_ir": "erg/s",
        "L_agn_bol": "erg/s",
        "log_L_ir": "dex",
        "log_L_agn_bol": "dex",
        "log_mstar": "dex",
    }
    outputs: ClassVar[dict[str, str]] = {
        "sed_radio": "erg/s/Hz",
    }

    def load(self, wave: jnp.ndarray | None = None) -> None:
        """No-op precomputation for power-law radio."""
        return None

    def declared_parameters(self) -> list[ParamDeclaration]:
        """Declare the 6 free parameters owned by radio power-law."""
        return super().declared_parameters()

    def predict(
        self,
        p: Mapping[str, jnp.ndarray],
        sed_in: jnp.ndarray,
        wave: jnp.ndarray,
        *,
        sed_unit_log10: float = 0.0,
        **inputs: Any,
    ) -> tuple[jnp.ndarray, Mapping[str, jnp.ndarray]]:
        """Predict radio SED via power-law model.

        Parameters
        ----------
        p : mapping[str, ndarray]
            Parameters with prefix stripped: q_ir, alpha_sf, loudness, alpha_agn,
            T_e, alpha_ff.
        sed_in : ndarray
            Input SED (stellar + nebular + AGN continuum).
        wave : ndarray
            Rest-frame wavelength grid in Angstrom.
        sed_unit_log10 : float, optional
            log10 of the SED unit to return the L_nu in [dex] (#1388): supplied by the
            base only when the unit is on. Default 0.0, physical [erg/s/Hz].
        **inputs : ndarray
            Opportunistic cross-component reads: L_ir, L_agn_bol, log_mstar
            (with defaults if not present).

        Returns
        -------
        tuple[ndarray, mapping]

            - sed_out: sed_in + radio continuum.
            - published: Dict with "sed_radio".

        """
        # Read cross-component inputs with fallbacks
        L_ir = jnp.asarray(inputs.get("L_ir", 0.0))
        L_agn_bol = jnp.asarray(inputs.get("L_agn_bol", 0.0))
        # Prefer published log companions in every precision: the linear ~1e44 erg/s
        # values overflow float32, and AGN's linear ``L_agn_bol`` is stop_gradient'ed so
        # it carries no derivative w.r.t. ``agn_log_lbol``. The kernels keep their
        # linear-value fallback for a genuinely absent log companion.
        log_L_ir = _published_log_or_linear(inputs.get("log_L_ir"), L_ir)
        log_L_agn_bol = _published_log_or_linear(inputs.get("log_L_agn_bol"), L_agn_bol)
        log_mstar = jnp.asarray(inputs.get("log_mstar", 10.0))
        redshift = jnp.asarray(require_redshift(p, "components.radio.radio_model.predict"))

        # Call radio_total (power-law path)
        L_radio = radio_total(
            wave,
            L_ir=L_ir,
            L_agn_bol=L_agn_bol,
            log_L_ir=log_L_ir,
            log_L_agn_bol=log_L_agn_bol,
            q_ir=jnp.asarray(p["q_ir"]),
            alpha_sf=jnp.asarray(p["alpha_sf"]),
            radio_loudness=jnp.asarray(p["loudness"]),
            alpha_agn=jnp.asarray(p["alpha_agn"]),
            log_mstar=log_mstar,
            redshift=redshift,
            sfr_mode=self.config.sfr_mode,
            include_freefree=self.config.include_freefree,
            T_e=jnp.asarray(p["T_e"]),
            alpha_ff=jnp.asarray(p["alpha_ff"]),
            sed_unit_log10=sed_unit_log10,
        )

        return sed_in + L_radio, {
            "sed_radio": L_radio,
        }

# SPDX-License-Identifier: BSD-3-Clause
r"""Hensley & Draine (2023) Astrodust+PAH dust IR emission as SEDModelComponent.

Faithful native reading of the published Astrodust+PAH emission grid
(Harvard Dataverse doi:10.7910/DVN/3B6E6S): a single continuous starlight-
intensity axis :math:`\log_{10} U` (91 points, -3..6) with discrete emission
columns (total / astrodust-only / PAH-only) and optional spinning-dust
microwave emission.  The template is interpolated over ``lgU`` and rescaled so
its frequency integral matches the dust-absorbed luminosity ``L_ir`` (energy
balance).

This is the sole ``astrodust`` model.  The earlier registry entry parameterized
astrodust with the Draine & Li (2007) ``(umin, gamma, qpah)`` knob-set by
translating the HD23 grid into a synthetic ``(umin, qpah)`` table: but that
grid has no ``qpah`` axis (``dust_qpah`` was a silent no-op) and no ``umin``
axis (``umin`` was merely ``10**lgU``).  The faithful ``lgU`` parameterization
below replaces it (see :ref:`the migration note <#871>`).

References
----------
.. [1] Hensley, B. S. & Draine, B. T. 2023, "The Astrodust+PAH Model: A Unified
   Description of the Extinction, Emission, and Polarization from Dust in the
   Diffuse Interstellar Medium", ApJ, 948, 55.  arXiv:2208.12365.
   doi:10.3847/1538-4357/acc4c2.
"""

from __future__ import annotations

import functools
import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, ClassVar

import jax
import jax.numpy as jnp
import numpy as np

from tengri.components.dust.astrodust_hd23 import (
    AstrodustHD23Templates,
    _resolve_astrodust_path,
    load_astrodust_hd23_or_raise,
    resample_lnu_on_aa_grid,
)
from tengri.components.dust.emission._component_base import EmissionComponent
from tengri.components.dust.emission._physics import integrate_lnu_over_nu
from tengri.parameters.priors import Uniform
from tengri.protocols.component import SEDComponentConfig
from tengri.utils.physics_constants import M_PROTON, M_SUN
from tengri.utils.scale import safe_ratio

__all__ = ["AstrodustIRConfig", "AstrodustIRSEDComponent"]


#: Valid ``AstrodustIRConfig.component`` selectors (separate emission columns
#: in the published grid).
_ASTRODUST_COMPONENTS: tuple[str, ...] = ("total", "astrodust", "pah")


@functools.cache
def _cached_astrodust_grid(template_path: str | None):
    """Process-cached raw HD23 grid.

    The published grid is wavelength/lgU only (no free-parameter axis), so it is
    a constant for the whole run. Caching it (a) avoids re-reading the HDF5 on
    every ``predict`` trace and (b) keeps the lazy path in :meth:`predict` leak-
    safe: the cached arrays are ``jnp.asarray`` of NumPy data (concrete, never
    tracers), so building the template inside a JIT trace introduces no escaping
    intermediate.
    """
    return load_astrodust_hd23_or_raise(template_path)


def _log_p0_msun_from_templates(templates: AstrodustHD23Templates) -> float:
    r"""log10(P0 [erg/s per Msun]): power per unit dust mass at U = 1.

    The frequency integral of the tabulated total (astrodust + PAH) per-H
    spectrum at lgU = 0 over the template's full wavelength range
    (0.1-30 000 um -- the same wavelength range tengri integrates the
    emitted SED over for L_IR), divided by the dust mass per H atom,
    (M_Ad + M_PAH)/M_H x m_H, converted to solar masses.  The Astrodust
    grid is linear in U (the tabulated power scales as P propto U), so this
    single reference value with an explicit -log10(U) term gives the power
    per unit dust mass at every U.
    """
    lgU = np.asarray(templates.lgU)
    i0 = int(jnp.argmin(jnp.abs(lgU - 0.0)))  # lgU == 0 is a grid node
    wave_aa = np.asarray(templates.wavelength_um) * 1.0e4
    power_per_h = float(
        integrate_lnu_over_nu(jnp.asarray(templates.L_nu_total)[i0], jnp.asarray(wave_aa))
    )
    mass_per_h = (float(templates.M_Ad_over_M_H) + float(templates.M_PAH_over_M_H)) * float(
        M_PROTON
    )  # g per H atom
    power_per_msun = power_per_h / mass_per_h * float(M_SUN)  # erg/s per Msun of dust
    return float(jnp.log10(power_per_msun))


@functools.cache
def _cached_log_p0_msun(template_path: str) -> float:
    """Return the concrete table-derived mass-power scale for a resolved path."""
    with jax.ensure_compile_time_eval():
        templates = load_astrodust_hd23_or_raise(template_path)
        return _log_p0_msun_from_templates(templates)


@dataclass(frozen=True)
class AstrodustIRConfig(SEDComponentConfig):
    r"""Configuration for the Astrodust+PAH IR emission component.

    Attributes
    ----------
    name : str
        Diagnostic identifier. Default ``"astrodust"``.
    component : {"total", "astrodust", "pah"}
        Which published emission column to re-radiate: the full thermal
        spectrum (``"total"`` = astrodust grains + PAHs), the astrodust-grain
        contribution only, or the PAH contribution only. Default ``"total"``.
    spinning_dust : bool
        Add the (``lgU``-independent) spinning-dust microwave emission on top
        of the thermal template. Default ``False``.
    f_cnm : float
        Cold-neutral-medium filling fraction used to mix the CNM/WNM
        spinning-dust spectra when ``spinning_dust=True``. Must lie in
        ``[0, 1]``. Default ``0.28`` (the published fiducial).
    template_path : str or None
        Override path to the Astrodust+PAH HDF5 grid. When ``None``, resolves
        the ``TENGRI_ASTRODUST_PATH`` env var, then the bundled
        ``data/astrodust_templates.h5``. Default ``None``.
    """

    name: str = "astrodust"
    component: str = "total"
    spinning_dust: bool = False
    f_cnm: float = 0.28
    template_path: str | None = None


class AstrodustIRSEDComponent(EmissionComponent):
    r"""Hensley & Draine (2023) Astrodust+PAH dust IR emission template.

    Re-emits the dust-absorbed luminosity ``L_ir`` with the shape of the
    published HD23 emission grid, interpolated over a single continuous
    starlight-intensity axis :math:`\log_{10} U` and rescaled to enforce
    energy balance.

    Attributes
    ----------
    name : str
        Registry key: ``"astrodust"``.
    parameter_prefix : str
        Domain prefix for parameters: ``"dust_"`` (inherited).
    config : AstrodustIRConfig
        Frozen configuration (emission column, spinning-dust toggle, path).

    Notes
    -----
    **Physical axes**: the published emission grid has exactly one continuous
    physics axis (``lgU``); ``component`` and ``spinning_dust`` select among
    discrete columns and are therefore configuration choices, not free
    parameters.

    **Cross-component contract**:

    - Reads ``state.derived["L_ir"]`` [erg/s] (published by the attenuator).
    - Publishes ``{"sed_dust_ir": L_nu}`` [erg/s/Hz] (the IR emission profile,
      consumed by :meth:`tengri.Posterior.sed_components`).

    **Energy balance**: the thermal template is rescaled so
    :math:`\int L_\nu \, d\nu = L_{\rm ir}` exactly. Spinning dust, when
    included, is added on top scaled by the same thermal-budget factor (its
    bolometric power is small).

    **Template loading**: the HDF5 grid loads in :meth:`load` (precompute, not
    JIT-ed) and caches the wave-resampled, component-selected template on
    ``self.data``; :meth:`predict` is then pure JAX.

    **JIT-compatible**: yes. **Gradient-safe**: yes (linear interpolation).

    **Pipeline ordering**: MUST run after dust attenuation so ``L_ir`` is
    present. Typical order:
    ``[Stellar, Nebular, DustAttenuation, Astrodust, IGM, Radio]``.
    """

    name = "astrodust"
    config: AstrodustIRConfig = AstrodustIRConfig()

    #: ``load`` resamples onto the ``wave`` it is given, so its arrays are
    #: tracers under a trace and concrete constants outside one. Neither may be
    #: cached on the instance: the first leaks a tracer, the second bakes 4.97 MB
    #: into the graph. The build-time resolution pass therefore skips this
    #: component and ``predict`` resolves per call (#1738).
    resolves_templates_at_trace_time: ClassVar[bool] = True

    cmb_supported: ClassVar[bool] = True

    #: Cross-component outputs: the re-emitted IR SED, the post-screen
    #: luminosity, and the dust-mass scale.
    outputs: ClassVar[dict[str, str]] = {
        "sed_dust_ir": "erg/s/Hz",
        "log_L_ir_emergent": "dex",
        "log_dust_mass": "dex",
    }

    #: Optional inputs: ``L_ir`` (erg/s) and its float32-safe log form
    #: (dex). The mass uses the log form so the out-of-range linear
    #: luminosity (~1e43 erg/s) is never materialized (#1206).
    optional_inputs: ClassVar[dict[str, str]] = {"L_ir": "erg/s", "log_L_ir": "dex"}

    # Free parameter (user-facing name, prefix-stripped): starlight intensity.
    lgU = Uniform(
        -3.0,
        6.0,
        default=1.0,
        description="log10(U), starlight intensity in local-ISRF (U=1) units",
        units="dex",
    )

    _citations_tuple: ClassVar[tuple[str, ...]] = ("hensley_draine2023",)

    def __init__(self, config: AstrodustIRConfig | None = None) -> None:
        # Override the class-level default config if an instance is provided.
        if config is not None:
            self.config = config

    def _select_component_um(self, templates: Any) -> jnp.ndarray:
        r"""Return the requested emission column on the grid's micron axis.

        Parameters
        ----------
        templates : AstrodustHD23Templates
            Loaded grid container.

        Returns
        -------
        jnp.ndarray, shape ``(n_lgU, n_wave_um)``
            :math:`L_\nu` per H atom [erg/s/Hz/H] for the selected component.

        Raises
        ------
        ValueError
            If ``config.component`` is not in :data:`_ASTRODUST_COMPONENTS`.
        """
        comp = self.config.component
        if comp == "total":
            return templates.L_nu_total
        if comp == "astrodust":
            return templates.L_nu_astrodust
        if comp == "pah":
            return templates.L_nu_pah
        raise ValueError(f"component={comp!r} not in {_ASTRODUST_COMPONENTS}")

    def _compose_spinning_um(self, templates: Any) -> jnp.ndarray:
        r"""Compose the spinning-dust spectrum for the selected component.

        Mixes the per-phase (CNM/WNM) spinning-dust columns at the configured
        cold-neutral-medium filling fraction ``f_cnm``.

        Parameters
        ----------
        templates : AstrodustHD23Templates
            Loaded grid container.

        Returns
        -------
        jnp.ndarray, shape ``(n_wave_um,)``
            Spinning-dust :math:`L_\nu` per H atom [erg/s/Hz/H].

        Raises
        ------
        ValueError
            If ``config.f_cnm`` is outside ``[0, 1]``.
        """
        f_cnm = float(self.config.f_cnm)
        if not (0.0 <= f_cnm <= 1.0):
            raise ValueError(f"f_cnm must be in [0, 1]; got {f_cnm!r}")
        comp = self.config.component
        if comp == "astrodust":
            return (
                f_cnm * templates.L_nu_spdust_Ad_CNM + (1.0 - f_cnm) * templates.L_nu_spdust_Ad_WNM
            )
        if comp == "pah":
            return (
                f_cnm * templates.L_nu_spdust_PAH_CNM
                + (1.0 - f_cnm) * templates.L_nu_spdust_PAH_WNM
            )
        # "total" -> astrodust + PAH at the chosen f_cnm
        return f_cnm * (templates.L_nu_spdust_Ad_CNM + templates.L_nu_spdust_PAH_CNM) + (
            1.0 - f_cnm
        ) * (templates.L_nu_spdust_Ad_WNM + templates.L_nu_spdust_PAH_WNM)

    def load(self, wave: jnp.ndarray | None = None) -> Any | None:
        r"""Load and resample the HD23 template onto the pipeline grid.

        Called at model-init time (not JIT-ed). Loads the published grid,
        selects the configured emission column, resamples it onto ``wave``,
        integrates the per-``lgU`` normalizations, and (if requested) composes
        the spinning-dust spectrum.

        Parameters
        ----------
        wave : ndarray, shape ``(n_wave,)``, optional
            Rest-frame wavelength grid in Angstrom. When ``None``, the
            component skips (returns ``None``).

        Returns
        -------
        dict or None
            ``{"lgU_grid", "lnu_template", "lnu_spinning"}``
            when loaded, else ``None``.

        Raises
        ------
        FileNotFoundError
            When the resolved grid path does not exist on disk. Astrodust
            carries no analytic fallback: the published templates are
            required for physically meaningful predictions.
        """
        # Missing grid raises loudly (no silent zeros: analytic fallbacks are
        # not suitable for science). The raw grid is process-cached (concrete).
        templates = _cached_astrodust_grid(self.config.template_path)
        # Resolve the table-derived scale as a concrete compile-time constant.
        path = str(_resolve_astrodust_path(self.config.template_path))
        log_p0_msun = _cached_log_p0_msun(path)

        if wave is None:
            warnings.warn(
                f"AstrodustIR component {self.name!r}: wave_grid is None. Component will skip.",
                UserWarning,
                stacklevel=2,
            )
            return None

        out_dtype = jnp.result_type(float)
        # float64 intermediates: the grid holds 1e-45..1e-31 erg/s/Hz, which float32
        # flushes in the resample (#3773). Only the order-unity result is cast back.
        with jax.enable_x64(True):
            wave_aa = jnp.asarray(wave, dtype=jnp.float64)
            lnu_template = resample_lnu_on_aa_grid(
                L_nu_um=self._select_component_um(templates),
                wave_um=templates.wavelength_um,
                wave_aa=wave_aa,
            )
            if self.config.spinning_dust:
                spd_aa = resample_lnu_on_aa_grid(
                    L_nu_um=self._compose_spinning_um(templates)[None, :],
                    wave_um=templates.wavelength_um,
                    wave_aa=wave_aa,
                )[0]
            else:
                spd_aa = jnp.zeros_like(wave_aa)

            # Store the template at order unity (a power of two keeps float64
            # bit-exact); ``predict`` normalizes on the evaluation grid, so the scale
            # cancels, and the spinning-dust term carries the same factor.
            peak = jnp.max(lnu_template)
            unit_scale = jnp.where(peak > 0.0, jnp.exp2(-jnp.floor(jnp.log2(peak))), 1.0)
            lnu_template = (lnu_template * unit_scale).astype(out_dtype)
            spd_aa = (spd_aa * unit_scale).astype(out_dtype)

        return {
            "lgU_grid": jnp.asarray(templates.lgU, dtype=out_dtype),
            "lnu_template": lnu_template,
            "lnu_spinning": spd_aa,
            "log_p0_msun": jnp.asarray(log_p0_msun, dtype=out_dtype),
        }

    def predict(
        self,
        p: Mapping[str, jnp.ndarray],
        sed_in: jnp.ndarray,
        wave: jnp.ndarray,
        **inputs: Any,
    ) -> tuple[jnp.ndarray, Mapping[str, jnp.ndarray]]:
        r"""Compute Astrodust+PAH IR emission and add it to the SED.

        Linearly interpolates the precomputed :math:`L_\nu(\lg U)` cube at the
        requested ``dust_lgU`` (clipped to the grid support :math:`[-3, 6]`),
        assembles the thermal and spinning-dust components, then rescales so
        the frequency integral equals ``L_ir``.

        .. math::

            L_\nu(\lambda) = \frac{L_{\rm ir}}{\int (\hat L_\nu + \hat L_\nu^{\rm spin}) \, d\nu}\,
            (\hat L_\nu(\lambda;\lg U) + \hat L_\nu^{\rm spin}(\lambda)),

        where :math:`\hat L_\nu` is the thermal template shape at ``lgU`` and
        :math:`\hat L_\nu^{\rm spin}` is the spinning-dust spectrum.

        **Energy balance**: normalization happens once, on the evaluation grid,
        after both additive terms are assembled. This ensures the delivered SED
        integrates to L_absorbed regardless of the native template grid spacing.

        Parameters
        ----------
        p : mapping[str, ndarray]
            Sliced parameters (prefix stripped): ``p["lgU"]`` [dex].
        sed_in : ndarray, shape ``(n_wave,)``
            Input SED [erg/s/Hz] (emission is added to it).
        wave : ndarray, shape ``(n_wave,)``
            Rest-frame wavelength grid [Angstrom].
        **inputs : ndarray
            ``L_ir``: dust-absorbed luminosity [erg/s].

        Returns
        -------
        tuple[ndarray, dict]
            ``(sed_out, {"sed_dust_ir": sed_emission})``.

        Notes
        -----
        **JIT-compatible**: yes. **Gradient-safe**: yes (linear interp,
        differentiable except at grid boundaries where clipping occurs).
        """
        L_ir = jnp.asarray(inputs.get("L_ir", 0.0))

        data = inputs.get("templates")
        if data is None:
            data = self.load(wave)
        if data is None:
            return sed_in, {}

        lgU_grid = data["lgU_grid"]
        lnu_template = data["lnu_template"]  # (n_lgU, n_wave)
        lnu_spinning = data["lnu_spinning"]

        lgU_clipped = jnp.clip(jnp.asarray(p["lgU"]), lgU_grid[0], lgU_grid[-1])

        # Dust mass: log10(M_dust / Msun) = log10(L_IR) - log10(P0) - log10(U),
        # with U = 10**lgU clipped to the template grid support, the same
        # value the emitted SED is interpolated at. P0 came with the loaded
        # tables (concrete arrays, never traced): keeping it a local avoids
        # mutating the component during a jit trace (#1738).
        log_p0 = jnp.asarray(data["log_p0_msun"])
        log_L_ir_input = inputs.get("log_L_ir")
        log_L_ir = jnp.asarray(log_L_ir_input) if log_L_ir_input is not None else jnp.log10(L_ir)
        log_dust_mass = jnp.asarray(log_L_ir) - log_p0 - lgU_clipped

        L_nu_thermal = jax.vmap(
            lambda col: jnp.interp(lgU_clipped, lgU_grid, col),
            in_axes=1,
        )(lnu_template)

        # Assemble combined spectrum: thermal + spinning dust
        combined_spectrum = L_nu_thermal + lnu_spinning

        # Renormalize on the evaluation grid AFTER resampling and assembly, with
        # the shared quadrature, so the published spectrum integrates to L_ir
        # exactly regardless of the native template grid spacing.
        t_integral = integrate_lnu_over_nu(combined_spectrum, jnp.asarray(wave))
        norm = safe_ratio(L_ir, t_integral)

        sed_emission = norm * combined_spectrum
        return sed_in + sed_emission, {"sed_dust_ir": sed_emission, "log_dust_mass": log_dust_mass}

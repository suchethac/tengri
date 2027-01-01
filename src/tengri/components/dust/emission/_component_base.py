# SPDX-License-Identifier: BSD-3-Clause
"""EmissionComponent: Abstract base class for dust IR emission models.

Centralizes the WavePrecomp photometry-LUT projection logic for all dust
emission templates (analytic and grid-based), recovering the pre-slim
DustSEDComponent.apply() orchestration for the three dispatch branches:

1. Photometry LUT (WavePrecomp): project full-wave emission onto filters
2. Spectrum LUT (SpectrumPrecomp): project onto spectrum pixels
3. Exact full-wave: compute the full SED

Concrete components (ModifiedBlackbodyIRSEDComponent, DaleCaseyIRSEDComponent,
...) inherit from EmissionComponent and focus ONLY on their predict() physics,
with no need to override apply().
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Mapping
from typing import Any, ClassVar

import jax.numpy as jnp

from tengri.components._z_response import interp_z_table
from tengri.components.dust.emission._cmb import (
    CMB_TEMPLATE_BETA_IR,
    cmb_luminosity_boost,
    cmb_observed_emission,
    template_far_ir_temperature,
)
from tengri.components.dust.emission._physics import (
    cmb_corrected_temperature,
    integrate_lnu_over_nu,
)
from tengri.components.sed_model_component import SEDModelComponent
from tengri.parameters.resolve import require_redshift
from tengri.protocols.component import BARE_NAME_ALLOWLIST, ForwardState
from tengri.utils.band_projection import project_bands
from tengri.utils.scale import representable_floor, sub_sed_unit

__all__ = ["EmissionComponent"]

#: Units of the LUT-path precomp families, which live outside ``outputs()``
#: because they exist only when a WavePrecomp model asks for them. Declared so
#: the L_ir rescale can decide per key instead of assuming every family is
#: luminosity-valued; ``_rescale_published`` raises on any key missing here.
#: Produced by ``_apply_photometry_precomp`` / ``_apply_spectrum_precomp``.
_PRECOMP_UNITS: dict[str, str] = {
    "dust_emission_phot_lnu_precomp": "erg/s/Hz",
    "dust_emission_restband_lnu_precomp": "erg/s/Hz",
    "dust_emission_spec_lnu_precomp": "erg/s/Hz",
}

#: Dust-emission components that publish a dust-mass scale
#: (``log_dust_mass`` [dex re Msun] in state.derived), computed from each
#: model's *own* source tables before any template normalization, with the
#: source recorded on the component. A model whose dust-emission backend is
#: not in this set raises :exc:`~tengri.config.exceptions.ConfigError` when
#: ``log_dust_mass`` is requested; the error names the entries below.
DUST_MODELS_WITH_MASS: frozenset[str] = frozenset(
    {"astrodust", "draine_li2007", "draine_li2014", "themis"}
)


def _log_dust_mass_fn(state, params):
    r"""Return the published ``log_dust_mass`` [dex re Msun], or raise loudly.

    Dust backends without a defined mass never publish the derived key, so
    asking for the property raises instead of returning a silent wrong value
    (a dropped keyword would look like a zero mass).
    """
    del params  # read from state.derived only
    value = state.derived.get("log_dust_mass")
    if value is None:
        from tengri.config.exceptions import ConfigError

        names = ", ".join(sorted(DUST_MODELS_WITH_MASS))
        raise ConfigError(
            "log_dust_mass is not defined for this dust model: its "
            "dust-emission component publishes no dust-mass scale (the key "
            "is absent from state.derived). Models with a published "
            f"dust-mass scale: {names}."
        )
    return value


def _apply_diffuse_screen(
    sed_ir: jnp.ndarray,
    published: Mapping[str, Any],
    dust_diff_t: jnp.ndarray,
    wave: jnp.ndarray,
    log_l_ir: jnp.ndarray | None,
) -> tuple[jnp.ndarray, dict[str, Any]]:
    r"""Single-pass diffuse-screen attenuation of re-emitted IR dust emission (#2533).

    Shared by both dispatch branches of :meth:`EmissionComponent.apply` --
    the WavePrecomp/SpectrumPrecomp LUT branch and the exact full-wave
    branch -- which used to duplicate this computation verbatim.

    Computes the transmission-weighted emergent luminosity

    .. math::

        \log_{10} L_{\rm ir,emergent} = \log_{10} L_{\rm ir}
            + \log_{10}\!\left(\frac{\int {\rm sed\_ir} \cdot T\,d\nu}
                                     {\int {\rm sed\_ir}\,d\nu}\right)

    on the ``sed_ir`` scale passed in (unit-``L_ir`` under L_ir factoring, so
    the ratio is exact regardless of any factoring upstream), publishes it as
    ``log_L_ir_emergent`` (only when ``log_l_ir`` is available: energy
    balance may be off upstream), then multiplies ``sed_ir`` by the screen
    ONCE -- no iteration, no renormalization back to ``L_ir`` -- and
    overwrites the published ``sed_dust_ir`` with the attenuated spectrum.
    ``predict()`` bound that key to the pre-screen array, and rebinding the
    local ``sed_ir`` name does not reach back into an already-returned dict
    (arrays are immutable), so the published key would otherwise silently
    keep reporting the unscreened emission.

    Parameters
    ----------
    sed_ir : ndarray
        Full-grid re-emitted IR SED, pre-screen [erg/s/Hz] (or unit-``L_ir``
        scale under L_ir factoring).
    published : mapping
        The dict of keys ``predict()`` already returned (``sed_dust_ir`` at
        minimum). Copied, never mutated in place.
    dust_diff_t : ndarray
        Diffuse dust screen transmission :math:`T(\lambda)` on the same grid
        as ``sed_ir`` (``state.derived["dust_diff_transmission"]``).
    wave : ndarray
        Rest-frame wavelength grid matching ``sed_ir`` [Angstrom].
    log_l_ir : ndarray or None
        ``state.derived.get("log_L_ir")``. When ``None`` (no energy-balance
        producer upstream), ``log_L_ir_emergent`` is not published.

    Returns
    -------
    tuple[ndarray, dict]
        ``(screened_sed_ir, published_with_screen_applied)``.
    """
    new_published = dict(published)

    # Transmission-weighted integral, computed BEFORE screening sed_ir:
    # (integral of sed_ir * T) / (integral of sed_ir) is the fraction of the
    # pre-screen IR budget that escapes.
    integral_full = integrate_lnu_over_nu(sed_ir, wave)
    integral_transmitted = integrate_lnu_over_nu(sed_ir * dust_diff_t, wave)
    # Avoid division by zero or log of zero. The denominator is made safe before
    # the divide too: a 0/0 in the unselected branch would turn the gradient NaN.
    has_flux = integral_full > 0
    transmission_factor = jnp.where(
        has_flux,
        integral_transmitted / jnp.where(has_flux, integral_full, 1.0),
        0.0,
    )
    transmission_factor = jnp.maximum(transmission_factor, representable_floor(1e-40))  # log floor
    if log_l_ir is not None:
        new_published["log_L_ir_emergent"] = jnp.asarray(log_l_ir) + jnp.log10(transmission_factor)

    sed_ir = sed_ir * dust_diff_t
    new_published["sed_dust_ir"] = sed_ir
    return sed_ir, new_published


def _with_cmb(inner: Callable) -> Callable:
    """Route a concrete ``predict`` through the opt-in CMB step (#2766).

    With ``self.cmb`` False the wrapper returns ``inner``'s own result
    untouched, so the default path is bit-identical to an unwrapped class.
    """

    @functools.wraps(inner)
    def predict(self, p, sed_in, wave, **inputs):
        if not self.cmb:
            return inner(self, p, sed_in, wave, **inputs)
        return self._predict_with_cmb(inner, p, sed_in, wave, **inputs)

    predict._cmb_wrapped = True  # type: ignore[attr-defined]
    return predict


class EmissionComponent(SEDModelComponent):
    """Abstract base for all dust IR emission models.

    Subclasses declare free parameters and define predict() physics.
    apply() is inherited and handles the three dispatch branches automatically.

    Notes
    -----
    **Registry**: Concrete subclasses (e.g., modified_blackbody, dale2014)
    register in _REGISTRY under their ``name``. EmissionComponent itself does NOT
    register: it is abstract (name not in vars(cls) at class-definition time).

    **JIT-compatible**: yes, all orchestration is pure JAX.
    """

    #: The component carries its SED as hat = L_nu / U in float32 (#1388).
    supports_sed_unit: ClassVar[bool] = True

    # Shared class attributes for all emission components
    parameter_prefix: str = "dust_"

    #: Every dust emission backend shares the ``"dust_ir"`` namespace, so its
    #: library lands beside the energy-balance LUT and band response already
    #: published for this subsystem, rather than in a slot of its own.
    #:
    #: The opt-in flag itself (:attr:`accepts_threaded_templates`), the lookup,
    #: and the eager loader live on
    #: :class:`~tengri.components.template_threading.TemplateThreading`: dust
    #: emission was simply the first subsystem to need them (#1649, generalized
    #: to every registered component in #1694).
    template_namespace: ClassVar[str] = "dust_ir"

    # Cross-component contract: all components consume L_ir and produce dust IR SED.
    # SEDModelComponent.__init_subclass__ collects these dicts into the DerivedKey
    # tuples and rebinds the shadowed accessor methods onto concrete subclasses.
    # EmissionComponent itself is abstract (defines no own ``name``) so it does not register.
    optional_inputs: ClassVar[dict[str, str]] = {"L_ir": "erg/s"}
    outputs: ClassVar[dict[str, str]] = {
        "sed_dust_ir": "erg/s/Hz",
        "log_L_ir_emergent": "dex",
    }

    #: Whether this backend renormalizes its template so that
    #: :math:`\\int L_\\nu\\,d\\nu = L_{\\rm ir}` — i.e. whether it carries the
    #: whole absorbed budget and can therefore be a model's *only* dust emitter.
    #:
    #: A backend that sets this False is a **building block**: it emits a
    #: physically correct piece of the IR SED (a feature forest, one grain
    #: population) scaled by ``L_ir`` but never renormalized to it, so selected
    #: on its own it silently loses the rest of the absorbed energy.
    #: ``SEDModel.build`` refuses such a type for the ``dust_emission`` group
    #: and says so, rather than returning a model whose energy balance is off by
    #: orders of magnitude with nothing raised. The component, its closure and
    #: its precompute grid stay available for composing a custom model.
    #:
    #: Derived, not restated: the grammar's standalone-selectable set is the
    #: registry filtered on this flag
    #: (``tengri.parameters.groups._standalone_dust_emission_types``), so a new
    #: building block is refused the day it registers.
    energy_balanced: ClassVar[bool] = True

    #: Whether the re-emitted IR dust emission passes through the diffuse dust
    #: screen (single pass, not iterated). When True, the emitted SED is
    #: multiplied by the diffuse dust transmission and the escaped IR luminosity
    #: is published as log_L_ir_emergent. Default False (off, bit-identical to today).
    diffuse_screen: ClassVar[bool] = False

    #: Whether this backend offers the opt-in CMB heating / contrast of da Cunha
    #: et al. (2013) (``dust_emission={'cmb': True}``, #2766). True for the
    #: tabulated models; the analytic ones apply the effect unconditionally.
    cmb_supported: ClassVar[bool] = False

    #: Whether the backend has a dust temperature parameter ``T`` that the CMB
    #: heats (Eq. 12). True only for the single-temperature libraries; the
    #: radiation-field libraries get the contrast only, see
    #: ``tengri.components.dust.emission._cmb``.
    cmb_heats_template: ClassVar[bool] = False

    #: Whether CMB heating / contrast is applied. Set per instance by the
    #: component factory from the ``cmb`` key. Default False: ``predict`` is
    #: then exactly the backend's own.
    cmb: ClassVar[bool] = False

    #: Fraction of ``L_ir`` a non-energy-balanced backend re-emits standalone,
    #: measured (``|int sed_dust_ir dnu| / L_ir`` at z = 0), quoted in the
    #: refusal so the user is told the size of the hole rather than only that
    #: the door is shut. ``None`` whenever :attr:`energy_balanced` is True,
    #: where the fraction is 1 by construction.
    standalone_l_ir_fraction: ClassVar[float | None] = None

    #: Whether ``apply`` may evaluate :meth:`predict` at ``L_ir = 1`` and
    #: re-apply the true scale in log space (#1206). Valid only for a model
    #: whose emission is exactly *proportional* to ``L_ir``: see
    #: ``tests/contract/test_dust_emission_l_ir_linearity.py``, which pins that
    #: property for every registered model. A model with an additive term is
    #: not proportional and must set this False, or factoring would return a
    #: silently wrong SED rather than an obviously broken one.
    factors_l_ir: ClassVar[bool] = True

    #: Registry key (``forward/precompute/registry.py``) of the precompute adapter that
    #: tabulates this model's band fluxes over its shape axes; ``None`` for a model with no
    #: adapter. Read when shape parameters are free and no exact band-response table exists.
    precompute_key: ClassVar[str | None] = None

    #: Free parameters (full names) that scale the emission without changing its shape, handled
    #: by :meth:`lookup_amplitude` instead of a table axis.
    lookup_amplitude_params: ClassVar[tuple[str, ...]] = ()

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        own_predict = cls.__dict__.get("predict")
        if own_predict is not None and not getattr(own_predict, "_cmb_wrapped", False):
            cls.predict = _with_cmb(own_predict)

    def _predict_with_cmb(
        self,
        inner: Callable,
        p: Mapping[str, jnp.ndarray],
        sed_in: jnp.ndarray,
        wave: jnp.ndarray,
        **inputs: Any,
    ) -> tuple[jnp.ndarray, dict[str, Any]]:
        r"""Evaluate ``inner`` and apply CMB heating / contrast to its emission.

        Parameters
        ----------
        inner : callable
            The backend's own ``predict``.
        p : mapping[str, ndarray]
            Prefix-stripped parameters; must carry ``redshift``.
        sed_in : ndarray, shape (n_wave,)
            Upstream SED, passed through unchanged. [erg/s/Hz]
        wave : ndarray, shape (n_wave,)
            Rest-frame wavelength grid. [Å]
        **inputs : ndarray
            Cross-component inputs (``L_ir``, ...), forwarded.

        Returns
        -------
        tuple[ndarray, dict]
            ``(sed_in + emission, published)`` with ``sed_dust_ir`` replaced by
            the CMB-corrected emission.

        Notes
        -----
        **JIT-compatible**: yes, all operations are ``jnp`` primitives.

        The correction is linear in the emission, so it commutes with the
        ``L_ir`` factoring and with the per-filter band response. A backend with
        a temperature parameter (:attr:`cmb_heats_template`) is read at the
        heated temperature (Eq. 12), scaled by the luminosity boost, and
        multiplied by the contrast (Eq. 18); any other backend gets the contrast
        at the heated version of its template temperature
        (``tengri.components.dust.emission._cmb.template_far_ir_temperature``),
        with its spectrum unchanged. See
        ``tengri.components.dust.emission._cmb`` for why.
        """
        z = jnp.asarray(
            require_redshift(p, f"{type(self).__name__}.predict (dust_emission cmb=True)")
        )
        zeros = jnp.zeros_like(wave)
        if self.cmb_heats_template:
            T_dust = p["T"]
            T_eff = cmb_corrected_temperature(T_dust, z, CMB_TEMPLATE_BETA_IR)
            emission, published = inner(self, {**p, "T": T_eff}, zeros, wave, **inputs)
            emission = emission * cmb_luminosity_boost(T_dust, z, CMB_TEMPLATE_BETA_IR)
        else:
            emission, published = inner(self, p, zeros, wave, **inputs)
            T_eff = cmb_corrected_temperature(
                template_far_ir_temperature(wave, emission), z, CMB_TEMPLATE_BETA_IR
            )
        emission = cmb_observed_emission(wave, emission, z, T_eff)
        published = dict(published)
        if "sed_dust_ir" in published:
            published["sed_dust_ir"] = emission
        return sed_in + emission, published

    def _factor_l_ir(
        self, state: ForwardState, input_kwargs: dict[str, Any]
    ) -> tuple[dict[str, Any], jnp.ndarray | None, jnp.ndarray]:
        """Swap ``L_ir`` for unity and return the offset and linear factor.

        Returns the inputs and no offset (leaving the inputs untouched) when
        the component is not proportional to ``L_ir`` or when the producer has
        published no dust-IR logarithmic scale key.

        Parameters
        ----------
        state : ForwardState
            Forward-pipeline state containing published dust-IR derived keys.
        input_kwargs : dict
            Optional-input values passed to dust-emission prediction.

        Returns
        -------
        tuple[dict, ndarray or None, ndarray]
            Factored inputs, logarithmic offset [dex], and linear factor
            [dimensionless]. Unless both are published, they are ``log_L_ir`` and 1.0.
        """
        log_l_ir_offset = state.derived.get("log_L_ir_offset")
        l_ir_factor = state.derived.get("L_ir_factor")
        if log_l_ir_offset is None or l_ir_factor is None:
            log_l_ir_offset, l_ir_factor = state.derived.get("log_L_ir"), jnp.asarray(1.0)
        if not self.factors_l_ir or log_l_ir_offset is None:
            return input_kwargs, None, l_ir_factor
        factored = dict(input_kwargs)
        factored["L_ir"] = jnp.ones_like(jnp.asarray(log_l_ir_offset))
        return factored, jnp.asarray(log_l_ir_offset), jnp.asarray(l_ir_factor)

    def _published_units(self) -> dict[str, str]:
        """Units of every key this component can publish, keyed by name.

        ``outputs()`` covers the full-grid families. The precomp families are
        declared here as well because they are *not* in ``outputs()``: they
        exist only on the LUT path: and a rescale policy that cannot see a
        key's units has to guess at it.
        """
        return {key.name: key.units for key in self.outputs()} | _PRECOMP_UNITS

    def _rescale_published(
        self,
        published: Mapping[str, Any],
        offset: jnp.ndarray | None,
        factor: jnp.ndarray,
        unit: float = 0.0,
    ) -> dict[str, Any]:
        """Re-apply the factored-out luminosity scale to published quantities.

        Only luminosity-valued outputs are rescaled: a dimensionless published
        quantity would be corrupted by the factor. A key with no declared units
        raises rather than defaulting either way: silently rescaling it corrupts
        a dimensionless quantity, and silently skipping it leaves a luminosity
        short by the factored-out scale. Both are quiet wrong answers.

        Parameters
        ----------
        published : mapping
            Unit-luminosity dust-emission outputs.
        offset : ndarray or None
            Logarithmic scale offset [dex]. ``None`` disables rescaling.
        factor : ndarray
            Linear dimensionless factor [dimensionless].
        unit : float, optional
            Logarithmic SED unit [dex].

        Returns
        -------
        dict
            Published outputs restored to physical units.
        """
        if offset is None:
            return dict(published)
        from tengri.utils.scale import ZERO_PEAK_PER_LUMINOSITY, apply_log10_scale

        units = self._published_units()
        missing = sorted(set(published) - set(units))
        if missing:
            raise KeyError(
                f"{type(self).__name__} publishes {missing} under L_ir factoring but "
                "declares no units for them, so they cannot be rescaled correctly. "
                "Add them to `outputs()` (full-grid families) or to `_PRECOMP_UNITS` "
                "(LUT families) in components/dust/emission/_component_base.py."
            )

        # #1388: an L_nu-valued family ("erg/s/Hz") is carried as hat = L_nu / U, so its offset
        # drops the unit; a luminosity ("erg/s") stays physical.
        # An "erg/s" value can be inf in float32, so its factor goes in before the scale: inf * 0
        # is NaN.
        def rescale(value, units):
            if "/Hz" in units:
                scale = sub_sed_unit(offset, unit)
                return apply_log10_scale(value, scale, zero_peak=ZERO_PEAK_PER_LUMINOSITY) * factor
            if "erg/s" in units:
                return apply_log10_scale(
                    value * factor, offset, zero_peak=ZERO_PEAK_PER_LUMINOSITY
                )
            return value

        return {name: rescale(value, units[name]) for name, value in published.items()}

    def _hat_published(self, published: Mapping[str, Any]) -> dict[str, Any]:
        """Convert the L_nu-valued published families of a physical result to hat units (#1388).

        # #1388 stage 3: the non-factored emission models (bosa, energy_balance_split) create a
        physical L_nu; they convert here, once, until each is rewritten to produce hat directly.
        """
        units = self._published_units()
        return {
            name: (value / 2.0**100 if "/Hz" in units.get(name, "") else value)
            for name, value in published.items()
        }

    def _restore_l_ir_scale(
        self,
        sed: jnp.ndarray,
        published: Mapping[str, Any],
        offset: jnp.ndarray | None,
        factor: jnp.ndarray,
        unit: float = 0.0,
    ) -> tuple[jnp.ndarray, dict[str, Any]]:
        """Re-apply the factored-out luminosity scale to a unit-``L_ir`` result.

        Parameters
        ----------
        sed : ndarray
            Unit-luminosity re-emitted SED [erg/s/Hz].
        published : mapping
            Unit-luminosity published quantities.
        offset : ndarray or None
            Logarithmic scale offset [dex].
        factor : ndarray
            Linear dimensionless factor [dimensionless].
        unit : float, optional
            Logarithmic SED unit [dex].

        Returns
        -------
        tuple[ndarray, dict]
            Restored SED and published quantities.

        Notes
        -----
        The factor multiplies the scaled SED, so a zero factor gives zero emission
        whose derivative in ``dust_eta_balance`` is the SED at a factor of one.
        """
        rescaled = self._rescale_published(published, offset, factor, unit)
        if offset is None:
            return sed, rescaled
        from tengri.utils.scale import ZERO_PEAK_PER_LUMINOSITY, apply_log10_scale

        # ``unit`` is log10 of the float32 SED unit (#1388): the restored SED is carried as hat.
        restored = apply_log10_scale(
            sed, sub_sed_unit(offset, unit), zero_peak=ZERO_PEAK_PER_LUMINOSITY
        )
        return restored * factor, rescaled

    def apply(
        self,
        state: ForwardState,
        params: Mapping[str, jnp.ndarray],
        ssp_data: Any | None = None,
        template_data: Mapping[str, Any] | None = None,
        ztable_data: Any | None = None,
    ) -> ForwardState:
        """Apply dust IR emission with WavePrecomp support.

        Orchestrates three branches:
        1. Photometry LUT (filter_eff_waves in state.derived): project
           full-wave emission onto filters via integral (exact) or effective
           wavelength sample (approximate).
        2. Spectrum LUT (spec_eff_waves in state.derived): project onto
           spectrum pixels.
        3. Exact full-wave: compute full SED and add to state.sed_intrinsic.

        Parameters
        ----------
        state : ForwardState
            Current pipeline state with wave, sed_intrinsic, derived keys.
        params : mapping
            Full parameter dict (sliced by prefix inside).
        ssp_data : object, optional
            SSP data (ignored for emission components).
        template_data : mapping, optional
            Cached templates and LUTs (e.g., dust_ir["energy_balance_lut"],
            dust_ir["emission_band_response"]).

        Returns
        -------
        ForwardState
            Updated state with sed_intrinsic and derived keys.
        """
        # Slice parameters: strip prefix
        prefix_len = len(self.parameter_prefix)
        p_sliced = {
            k[prefix_len:]: v for k, v in params.items() if k.startswith(self.parameter_prefix)
        }

        # Bare-name allowlist (e.g. redshift): pass through unstripped
        for _bare in BARE_NAME_ALLOWLIST:
            if _bare in params:
                p_sliced[_bare] = params[_bare]

        # Look up optional inputs (using the method from base class, not the dict attribute)
        input_kwargs = {}
        for opt_key in super().optional_inputs():
            key_name = opt_key.name
            if key_name in state.derived:
                input_kwargs[key_name] = state.derived[key_name]
            else:
                # An absent input means "no contribution". For a linear
                # quantity that is 0.0; for a *log* quantity 0.0 would mean
                # 1.0 linear, so the zero sentinel is -inf (#1206).
                absent = -jnp.inf if opt_key.units == "dex" else 0.0
                input_kwargs[key_name] = jnp.asarray(absent)
        # A producer may publish only ``log_L_ir``: it is then the scale itself, with factor one.
        pair = {"log_L_ir_offset", "L_ir_factor"}
        if pair <= set(input_kwargs) and not pair <= set(state.derived):
            input_kwargs["log_L_ir_offset"] = input_kwargs["log_L_ir"]
            input_kwargs["L_ir_factor"] = jnp.asarray(1.0)

        # ``L_ir`` is ~2.4e43 erg/s and therefore inf in pure float32, while the
        # emitted SED it normalizes to (~4e30 erg/s/Hz) is comfortably in range.
        # Evaluate the template at unit luminosity and re-apply the true scale
        # in log space, so the out-of-range value is never materialized. Exact
        # for a model proportional to L_ir; see :attr:`factors_l_ir`.
        input_kwargs, log_l_ir_offset, l_ir_factor = self._factor_l_ir(state, input_kwargs)

        # Initialize SED if not yet done
        if state.sed_intrinsic is None:
            sed_in = jnp.zeros_like(state.wave)
        else:
            sed_in = state.sed_intrinsic

        # Detect WavePrecomp and SpectrumPrecomp branches
        spec_eff_waves = state.derived.get("spec_eff_waves")
        filter_eff_waves = state.derived.get("filter_eff_waves")

        # When diffuse_screen is True, the emission passes through the diffuse
        # dust screen: sed_ir gets multiplied by T(λ) before being added to the SED.
        # This requires evaluating predict with zero input SED (never apply screen to sed_in).
        dust_diff_t = None
        if self.diffuse_screen:
            dust_diff_t = state.derived.get("dust_diff_transmission")
            if dust_diff_t is None:
                raise ValueError(
                    f"{type(self).__name__}: diffuse_screen=True requires a dust attenuator "
                    "that publishes dust_diff_transmission. Check that dust_attenuation is "
                    "enabled and before dust_emission in the pipeline."
                )
            dust_diff_t = jnp.asarray(dust_diff_t)

        if spec_eff_waves is not None or filter_eff_waves is not None:
            # ONE full-grid evaluation, shared by every consumer below. Each LUT branch
            # used to recompute it, which jit made free (CSE) but eager execution did not
            #: and predict_state, Prediction, and most of the test suite run eager.
            # Build a SEPARATE dict for predict. Mutating ``input_kwargs`` would
            # also inject ``templates`` into the two ``_apply_*_precomp`` helpers
            # below, which forward it with ``**input_kwargs`` and do not accept
            # it: that leaked through to the nebular line-catalog path and broke
            # tests/contract/test_line_ratio_data.py.
            predict_kwargs = dict(input_kwargs)
            if self.accepts_threaded_templates:
                predict_kwargs["templates"] = self.threaded_templates(template_data)
            sed_ir, published_full = self.predict(
                p_sliced, jnp.zeros_like(state.wave), state.wave, **predict_kwargs
            )

            # Apply the single-pass diffuse screen (log_L_ir_emergent + the
            # sed_ir/sed_dust_ir attenuation) before the LUT projections
            # below: see ``_apply_diffuse_screen``. Only published when
            # diffuse_screen=True.
            published_full = dict(published_full) if published_full else {}
            if self.diffuse_screen:
                sed_ir, published_full = _apply_diffuse_screen(
                    sed_ir,
                    published_full,
                    dust_diff_t,
                    state.wave,
                    state.derived.get("log_L_ir"),
                )

            # LUT path: publish the precomp families the LUT projectors consume...
            # These stay at the same (unit-L_ir) scale as ``sed_ir`` until the
            # single rescale below: the band-response branch multiplies ``L_ir``
            # directly while the others resample ``sed_ir``, so rescaling either
            # one early would leave the branches inconsistent with each other.
            published: dict[str, Any] = {}

            if filter_eff_waves is not None:
                published.update(
                    self._apply_photometry_precomp(
                        p_sliced, state, filter_eff_waves, template_data, sed_ir, **input_kwargs
                    )
                )

            if spec_eff_waves is not None:
                published.update(
                    self._apply_spectrum_precomp(
                        p_sliced, state, spec_eff_waves, sed_ir, **input_kwargs
                    )
                )

            # One rescale for every L_nu-valued family produced above, through
            # the same units-aware policy the full-grid families use: these
            # keys happen to be L_nu-valued today, but nothing said so, and an
            # unconditional rescale would silently corrupt the first
            # dimensionless precomp family anyone adds.
            published = self._rescale_published(
                published,
                log_l_ir_offset,
                l_ir_factor,
                state.sed_unit_log10,
            )
            sed_ir, published_full = self._restore_l_ir_scale(
                sed_ir,
                published_full,
                log_l_ir_offset,
                l_ir_factor,
                state.sed_unit_log10,
            )
            if log_l_ir_offset is None and state.sed_unit_log10 != 0.0:
                # #1388 stage 3: this model is not L_ir-factored and creates a physical L_nu;
                # it converts at source once its template is rewritten.
                sed_ir = sed_ir / 2.0**100
                published = self._hat_published(published)
                published_full = self._hat_published(published_full)

            # ...and STILL add to sed_intrinsic. This used to return without touching it,
            # which left the panchromatic model SED of every WavePrecomp model with NO
            # dust IR at all: ``Prediction.photometry()`` (exact by default, #1097) read
            # 5.8x low in W3 and 6x low in W4: bit-identical to a model built with no
            # dust emission: while the likelihood, which reads the LUT families, was
            # correct. So fits were fine and every best-fit overlay, residual plot, and
            # mid-IR diagnostic drawn from one was silently missing the IR bump.
            #
            # It costs nothing: the fast path is fast because ``predict_via_precomp``
            # never READS ``sed_intrinsic``, so XLA prunes the full-grid chain outright.
            # Writing an array nobody reads is still dead code. Radio and X-ray have
            # always added unconditionally and still compile to ~143 us.
            # An emission component is additive by contract, so sed_in + sed_ir is exactly
            # what predict(p, sed_in, wave) returns: pinned by
            # tests/regression/bug/test_precomp_sed_intrinsic_completeness.py, which
            # compares this against the exact path.
            new_derived = self._merge_published(state.derived, {**published_full, **published})
            return state.with_(sed_intrinsic=sed_in + sed_ir, derived=new_derived)
        else:
            # Exact full-wave path. Threads the IR library as a primal (#1649)
            # AND factors L_ir (#1206): the two arrived on this line from
            # different branches and are independent: threading decides how the
            # template reaches predict, factoring decides at what scale it is
            # evaluated. Keeping only one silently drops either 66 MB per
            # compile or float32 survival.
            predict_kwargs = dict(input_kwargs)
            if self.accepts_threaded_templates:
                predict_kwargs["templates"] = self.threaded_templates(template_data)
            # Under L_ir factoring the emission must be evaluated on its own
            # (sed_in would otherwise be scaled with it), so pass zeros and add
            # the upstream SED back after rescaling. When diffuse_screen is True,
            # always evaluate with zeros so the screen applies only to the emission.
            if self.diffuse_screen or log_l_ir_offset is not None or state.sed_unit_log10 != 0.0:
                sed_ir, published = self.predict(
                    p_sliced, jnp.zeros_like(state.wave), state.wave, **predict_kwargs
                )
                # Apply the single-pass diffuse screen (exact path); see
                # ``_apply_diffuse_screen``.
                if self.diffuse_screen:
                    sed_ir, published = _apply_diffuse_screen(
                        sed_ir,
                        published,
                        dust_diff_t,
                        state.wave,
                        state.derived.get("log_L_ir"),
                    )
                sed_ir, published = self._restore_l_ir_scale(
                    sed_ir,
                    published,
                    log_l_ir_offset,
                    l_ir_factor,
                    state.sed_unit_log10,
                )
                if log_l_ir_offset is None and state.sed_unit_log10 != 0.0:
                    # #1388 stage 3: not L_ir-factored, creates a physical L_nu; converts here.
                    sed_ir = sed_ir / 2.0**100
                    published = self._hat_published(published)
                sed_out = sed_in + sed_ir
            else:
                sed_out, published = self.predict(p_sliced, sed_in, state.wave, **predict_kwargs)
            new_derived = self._merge_published(state.derived, published)
            return state.with_(sed_intrinsic=sed_out, derived=new_derived)

    def _apply_photometry_precomp(
        self,
        p: Mapping[str, jnp.ndarray],
        state: ForwardState,
        filter_eff_waves: jnp.ndarray,
        template_data: Mapping[str, Any] | None,
        sed_ir: jnp.ndarray,
        **inputs: Any,
    ) -> Mapping[str, jnp.ndarray]:
        """Project dust IR emission onto photometry filters.

        Recovers pre-slim DustSEDComponent.apply() photometry-LUT logic with
        four branches:
        1. band_response (linear models like Dale2014): exact, fast
        2. shape_table (free shape, one redshift): adapter lookup, or filter weights (exact)
        3. padded_curves: full filter integral (exact)
        4. fallback: effective-wavelength sample (default)

        Parameters
        ----------
        p : mapping[str, ndarray]
            Parameters with prefix stripped.
        state : ForwardState
            Pipeline state (provides wave, derived keys).
        filter_eff_waves : ndarray, shape (n_filter,)
            Rest-frame filter effective wavelengths in Angstrom.
        template_data : mapping, optional
            Cached LUTs and responses (dust_ir dict).
        **inputs : ndarray
            Cross-component inputs (L_ir, etc.).

        Returns
        -------
        mapping[str, ndarray]
            Published dict with dust_emission_phot_lnu_precomp and
            dust_emission_restband_lnu_precomp keys.
        """
        # ``sed_ir`` is the full-grid emission, computed ONCE by apply() and shared with
        # the spectrum branch and with sed_intrinsic. Recomputing it per branch was three
        # identical full-grid evaluations: free under jit (CSE + DCE), but real work in
        # eager mode, which is what predict_state and the test suite actually run.
        L_ir = jnp.asarray(inputs.get("L_ir", 0.0))

        # Try to get band response (exact for linear models)
        band_response = None
        shape_table = None
        if isinstance(template_data, dict):
            _dir = template_data.get("dust_ir")
            if isinstance(_dir, dict):
                band_response = _dir.get("emission_band_response")
                shape_table = _dir.get("emission_shape_table")

        # Project emission onto filters
        if band_response is not None:
            # Exact fast path: template is linear in L_ir, so integral = L_ir * R,
            # with R read at the redshift this evaluation runs at (the merged
            # params' ``redshift``): the table spans the model's redshift range,
            # and a one-node table (a single Fixed z) needs no redshift at all.
            if band_response["ln1pz"].shape[0] == 1:
                response = band_response["values"][0]
            else:
                response = interp_z_table(
                    band_response,
                    require_redshift(
                        p, "components.dust.emission._component_base._apply_photometry_precomp"
                    ),
                    extrapolate=True,
                )
            phot_lnu = self._times_l_ir(response, L_ir, state)
        elif shape_table is not None:
            # Free shape parameters: the registry adapter tabulated the band fluxes over the
            # shape axes at build, or the filter integral was stored as weights, so no filter
            # is integrated per call.
            phot_lnu = self._shape_table_phot(p, shape_table, L_ir, sed_ir)
        else:
            # Exact path: full filter integral (when padded curves are available)
            bands = state.derived.get("phot_band_spec")
            if bands is not None:
                redshift = jnp.asarray(
                    require_redshift(
                        p, "components.dust.emission._component_base._apply_photometry_precomp"
                    )
                )
                # Dust IR re-emission has no Lyman-limit step: ordinary quadrature.
                phot_lnu = project_bands(
                    sed_ir, state.wave, bands.replace(lyc_gate=False), redshift
                )
            else:
                # Fallback: effective wavelength sample (no padded curves)
                phot_lnu = jnp.interp(filter_eff_waves, state.wave, sed_ir)

        if band_response is None and shape_table is not None:
            # Free shape: the rest band is read from the same table at z = 0, so no
            # per-call filter integral remains (#2559 publishes it beside the photometry).
            restband_lnu = self._shape_table_phot(p, shape_table, L_ir, sed_ir, rest=True)
        else:
            restband_lnu = self._restband_phot_lnu(
                sed_ir,
                state,
                band_response,
                L_ir,
                filter_eff_waves,
            )
        return {
            "dust_emission_phot_lnu_precomp": phot_lnu,
            "dust_emission_restband_lnu_precomp": restband_lnu,
        }

    def _times_l_ir(
        self, response: jnp.ndarray, L_ir: jnp.ndarray, state: ForwardState
    ) -> jnp.ndarray:
        """Scale a per-unit-luminosity band response by the infrared luminosity.

        A model that opts out of the ``L_ir`` factoring receives the physical ``L_ir``
        (~1e43 erg/s, ``inf`` in float32), so its response is scaled from ``log_L_ir``.
        """
        log_l_ir = state.derived.get("log_L_ir")
        if self.factors_l_ir or log_l_ir is None:
            return L_ir * response
        from tengri.utils.scale import ZERO_PEAK_PER_LUMINOSITY, apply_log10_scale

        return apply_log10_scale(
            response, jnp.asarray(log_l_ir), zero_peak=ZERO_PEAK_PER_LUMINOSITY
        )

    def _restband_phot_lnu(
        self,
        sed_ir: jnp.ndarray,
        state: ForwardState,
        band_response: Mapping[str, Any] | None,
        L_ir: jnp.ndarray,
        filter_eff_waves: jnp.ndarray,
    ) -> jnp.ndarray:
        """Dust IR emission integrated through the rest band (#2559).

        ``phot_rest_fnu`` is the SED at z = 0, so the rest band is the unit-luminosity
        integral at redshift 0, not the observed-band value. Three sources, in order:
        the band-response table's ``rest_values``, the padded-filter integral at z = 0,
        and an effective-wavelength sample at the rest-band pivots.

        Returns
        -------
        ndarray, shape (n_filter,)
            Rest-band luminosity [erg/s/Hz].
        """
        table = None if band_response is None else band_response.get("rest_values")
        if table is not None:
            return self._times_l_ir(table, L_ir, state)
        bands = state.derived.get("phot_band_spec")
        if bands is not None:
            return project_bands(sed_ir, state.wave, bands, 0.0)
        rest_eff = state.derived.get("filter_restband_eff_waves")
        if rest_eff is None:
            rest_eff = filter_eff_waves
        return jnp.interp(rest_eff, state.wave, sed_ir)

    def lookup_amplitude(self, p: Mapping[str, jnp.ndarray]) -> jnp.ndarray:
        """Factor the registry table does not carry, multiplying ``L_ir`` (1 by default).

        The table is built at the closure's default for every parameter that is not a shape
        axis; a component whose emission is linear in such a parameter returns its ratio to
        that default here.

        Parameters
        ----------
        p : mapping[str, ndarray]
            Parameters with prefix stripped.

        Returns
        -------
        ndarray
            Dimensionless multiplier.
        """
        return jnp.asarray(1.0)

    def _shape_table_phot(
        self,
        p: Mapping[str, jnp.ndarray],
        table: Mapping[str, Any],
        L_ir: jnp.ndarray,
        sed_ir: jnp.ndarray,
        *,
        rest: bool = False,
    ) -> jnp.ndarray:
        """Band fluxes at the current shape parameters, from the free-shape table.

        The table is either the registry adapter's, read at the shape parameters, or filter
        weights applied to the emission template of this call.

        Parameters
        ----------
        p : mapping[str, ndarray]
            Parameters with prefix stripped.
        table : mapping
            The table arrays (``dust_ir["emission_shape_table"]``).
        L_ir : ndarray
            Amplitude the exact band-response branch multiplies [erg/s, or 1 when factored].
        sed_ir : ndarray, shape (n_wave,)
            Emission on the full grid, already scaled by ``L_ir`` [erg/s/Hz].
        rest : bool, optional
            Read the z = 0 rest-band table (``table["rest"]``) instead of the observed-frame one.

        Returns
        -------
        ndarray, shape (n_filter,)
            Photometric L_nu [erg/s/Hz].
        """
        band = table["rest"] if rest else table
        if "weights" in band:
            return band["weights"].astype(sed_ir.dtype) @ sed_ir

        from tengri.forward.precompute import registry

        module = registry.resolve(self.precompute_key)
        prefix_len = len(self.parameter_prefix)
        names = [n for n in module.AXIS_PARAMS[self.precompute_key] if n in table["axes"]]
        values = [p[n[prefix_len:]] for n in names]
        return module.lookup_from_table(
            band, self.precompute_key, L_ir * self.lookup_amplitude(p), *values
        )

    def _apply_spectrum_precomp(
        self,
        p: Mapping[str, jnp.ndarray],
        state: ForwardState,
        spec_eff_waves: jnp.ndarray,
        sed_ir: jnp.ndarray,
        **inputs: Any,
    ) -> Mapping[str, jnp.ndarray]:
        """Project dust IR emission onto spectrum pixels.

        Similar to photometry LUT but for spectrum pixels: sample the
        full-wave emission at spectrum effective wavelengths.

        Parameters
        ----------
        p : mapping[str, ndarray]
            Parameters with prefix stripped.
        state : ForwardState
            Pipeline state.
        spec_eff_waves : ndarray, shape (n_pixel,)
            Rest-frame spectrum effective wavelengths in Angstrom.
        **inputs : ndarray
            Cross-component inputs (L_ir, etc.).

        Returns
        -------
        mapping[str, ndarray]
            Published dict with dust_emission_spec_lnu_precomp key.
        """
        # ``sed_ir`` is the shared full-grid emission from apply() (see the photometry
        # branch). Sample at spectrum pixels.
        from tengri.observation.spectrum import lattice_cell_lnu

        spec_lnu = lattice_cell_lnu(spec_eff_waves, state.wave, sed_ir)

        return {"dust_emission_spec_lnu_precomp": spec_lnu}

    def predict(
        self, p: Mapping[str, jnp.ndarray], sed_in: jnp.ndarray, wave: jnp.ndarray, **inputs: Any
    ) -> tuple[jnp.ndarray, Mapping[str, jnp.ndarray]]:
        """Pure JAX emission prediction. MUST be implemented by concrete subclass.

        Parameters
        ----------
        p : mapping[str, ndarray]
            Parameters with prefix stripped.
        sed_in : ndarray, shape (n_wave,)
            Input SED (ignored for emission: typically zeros).
        wave : ndarray, shape (n_wave,)
            Rest-frame wavelength grid in Angstrom.
        **inputs : ndarray
            L_ir (scalar) and other inputs.

        Returns
        -------
        tuple[ndarray, mapping]
            (sed_ir, {"sed_dust_ir": sed_ir}) where sed_ir is the emission
            in erg/s/Hz.
        """
        raise NotImplementedError(f"{type(self).__name__}.predict() must be implemented")

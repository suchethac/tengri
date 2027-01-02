# SPDX-License-Identifier: BSD-3-Clause
"""NebularSEDComponent: nebular emission as a SEDComponent.

A thin SEDComponent that dispatches to a chosen backend (BakedIn,
CloudyGrid, or Cue). For ``BakedInBackend`` the nebular emission is
already folded into the SSP grid at fixed ``logU`` and escape fraction
the component is then a no-op on the SED, and only publishes
``state.derived["nebular_backend"]`` so downstream observation models
know whether emission lines need adding separately or are already
present in the stellar templates.

CueBackend and CloudyGridBackend become free-parameter components: they
read the stellar-published ionizing rate: ``log_nion`` for the log-domain
consumers (grid path and Cue fallback), ``nion`` for the deferred erg/s
line paths: and add the resulting line + continuum SED to ``sed_intrinsic``.
"""

from __future__ import annotations

import inspect
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from functools import cache, partial
from typing import Any, ClassVar

import jax.numpy as jnp
import numpy as np

from tengri.components.lyc import (
    LYMAN_LIMIT_AA,
    ionizing_mask,
    log10_lyc_luminosity,
    lyc_shares,
)
from tengri.components.nebular._constants import _LSUN_ERG
from tengri.components.nebular._models import resolve_nebular_backend
from tengri.components.nebular._params import (
    DEFAULT_NEB_DIG_DELTA_LOGU,
    DEFAULT_NEB_DIG_FRAC,
    DEFAULT_NEB_FDUST_FRAC,
    DEFAULT_NEB_FESC,
    DEFAULT_NEB_FESC_LYA,
)
from tengri.components.nebular._shared import (
    line_kinematics_for,
    render_nebular_lines,
    rendered_line_centers_and_widths,
)
from tengri.components.nebular.dig import (
    mix_dig_emission,
    mix_dig_grid_reconstruction,
    mix_dig_line_luminosities,
)
from tengri.components.template_threading import TemplateThreading
from tengri.config.exceptions import BackendError
from tengri.config.settings import CUE_FULL_CATALOG_DEFAULT
from tengri.forward.energy_balance import log10_fdust_lyc_credit
from tengri.observation.line_projection import (
    nebular_lines_band_rows,
    split_amplitude,
)
from tengri.parameters.resolve import require_redshift
from tengri.protocols.component import (
    DerivedKey,
    ForwardState,
    ParamDeclaration,
    SEDComponentConfig,
    SEDComponentState,
)
from tengri.utils.band_projection import BandSpec
from tengri.utils.physics_constants import C_KM_S
from tengri.utils.scale import log10_magnitude

__all__ = ["NebularSEDComponent", "NebularSEDComponentConfig"]

#: Nebular parameters only some photoionization backends model. CB19 carries
#: them as four of its seven interpolation axes (``neb_hbfrac`` joined the
#: other three in #2213); CLOUDY, Cue and the baked-in backend have no such
#: axes. They are threaded per backend by :func:`_backend_accepted_params`
#: rather than added to the shared kwargs unconditionally.
_BACKEND_OPTIONAL_PARAMS: tuple[str, ...] = (
    "neb_log_nH",
    "neb_co",
    "neb_dno",
    "neb_hbfrac",
    "neb_xi_d",
    "neb_co_ratio",
)

#: Backend methods the shared kwargs dict is splatted into. A parameter is
#: threaded only when *every* method that exists names it, so a backend that
#: models an axis in one call and not the other is never handed a value one of
#: them would drop.
_BACKEND_KWARG_SINKS: tuple[str, ...] = (
    "predict_nebular_sed",
    "predict_nebular_line_luminosities",
)


@cache
def _backend_accepted_params(backend_cls: type) -> frozenset[str]:
    """Which :data:`_BACKEND_OPTIONAL_PARAMS` this backend class names.

    Parameters
    ----------
    backend_cls : type
        Backend class (not instance), so the result caches per class.

    Returns
    -------
    frozenset of str
        Subset of :data:`_BACKEND_OPTIONAL_PARAMS` named by every method in
        :data:`_BACKEND_KWARG_SINKS` the class defines.

    Notes
    -----
    **JIT-compatible**: no, signature introspection, cached per class and
    evaluated at apply time before entering any JAX transform.

    Every backend's ``predict_nebular_sed`` ends in ``**kwargs``, so passing an
    unmodeled parameter raises nothing: it is silently dropped, which is
    indistinguishable from being read. The named parameters are therefore the
    only honest test of whether a backend models an axis.

    This is the general form of a defect measured on CB19: the component built
    one shared kwargs dict that never contained ``neb_log_nH``, ``neb_co`` or
    ``neb_dno``, so the backend received its signature defaults on every call
    while the sampler was free to propose values. Sweeping each across its full
    declared support moved the SED by exactly 0.0: three free dimensions that
    could not affect the fit, on a backend whose own docstring advertises being
    differentiable through them.
    """
    accepted = set(_BACKEND_OPTIONAL_PARAMS)
    for method_name in _BACKEND_KWARG_SINKS:
        method = getattr(backend_cls, method_name, None)
        if method is None:
            continue
        try:
            named = set(inspect.signature(method).parameters)
        except (TypeError, ValueError):  # pragma: no cover - C-implemented callables
            return frozenset()
        accepted &= named
    return frozenset(accepted)


#: The ``state.derived`` keys a backend may read, by name, with units and descriptions.
_READ_KEYS: dict[str, DerivedKey] = {
    "lnu_age": DerivedKey("lnu_age", "erg/s/Hz", "Per-age L_nu cube (n_age, n_wave)"),
    "ssp_ages_yr": DerivedKey("ssp_ages_yr", "yr", "SSP age axis"),
    "age_weights": DerivedKey("age_weights", "Msun", "CSP mass weights per SSP age bin"),
}


@dataclass(frozen=True)
class NebularSEDComponentConfig(SEDComponentConfig):
    r"""Frozen knobs for :class:`NebularSEDComponent`.

    Attributes
    ----------
    name : str
        Diagnostic identifier. Default ``"nebular"``.
    backend : str
        Nebular backend identifier: used for parameter declarations
        and the :data:`state.derived["nebular_backend"]` marker.
        ``"baked_in"`` (zero-parameter no-op marker; emission is
        already in the SSP grid), ``"cloudy_grid"``
        (HDF5 grid interpolation, requires a backend instance via
        :attr:`NebularSEDComponent.backend`), or ``"cue"`` (NN
        emulator, also requires a backend instance).
    suppress_baked_in_warning : bool
        Whether to silence the ``BakedInNebularWarning`` emitted when
        :class:`BakedInBackend` is constructed. Default ``True`` for
        adapter use.
    cue_full_catalog : bool
        For the ``"cue"`` backend only. When ``True`` (the default since
        #2239), expose the full Cue-trained line catalog (~138 species) via
        ``state.derived["line_waves"]`` / ``["line_lums"]`` so users can
        query HeII 1640, C IV 1549 and other high-z diagnostics via
        :meth:`tengri.forward.prediction.EmissionLines.get`. ``False``
        narrows to the legacy 128-line CLOUDY/FSPS-matched subset (the sole
        default before #2239, added by #303 to avoid surprising users who
        iterated over ``all_waves`` / ``all_lums``); kept as the explicit
        opt-out for cross-code comparisons. Affects one headline accessor:
        ``civ_1549`` (C IV, a Cue-only line) has no entry within 5 A in the
        128-line subset and returns NaN there with a warning (#2192's
        no-match answer, made loud by #2239), while every other headline
        Hα/Hβ/etc. accessor, ``predict_photometry`` and ``rest_sed`` are
        bit-identical either way (#2236).
    dig_active : bool
        Whether Diffuse Ionized Gas (DIG) mixing is active. When ``False``,
        the nebular backend is evaluated once per channel (HII only). When
        ``True`` (the bare-dataclass default), both HII and DIG components
        are evaluated and mixed -- the same defensive-fallback shape as
        :attr:`cue_full_catalog`, permissive rather than silently dropping a
        direct caller's declared physics. The grammar path
        (:meth:`~tengri.SEDModel.build`) never relies on this default: it
        always resolves the field explicitly via ``_dig_may_be_active(spec)``,
        which reads ``False`` for a spec that pins ``neb_dig_frac`` at its
        declared ``Fixed(0.0)``. A call-time override of a spec-pinned
        ``neb_dig_frac`` (e.g. passing a nonzero value through ``params`` at
        predict time) is not honored on this path: this field is fixed once
        at build time and does not re-read a later runtime value (#2296)
        (#2262).
    publish_line_fraction : bool
        For the ``"cue"`` backend on the exact path only. When ``True``, build
        ``sed_nebular`` from :meth:`CueBackend.predict_nebular_split` as
        continuum plus rendered lines (the same arithmetic as
        ``predict_nebular_sed``, so ``sed_nebular`` is unchanged) and publish
        ``state.derived["nebular_line_frac"]``, the line share of it, which
        ``Spectroscopy(nebular_lines=False)`` reads to drop the lines from the
        spectrum only. Needs DIG inactive (the split has no DIG mix).
        Default ``False``.

    Raises
    ------
    ValueError
        If ``publish_line_fraction`` is set with a backend other than
        ``"cue"`` or with DIG active.
    """

    name: str = "nebular"
    backend: str = "baked_in"
    suppress_baked_in_warning: bool = True
    cue_full_catalog: bool = CUE_FULL_CATALOG_DEFAULT
    dig_active: bool = True
    publish_line_fraction: bool = False

    def __post_init__(self) -> None:
        from tengri.components.nebular._models import refuse_withheld_nebular

        refuse_withheld_nebular(self.backend)
        backend_cls = resolve_nebular_backend(self.backend)
        if self.publish_line_fraction and not backend_cls.line_fraction_policy:
            raise ValueError(
                f"publish_line_fraction is only available for the 'cue' nebular backend "
                f"(got {self.backend!r})."
            )
        if self.publish_line_fraction and self.dig_active:
            raise ValueError(
                "publish_line_fraction needs DIG inactive: the continuum + line split it "
                "publishes has no DIG mix. Pin neb_dig_frac at Fixed(0.0)."
            )


@dataclass(frozen=True)
class NebularSEDComponentState(SEDComponentState):
    r"""State for the nebular component.

    BakedIn has no precomputed tensors: the backend handle is held on
    the component itself. Non-BakedIn backends (Cue / CloudyGrid /
    Shock) optionally cache filter passbands when
    ``approx=WavePrecomp()`` is set on the parent SEDModel;
    :meth:`NebularSEDComponent.apply` uses them to filter-integrate the
    nebular SED contribution and publish ``nebular_phot_lnu_precomp``.
    """

    name: str = "nebular"
    filter_waves: Any | None = None
    filter_trans: Any | None = None
    #: BandSpec the cached passbands are integrated with (convention, sub-band scheme).
    band_spec: Any | None = None


@dataclass(frozen=True)
class NebularSEDComponent(TemplateThreading):
    r"""SEDComponent adapter wrapping :class:`BakedInBackend`.

    Notes
    -----
    **JIT-compatible**: yes, :meth:`apply` does no JAX work; it just
    publishes a ``state.derived["nebular_backend"]`` flag.
    **No-op on SED**: ``state.sed_intrinsic`` is unchanged. Nebular
    emission for the BakedIn case is in the SSP grid already and was
    accumulated by :class:`StellarSEDComponent` (when that lands).

    The zero-parameter edge case: :meth:`declared_parameters` returns
    ``[]``. The :func:`merge_declared_parameters` helper handles this
    cleanly: an empty list contributes nothing to the merged prior
    dict.
    """

    #: The component carries its SED as hat = L_nu / U in float32 (#1388).
    supports_sed_unit: ClassVar[bool] = True

    config: NebularSEDComponentConfig = field(default_factory=NebularSEDComponentConfig)
    backend: Any | None = None
    name: str = "nebular"
    _state: NebularSEDComponentState | None = None
    #: The backend class the config string selects, resolved once in ``__post_init__``.
    _backend_cls: type = field(init=False, repr=False, compare=False, default=None)
    #: Optional per-Q_H nebular grid (:class:`NebularGridTable`). When attached
    #: (via :meth:`SEDModel.enable_fast_nebular`) and it carries a photometry
    #: channel, :meth:`apply` reconstructs ``nebular_phot_lnu_precomp`` as
    #: ``Q_H x interp(grid)`` instead of the per-eval filter integration: which
    #: makes the Cue forward dead for the photometry channel (XLA prunes it).
    #: Typed loosely to avoid an import cycle; it is a ``NebularGridTable``.
    grid_table: Any | None = None
    #: ``True`` when a full SED consumer rules out the grid's band shortcut.
    #: Set from the assembled chain by :meth:`SEDModel.enable_fast_nebular`.
    #:
    #: Named for what the component must *do*, not for the one key that drives
    #: it today: ``sed_shock`` has the same exposure and would share this gate.
    #:
    #: The census reads the component contract, so it cannot see a reader that
    #: takes a published key off ``state.derived`` without declaring an input:
    #: ``state_to_sed_components`` and the accumulated ``state.sed_intrinsic``
    #: are both such readers. They ask :meth:`materialized` for a publishing
    #: variant instead of being enumerated here (#1673).
    must_materialize_sed: bool = False
    # Tuple prefix so the photoionization backends (``neb_*``, ``ionspec_*``,
    # ``gas_*``) flow through the standard prefix-stripping path. Backends
    # silently ignore keys they don't consume. ``shock_*`` stays in the tuple
    # so the parameter partition of the nebular component is unchanged.
    parameter_prefix: tuple[str, ...] = ("neb_", "shock_", "ionspec_", "gas_", "eline_")
    #: The model's observation, whose kinematic groups give each rendered line its width
    #: and offset (``line_kinematics_at``); ``None`` is a photometry-only model.
    observation: Any | None = field(default=None, repr=False, compare=False)
    #: Keep the grid's bands and lines, but materialize the SED for dust heating.
    exact_nebular_energy_balance: bool = False

    def __post_init__(self) -> None:
        """Resolve the backend class from the config string once; the component keeps it."""
        object.__setattr__(self, "_backend_cls", resolve_nebular_backend(self.config.backend))

    @property
    def backend_class(self) -> type:
        """The backend class this component selected, for capability checks."""
        return self._backend_cls

    def materialized(self) -> NebularSEDComponent:
        """Variant that computes the nebular continuum instead of zeroing it.

        The publication hook :func:`~tengri.forward.orchestrator.materialized_chain`
        asks for. Readers of the full forward state need the exact SED and
        its projections rather than grid channels (#1673).

        Returns
        -------
        NebularSEDComponent
            ``self`` when the continuum is already materialized, else a copy
            with :attr:`must_materialize_sed` set. Returning ``self`` unchanged
            keeps the chain's identity stable for callers that cache on it.

        Notes
        -----
        **JIT-compatible**: not applicable; composition-time only.
        """
        if self.must_materialize_sed:
            return self
        return replace(self, must_materialize_sed=True, exact_nebular_energy_balance=False)

    def citations(self) -> tuple[str, ...]:
        """Nebular-backend citations (Cue / Cloudy / baked-in) are
        config-driven via
        :data:`tengri.citations.associations.NEBULAR_BACKEND_CITATIONS`."""
        return ()

    def declared_parameters(self) -> list[ParamDeclaration]:
        r"""Free parameters this component owns.

        Per backend:

        - ``baked_in``: zero parameters (SSP grid is fixed).
        - ``cloudy_grid``: standard nebular knobs ``neb_logU``,
          ``neb_logZ_gas``, ``neb_fesc``, ``neb_fesc_lya``.
        - ``cue``: 4 standard knobs **plus** the 7 Cue ionizing-spectrum
          shape parameters (``ionspec_index1..4``,
          ``ionspec_logLratio1..3``) **plus** 3 gas-property knobs
          beyond logU/logZ (``gas_logn``, ``gas_logno``, ``gas_logco``).
          Cue is genuinely 12-parameter.

        """
        return list(self._backend_cls.parameters())

    def outputs(self) -> tuple[DerivedKey, ...]:
        """Cross-component derived keys this nebular component publishes.

        See :func:`tengri.forward.orchestrator.validate_pipeline`.
        """
        outs = [
            DerivedKey(
                "sed_nebular",
                "erg/s/Hz",
                "Photoionized continuum + lines; ABSENT for a non-additive "
                "(template-mode, baked-in) backend, whose emission is already "
                "inside sed_intrinsic -- every reader treats absence as zero "
                "and skips the term (#3868)",
            ),
            DerivedKey(
                "nebular_line_frac",
                "",
                "Nebular line share of sed_nebular (spectrum line removal)",
            ),
            DerivedKey("line_waves", "Angstrom", "Line vacuum wavelengths"),
            DerivedKey("line_lums", "erg/s", "Line luminosities"),
            DerivedKey("log_line_lums", "dex", "log10(line luminosities / (erg/s)); float32-safe"),
            DerivedKey(
                "lyc_transmission",
                "",
                "Stellar LyC survival fraction: neb_fesc below 912 A, 1 above, "
                "trapezoid-exact at the two nodes bracketing the edge",
            ),
            DerivedKey(
                "lyc_fdust",
                "",
                "Absolute HII-region dust-absorption share of the ionizing "
                "budget (#2539 item 2), f_dust = lyc_shares(neb_fesc, "
                "neb_fdust_frac)[1] (#2436): published because a dust "
                "component's 'dust_'-prefixed params slice never carries a "
                "'neb_'-prefixed key (slice_params_for_component, ADR-0006); "
                "two_component reads this instead of re-deriving it from "
                "params['neb_fdust_frac'] when lyc_reprocessed_by='young' to "
                "compute its own young-weighted credit.",
            ),
            DerivedKey(
                "lyc_fesc",
                "",
                "Raw neb_fesc value (#2539 item 1), same cross-prefix reason as "
                "lyc_fdust: two_component's WavePrecomp energy-balance LUT branch "
                "reads this to combine its A_0 + fesc*A_1 stellar tables.",
            ),
            DerivedKey(
                "log_L_lyc_dust",
                "dex",
                "log10(L_LyC_dust / (erg/s)): LyC energy the absolute f_dust "
                "share (lyc_shares(neb_fesc, neb_fdust_frac)[1], #2436) assigns "
                "to dust inside HII regions (#2539); introspection value, kept "
                "bit-identical to the pre-item-3 credit. Absent/-inf when "
                "f_dust == 0 (the neb_fdust_frac == 0 default) or "
                "sed_intrinsic has not been populated yet.",
            ),
            DerivedKey(
                "log_L_lyc",
                "dex",
                "log10(L_LyC / (erg/s)): the RAW (pre-fesc, pre-fdust) "
                "Lyman-continuum luminosity of the whole stellar population "
                "(#2539 item 3); dust attenuators combine this with lyc_fdust via "
                "energy_balance.log10_add_fdust_credit to credit log_L_absorbed "
                "with a nonzero gradient at f_dust == 0.",
            ),
        ]
        return tuple(outs)

    def inputs(self) -> tuple[DerivedKey, ...]:
        """Cross-component derived keys this nebular component reads.

        Backend-dependent:

        - ``"baked_in"`` (Sanders+2024 grid) reads nothing from
          ``state.derived``: the backend operates on the SED in-place
          and ignores stellar-age-resolved tensors. Returns ``()``.
        - All other photoionization backends (``"cue"``,
          ``"cloudy_grid"``, ``"cb19"``, ``"gutkin16"``, ``"mappings"``)
          require the age-resolved stellar outputs to weight per-age
          ionizing rates. Returns ``lnu_age`` +
          ``ssp_ages_yr`` (and ``age_weights`` for the CloudyGrid
          path, which sums the per-bin grid lookups).

        Promotes the previously-fatal KeyError at JIT trace time
        (``state.derived["lnu_age"]`` → ``KeyError`` if Stellar is
        absent) to a construction-time
        :class:`tengri.protocols.component.ComponentIOError` with a
        "Did you mean: ..." hint. Phase A of issue #21; see
        ADR-0004 for the input/output design.
        """
        return tuple(_READ_KEYS[name] for name in self._backend_cls.reads)

    def precompute(
        self,
        ssp_data: Any | None = None,
        wave_grid: jnp.ndarray | None = None,
        approx: Mapping[str, bool] | None = None,
        filters: tuple[tuple[jnp.ndarray, jnp.ndarray], ...] | None = None,
        bands: BandSpec | None = None,
    ) -> NebularSEDComponentState:
        r"""Construct the backend handle and cache filters when wave_precomp on.

        BakedIn nebular doesn't need filters: its emission is in the SSP
        grid and is covered by the stellar LUT. Non-BakedIn backends
        (Cue / CloudyGrid / Shock) cache the filter passbands so
        :meth:`apply` can publish ``nebular_phot_lnu_precomp`` for
        consumption by ``predict_via_precomp``.
        """
        del ssp_data, wave_grid
        approx = approx or {}
        cache_filters = (
            approx.get("wave_precomp") and filters is not None and self._backend_cls.caches_filters
        )
        cached_filter_waves = None
        cached_filter_trans = None
        if cache_filters:
            if bands is None:
                raise ValueError(
                    "NebularSEDComponent.precompute: cached passbands need the observation's "
                    "BandSpec; pass bands=."
                )
            cached_filter_waves = tuple(jnp.asarray(fw) for fw, _ in filters)
            cached_filter_trans = tuple(jnp.asarray(ft) for _, ft in filters)

        self._backend_cls.precompute_check(suppress_warning=self.config.suppress_baked_in_warning)
        if not self._backend_cls.requires_instance:
            return NebularSEDComponentState(name=self.name)
        if self.backend is None:
            raise ValueError(
                f"NebularSEDComponent(backend={self.config.backend!r}) requires "
                f"a pre-constructed backend instance via the ``backend`` "
                f"constructor field (Cue/CloudyGrid/CB19/MAPPINGS/Shock need their "
                f"weights/grid/abundance configuration which the "
                f"orchestrator does not know about)."
            )
        return NebularSEDComponentState(
            name=self.name,
            filter_waves=cached_filter_waves,
            filter_trans=cached_filter_trans,
            band_spec=bands if cache_filters else None,
        )

    def _common_backend_kwargs(self, state, params, log_z) -> dict:
        """Keyword arguments every photoionization backend call shares.

        The one place the kwargs dict is assembled: :meth:`apply` (exact path)
        and :meth:`split_sed` (the fast grid's build-time probe) both call it, so
        the grid is built from exactly the arguments the exact path uses.

        Parameters
        ----------
        state : ForwardState
            Current pipeline state (``state.wave`` is the output grid).
        params : Mapping
            Prefix-sliced parameter dict this component sees.
        log_z : array_like, shape ()
            Stellar metallicity ``log10(Z)`` (absolute).

        Returns
        -------
        dict
            Backend keyword arguments.
        """
        # Cue / CloudyGrid both expect ``neb_logZ_gas`` in **absolute**
        # log10(Z), matching the convention used by ``log_z``. Public
        # params carry it in Z/Zsun, so apply the LOG10_ZSUN offset
        # here (mirrors the legacy ``param_map`` translation in
        # parameters/translate.py).
        from tengri.parameters.translate import LOG10_ZSUN

        _neb_logZ_gas = params.get("neb_logZ_gas")
        if _neb_logZ_gas is not None:
            _neb_logZ_gas = jnp.asarray(_neb_logZ_gas) + LOG10_ZSUN
        # NEB_LOGU_DEFAULT: read from the declaration (#2222 review M3), not
        # repeated as a literal, so this and NEB_LOGU_DEFAULT's own
        # "cannot drift apart" docstring claim both stay true.
        from tengri.components.nebular.nebular_grid_precompute import NEB_LOGU_DEFAULT

        common_kwargs = {
            "ssp_wave": state.wave,
            "log_z": log_z,
            "neb_logU": jnp.asarray(params.get("neb_logU", NEB_LOGU_DEFAULT)),
            "neb_logZ_gas": _neb_logZ_gas,
            "neb_fesc": jnp.asarray(params.get("neb_fesc", DEFAULT_NEB_FESC)),
            "neb_fesc_lya": jnp.asarray(params.get("neb_fesc_lya", DEFAULT_NEB_FESC_LYA)),
            # #2436: the fraction of the NON-escaping budget dust absorbs, not
            # the retired absolute share -- backends convert via `lyc_shares`.
            "neb_fdust_frac": jnp.asarray(params.get("neb_fdust_frac", DEFAULT_NEB_FDUST_FRAC)),
            # Width and offset of each rendered line, from the observation's kinematic
            # groups (``eline_sigma_kms[_<group>]``, ``eline_delta_v_kms[_<group>]``),
            # resolved where the backend knows its line wavelengths.
            "line_sigma_kms": self._line_kinematics(params),
        }
        # Axes only some backends model (CB19's log_nH / log_CO / dNO / hbfrac).
        # Passed only to a backend that names them; a value absent from
        # ``params`` falls through to the backend's own signature default,
        # which matches the registry default for each, so the two cannot
        # disagree.
        for _name in _backend_accepted_params(type(self.backend)):
            if _name in params:
                common_kwargs[_name] = jnp.asarray(params[_name])
        return common_kwargs

    def _line_kinematics(self, params):
        """The backend's per-line width and offset: groups matched on its concrete catalog."""
        from tengri.forward.properties import static_line_wavelengths

        catalog = (
            None
            if self.backend is None
            # The render is always the full catalog.
            else static_line_wavelengths(self.backend, True)
        )
        return line_kinematics_for(params, self.observation, catalog)

    def _stellar_log_z(self, state, params):
        """Present-day stellar ``log10(Z)`` (absolute) that the backends consume.

        Parameters
        ----------
        state : ForwardState
            Current pipeline state; ``log_metallicity_history[0]`` when published.
        params : Mapping
            Prefix-sliced parameters; ``met_logzsol`` is the fallback.

        Returns
        -------
        ndarray, shape ()
            ``log10(Z)`` (absolute).
        """
        log_z_history = state.derived.get("log_metallicity_history")
        if log_z_history is not None:
            return jnp.asarray(log_z_history)[0]  # present-day value
        from tengri.parameters.translate import LOG10_ZSUN

        return jnp.asarray(params["met_logzsol"]) + LOG10_ZSUN

    def split_sed(self, state, params, template_data=None):
        r"""The nebular SED as continuum plus line catalog, for the fast grid's build.

        Calls the backend with exactly the arguments :meth:`apply` uses (the HII
        regime only; the DIG mix is applied at reconstruction time), but
        returns the two halves of the SED instead of their sum. The fast nebular
        grid tabulates them separately: a line crosses a bandpass edge as
        :math:`(1+z)\lambda_0` (needs the evaluation :math:`z`), the continuum
        is a smooth function of :math:`z` (can be tabulated).

        Parameters
        ----------
        state : ForwardState
            State after the upstream (stellar) components ran.
        params : Mapping
            Prefix-sliced parameter dict this component sees (and ``redshift``).
        template_data : Any or None, optional
            Backend weights threaded as a JIT argument (default: the backend's).

        Returns
        -------
        cont : ndarray, shape (n_wave,)
            Continuum on ``state.wave`` [erg/s/Hz].
        line_wave : ndarray, shape (n_lines,)
            Line centers **as the SED renders them** [Angstrom, vacuum]. For Cue
            these are the network wavelengths converted from the weights file's
            air labels once at load, the same array as the published
            ``line_waves`` catalog.
        log_line_lum : ndarray, shape (n_lines,)
            ``log10`` of the integrated line luminosities [dex re erg/s]
            (``-inf`` for a dark line). Kept in log because a strong line is
            ~1e40 erg/s, past float32's range.

        Notes
        -----
        **JIT-compatible**: yes. ``cont + render_nebular_lines(line_wave,
        10**log_line_lum, ...)`` reproduces ``sed_nebular`` of the exact path.
        Backends without a continuum (CB19, MAPPINGS) return a zero continuum.
        """
        if not self._backend_cls.supports_split_sed:
            raise ValueError(
                f"split_sed: nebular backend {self.config.backend!r} has no "
                "continuum + line-catalog split."
            )
        if isinstance(template_data, dict) and "nebular" in template_data:
            template_data = template_data["nebular"]
        backend = self.backend
        log_z = self._stellar_log_z(state, params)
        common = self._common_backend_kwargs(state, params, log_z)
        # The SED's line width is a render argument, not a backend input.
        common.pop("line_sigma_kms")
        call = backend.call_kwargs(state, params, common)
        cont, line_wave, line_lum = backend.split_nebular(call, template_data)
        lsun_erg = getattr(backend, "lsun_erg", _LSUN_ERG)
        # Build mode (Cue keep_age_axis): the log takes the age sum; the continuum keeps its axis.
        summed_lum = line_lum.sum(axis=0) if jnp.ndim(line_lum) > 1 else line_lum
        return (
            cont * lsun_erg,
            jnp.asarray(line_wave),
            log10_magnitude(summed_lum) + float(np.log10(lsun_erg)),
        )

    def _grid_interp_point(self, grid, params, state, *, neb_logU=None):
        """Assemble the ionization interp point for :attr:`grid_table`.

        ``neb_logU`` / ``neb_logZ_gas`` are in the (prefix-sliced) ``params`` this
        component sees; ``met_logzsol`` is **not** (the stellar component owns it),
        so it is sourced from the stellar-published absolute metallicity history
        and converted back to relative ``log10(Z/Zsun)``: the units the grid axis
        was built in. Returns a dict keyed by ``grid.axis_names`` for
        :func:`reconstruct_nebular_phot`.

        ``neb_logU`` may join ``grid.axis_names`` purely because DIG mixing
        could be active (#2222), even when it is itself Fixed, and a Fixed
        value is not guaranteed present in ``params``. Pass the caller's own
        already-defaulted value (``common_kwargs["neb_logU"]`` in
        :meth:`apply`) via the ``neb_logU`` keyword so the HII query point
        matches what the exact path would use, instead of re-deriving the
        same default here.

        Parameters
        ----------
        grid : NebularGridTable
            The attached per-Q_H grid.
        params : Mapping
            Prefix-sliced parameter dict this component sees.
        state : ForwardState
            Current pipeline state (for the stellar-published metallicity
            history).
        neb_logU : float or None, keyword-only, optional
            Already-defaulted ``neb_logU`` value; used verbatim instead of
            ``params["neb_logU"]`` when ``"neb_logU"`` is one of
            ``grid.axis_names``. ``None`` (default) falls back to
            ``params[name]``, which is correct whenever ``neb_logU`` is free
            (hence always present).
        """
        point = {}
        for name in grid.axis_names:
            if name == "met_logzsol":
                from tengri.parameters.translate import LOG10_ZSUN

                log_z_hist = state.derived.get("log_metallicity_history")
                point[name] = jnp.asarray(log_z_hist)[0] - LOG10_ZSUN
            elif name == "neb_logU" and neb_logU is not None:
                point[name] = jnp.asarray(neb_logU)
            else:
                point[name] = jnp.asarray(params[name])
        return point

    def apply(
        self,
        state: ForwardState,
        params: Mapping[str, jnp.ndarray],
        ssp_data: Any | None = None,
        template_data: Any | None = None,
        ztable_data: Any | None = None,
    ) -> ForwardState:
        r"""Compute nebular SED via the configured backend; add to ``sed_intrinsic``.

        For ``backend="baked_in"`` the SED is unchanged (emission is
        already in the SSP grid). For Cue / CloudyGrid the backend is
        called and the result is added to ``state.sed_intrinsic``.

        Cross-component reads (Cue/CloudyGrid):

        - ``state.derived["log_metallicity_history"]``: falls back to
          ``params["met_logzsol"]`` if not published.
        - ``state.derived["lnu_age"]``: for the SSP-weighted Q_H
          computation in CloudyGrid.

        Returns
        -------
        ForwardState
            New state with ``derived["sed_nebular"]`` populated for every
            additive backend; ABSENT for a non-additive (baked-in, template-mode)
            backend, whose emission is already inside ``sed_intrinsic`` and whose
            readers treat absence as zero (#3868). ``derived["sed_shock"]``
            is not published here; it is absent unless ``ShockNebular`` runs.
            ``sed_intrinsic`` is updated to include the active emission
            for non-BakedIn backends.
        """
        # NOTE: do not publish ``self.config.backend`` (a Python string)
        # to ``state.derived``: strings are not JAX leaves and break
        # ``jax.jit`` traces. The backend identity is in
        # ``self.config.backend`` (eager-time inspection only).

        # SEDModel._template_data_for_jit wraps the backend's weights/grid
        # bundle in a namespaced dict ``{"nebular": <bundle>, ...}`` so the
        # JIT closure can thread heterogeneous template payloads (nebular +
        # dust IR + AGN). Backends expect the unwrapped bundle, so peel
        # the ``"nebular"`` slot off here. ``None`` is preserved (no
        # threading active → backend falls back to the closure-captured
        # ``self.weights`` / ``self.grid``).
        # The fast grid's continuum z-table rides in the same channel (the largest
        # single array the fast path reads: tens of MB for a three-axis grid), so
        # it enters the compiled program as an argument, not a baked constant.
        grid_arrays = (
            template_data.get("nebular_grid") if isinstance(template_data, dict) else None
        )
        # The CLOUDY age-resolved band table (WavePrecomp, #2324) rides beside the
        # grid, under its own key, for the same reason: the ``nebular`` slot is the
        # backend's own bundle and is peeled below.
        band_table = (
            template_data.get("nebular_band_table") if isinstance(template_data, dict) else None
        )
        if isinstance(template_data, dict) and "nebular" in template_data:
            template_data = template_data["nebular"]

        # A non-additive backend (the baked-in / template mode) leaves the
        # key ABSENT rather than publishing zeros: the emission is already
        # inside ``sed_intrinsic``, and a published zero array costs every
        # spectrum evaluation an instrument-only LSF projection of nothing
        # (#3868). Every direct reader treats absence as zero. ``ShockNebular``
        # (#851) owns the shock SED ``sed_shock``; ``Posterior`` reads it via
        # ``.get(..., zeros)`` so an unset key is harmless.
        zeros = jnp.zeros_like(state.wave)

        if not self._backend_cls.additive:
            return state.with_()

        # Stellar metallicity (absolute log10(Z)) for downstream backends.
        log_z = self._stellar_log_z(state, params)

        # ── Photoionization backends (Cue + CloudyGrid) ───────────────
        common_kwargs = self._common_backend_kwargs(state, params, log_z)
        # ── Diffuse-ionized-gas (DIG) mixing (issue #259, #2221) ───────
        # The DIG component is a second photoionization regime with a
        # lower ionization parameter (log U_DIG = log U_HII + Δlog U,
        # where Δlog U < 0). ``mix_dig_emission`` / ``mix_dig_line_luminosities``
        # (dig.py) own the linear mass-fraction mix and its zero-fraction
        # short-circuit: each builds ONE frozen keyword dict and reuses it for
        # the HII and DIG backend calls, so any kwarg resolved by a backend
        # branch below (e.g. ``cue_population``) reaches both evaluations
        # identically by construction, rather than by a snapshot-then-comment
        # convention. That structural guarantee is what #2195 needed: before
        # it, a snapshot taken here (~80 lines above the cue branch) missed
        # ``cue_population``, and the DIG call fell back to Cue's
        # population-independent defaults.
        _dig_frac = params.get("neb_dig_frac", DEFAULT_NEB_DIG_FRAC)
        _dig_delta_logU = params.get("neb_dig_delta_logU", DEFAULT_NEB_DIG_DELTA_LOGU)

        # Both band frames must be served (#1665). Dust heating can use the SED
        # without forcing the bands or the separate line catalog off the grid.
        use_grid = (
            self.grid_table is not None
            and self.grid_table.serves_bands
            and not self.must_materialize_sed
        )

        need_sed = not use_grid or self.exact_nebular_energy_balance
        call = self.backend.call_kwargs(state, params, common_kwargs) if need_sed else None
        if use_grid and self.exact_nebular_energy_balance:
            call["_fixed_line_cells"] = self.grid_table._heating_line_cells
        line_frac = None
        rendered_lines = None  # (waves, [Lsun], kinematics) of the lines the SED renders
        line_deposit_lsun = None  # their deposit on the grid [Lsun/Hz], when the backend hands it
        # #1388: a backend that returns hat = L_nu / U itself (Cue) needs no publish shim below
        # while its SED comes from the backend rather than a precomputed grid.
        sed_native = (
            state.sed_unit_log10 != 0.0
            and getattr(self.backend, "hat_native_sed", False)
            and not use_grid
        )
        _unit_kw = {"sed_unit_log10": state.sed_unit_log10} if sed_native else {}
        if not need_sed:
            nebular_sed = zeros
        elif self._backend_cls.line_fraction_policy and self.config.publish_line_fraction:
            # Continuum + rendered lines, the arithmetic of CueBackend.predict_nebular_sed
            # (HII only, DIG inactive by the config check), kept as two halves so the line
            # share can be published for the spectrum-only line removal.
            split_kwargs = dict(call)
            line_sigma_kms = split_kwargs.pop("line_sigma_kms", 0.0)
            cells = split_kwargs.pop("_fixed_line_cells", None)
            cont_lsun, line_wav, line_lum = self.backend.predict_nebular_split(
                **split_kwargs, template_data=template_data
            )
            lines_lsun = render_nebular_lines(
                line_wav, line_lum, split_kwargs["ssp_wave"], line_sigma_kms, _fixed_cells=cells
            )
            total_lsun = cont_lsun + lines_lsun
            if jnp.ndim(total_lsun) > 1:
                raise BackendError(
                    "line fraction with a kept per-age axis: the age sum must come "
                    "before lines_lsun / total_lsun (stage 2, not built yet)"
                )
            # CueBackend.lsun_erg: the L_sun the network was trained on, the
            # constant predict_nebular_sed converts with.
            nebular_sed = total_lsun * (
                self.backend.lsun_erg / 2.0**100 if sed_native else self.backend.lsun_erg
            )
            rendered_lines = (line_wav, line_lum, line_sigma_kms)
            line_frac = jnp.where(
                total_lsun > 0, lines_lsun / jnp.where(total_lsun > 0, total_lsun, 1.0), 0.0
            )
        else:
            # Cue hands back the lines its SED renders (mixed like the SED when DIG is on),
            # at no extra forward.
            lines_sink = [] if self._backend_cls.line_fraction_policy and not use_grid else None
            sink_kwargs = {} if lines_sink is None else {"_lines_sink": lines_sink}
            nebular_sed = mix_dig_emission(
                self.backend,
                neb_dig_frac=_dig_frac,
                neb_dig_delta_logU=_dig_delta_logU,
                dig_active=self.config.dig_active,
                template_data=template_data,
                **call,
                **sink_kwargs,
                **_unit_kw,
            )
            if lines_sink:
                sink_wav, sink_lum, sink_deposit = lines_sink[0]
                rendered_lines = (sink_wav, sink_lum, call.get("line_sigma_kms", 0.0))
                line_deposit_lsun = sink_deposit
        # Publish the discrete line catalog (``line_waves`` /
        # ``line_lums``) when the backend supports it. This is what the
        # legacy ``state_to_emission_lines`` bridge consumes. Skipped on the
        # fast grid path: predict_line_fluxes reconstructs lines from the grid,
        # so the Cue line-catalog forward is not run.
        if not use_grid and hasattr(self.backend, "predict_nebular_line_luminosities"):
            try:
                line_waves, line_lums = mix_dig_line_luminosities(
                    self.backend,
                    neb_dig_frac=_dig_frac,
                    neb_dig_delta_logU=_dig_delta_logU,
                    dig_active=self.config.dig_active,
                    template_data=template_data,
                    **call,
                    **self.backend.line_catalog_kwargs(full_catalog=self.config.cue_full_catalog),
                )
                # Vacuum wavelengths throughout: every backend's loader converts
                # its air labels to vacuum ONCE at ingestion (cue:
                # ``load_cue_weights``; mappings: ``catalog_air_to_vacuum``; feltre and
                # gutkin16: their builders, ``scripts/build_feltre_grid.py`` and
                # ``scripts/build_gutkin16_grid.py``; cb19: its declared air lines;
                # cloudy_grid is vacuum as published), so ``line_waves`` is published
                # as-is. There is no
                # post-hoc air/vacuum vote here: a second conversion would be a
                # double conversion. ``line_waves`` may be a tracer under a
                # jitted sampler, which is why nothing is read from it on the host.

                # THE unit seam (#1559). Every backend returns [Lsun]; the
                # published ``line_lums`` DerivedKey is [erg/s], and
                # ``predict_line_fluxes`` divides by 4 pi d_L^2 with no further
                # conversion. This one multiply is what reconciles them.
                #
                # It used to live inside CueBackend and nowhere else, so Cue
                # came out right and CloudyGrid / CB19 / MappingsPhoto came out
                # a factor L_sun too faint: invisible to every per-backend
                # test, because a global scale cancels in the line ratios and
                # monotonicity checks they all use.
                #
                # The constant is the *backend's*, not a global. Cue's network
                # was trained on L_sun = 3.839e33 and the grid backends are
                # tabulated against IAU 3.828e33; using one value for both puts
                # a systematic 0.287% on whichever backend it does not belong
                # to. That is far too small for the units test to catch, so it
                # would have shipped.
                lsun_erg = getattr(self.backend, "lsun_erg", _LSUN_ERG)

                # The log companion (#1534) is taken on the [Lsun] side, before
                # the multiply that leaves the float32 window: taken after, the
                # value is already ``inf`` and its log carries nothing.
                # ``log10_magnitude`` keeps a dark line (``-inf``) distinct from
                # a corrupt one (``+inf``), #1527.
                # Build mode (Cue keep_age_axis): the log takes the age sum, so the
                # per-age linear catalog is the only thing that keeps the axis.
                per_age = jnp.ndim(line_lums) > 1
                summed_lums = line_lums.sum(axis=0) if per_age else line_lums
                log_line_lums = log10_magnitude(summed_lums) + float(np.log10(lsun_erg))
                # The per-age log keeps the axis in float32 for the per-age table (#3573).
                log_per_age = (
                    log10_magnitude(line_lums) + float(np.log10(lsun_erg)) if per_age else None
                )
                if not self._backend_cls.line_fraction_policy and call is not None:
                    # The catalog is the line list the SED renders (Cue renders its own).
                    rendered_lines = (line_waves, line_lums, call.get("line_sigma_kms", 0.0))
                state = state.with_(
                    derived=state.derived.with_(
                        line_waves=line_waves,
                        line_lums=line_lums * lsun_erg,
                        log_line_lums=log_line_lums,
                        log_line_lums_per_age=log_per_age,
                    )
                )
            except Exception as exc:
                # A backend without a line catalog never reaches this block (the
                # ``hasattr`` gate above). Any failure once the catalog is requested
                # is raised: a dropped publish would silently disable line-flux
                # fitting downstream (#3284).
                raise BackendError(
                    f"nebular backend {self.config.backend!r}: discrete line-catalog "
                    f"publish failed ({type(exc).__name__}: {exc})"
                ) from exc

        if rendered_lines is not None and not use_grid:
            # The exact band projection takes the lines off the node grid (#4255): where the
            # renderer put each line, its width and intrinsic luminosity, and the share of
            # ``sed_nebular`` the rendered lines hold node by node.
            waves_r, lums_r, kinematics_r = rendered_lines
            lsun_r = getattr(self.backend, "lsun_erg", _LSUN_ERG)
            centers, sigma = rendered_line_centers_and_widths(waves_r, kinematics_r)
            log_lums_r, amp_r = split_amplitude(lums_r, float(np.log10(lsun_r)))
            # ``log_lums_r`` stays physical [dex, erg/s]; the line light is in the unit of
            # ``nebular_sed`` (#1388), which ``amp`` carries for every projection.
            if sed_native:
                amp_r = amp_r / 2.0**100
                lsun_r = lsun_r / 2.0**100
            band_overrides = {
                "line_band_waves": centers,
                "line_sigma_kms": sigma,
                "log_line_band_lums": log_lums_r,
                "line_band_amp": amp_r,
                "sed_nebular_intrinsic": nebular_sed,
            }
            rendered = (
                line_deposit_lsun
                if line_deposit_lsun is not None
                else render_nebular_lines(waves_r, lums_r, call["ssp_wave"], kinematics_r)
            )
            live = nebular_sed > 0
            # Where the SED is 0 (no line light) the deposit is the rendered light itself,
            # 0 with a nonzero slope; elsewhere it is the SED times its line share.
            frac = jnp.where(live, rendered * lsun_r / jnp.where(live, nebular_sed, 1.0), 0.0)
            band_overrides["line_band_deposit"] = jnp.where(
                live, nebular_sed * frac, rendered * lsun_r
            )
            state = state.with_(derived=state.derived.with_(**band_overrides))

        # Add nebular contribution to sed_intrinsic. Birth-cloud + diffuse
        # dust attenuation of this continuum is the dust component's
        # responsibility: ``DustSEDComponent`` declares ``sed_nebular`` an
        # optional input, so the topological sort runs it AFTER this component
        # and reddens the published ``sed_nebular`` with the young-limit screen.

        # Photoionized path: ``sed_nebular`` carries continuum + lines;
        # no ``sed_shock`` is published here: ``ShockNebular`` writes it when its
        # component is present, and readers treat its absence as zero. A zero
        # placeholder would be integrated over every filter by the dust component.
        # Filter-integrate the nebular SED and publish
        # ``nebular_phot_lnu_precomp`` for consumption by predict_via_precomp.
        derived_overrides = dict(sed_nebular=nebular_sed)
        if line_frac is not None:
            derived_overrides["nebular_line_frac"] = line_frac
        # The grid fixes the ionizing shape at build: its share is the build-time constant.
        grid_share = getattr(self.grid_table, "cue_clamped_qh_share", None) if use_grid else None
        derived_overrides.update(
            self.backend.extra_derived(common_kwargs, params, state, clamped_share=grid_share)
        )
        grid = self.grid_table
        if use_grid:
            # FAST path (#950): reconstruct the intrinsic nebular photometry from
            # the per-Q_H grid, ``L_nu = 10^{log_nion + interp(grid)}``, instead of the
            # per-eval filter integration below. The downstream contract is
            # identical: ``predict_via_precomp`` applies the young-limit dust
            # screen (at the filter level) and the cosmology dimming to this same
            # ``nebular_phot_lnu_precomp`` key, so only the intrinsic-L_nu source
            # changes. log10(Q_H) is the stellar-published ``log_nion``.
            from tengri.components.nebular.nebular_grid_per_age_read import (
                CHANNELS,
                grid_at,
                grid_reader,
                per_age_log_shares,
            )
            from tengri.components.nebular.nebular_grid_precompute import (
                nebular_subband_decomposition,
                reconstruct_nebular_eb_absorbed_per_qh,
                reconstruct_nebular_phot,
                reconstruct_nebular_phot_subband,
                reconstruct_nebular_restband,
                reconstruct_nebular_restband_subband,
                reconstruct_nebular_subband_waves,
                reconstruction_amplitude_log10,
                reconstruction_escape_factor,
            )

            # Photometry reads only the per-age channel factors, never the line field.
            channels = frozenset({CHANNELS})
            log_nion = reconstruction_amplitude_log10(state.derived["log_nion"], params)
            interp_point = self._grid_interp_point(
                grid, params, state, neb_logU=common_kwargs["neb_logU"]
            )
            if grid_arrays is not None:
                # The template arrays and the grid's axes must come from one table: a mismatch
                # would read a window of one table's arrays with another table's stencil.
                if "per_age_u" in grid_arrays and grid is not None:
                    dims = tuple(grid_arrays["per_age_u"].shape[:-2])
                    axes = tuple(len(a) for a in grid.axes)
                    if dims != axes:
                        raise ValueError(
                            f"nebular grid template arrays have grid dims {dims} but the "
                            f"chain's grid_table has axes {axes}: they come from different tables"
                        )
                grid = replace(grid, **grid_arrays)
            # A per-age table is read through the history-weighted window of each point
            # (``shares`` None for a composite table: its readers run unchanged).
            shares = None
            if grid.per_age_log_line_per_qh is not None:
                shares = per_age_log_shares(
                    state.derived["lnu_age_ion"], state.derived["ssp_wave_ion"]
                )
            # DIG mixing (#2222): two lookups against this same table (HII at
            # interp_point["neb_logU"], DIG at neb_logU + neb_dig_delta_logU),
            # mixed by neb_dig_frac -- the grid-path counterpart of the exact
            # path's mix_dig_emission/mix_dig_line_luminosities calls above.
            # Costs nothing extra at the declared Fixed(0.0) default: NOT
            # because neb_dig_frac is a Python 0.0 here (through apply() it is
            # always a JAX array/tracer, so that check never fires -- #2262),
            # but because self.config.dig_active was resolved to False at
            # build time from the spec (_dig_may_be_active), which makes
            # _mix_dig_backend_evaluations skip the second reconstruct() call
            # outright.
            if grid.serves_split_bands:
                # The band photometry at the EVALUATION redshift: the lines as
                # delta lines at (1+z) x lambda_0, the continuum from the
                # ln(1+z) table. ``params["redshift"]`` is what the exact path
                # reads below, so a catalog fit's per-galaxy value (the runtime
                # override of the Fixed placeholder) reaches the grid too.
                z = jnp.asarray(require_redshift(params, "components.nebular.component.apply"))
                packed = mix_dig_grid_reconstruction(
                    partial(reconstruct_nebular_phot, redshift=z, packed=True),
                    log_nion,
                    interp_point,
                    grid,
                    neb_dig_frac=_dig_frac,
                    neb_dig_delta_logU=_dig_delta_logU,
                    dig_active=self.config.dig_active,
                )
                line_bands, cont_band = packed[:-1], packed[-1]
                derived_overrides["nebular_phot_lnu_lines_precomp"] = line_bands
                derived_overrides["nebular_phot_lnu_cont_precomp"] = cont_band
                derived_overrides["nebular_line_phot_waves_rest"] = jnp.asarray(
                    grid.sed_line_waves
                )
                derived_overrides["nebular_line_phot_sigma_kms"] = jnp.asarray(grid.line_sigma_kms)
                # Where the lines are drawn (offset applied): what the IGM averages around.
                derived_overrides["nebular_line_phot_band_waves"] = jnp.asarray(
                    grid.sed_line_waves
                ) * (1.0 + jnp.asarray(grid.line_delta_v_kms) / C_KM_S)
                if grid.cont_subband_frac is not None:
                    # The observed sub-bands at the EVALUATION redshift: each SED
                    # line on the grid nodes around it, plus the continuum's
                    # chunks. A dust screen reads them, and so does the IGM, which
                    # steps across Ly-alpha inside a band.
                    phi_sub, lam_sub = nebular_subband_decomposition(packed, z, grid)
                    derived_overrides["nebular_phot_lnu_subband_precomp"] = phi_sub
                    derived_overrides["nebular_subband_waves_rest_precomp"] = lam_sub
                    # The decomposition packs 5 line node columns per SED line
                    # first; the trailing K columns are the continuum chunks, which
                    # the dust-free grid branch screens at their nodes without the
                    # line columns. K is static on the table; slicing keeps one
                    # computation path for both keys.
                    n_cont = int(grid.cont_subband_frac.shape[-1])
                    derived_overrides["nebular_phot_lnu_cont_subband_precomp"] = phi_sub[
                        :, -n_cont:
                    ]
                    derived_overrides["nebular_cont_subband_waves_rest_precomp"] = lam_sub[
                        :, -n_cont:
                    ]
                    derived_overrides["nebular_cont_shape_precomp"] = grid.cont_shape
                    derived_overrides["nebular_cont_shape_waves_rest_precomp"] = (
                        grid.cont_shape_waves
                    )
                derived_overrides["nebular_phot_lnu_precomp"] = line_bands.sum(axis=-2) + cont_band
            else:
                derived_overrides["nebular_phot_lnu_precomp"] = mix_dig_grid_reconstruction(
                    grid_reader(reconstruct_nebular_phot, shares, channels),
                    log_nion,
                    interp_point,
                    grid,
                    neb_dig_frac=_dig_frac,
                    neb_dig_delta_logU=_dig_delta_logU,
                    dig_active=self.config.dig_active,
                )
            # The rest-frame twin, from the same interpolation point (#1665).
            # The exact path emits these two together; emitting only the first
            # left every rest-frame consumer summing a band with the nebular
            # emission missing: 13/13 spectral indices wrong, worst +1733 %.
            derived_overrides["nebular_restband_lnu_precomp"] = mix_dig_grid_reconstruction(
                grid_reader(reconstruct_nebular_restband, shares, channels),
                log_nion,
                interp_point,
                grid,
                neb_dig_frac=_dig_frac,
                neb_dig_delta_logU=_dig_delta_logU,
                dig_active=self.config.dig_active,
            )
            grid_serves_dust = grid.serves_dust
            # A per-age table has sub-bands with or without dust: the IGM reads them too, so a
            # dust-free model takes its lines and continuum at their own wavelengths (#4255).
            per_age_bands = grid.per_age_columns is not None and grid.serves_dust_bands
            if grid_serves_dust or self.exact_nebular_energy_balance or per_age_bands:
                # Per-subband nebular photometry (observed and rest frames). A split
                # table published the observed chunks above at the evaluation
                # redshift; its ``log_phot_subband_per_qh`` channel is the reference
                # redshift's and is not read.
                if not grid.serves_split_bands:
                    derived_overrides["nebular_phot_lnu_subband_precomp"] = (
                        mix_dig_grid_reconstruction(
                            grid_reader(reconstruct_nebular_phot_subband, shares, channels),
                            log_nion,
                            interp_point,
                            grid,
                            neb_dig_frac=_dig_frac,
                            neb_dig_delta_logU=_dig_delta_logU,
                            dig_active=self.config.dig_active,
                        )
                    )
                    derived_overrides["nebular_subband_waves_rest_precomp"] = (
                        reconstruct_nebular_subband_waves(
                            interp_point,
                            grid_at(grid, interp_point, shares, channels),
                            rest=False,
                        )
                    )
                    if grid.uv_line_waves is not None:
                        # The trailing sub-band columns are these lines, one each.
                        derived_overrides["nebular_uv_line_waves"] = grid.uv_line_waves
                        derived_overrides["nebular_uv_line_sigma_kms"] = grid.uv_line_sigma_kms
                derived_overrides["nebular_restband_lnu_subband_precomp"] = (
                    mix_dig_grid_reconstruction(
                        grid_reader(reconstruct_nebular_restband_subband, shares, channels),
                        log_nion,
                        interp_point,
                        grid,
                        neb_dig_frac=_dig_frac,
                        neb_dig_delta_logU=_dig_delta_logU,
                        dig_active=self.config.dig_active,
                    )
                )
                # Rest-band wavelengths: HII point only, linear per unit Q_H
                derived_overrides["nebular_restband_subband_waves_precomp"] = (
                    reconstruct_nebular_subband_waves(
                        interp_point,
                        grid_at(grid, interp_point, shares, channels),
                        rest=True,
                    )
                )
            if grid_serves_dust:
                derived_overrides["nebular_eb_absorbed_per_qh_grid_precomp"] = (
                    reconstruction_escape_factor(params)
                    * mix_dig_grid_reconstruction(
                        grid_reader(
                            lambda _amplitude, point, tbl: reconstruct_nebular_eb_absorbed_per_qh(
                                point, tbl
                            ),
                            shares,
                            channels,
                        ),
                        jnp.zeros(()),
                        interp_point,
                        grid,
                        neb_dig_frac=_dig_frac,
                        neb_dig_delta_logU=_dig_delta_logU,
                        dig_active=self.config.dig_active,
                    )
                )
        elif (
            self._state is not None
            and self._state.filter_waves is not None
            and self._state.filter_trans is not None
        ):
            from tengri.observation.photometry import lnu_filter_integral

            z = jnp.asarray(require_redshift(params, "components.nebular.component.apply"))
            if band_table is not None:
                # CLOUDY band table (#2324): the observed and rest band rows are the
                # contraction over ages of the tabulated per-age bands, so the
                # per-call filter integrals are skipped. Exact mode keeps them.
                from tengri.components.nebular.cloudy_band_table import table_band_photometry

                log_z_gas = common_kwargs["neb_logZ_gas"]
                bands = table_band_photometry(
                    band_table,
                    self.backend,
                    jnp.log10(jnp.asarray(state.derived["ssp_ages_yr"])),
                    state.derived["age_weights"],
                    log_z,
                    log_z if log_z_gas is None else log_z_gas,
                    common_kwargs["neb_logU"],
                    common_kwargs["neb_fesc"],
                    common_kwargs["neb_fdust_frac"],
                    common_kwargs["neb_fesc_lya"],
                )
                # The table holds erg/s/Hz; the division at the end skips a native backend (#4706).
                if sed_native:
                    bands = bands / 2.0**100
                derived_overrides["nebular_phot_lnu_precomp"] = bands[0]
                derived_overrides["nebular_restband_lnu_precomp"] = bands[1]
            else:
                # The rendered lines leave the node grid and enter analytically, as in the
                # exact projection (#4255): the grid integral sees the continuum only.
                split_rows = nebular_lines_band_rows(
                    state.derived, nebular_sed, self._state.band_spec, z, state.wave
                )
                if split_rows is None:
                    band_sed, lines_obs, lines_rest = nebular_sed, 0.0, 0.0
                else:
                    band_sed, lines_obs, lines_rest = split_rows
                nebular_phot_lnu_precomp = lines_obs + jnp.stack(
                    [
                        lnu_filter_integral(
                            band_sed,
                            state.wave,
                            fw,
                            ft,
                            redshift=z,
                            convention=self._state.band_spec.convention,
                        )
                        for fw, ft in zip(
                            self._state.filter_waves,
                            self._state.filter_trans,
                            strict=False,
                        )
                    ],
                    axis=-1,
                )
                derived_overrides["nebular_phot_lnu_precomp"] = nebular_phot_lnu_precomp
                # The REST band (#1148). ``phot_rest_fnu`` is the SED reprojected at
                # z=0, so the filter sits in the REST frame and samples the rest SED at
                # its own pivot: the SAME integral with redshift=0, not the observed-band
                # value reused. Reusing it is what made the LUT report a different
                # physical quantity from the exact path (769 % in des_g at z=0.5).
                derived_overrides["nebular_restband_lnu_precomp"] = lines_rest + jnp.stack(
                    [
                        lnu_filter_integral(
                            band_sed,
                            state.wave,
                            fw,
                            ft,
                            redshift=0.0,
                            convention=self._state.band_spec.convention,
                        )
                        for fw, ft in zip(
                            self._state.filter_waves,
                            self._state.filter_trans,
                            strict=False,
                        )
                    ],
                    axis=-1,
                )

        # Spectrum table family (SpectrumPrecomp): the *un-attenuated* rest-frame
        # nebular SED on the cells of the spectrum lattice, loaded as the exact
        # projection loads it. ``predict_spectrum_via_precomp`` puts
        # this in the dust-attenuable bucket and reddens it by the young-limit
        # screen (T_bc·T_diff), matching the exact path. Without this family the
        # Cue/CloudyGrid nebular emission was silently dropped from
        # ``predict_spectrum`` under ``approx=SpectrumPrecomp()`` (lines
        # vanished). BakedIn nebular is carried by ``stellar_spec_lnu_precomp``.
        # Build mode (Cue keep_age_axis): the spectrum family and the stellar total take the
        # age sum, so they keep their (n_wave,) shape; only ``sed_nebular`` keeps the per-age axis.
        neb_total = nebular_sed.sum(axis=0) if jnp.ndim(nebular_sed) > 1 else nebular_sed
        spec_eff = state.derived.get("spec_eff_waves")
        if spec_eff is not None:
            from tengri.observation.spectrum import lattice_cell_lnu

            derived_overrides["nebular_spec_lnu_precomp"] = lattice_cell_lnu(
                spec_eff, state.wave, neb_total
            )

        # Issue #301: ``neb_fesc`` is the fraction of LyC photons that
        # *escape* the HII region (observed unattenuated); the absorbed
        # fraction (1 - fesc) drives the nebular emission. The current
        # code already scales the nebular continuum (Cue cue.py:1656) and
        # lines (cue.py:1214) by (1 - fesc), but the stellar LyC below
        # 912 Å was passed through untouched: overestimating the
        # observed ionizing continuum at fesc < 1 and breaking energy
        # balance against the nebular emission. Attenuate stellar LyC by
        # ``fesc`` here so the SED reflects "stellar LyC × fesc + nebular
        # ∝ (1 − fesc)" globally.
        neb_fesc = jnp.asarray(params.get("neb_fesc", DEFAULT_NEB_FESC))
        # Publish the stellar-LyC survival fraction so the two-component dust
        # component: which rebuilds the stellar SED from the *unmasked* per-age
        # ``lnu_age`` cube: can apply the same fesc absorption. Masking only
        # ``sed_intrinsic`` here is enough for the single-screen path (it
        # attenuates ``sed_intrinsic`` directly) but is bypassed by the
        # two-component path, which previously leaked / negated the LyC below
        # 912 Å (#824). At fesc=0 the stellar LyC is fully absorbed, matching
        # CIGALE / FSPS / bagpipes.
        #
        # #2447/one-Lyman-edge (module docstring of ``tengri.components.lyc``):
        # a plain per-node ``where(ionizing_mask(wave), fesc, 1)`` step is
        # exact PROVIDED every integral that separates or spans the edge
        # reads it through :func:`tengri.components.lyc.edge_trapezoid`'s
        # step-model bracket cell rather than a plain trapezoid -- the
        # exactness now lives at the quadrature call site, not in a
        # per-node reweighting here (the retired ``lyman_edge_transmission``
        # blended the two nodes bracketing the edge to make an ordinary
        # trapezoid exact; that trick is no longer needed once every
        # consumer integrates edge-aware).
        lyc_transmission = jnp.where(ionizing_mask(state.wave), neb_fesc, 1.0)
        derived_overrides["lyc_transmission"] = lyc_transmission

        # Absolute HII-region dust-absorption share, published for the SAME
        # cross-prefix reason as lyc_transmission above (#2539 item 2):
        # DustSEDComponent's parameter_prefix is "dust_", so the
        # orchestrator's slice_params_for_component (ADR-0006) NEVER hands it
        # a "neb_"-prefixed key -- params.get("neb_fdust_frac", ...) inside a
        # dust component silently and always returns the 0.0 default, a
        # measured bug (two_component's lyc_reprocessed_by='young' credit was a
        # permanent no-op through this path). Cross-component values only
        # travel through ``state.derived``, never through another
        # component's params slice; this is the neb_fdust analog of
        # lyc_transmission. #2436: neb_fdust_frac is the fraction of the
        # NON-escaping budget, so the absolute share downstream consumers
        # need is derived through the one shared ``lyc_shares`` helper
        # (``_recombination_coeffs.py``), not read off the raw parameter.
        neb_fdust_frac = jnp.asarray(params.get("neb_fdust_frac", DEFAULT_NEB_FDUST_FRAC))
        _, neb_fdust, _ = lyc_shares(neb_fesc, neb_fdust_frac)
        derived_overrides["lyc_fdust"] = neb_fdust

        # Raw neb_fesc value, same cross-prefix reason (#2539 item 1): the
        # two-component WavePrecomp energy-balance LUT branch needs the
        # runtime fesc to combine its A_0 + fesc*A_1 stellar tables, and
        # can no more read params["neb_fesc"] directly than the dust
        # attenuators above can read params["neb_fdust_frac"].
        derived_overrides["lyc_fesc"] = neb_fesc

        sed_intrinsic = state.sed_intrinsic
        if sed_intrinsic is not None:
            sed_intrinsic = sed_intrinsic * lyc_transmission

        # ── Precomp-path Lyman-continuum mask correction (#2439, #2427) ────
        # The dense path masks sed_intrinsic below 912 Å; the LUT path needs
        # the same correction on the whole-band bucket (R3, exact algebraic
        # split at the physical edge, built in preintegrate_grid) AND its
        # per-age twin (R3d): the DerivedState contract
        # ``sum(stellar_phot_lnu_per_age_precomp, age) ==
        # stellar_phot_lnu_precomp`` (protocols/derived_state.py) must still
        # hold after the correction, and the Taylor/no-subband two_component
        # path reads the per-age bucket directly.
        # A fully-Lyman-continuum band (the whole filter support is rest λ <
        # 912 Å, e.g. GALEX NUV at z=3) is all ``lyc``: at fesc = 0 the answer
        # is exactly 0. It is built as the sum of the published λ >= 912 half and
        # ``fesc`` times the λ < 912 half, so it IS exactly 0 there, and can
        # never be negative (``ab_mag_from_flux`` takes a log of it).
        stellar_phot_lyc = state.derived.get("stellar_phot_lnu_precomp_lyc")
        if stellar_phot_lyc is not None:
            # ``above + fesc * lyc``, never ``whole - (1 - fesc) * lyc``: the
            # stellar component publishes the lambda >= 912 half of the split
            # from the same cumulative integral as the lambda < 912 half, so a
            # band wholly below the edge is EXACTLY zero at fesc = 0. The
            # subtraction returned two equal ~1e30 numbers' rounding residue there
            # (2e14, a different value in every compiled graph), which is a flux
            # in a band the physics leaves dark.
            stellar_phot_above = state.derived.get("stellar_phot_lnu_precomp_nolyc")
            if stellar_phot_above is not None:
                derived_overrides["stellar_phot_lnu_precomp"] = (
                    stellar_phot_above + neb_fesc * stellar_phot_lyc
                )
            per_age_lyc = state.derived.get("stellar_phot_lnu_per_age_precomp_lyc")
            per_age_above = state.derived.get("stellar_phot_lnu_per_age_precomp_nolyc")
            if per_age_lyc is not None and per_age_above is not None:
                derived_overrides["stellar_phot_lnu_per_age_precomp"] = (
                    per_age_above + neb_fesc * per_age_lyc
                )

        # ── Sub-band Lyman-continuum factor (#2439, #2427, R1/R2) ──────────
        # Publish the per-chunk factor, not a correction applied here: two
        # downstream reconstructions read the RAW sub-band tensors and each
        # applies its OWN dense-path rule to this factor, so this component
        # must not pre-apply one (R2 -- a flat correction here that
        # ``two_component`` then re-corrected for its birth-cloud grading
        # would double-count). (1) A *dust-free* model with a precomputable
        # mean-IGM (``igm={'type': 'inoue', ...}``) reads it directly in
        # ``observation.predict_via_precomp``'s ``sub_per_age_igm is not
        # None`` branch -- flat across age, matching THIS component's own
        # ``sed_intrinsic`` mask above, since there is no birth-cloud concept
        # without a two_component dust screen. (2) ``DustSEDComponent``
        # (two_component), when it runs, OVERWRITES this same key with its
        # own y(age)-graded ``1 - y(a)(1-fesc)`` (or the flat rule under
        # ``lyc_reprocessed_by='all'``) -- same key, so whichever component runs
        # last for a given model wins, by construction, and there is exactly
        # one factor per model. When R1 forced a chunk boundary at the
        # physical edge (LYMAN_LIMIT_AA(1+z)), ``ionizing_mask(sub_waves)``
        # categorizes every chunk exactly (no chunk can straddle); when it
        # did not (this model's mask is not live, or a filter genuinely does
        # not straddle), the categorization is the pre-#2439 approximation,
        # but the factor is then applied to nothing that differs from before
        # (case #2439 instances aside, sub-band accuracy is unrelated to this).
        sub_waves = state.derived.get("stellar_subband_waves_rest_precomp")
        if sub_waves is not None:
            derived_overrides["stellar_subband_lyc_factor_precomp"] = jnp.where(
                ionizing_mask(sub_waves), neb_fesc, jnp.ones_like(sub_waves)
            )

        # ── SpectrumPrecomp: the same mask on the cells of the spectrum lattice
        # (#2439, #2427, item 5). The masked SED is a step at the Lyman edge, so the
        # cell the edge falls in is weighted by the part of it below the edge, as the
        # exact projection's cell mean is. ``spec_eff`` holds the rest-frame cell
        # centers, published by StellarSEDComponent before this component runs.
        stellar_spec = state.derived.get("stellar_spec_lnu_precomp")
        if stellar_spec is not None and spec_eff is not None:
            from tengri.observation.spectrum import lattice_cell_fraction_below

            ionizing = lattice_cell_fraction_below(spec_eff, LYMAN_LIMIT_AA)
            spec_lyc_mask = 1.0 - ionizing * (1.0 - neb_fesc)
            derived_overrides["stellar_spec_lnu_precomp"] = stellar_spec * spec_lyc_mask

        # ── Lyman-continuum dust absorption energy (#2539) ────────────────────
        # neb_fdust (the absolute HII-region dust-absorption share, #2436:
        # lyc_shares(neb_fesc, neb_fdust_frac)[1]) assigns a fraction of LyC
        # photons to dust heating inside HII regions, not nebular emission
        # (CIGALE: ``dust.luminosity = (lum_ly_young + lum_ly_old) * fdust``,
        # pcigale/sed_modules/nebular.py:191-193). This energy must be credited
        # to the dust IR budget. Compute the RAW (pre-fesc) stellar LyC
        # luminosity below 912 Å of the population the escape/dust k-factor
        # above was applied to -- the WHOLE stellar SED, since this component
        # has no age structure of its own -- and publish
        # log_L_lyc_dust = log10(neb_fdust) + log_L_lyc (dex) for dust
        # attenuators to add into their absorbed-luminosity integral.
        #
        # Population match (#2539 item 2): single_component and wg00 have no
        # birth-cloud/diffuse split, so the whole population credited here is
        # exactly the population their screen ran the fesc/fdust mask over.
        # two_component with lyc_reprocessed_by='all' also routes ALL stellar LyC
        # through the gas (two_component.py Sec. 2a), so this key matches
        # there too. two_component with lyc_reprocessed_by='young' (default) routes
        # only the YOUNG/birth-cloud population's LyC through the gas; it does
        # NOT read this key in that case, it recomputes its own young-weighted
        # credit from its own per-age cube (see DustSEDComponent.apply), using
        # the ``lyc_fdust`` derived key published above (#2539 item 2) since
        # its own "dust_"-prefixed params slice never carries neb_fdust_frac.
        # LyC-ONLY luminosity: the raw (fesc-independent) whole-population
        # credit, ``L_LyC = ∫ L_ν dν`` over the ionizing side (one Lyman edge,
        # module docstring of ``tengri.components.lyc``). Computed from the
        # per-age ionizing luminosities published by stellar (log_L_lyc_age,
        # shape n_age) to avoid materializing the full stellar SED (which is
        # dead code on the FeaturePrecomp path, #2539, G1/G2).
        log_L_lyc_age = state.derived.get("log_L_lyc_age")
        if log_L_lyc_age is not None:
            lnu_age_ion = state.derived.get("lnu_age_ion")
            ssp_wave_ion = state.derived.get("ssp_wave_ion")
            if lnu_age_ion is not None:
                # Cheap path (G1/G2 FLOP guard): sum the per-age, per-Msun
                # ionizing slice over ages FIRST (uniform weights -- the
                # whole population, unlike two_component's young-only share),
                # THEN peak-factor/integrate ONCE. Mathematically identical
                # to log10_age_sum_lyc(log_L_lyc_age) (edge_trapezoid is
                # linear in its input for fixed wave/edge; bit-identical to
                # float64 round-off) but pays for the edge-aware quadrature a
                # single time instead of once per age -- see log_L_lyc_age's
                # docstring in protocols/derived_state.py.
                whole_population_lnu = jnp.sum(lnu_age_ion, axis=0)
                log_L_lyc = log10_lyc_luminosity(
                    whole_population_lnu,
                    ssp_wave_ion,
                    log10_scale=state.derived["log_stellar_mass_scale"],
                )
            else:
                # n_ion_bins == 0 (no ionizing content at all): log_L_lyc_age
                # is a cheap (-inf)-filled array, so the per-age reduction
                # below costs nothing extra either way.
                from tengri.components.lyc import log10_age_sum_lyc

                log_L_lyc = log10_age_sum_lyc(log_L_lyc_age)
            # Gradient-safe double-where log-add (#2539 item 3): value is
            # bit-identical to -inf at neb_fdust == 0 (neb_fdust_frac == 0,
            # the default, or neb_fesc == 1), gradient finite everywhere (see
            # log10_fdust_lyc_credit).
            derived_overrides["log_L_lyc_dust"] = log10_fdust_lyc_credit(log_L_lyc, neb_fdust)
            # RAW (pre-fdust) LyC luminosity of the whole population (#2539
            # item 3): published alongside ``lyc_fdust`` so dust attenuators
            # can credit it into log_L_absorbed with the smooth
            # log10_add_fdust_credit combine instead of log10_add-ing the
            # already fdust-multiplied log_L_lyc_dust above (see that
            # function's docstring for why the pre-multiplied form has a
            # gradient defect at neb_fdust == 0). The ionizing side of the SAME
            # step model the dust-EB mask uses for its complementary "nonionizing"
            # side, so the credit and the exclusion can never drift onto different
            # bracket-cell conventions.
            derived_overrides["log_L_lyc"] = log_L_lyc

        # #1388 stage 3: the nebular producers (lsun_erg at ~648 and ~822, the grid
        # reconstructions) create physical L_nu and convert at source later. Until then every
        # L_nu-valued key this component publishes is divided by U once, here, so the state
        # carries only hat arrays (dimensionless keys and physical log10 values are not touched).
        if state.sed_unit_log10 != 0.0 and not sed_native:
            neb_total = neb_total / 2.0**100
            for key in _NEBULAR_LNU_KEYS:
                if key in derived_overrides:
                    derived_overrides[key] = derived_overrides[key] / 2.0**100
            if rendered_lines is not None and not use_grid:
                for key in _NEBULAR_LINE_KEYS:
                    derived_overrides[key] = state.derived[key] / 2.0**100
        return state.with_(
            sed_intrinsic=(sed_intrinsic + neb_total if sed_intrinsic is not None else neb_total),
            derived=state.derived.with_(**derived_overrides),
        )


#: Derived keys of the nebular component that hold an L_nu array [erg/s/Hz] (#1388 stage 3 shim).
_NEBULAR_LNU_KEYS = (
    "sed_nebular",
    "nebular_phot_lnu_precomp",
    "nebular_phot_lnu_lines_precomp",
    "nebular_phot_lnu_cont_precomp",
    "nebular_phot_lnu_cont_subband_precomp",
    "nebular_phot_lnu_subband_precomp",
    "nebular_restband_lnu_precomp",
    "nebular_restband_lnu_subband_precomp",
    "nebular_spec_lnu_precomp",
)
#: The same for the line pieces the exact band projection reads (#4255), published mid-``apply``.
_NEBULAR_LINE_KEYS = ("line_band_amp", "line_band_deposit", "sed_nebular_intrinsic")


# ─────────────────────────────────────────────────────────────────────
# Lines group property registration (Phase 1B)
# ─────────────────────────────────────────────────────────────────────


def _line_ratio_floor() -> float:
    """The luminosity at or below which a line counts as not emitted (#1404, #1568).

    ``1e-300`` is far below float32's smallest subnormal (1.4e-45), so it is
    made representable: a floor that rounds to 0 in float32 would put the
    threshold at a different place there than in float64.

    Evaluated at trace time, not import time: ``representable_floor`` resolves
    against the *working* dtype, so a module-level constant computed once at
    import would be pinned to whichever dtype happened to be active then.
    float64 keeps ``1e-300`` exactly.
    """
    from tengri.utils.scale import representable_floor

    return representable_floor(1e-300)


def _defined_ratio(num, den):
    """``num / den`` where both lines are emitted, NaN where either is absent (#1404)."""
    floor = _line_ratio_floor()
    ok = (num > floor) & (den > floor)
    return jnp.where(ok, num / jnp.where(ok, den, 1.0), jnp.nan)


def _defined_log_ratio(num, den):
    """``log10(num / den)`` where both lines are emitted, NaN where either is absent (#1404)."""
    floor = _line_ratio_floor()
    ok = (num > floor) & (den > floor)
    safe_num, safe_den = jnp.where(ok, num, 1.0), jnp.where(ok, den, 1.0)
    return jnp.where(ok, jnp.log10(safe_num / safe_den), jnp.nan)


def _line_lums_for_ratios(derived):
    """``(line_waves, line_lums)`` on a peak-relative scale, for ratio diagnostics.

    Every caller uses these luminosities **only inside a ratio**, so any factor
    common to all lines cancels exactly. Rescaling by the brightest line is
    therefore free, and it is what makes the ratios computable in float32: the
    published ``line_lums`` are erg/s (~1e41-1e43) and 83% of the array is
    ``inf`` there, which turned six finite diagnostics: BPT, R23, O32, the
    Balmer decrement: into ``NaN`` (#1837).

    The scale is recovered from the ``log_line_lums`` companion, which is exact
    in float32, rather than from the overflowed linear array. Falls back to the
    linear key for chains that publish no companion.

    Notes
    -----
    Ratios in the live regime are unchanged in float64 (a common factor,
    divided out). A line at or below :func:`_line_ratio_floor` is not emitted,
    and a ratio that needs it is NaN (#1404).

    This deliberately does not serve :func:`_line_luminosity_helper`, which
    returns *absolute* line luminosities in Lsun (#1206 §A) via its own
    log-to-Lsun conversion, not this peak-relative one.
    """
    from tengri.utils.scale import pow10

    line_waves = jnp.asarray(derived["line_waves"])
    # Reddened catalog when a dust component published one (#1867). This is the
    # surface BPT / R23 / O32 / the Balmer decrement are computed from, so
    # reading the intrinsic catalog here pins the Balmer decrement at its
    # Case-B value however much dust the model has -- which is the single most
    # visible symptom of #1867, and the one a ratio diagnostic exists to show.
    log_lums = derived.get("log_line_lums_attenuated", derived.get("log_line_lums"))
    if log_lums is None:
        return line_waves, jnp.asarray(derived["line_lums"])
    log_lums = jnp.asarray(log_lums)
    # ``-inf`` marks a genuinely dark line and powers back to exactly 0.0. An
    # all-dark catalog leaves the peak non-finite; fall back to a zero offset so
    # every weight underflows to 0 exactly as the linear path did.
    peak = jnp.max(log_lums)
    peak = jnp.where(jnp.isfinite(peak), peak, 0.0)
    return line_waves, pow10(log_lums - peak)


def _line_luminosity_helper(state, params, line_key):
    """Extract one line luminosity [Lsun], dust-reddened if available.

    **Breaking, no alias (#1206 §A).** Returns :math:`L_\\odot`, not erg/s: an
    optical line is ~1e40-1e42 erg/s, past float32's 3.4e38 ceiling, so the
    linear erg/s value was ``inf`` at exactly the precision this property
    exists to serve. Reads the log10 catalog through
    :func:`_log_line_luminosity_helper` (dust-reddened when a dust component
    published one, exactly as before -- see that function's docstring) and
    converts with one ``pow10(log_x - LOG10_L_SUN)``, never materializing the
    erg/s intermediate. ``log_halpha`` and its ten siblings stay in dex re
    erg/s and are unaffected: ``log_halpha == log10(halpha * L_sun)``.

    This one lookup is what makes BOTH public line surfaces observed:
    ``pred.lines.*`` and ``predict_properties(names=("halpha", ...))`` route
    through these property functions. Before #1867 they read the intrinsic
    catalog while documented as observed, so the Balmer decrement sat at 2.7886
    however hard dust was varied. Reddening in the accessor instead would have
    fixed only the interactive path and left the fit surface wrong.
    """
    from tengri.utils.scale import pow10
    from tengri.utils.sed_quantities import LOG10_L_SUN

    log_lum_erg_s = _log_line_luminosity_helper(state, params, line_key)
    return pow10(log_lum_erg_s - LOG10_L_SUN)


def _lya_fn(state, params):
    """Lyman alpha line luminosity [Lsun]."""
    return _line_luminosity_helper(state, params, "lya")


def _civ_1549_fn(state, params):
    """CIV 1549 line luminosity [Lsun]."""
    return _line_luminosity_helper(state, params, "civ_1549")


def _oii_fn(state, params):
    """OII line luminosity [Lsun]."""
    return _line_luminosity_helper(state, params, "oii")


def _hbeta_fn(state, params):
    """Hβ line luminosity [Lsun]."""
    return _line_luminosity_helper(state, params, "hbeta")


def _oiii_4959_fn(state, params):
    """OIII 4959 line luminosity [Lsun]."""
    return _line_luminosity_helper(state, params, "oiii_4959")


def _oiii_5007_fn(state, params):
    """OIII 5007 line luminosity [Lsun]."""
    return _line_luminosity_helper(state, params, "oiii_5007")


def _nii_6548_fn(state, params):
    """NII 6548 line luminosity [Lsun]."""
    return _line_luminosity_helper(state, params, "nii_6548")


def _halpha_fn(state, params):
    """Hα line luminosity [Lsun]."""
    return _line_luminosity_helper(state, params, "halpha")


def _nii_6584_fn(state, params):
    """NII 6584 line luminosity [Lsun]."""
    return _line_luminosity_helper(state, params, "nii_6584")


def _sii_6717_fn(state, params):
    """SII 6717 line luminosity [Lsun]."""
    return _line_luminosity_helper(state, params, "sii_6717")


def _sii_6731_fn(state, params):
    """SII 6731 line luminosity [Lsun]."""
    return _line_luminosity_helper(state, params, "sii_6731")


def _bpt_nii_fn(state, params):
    """BPT-NII diagnostic: log10([NII]6584 / Hα) [dex]."""
    derived = state.derived
    nan_scalar = jnp.asarray(jnp.nan)

    if "line_waves" not in derived or "line_lums" not in derived:
        return nan_scalar

    from tengri.utils.sed_quantities import KEY_LINES, extract_line_luminosity

    line_waves, line_lums = _line_lums_for_ratios(derived)
    nii_6584 = extract_line_luminosity(line_waves, line_lums, KEY_LINES["nii_6584"])
    halpha = extract_line_luminosity(line_waves, line_lums, KEY_LINES["halpha"])
    return _defined_log_ratio(nii_6584, halpha)


def _bpt_sii_fn(state, params):
    """BPT-SII diagnostic: log10(([SII]6717+6731) / Hα) [dex]."""
    derived = state.derived
    nan_scalar = jnp.asarray(jnp.nan)

    if "line_waves" not in derived or "line_lums" not in derived:
        return nan_scalar

    from tengri.utils.sed_quantities import KEY_LINES, extract_line_luminosity

    line_waves, line_lums = _line_lums_for_ratios(derived)
    sii_6717 = extract_line_luminosity(line_waves, line_lums, KEY_LINES["sii_6717"])
    sii_6731 = extract_line_luminosity(line_waves, line_lums, KEY_LINES["sii_6731"])
    halpha = extract_line_luminosity(line_waves, line_lums, KEY_LINES["halpha"])
    sii_total = sii_6717 + sii_6731
    return _defined_log_ratio(sii_total, halpha)


def _o3hb_fn(state, params):
    """[OIII]5007/Hβ diagnostic: log10([OIII]5007 / Hβ) [dex]."""
    derived = state.derived
    nan_scalar = jnp.asarray(jnp.nan)

    if "line_waves" not in derived or "line_lums" not in derived:
        return nan_scalar

    from tengri.utils.sed_quantities import KEY_LINES, extract_line_luminosity

    line_waves, line_lums = _line_lums_for_ratios(derived)
    oiii_5007 = extract_line_luminosity(line_waves, line_lums, KEY_LINES["oiii_5007"])
    hbeta = extract_line_luminosity(line_waves, line_lums, KEY_LINES["hbeta"])
    return _defined_log_ratio(oiii_5007, hbeta)


def _r23_fn(state, params):
    """R23 metallicity indicator: log10(([OII]+[OIII]4959+5007)/Hβ) [dex]."""
    derived = state.derived
    nan_scalar = jnp.asarray(jnp.nan)

    if "line_waves" not in derived or "line_lums" not in derived:
        return nan_scalar

    from tengri.utils.sed_quantities import KEY_LINES, extract_line_luminosity

    line_waves, line_lums = _line_lums_for_ratios(derived)
    oii = extract_line_luminosity(line_waves, line_lums, KEY_LINES["oii"])
    oiii_4959 = extract_line_luminosity(line_waves, line_lums, KEY_LINES["oiii_4959"])
    oiii_5007 = extract_line_luminosity(line_waves, line_lums, KEY_LINES["oiii_5007"])
    hbeta = extract_line_luminosity(line_waves, line_lums, KEY_LINES["hbeta"])
    numerator = oii + oiii_4959 + oiii_5007
    return _defined_log_ratio(numerator, hbeta)


def _o32_fn(state, params):
    """O32 ionization parameter: log10([OIII]5007 / [OII]) [dex]."""
    derived = state.derived
    nan_scalar = jnp.asarray(jnp.nan)

    if "line_waves" not in derived or "line_lums" not in derived:
        return nan_scalar

    from tengri.utils.sed_quantities import KEY_LINES, extract_line_luminosity

    line_waves, line_lums = _line_lums_for_ratios(derived)
    oiii_5007 = extract_line_luminosity(line_waves, line_lums, KEY_LINES["oiii_5007"])
    oii = extract_line_luminosity(line_waves, line_lums, KEY_LINES["oii"])
    return _defined_log_ratio(oiii_5007, oii)


def _balmer_decrement_fn(state, params):
    """Balmer decrement: Hα/Hβ [dimensionless]."""
    derived = state.derived
    nan_scalar = jnp.asarray(jnp.nan)

    if "line_waves" not in derived or "line_lums" not in derived:
        return nan_scalar

    from tengri.utils.sed_quantities import KEY_LINES, extract_line_luminosity

    line_waves, line_lums = _line_lums_for_ratios(derived)
    halpha = extract_line_luminosity(line_waves, line_lums, KEY_LINES["halpha"])
    hbeta = extract_line_luminosity(line_waves, line_lums, KEY_LINES["hbeta"])
    return _defined_ratio(halpha, hbeta)


from tengri.forward.properties import Property, register_properties


def _cue_log_no_fn(state, params):
    """Absolute [N/O] Cue is fed [dex]; NaN for a non-Cue backend."""
    value = state.derived.get("neb_log_no")
    return jnp.asarray(jnp.nan) if value is None else jnp.asarray(value)


_LINES_PROPERTIES = {
    "log_no": Property(
        units="dex",
        group="lines",
        doc=(
            "Absolute [N/O] = log10((N/O)/(N/O)_sun) the Cue backend is fed: gas_logno under "
            "nitrogen='absolute', else the named N/O-O/H relation at the gas metallicity plus "
            "gas_logno. NaN for other backends."
        ),
        fn=_cue_log_no_fn,
    ),
    "lya": Property(
        units="Lsun",
        group="lines",
        doc="Lyman alpha line luminosity",
        fn=_lya_fn,
    ),
    "civ_1549": Property(
        units="Lsun",
        group="lines",
        doc=(
            "CIV 1549 line luminosity, NaN with a warning on cue's legacy "
            "128-line subset (full_catalog=false), where no catalog line "
            "falls within tolerance of this wavelength"
        ),
        fn=_civ_1549_fn,
    ),
    "oii": Property(
        units="Lsun",
        group="lines",
        doc="OII line luminosity",
        fn=_oii_fn,
    ),
    "hbeta": Property(
        units="Lsun",
        group="lines",
        doc="Hβ line luminosity",
        fn=_hbeta_fn,
    ),
    "oiii_4959": Property(
        units="Lsun",
        group="lines",
        doc="OIII 4959 line luminosity",
        fn=_oiii_4959_fn,
    ),
    "oiii_5007": Property(
        units="Lsun",
        group="lines",
        doc="OIII 5007 line luminosity",
        fn=_oiii_5007_fn,
    ),
    "nii_6548": Property(
        units="Lsun",
        group="lines",
        doc="NII 6548 line luminosity",
        fn=_nii_6548_fn,
    ),
    "halpha": Property(
        units="Lsun",
        group="lines",
        doc="Hα line luminosity",
        fn=_halpha_fn,
    ),
    "nii_6584": Property(
        units="Lsun",
        group="lines",
        doc="NII 6584 line luminosity",
        fn=_nii_6584_fn,
    ),
    "sii_6717": Property(
        units="Lsun",
        group="lines",
        doc="SII 6717 line luminosity",
        fn=_sii_6717_fn,
    ),
    "sii_6731": Property(
        units="Lsun",
        group="lines",
        doc="SII 6731 line luminosity",
        fn=_sii_6731_fn,
    ),
    "bpt_nii": Property(
        units="dex",
        group="lines",
        doc="BPT-NII diagnostic: log10([NII]6584 / Hα)",
        fn=_bpt_nii_fn,
    ),
    "bpt_sii": Property(
        units="dex",
        group="lines",
        doc="BPT-SII diagnostic: log10(([SII]6717+6731) / Hα)",
        fn=_bpt_sii_fn,
    ),
    "o3hb": Property(
        units="dex",
        group="lines",
        doc="[OIII]5007/Hβ diagnostic: log10([OIII]5007 / Hβ)",
        fn=_o3hb_fn,
    ),
    "r23": Property(
        units="dex",
        group="lines",
        doc="R23 metallicity indicator: log10(([OII]+[OIII]4959+5007)/Hβ)",
        fn=_r23_fn,
    ),
    "o32": Property(
        units="dex",
        group="lines",
        doc="O32 ionization parameter: log10([OIII]5007 / [OII])",
        fn=_o32_fn,
    ),
    "balmer_decrement": Property(
        units="",
        group="lines",
        doc="Balmer decrement: Hα/Hβ",
        fn=_balmer_decrement_fn,
    ),
}


def _log_line_luminosity_helper(state, params, line_key):
    """``log10`` of a single line luminosity, read from the upstream log catalog.

    Reads ``derived["log_line_lums"]`` rather than taking a ``log10`` of the linear
    ``line_lums``. The distinction is the whole point: line luminosities are
    ~1e40-1e42 erg/s, past float32's 3.4e38 ceiling, so the linear value is already
    ``inf`` there and a log taken afterwards reports ``+inf`` faithfully and
    uselessly (#1534).
    """
    from tengri.utils.sed_quantities import KEY_LINES, extract_log_line_luminosity

    derived = state.derived
    if "line_waves" not in derived or "log_line_lums" not in derived:
        return jnp.asarray(jnp.nan)

    # Prefer the dust-reddened catalog, exactly as `_line_luminosity_helper`
    # does. These two MUST agree: `log_civ_1549` is asserted to equal
    # `log10(civ_1549)` by
    # `tests/regression/precision/test_log_line_properties.py`, and reddening
    # one without the other broke that assertion in the first draft of #1867 --
    # a companion left behind, which is the same defect class #1867 is.
    log_key = (
        "log_line_lums_attenuated" if "log_line_lums_attenuated" in derived else "log_line_lums"
    )
    return extract_log_line_luminosity(
        jnp.asarray(derived["line_waves"]),
        jnp.asarray(derived[log_key]),
        KEY_LINES[line_key],
    )


def _make_log_line_fn(line_key):
    """Build the accessor for one line's log companion.

    A factory rather than eleven near-identical module-level functions: the linear
    side already carries eleven copies of a one-line body, and duplicating that for
    the log side would double a shape that is pure boilerplate.
    """

    def _fn(state, params, _key=line_key):
        return _log_line_luminosity_helper(state, params, _key)

    _fn.__name__ = f"_log_{line_key}_fn"
    _fn.__doc__ = (
        f"log10 of the {line_key} line luminosity [dex re erg/s]. "
        f"`log_{line_key} = log10({line_key}) + log10(L_sun)`."
    )
    return _fn


#: The eleven line-luminosity names, explicit rather than a ``prop.units ==
#: "erg/s"`` census (#1206 §A): the linear properties moved to ``units="Lsun"``,
#: so that census would silently stop matching anything the day this list
#: stopped being hand-kept. Every name here has a linear sibling in
#: ``_LINES_PROPERTIES`` above; ``bpt_nii``, ``o32`` and the other
#: ratio/diagnostic properties are deliberately excluded: they are already
#: dimensionless or in dex and are float32-representable as they stand.
_LOG_LINE_NAMES = (
    "lya",
    "civ_1549",
    "oii",
    "hbeta",
    "oiii_4959",
    "oiii_5007",
    "nii_6548",
    "halpha",
    "nii_6584",
    "sii_6717",
    "sii_6731",
)

_LOG_LINE_PROPERTIES = {
    f"log_{name}": Property(
        units="dex",
        group="lines",
        doc=(
            f"log10 of {_LINES_PROPERTIES[name].doc.lower()} [dex re erg/s]; "
            f"float32-safe form of `{name}`. `log_{name} = "
            f"log10({name}) + log10(L_sun)`."
        ),
        fn=_make_log_line_fn(name),
    )
    for name in _LOG_LINE_NAMES
}

_LINES_PROPERTIES.update(_LOG_LINE_PROPERTIES)

register_properties("nebular", _LINES_PROPERTIES)

del Property, register_properties, _LINES_PROPERTIES, _LOG_LINE_PROPERTIES


# Register in the unified component dispatch table so build_components resolves
# the nebular component via _resolve_registry_component (single dispatch, #845)
# instead of importing the class directly.
from tengri.components.sed_model_component import _REGISTRY

_REGISTRY["nebular"] = NebularSEDComponent

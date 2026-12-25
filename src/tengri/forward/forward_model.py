# SPDX-License-Identifier: BSD-3-Clause
"""ForwardModel, the outer shell of the forward chain.

Owns a tuple of :class:`Population` objects and an :class:`Observation`.
Exposes a single ``.predict(params)`` method that inference calls.
The architecture spec is at
``docs/dev/archive/forward-model-architecture.md`` §5–§6.

Single-population fits use bare parameter names
(``sfh_dpl_alpha``, ``dust_tau_v``). Multi-population fits use the
``{population_name}.{prefix}_{param}`` namespace defined in
`ADR-0012 <../adr/0012-forward-model-population.md>`_. Cross-population
state keys follow the same convention via the typed
:class:`tengri.protocols.DerivedState`.
"""

from __future__ import annotations

import functools
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

import jax.numpy as jnp
import numpy as np

from tengri.forward._model_runtime import _ModelRuntime
from tengri.forward.population import Population
from tengri.inference._backend_registry import DEFAULT_METHOD
from tengri.observation.noise import DETECTED as _DETECTED
from tengri.parameters.resolve import merge_fixed_params
from tengri.protocols.component import ForwardState
from tengri.protocols.derived_state import DerivedState
from tengri.protocols.observation import accepted_predict_kwargs

__all__ = ["ForwardModel"]


def _filters_fingerprint(obs):
    """Compute content-hash of filter transmission curves.

    Parameters
    ----------
    obs : object
        Observation model with optional ``.photometry`` attribute.

    Returns
    -------
    int or None
        Hash of filter transmission curves, or None if obs has no photometry.
    """
    if obs is None or not hasattr(obs, "photometry") or obs.photometry is None:
        return None
    return hash(tuple(np.asarray(t).tobytes() for t in obs.photometry.filter_trans))


def _approx_family_map(approx):
    """Split an ``approx`` grammar value into per-family configs.

    Returns ``None`` when the value is not parseable (unknown member or a
    duplicated family), the caller then falls through to ``with_approx``,
    whose canonical validation owns the teaching error.
    """
    from tengri.forward.sed_model import FeaturePrecomp, SpectrumPrecomp, WavePrecomp

    items = approx if isinstance(approx, tuple) else (approx,)
    fam = {"wave": None, "spectrum": None, "feature": None}
    for item in items:
        if isinstance(item, WavePrecomp):
            key = "wave"
        elif isinstance(item, SpectrumPrecomp):
            key = "spectrum"
        elif isinstance(item, FeaturePrecomp):
            key = "feature"
        else:
            return None
        if fam[key] is not None:
            return None
        fam[key] = item
    return fam


def _resolve_sed_approx(sed, approx, observation):
    """Spec §5 reuse-on-match (#1367): reuse a sed that already carries exactly
    the requested LUT against the same filters; otherwise rebuild it against
    the authoritative observation."""
    fam = _approx_family_map(approx)
    sed_obs = getattr(sed, "observation", None)
    same_filters = sed_obs is not None and _filters_fingerprint(sed_obs) == _filters_fingerprint(
        observation
    )
    if (
        fam is not None
        and same_filters
        and getattr(sed, "_approx_config_wave", None) == fam["wave"]
        and getattr(sed, "_approx_config_spec", None) == fam["spectrum"]
        and getattr(sed, "_approx_config_feature", None) == fam["feature"]
    ):
        return sed
    return sed.with_approx(approx, observation=observation)


def _resolve_channel_tuples(data, noise, data_type, photometry, spectrum):
    """``photometry=(flux, noise)`` / ``spectrum=(flux, noise)`` -> ``(data, noise, data_type)``.

    Both given is a joint fit: photometry first, the order the joint likelihood
    splits on. Positional ``data`` alongside either is ambiguous and raises.
    """
    if data is not None or noise is not None:
        raise TypeError(
            "fit(): pass either positional (data, noise) or photometry=/spectrum= "
            "tuples, not both."
        )
    if photometry is not None and spectrum is not None:
        flux_p, noise_p = photometry
        flux_s, noise_s = spectrum
        return (
            jnp.concatenate([jnp.asarray(flux_p), jnp.asarray(flux_s)]),
            jnp.concatenate([jnp.asarray(noise_p), jnp.asarray(noise_s)]),
            data_type or "joint",
        )
    if photometry is not None:
        flux, err = photometry
        return flux, err, data_type or "photometry"
    flux, err = spectrum
    return flux, err, data_type or "spectroscopy"


def _run_fitter(fitter, method, init, key, run_kwargs):
    """Run ``fitter``; ``init="map"`` warm-starts ``method`` from a MAP fit first."""
    if init is None:
        return fitter.run(method, key=key, **run_kwargs)
    if init != "map":
        raise ValueError(f"fit(init=...) must be None or 'map', got {init!r}.")
    return fitter.run(method, key=key, init_from=fitter.run("map"), **run_kwargs)


@dataclass(frozen=True)
class ForwardModel(_ModelRuntime):
    """The outer shell of the forward model, and the surface inference consumes.

    Holds one or more populations plus an observation, and exposes
    ``.predict(params)`` as the single API every inference backend talks to.
    A backend never has to ask which channels exist, the returned dict says
    so, which is what lets one ``Fitter`` drive photometry, spectroscopy,
    joint, and hierarchical fits without branching.

    Build the SED chain, wrap it, fit it. :meth:`fit` is the canonical entry
    point for inference; it is exactly ``Fitter(self, data, noise).run(method)``.

    Parameters
    ----------
    populations : tuple of Population
        One or more populations. Each carries an SED ``SubModel`` and
        optionally a spatial ``SubModel``. Names must be distinct.
    observation : object
        Observation model exposing ``predict(state, params) -> dict``
        (single-population) and ``predict_summed(per_pop_states, params)``
        (multi-population).

    Notes
    -----
    **Construction.** Prefer :meth:`build` over the raw constructor, it
    accepts the ``sed=`` / ``population=`` / ``populations=`` forms and wraps
    them into the uniform ``populations`` tuple for you.

    **Parameter names.** Single-population fits use flat names
    (``sfh_dpl_alpha``, ``dust_tau_v``). Multi-population decompositions
    namespace by population, ``<population>.<component_prefix>_<param>``,
    ``disc.sfh_dpl_alpha``, ``bulge.dust_tau_v``, so three stellar components
    in three populations do not collide.

    **JIT.** ``predict`` and the channel-specific ``predict_photometry`` /
    ``predict_spectrum`` are traced by the inference backends under
    ``jax.jit``. Prefer :meth:`predict_photometry` on the fitting hot path;
    :meth:`predict_observables` returns the full dict and bypasses the
    photometry lookup table.

    See Also
    --------
    build : construct one, the recommended path.
    fit : run inference; the canonical entry point.
    tengri.SEDModel : the SED physics chain that goes inside a population.
    tengri.Fitter : the inference engine :meth:`fit` delegates to.

    Examples
    --------
    Wrap an SED chain and fit photometry:

    >>> from tengri import ForwardModel, SEDModel  # doctest: +SKIP
    >>> sed = SEDModel.build(ssp_data=ssp, observation=obs, **config)  # doctest: +SKIP
    >>> forward = ForwardModel.build(sed=sed, observation=obs)  # doctest: +SKIP
    >>> result = forward.fit(flux, noise, method="mcmc_nuts")  # doctest: +SKIP
    >>> result.properties["stellar_mass"].shape  # doctest: +SKIP
    (4000,)

    Hierarchical fit over a population sharing PSD hyperparameters:

    >>> pop = PopulationSEDModel(  # doctest: +SKIP
    ...     sed=sed,
    ...     galaxies=galaxies,
    ...     shared=("sfh_field_psd_sigma", "sfh_field_psd_tau_myr"),
    ... )
    >>> forward = ForwardModel.build(population=pop, observation=obs)  # doctest: +SKIP
    >>> result = forward.fit(method="vi")  # doctest: +SKIP
    """

    populations: tuple[Population, ...]
    observation: Any
    mode: str = "single"

    # ── Legacy-SEDModel delegations (for Fitter consumption) ─────────
    # The Fitter inner machinery (loss_fn, JIT compile, posterior
    # warm-start) reaches into ~12 SEDModel attributes. These
    # properties delegate so a ForwardModel can stand in for an
    # SEDModel anywhere the Fitter needs it. For hierarchical fits,
    # the inner SubModel is a PopulationSEDModel whose own attributes
    # delegate to its template SEDModel, three-level chain.

    @property
    def spec(self):
        """The :class:`Parameters`-shaped spec the Fitter consumes.

        Delegates to ``self.populations[0].sed.spec``. For single-
        galaxy fits, that's the :class:`SEDModel`'s scalar spec; for
        hierarchical fits (PopulationSEDModel), it's the batched
        :class:`PopulationSpecView`.

        Notes
        -----
        For multi-population galaxy decompositions, this returns the *first*
        population's spec; those fits use namespaced parameter names.
        """
        return self.populations[0].sed.spec

    def _inner_sed_for_delegation(self):
        """Resolve the underlying SEDModel held by the first population.

        For plain SEDModel forwards, the inner SED is ``populations[0].sed``;
        for PopulationSEDModel-wrapped forwards, it's
        ``populations[0].sed.sed`` (the template). Migration-2 properties
        share this resolver to avoid duplicating the walk.
        """
        sub = self.populations[0].sed
        return getattr(sub, "sed", sub)

    @property
    def wave_obs(self):
        """Observed-frame spectroscopy wavelength grid, or ``None``.

        Delegates to the first population's inner SED, single-population
        and hierarchical fits share one spectroscopy grid across the
        channel.
        """
        return getattr(self._inner_sed_for_delegation(), "wave_obs", None)

    @property
    def has_fixedz_photometry_precompute(self) -> bool:
        """Fast-path eligibility, delegated from the inner SED."""
        return bool(
            getattr(self._inner_sed_for_delegation(), "has_fixedz_photometry_precompute", False)
        )

    # ── Inner-SED delegation (#1300) ─────────────────────────────────
    #
    # ForwardModel is the canonical inference surface (#211) but has no
    # ``__getattr__`` fall-through, it forwards through an explicit list. The
    # inference stack does ``model = fitter.model`` and then calls SEDModel
    # methods on it, so anything absent from that list raised AttributeError:
    # the DEPRECATED ``Fitter(sed_model, ...)`` path worked and the recommended
    # one did not. A sweep of ``src/tengri/inference`` for ``model.<attr>``
    # found twelve such methods, reached from loss_functions, jit_engine,
    # fitter, posterior and _sample_utils.
    #
    # Forwarding is semantically correct for a SINGLE population: the JIT cache
    # is keyed on ``compile_signature()`` rather than object identity, and the
    # ``*_via_state`` pair runs the component chain against the SED's own
    # observation. It is NOT correct for a multi-population forward, where
    # ``populations[0]`` is an arbitrary pick, those raise instead.

    _DELEGATED_TO_INNER_SED = (
        "_has_line_catalog",
        "_band_spec",
        "measure_line_fluxes",
        "line_design",
        "_get_or_build_predict_observables_jit",
        "_get_or_build_predict_observables_lines_jit",
        "_get_dl_cm",
        "_get_redshift",
        "_photometry_via_state",
        "_spectrum_via_state",
        "_predict_derived",
        "_predict_rest_sed",
        "_predict_sfh_quantities",
        "_template_data_for_jit",
        "_ztable_data_for_jit",
        "ssp_data",
        "mock",
        "name",
        "predict_observables_jit",
        "predict_properties",
        "threaded_template_inputs",
    )

    def _single_inner_sed(self, what: str):
        """Inner SED for a delegation that only makes sense for one population.

        Raises rather than silently answering for ``populations[0]``: picking an
        arbitrary population would fail open, which is the shape of #1271.
        """
        if len(self.populations) != 1:
            raise NotImplementedError(
                f"{type(self).__name__}.{what} delegates to a single inner SED, but this "
                f"ForwardModel holds {len(self.populations)} populations. Call it on the "
                f"population you mean (e.g. forward.populations[i].sed.{what})."
            )
        return self._inner_sed_for_delegation()

    def _has_line_catalog(self) -> bool:
        """Whether the nebular backend publishes a discrete line catalog.

        ``loss_functions`` calls this whenever the observation carries line
        fluxes, to choose between *predicting* lines (photoionization backends)
        and *measuring* them off the spectrum (wNE / shock).
        """
        fn = getattr(self._single_inner_sed("_has_line_catalog"), "_has_line_catalog", None)
        return bool(fn()) if callable(fn) else False

    @property
    def _fast_line_measurement(self) -> bool:
        """Whether the inner SED measures lines off its line table (``measure_line_fluxes``)."""
        return self._supports_jit_threading() and bool(
            getattr(self._inner_sed_for_delegation(), "_fast_line_measurement", False)
        )

    def _lines_served_state_free(self) -> bool:
        """Whether the line fluxes come from a table, so a fit needs no full forward for them.

        ``False`` for a topology the threaded forward does not support: there is no single
        SED to answer for, and the full forward is always correct.
        """
        return (
            self._supports_jit_threading()
            and self._inner_sed_for_delegation()._lines_served_state_free()
        )

    def _observables_chain_is_full_state(self) -> bool:
        """Whether one full-state pass gives the exact observables; ``False`` as above."""
        return (
            self._supports_jit_threading()
            and self._inner_sed_for_delegation()._observables_chain_is_full_state()
        )

    @property
    def available_properties(self):
        """Derived-property catalog of the inner SED."""
        return self._single_inner_sed("available_properties").available_properties

    def _supports_jit_threading(self) -> bool:
        """Whether the threaded (``data_args``) forward is valid for this topology.

        The threaded forward, ``predict_observables_jit`` / ``predict_state`` with
        ``ssp_data`` and ``template_data`` passed in, is written for a plain
        single-population SED forward. On a hierarchical
        (:class:`PopulationSEDModel`-wrapped) forward it mis-broadcasts the galaxy
        axis against the SFH grid (``mul got incompatible shapes (256,), (3,)``).

        Hierarchical and multi-population forwards were previously excluded by
        *accident*: ``Fitter._build_data_args`` read ``model.ssp_data``, which did
        not exist, and a ``contextlib.suppress`` swallowed the ``AttributeError``.
        Adding that delegation turned threading on for topologies it does not
        support. This states the exclusion instead of relying on a missing
        attribute, and keeps the topology test next to the other topology guards.

        Returns
        -------
        bool
            True only for a single, non-spatial, non-``PopulationSEDModel``
            population.
        """
        if len(self.populations) != 1 or self.populations[0].spatial is not None:
            return False
        sub = self.populations[0].sed
        # A PopulationSEDModel wraps its template as ``.sed``; a plain SEDModel
        # does not, so this distinguishes hierarchical from single-galaxy.
        return getattr(sub, "sed", sub) is sub

    @property
    def ssp_data(self):
        """SSP grid of the inner SED."""
        # A property, not one of the auto-installed method delegations: callers read
        # ``model.ssp_data`` as an attribute, and a bound method would be threaded in
        # place of the grid. Load-bearing for JIT data threading:
        # ``Fitter._build_data_args`` reads it to fill ``data_args["_jit_inputs"]``.
        # While it was missing, that read failed silently, the SSP grid was
        # closure-captured into every compiled loss, inlined twice as hex (267.6 MB of
        # a 274.6 MB program on a 15x93x5994 float64 grid), and XLA compilation was
        # OOM-killed. Guarded by tests/contract/test_loss_ssp_threading.py.
        return self._single_inner_sed("ssp_data").ssp_data

    @property
    def z_fixed(self):
        """Fixed redshift, or ``None``, delegated from the inner SED."""
        return getattr(self._inner_sed_for_delegation(), "z_fixed", None)

    @property
    def dl_cm_fixed(self):
        """Fixed luminosity distance [cm], or ``None``, delegated from the inner SED."""
        return getattr(self._inner_sed_for_delegation(), "dl_cm_fixed", None)

    @property
    def n_grid(self):
        """PSD-grid resolution, or ``0``, delegated from the inner SED."""
        return getattr(self._inner_sed_for_delegation(), "n_grid", 0)

    @property
    def uses_stochastic_sfh(self) -> bool:
        """Stochastic-SFH flag delegated from the inner SED."""
        return bool(getattr(self._inner_sed_for_delegation(), "uses_stochastic_sfh", False))

    # ── Explicit delegates (Migration 2 step 4) ──────────────────────
    # These methods/properties forward to the first population's inner
    # SED so callers (Fitter, loss_functions, jit_engine, hierarchical,
    # standardized) don't rely on the legacy ``__getattr__`` fall-through.
    # Single-population semantics; multi-population fits use the
    # namespace machinery in :meth:`predict` directly.

    @property
    def wavelengths(self):
        """Rest-frame wavelength grid delegated from the inner SED."""
        return self._inner_sed_for_delegation().wavelengths

    def compile_signature(self):
        """Structural signature of the inner SED and of an observation set on this wrapper.

        :meth:`fit` puts a ``Data`` record's lines on the wrapper's observation only; what
        they state (limits, Milky Way correction) selects compiled branches.
        """
        inner = self._inner_sed_for_delegation()
        signature = inner.compile_signature()
        own = self.observation
        if own is None or own is getattr(inner, "observation", None):
            return signature
        return (signature, own.cache_key())

    def predict_spectrum(
        self, params, wave_obs=None, wave_chunk_size=None, *, ssp_data=None, template_data=None
    ):
        """Channel-specific prediction: ``spec_fnu`` extracted from :meth:`predict_observables`.

        Symmetric with :meth:`predict_photometry`. Single-galaxy fits return
        shape ``(n_pix,)`` and hierarchical fits (:class:`PopulationSEDModel`)
        return ``(N_gal, n_pix)``.

        An explicit ``wave_obs``/``wave_chunk_size`` (interactive plotting on a
        custom grid) evaluates the SED on the requested grid.

        ``ssp_data``/``template_data`` are the JIT-threading channel, see
        :meth:`SEDModel.predict_photometry`.
        """
        if wave_obs is None and wave_chunk_size is None:
            pred = self.predict_observables(params, ssp_data=ssp_data, template_data=template_data)
            for key in ("spec_fnu", "spec_obs"):
                if key in pred:
                    return pred[key]
            raise KeyError(
                f"predict_spectrum: no spectroscopic channel in prediction dict "
                f"(saw keys: {list(pred)})"
            )
        return self._inner_sed_for_delegation().predict_spectrum(
            params,
            wave_obs=wave_obs,
            wave_chunk_size=wave_chunk_size,
            ssp_data=ssp_data,
            template_data=template_data,
        )

    def predict_photometry_components(self, params):
        """Delegate to :meth:`SEDModel.predict_photometry_components` on the inner SED."""
        return self._inner_sed_for_delegation()._photometry_via_state(params)

    def predict_spectrum_components(self, params, wave_obs=None):
        """Delegate to :meth:`SEDModel.predict_spectrum_components` on the inner SED."""
        return self._inner_sed_for_delegation()._spectrum_via_state(params, wave_obs=wave_obs)

    def predict_line_fluxes(self, params, target_wavelengths=None, **kwargs):
        """Delegate to :meth:`SEDModel.predict_line_fluxes` on the inner SED.

        Forwards ``**kwargs`` (``tolerance_aa``, ``state=``) unchanged.
        """
        return self._inner_sed_for_delegation().predict_line_fluxes(
            params, target_wavelengths=target_wavelengths, **kwargs
        )

    def line_model_sigma_frac(self, target_wavelengths, **kwargs):
        """Delegate to :meth:`SEDModel.line_model_sigma_frac` on the inner SED."""
        return self._inner_sed_for_delegation().line_model_sigma_frac(target_wavelengths, **kwargs)

    def predict_line_ratios(self, params, line_ratio_data, **kwargs):
        """Delegate to :meth:`SEDModel.predict_line_ratios` on the inner SED."""
        return self._inner_sed_for_delegation().predict_line_ratios(
            params, line_ratio_data, **kwargs
        )

    def predict_spectral_indices(self, params, index_defs, **kwargs):
        """Delegate to :meth:`SEDModel.predict_spectral_indices` on the inner SED."""
        return self._inner_sed_for_delegation().predict_spectral_indices(
            params, index_defs, **kwargs
        )

    def predict_state(
        self,
        params,
        fixed_values=None,
        ssp_data=None,
        template_data=None,
        *,
        observables_only=False,
    ):
        """Delegate to :meth:`SEDModel.predict_state` on the inner SED.

        ``ssp_data`` and ``template_data`` are the **JIT-threading** channel: when
        given, the SSP grid and template arrays are passed in rather than closed
        over by the forward. ``observables_only`` is the publication-shortcut
        opt-in; see :meth:`SEDModel.predict_state`.
        """
        return self._inner_sed_for_delegation().predict_state(
            params,
            fixed_values=fixed_values,
            ssp_data=ssp_data,
            template_data=template_data,
            observables_only=observables_only,
        )

    def _predict_state_scaled(self, params, *args, **kwargs):
        """Delegate to :meth:`SEDModel._predict_state_scaled` on the inner SED."""
        return self._inner_sed_for_delegation()._predict_state_scaled(params, *args, **kwargs)

    def predict_derived(self, params):
        """Delegate to :meth:`SEDModel.predict_derived` on the inner SED."""
        return self._inner_sed_for_delegation()._predict_derived(params)

    def predict_sfh(self, params, *args, **kwargs):
        """Delegate to :meth:`SEDModel.predict_sfh` on the inner SED."""
        return self._inner_sed_for_delegation().predict_sfh(params, *args, **kwargs)

    def predict_sfh_quantities(self, params, *args, **kwargs):
        """Delegate to :meth:`SEDModel.predict_sfh_quantities` on the inner SED."""
        return self._inner_sed_for_delegation()._predict_sfh_quantities(params, *args, **kwargs)

    def predict_rest_sed(self, params, *args, **kwargs):
        """Delegate to :meth:`SEDModel.predict_rest_sed` on the inner SED."""
        return self._inner_sed_for_delegation()._predict_rest_sed(params, *args, **kwargs)

    def predict_magnitudes(self, params):
        """Delegate to :meth:`SEDModel.predict_magnitudes` on the inner SED."""
        return self._inner_sed_for_delegation()._predict_magnitudes(params)

    def xi_to_params(self, xi):
        """Delegate to :meth:`SEDModel.xi_to_params` on the inner SED."""
        return self._inner_sed_for_delegation().xi_to_params(xi)

    def predict_photometry(self, params, *, ssp_data=None, template_data=None):
        """Channel-specific prediction: ``phot_fnu`` extracted from :meth:`predict_observables`.

        Single-galaxy fits return shape ``(n_filters,)``; hierarchical
        fits (PopulationSEDModel) return shape ``(N_gal, n_filters)``.

        Parameters
        ----------
        params : Mapping
            Free-parameter dict.
        ssp_data, template_data : Any | None, keyword-only, optional
            The JIT-threading channel, see
            :meth:`SEDModel.predict_photometry`. Pass these only when wrapping
            this method in your own JAX transform; ``None`` (default) uses the
            model's own arrays, which is correct for every ordinary call.
        """
        pred = self.predict_observables(params, ssp_data=ssp_data, template_data=template_data)
        for key in ("phot_fnu", "fnu_obs"):
            if key in pred:
                return pred[key]
        raise KeyError(
            f"predict_photometry: no photometric channel in prediction dict "
            f"(saw keys: {list(pred)})"
        )

    @classmethod
    def build(
        cls,
        *,
        sed: Any | None = None,
        spatial: Any | None = None,
        population: Any | None = None,
        populations: Iterable[Population] | None = None,
        mode: str | None = None,
        observation: Any | None = None,
        approx: Any | None = None,
    ) -> ForwardModel:
        """Construct a :class:`ForwardModel`.

        Three forms:

        - **Single-population sugar (the common case):** pass
          ``sed=<SEDModel>`` and ``observation=<Observation>``,
          optionally ``spatial=<SpatialModel>``. They are wrapped into
          a one-element ``populations`` tuple with ``name="default"``.
        - **Hierarchical population:** pass
          ``population=<PopulationSEDModel>`` for a hierarchical fit
          across many galaxies sharing some parameters (e.g. PSD).
          The PopulationSEDModel holds the SED template, the per-galaxy
          data, the names of shared parameters, and their priors.
          Inference goes through the standard
          ``Fitter(forward, ...).run('vi')`` path.
        - **Multi-population explicit:** pass ``populations=[...]``
          for galaxy decompositions (AGN + bulge + disc).
          Names must be unique and must not contain ``.``.

        Parameters
        ----------
        sed : SEDModel or SubModel, optional
            Single-population shortcut. Mutually exclusive with
            ``population`` and ``populations``.
        spatial : SpatialModel or SubModel, optional
            Single-population spatial side. Only valid when ``sed=``
            is also given.
        population : PopulationSEDModel or SubModel, optional
            Hierarchical-population shortcut. Mutually exclusive with
            ``sed`` and ``populations``. The PopulationSEDModel is held
            inside ``Population(name="default", sed=population)``.
        populations : iterable of Population, optional
            Explicit population list for galaxy decompositions.
            Mutually exclusive with ``sed`` and ``population``.
        observation : object, optional
            Observation model. Inherited from ``sed`` when omitted.
        approx : WavePrecomp or SpectrumPrecomp or FeaturePrecomp or tuple, optional
            LUT policy, built against ``observation``. Same grammar as
            ``SEDModel.build(approx=...)``. A sed already carrying exactly this
            LUT against the same filters is used as-is; a different-filter LUT is
            rebuilt; with no LUT, one is built. Only valid with the ``sed=``
            form; ``None`` (default) leaves the sed untouched.

        Returns
        -------
        ForwardModel

        Raises
        ------
        ValueError
            If construction doesn't get exactly one of ``sed``,
            ``population``, or ``populations``; if ``spatial=`` is
            given without ``sed=``; or if ``populations`` contains
            duplicate names.
        """
        if spatial is not None and sed is None:
            raise ValueError(
                "ForwardModel.build(spatial=...) requires sed=... too. "
                "Use populations=[...] for explicit pairing."
            )
        if approx is not None and sed is None:
            raise ValueError(
                "ForwardModel.build(approx=...) applies to the single-sed form "
                "(sed=...). For populations=[...] / population=..., build each "
                "SEDModel with its own approx= (SEDModel.build(..., approx=...))."
            )
        # Resolve observation: inherit from sed if omitted
        if observation is None:
            if sed is None:
                raise TypeError(
                    "ForwardModel.build(populations=...)/(population=...) requires "
                    "observation=... explicitly (no single sed to inherit from)."
                )
            observation = getattr(sed, "observation", None)
            if observation is None:
                raise TypeError("ForwardModel.build needs observation=... (the sed carries none).")
        elif sed is not None:
            sed_obs = getattr(sed, "observation", None)
            if (
                approx is None
                and sed_obs is not None
                and _filters_fingerprint(sed_obs) != _filters_fingerprint(observation)
                and getattr(sed, "_approx", {}).get("wave_precomp")
            ):
                raise ValueError(
                    "This sed carries a WavePrecomp LUT integrated against different "
                    "filters than the observation passed to ForwardModel.build, its "
                    "photometry would be silently wrong (#1315). Rebuild the sed with "
                    "this observation, or build it without approx=, or pass approx= "
                    "here to rebuild the LUT against this observation (#1367)."
                )

        provided = sum(x is not None for x in (sed, population, populations))
        if provided != 1:
            raise ValueError(
                "ForwardModel.build needs exactly one of sed=..., "
                "population=..., or populations=..."
            )

        if sed is not None:
            if approx is not None:
                sed = _resolve_sed_approx(sed, approx, observation)
            pops = (Population(name="default", sed=sed, spatial=spatial),)
        elif population is not None:
            pops = (Population(name="default", sed=population),)
        else:
            assert populations is not None
            pops = tuple(populations)

        if len(pops) == 0:
            raise ValueError("ForwardModel needs at least one population.")
        names = [p.name for p in pops]
        if len(set(names)) != len(names):
            duplicates = {n for n in names if names.count(n) > 1}
            raise ValueError(
                f"ForwardModel.build: population names must be distinct; "
                f"got duplicates {duplicates}."
            )

        # Validate and infer mode
        valid_modes = ("single", "multi_population", "hierarchical")
        if mode is not None and mode not in valid_modes:
            raise ValueError(f"mode={mode!r} is not valid. Choose from: {', '.join(valid_modes)}")

        # Infer mode based on which kwargs were provided
        if populations is not None:
            inferred_mode = "multi_population"
        elif population is not None:
            inferred_mode = "hierarchical"
        else:
            inferred_mode = "single"

        # Check for hierarchical mode (reserved for #1319)
        if mode == "hierarchical" and population is None:
            raise NotImplementedError(
                "mode='hierarchical' requires the #1319 shared= parameter "
                "(not yet implemented). See issue #1319."
            )

        # Validate mode assertion
        if mode is not None and mode != inferred_mode:
            if mode == "multi_population":
                raise ValueError(
                    f"mode='multi_population' requires populations=... "
                    f"(got {['sed=', 'population='][population is not None]}); "
                    f"inferred mode would be {inferred_mode!r}"
                )
            else:
                needed = {
                    "single": "sed=",
                    "hierarchical": "population=",
                }[mode]
                got_kwarg = ["sed=", "population=", "populations="][
                    [sed is not None, population is not None, populations is not None].index(True)
                ]
                raise ValueError(
                    f"mode={mode!r} requires {needed} (got {got_kwarg}); "
                    f"inferred mode would be {inferred_mode!r}"
                )

        return cls(populations=pops, observation=observation, mode=inferred_mode)

    def predict(self, params: Mapping[str, Any]) -> Any:
        """Lazy :class:`~tengri.forward.prediction.Prediction` for derived quantities.

        Symmetric with :meth:`SEDModel.predict`. Delegates to the inner
        SED's ``predict``, so the rich attribute groups
        (``.sfh``, ``.sed``, ``.lines``, ``.radio``, ``.xray``,
        ``.ionizing``, ``.photometry()``, ``.spectrum()``, ``.magnitudes()``)
        are available directly on a ``ForwardModel``.

        For the JIT-safe channel dict consumed by the inference path, use
        :meth:`predict_observables` instead.

        Parameters
        ----------
        params : mapping of str -> array
            Free parameter values. Single-population fits use bare
            names (``"sfh_dpl_alpha"``).

        Returns
        -------
        Prediction
            Lazy caching wrapper with ``.sfh``, ``.sed``, ``.lines``,
            ``.radio``, ``.xray``, ``.ionizing``, ``.photometry()``,
            ``.spectrum``, and ``.magnitudes`` property groups.

        Raises
        ------
        NotImplementedError
            For multi-population forward models. ``Prediction`` is a
            single-population shape; explicit galaxy decompositions
            (AGN + bulge + disc) should iterate populations and call
            ``.predict`` on each, or use :meth:`predict_observables`
            for the combined channel dict.

        Notes
        -----
        **JIT-compatible**: no, :class:`Prediction` uses Python-side
        caching. Use :meth:`predict_observables` inside JIT.
        """
        if len(self.populations) != 1:
            raise NotImplementedError(
                "ForwardModel.predict() (lazy Prediction) is single-population only. "
                "Multi-population galaxy decompositions should call .predict() on "
                "each population's inner SED, or use .predict_observables() for the "
                "combined channel dict."
            )
        sub = self.populations[0].sed
        inner = getattr(sub, "sed", sub)
        if not hasattr(inner, "predict"):
            raise AttributeError(
                f"Inner population SED ({type(inner).__name__}) does not implement "
                "predict(); cannot produce a Prediction. Use .predict_observables() "
                "for the channel dict instead."
            )
        return inner.predict(params)

    def predict_observables(
        self,
        params: Mapping[str, jnp.ndarray],
        *,
        ssp_data=None,
        template_data=None,
    ) -> Mapping[str, jnp.ndarray]:
        """Predicted observables for the given parameters.

        Per-population orchestration:

        1. For each population, slice ``params`` by namespace
           (``"<name>.<key>"`` → ``"<key>"``; bare names like
           ``redshift`` pass through to all populations).
        2. Merge the population's fixed-parameter values.
        3. Run the population's SED sub-model, then its spatial sub-model if
           present.
        4. Hand all per-population states to the observation.

        For a single-population fit, the observation receives the one
        state via ``observation.predict(state, params)``. For
        multi-population, the observation receives the dict of states
        via ``observation.predict_summed(per_pop_states, params)``,
        falling back to a default sum if the observation does not
        provide ``predict_summed``.

        Cross-population reads (a component in one population reading
        a derived key published by another) are supported by copying
        each population's typed derived bundle into every other
        population's state under the namespaced key
        (``"agn.L_bolometric"``, etc.) before the next sub-model runs.

        Parameters
        ----------
        params : mapping of str -> array
            Free parameter values. Single-population fits use bare
            names (``"sfh_dpl_alpha"``); multi-population fits use
            namespaced names (``"disc.sfh_dpl_alpha"``).

        Returns
        -------
        mapping of str -> array
            Prediction dict, keyed by observation channel.
        """
        # Fast path (issue #281, predict-half): a single-population,
        # photometry-only model built with a WavePrecomp LUT can serve its
        # photometry straight from the inner SEDModel's LUT-aware orchestrator
        # (``predict_observables_jit``), skipping the full-resolution component
        # cube that the general per-population path below builds. That cube,
        # not the LUT projection, is the ~11-16x cost on plain photometry, so
        # without this the LUT never helps ``predict_observables`` (the fit path
        # already routes through ``predict_photometry`` and was unaffected).
        # Tightly guarded: multi-population, spatial, spectroscopy/joint,
        # and exact (non-LUT) models all fall through to the unchanged orchestration.
        if len(self.populations) == 1 and self.populations[0].spatial is None:
            only = self.populations[0].sed
            obs = self.observation
            inner = getattr(only, "sed", only)
            if (
                obs is not None
                and getattr(obs, "can_do_photometry", False)
                and not getattr(obs, "can_do_spectroscopy", False)
                and hasattr(inner, "predict_observables_jit")
                and bool(getattr(inner, "_approx", {}).get("wave_precomp"))
            ):
                if inner is not only:  # PopulationSEDModel: one LUT read per galaxy
                    return only._map_galaxies(
                        lambda one: dict(
                            inner.predict_observables_jit(
                                one, ssp_data=ssp_data, template_data=template_data
                            )._asdict()
                        ),
                        self._params_for_population(params, self.populations[0]),
                    )
                return dict(
                    only.predict_observables_jit(
                        params, ssp_data=ssp_data, template_data=template_data
                    )._asdict()
                )

        is_multipop = len(self.populations) > 1

        # ── Pass 1: run each population's SED + Spatial, collect states.
        per_pop_states: dict[str, ForwardState] = {}
        per_pop_derived: dict[str, dict[str, Any]] = {}
        per_pop_params: dict[str, dict[str, Any]] = {}
        # The JIT-threading channel reaches ``run`` only on the topologies the
        # threaded forward is actually written for. ``_supports_jit_threading``
        # is that predicate already, single, non-spatial, non-PopulationSEDModel,
        # so ask it rather than restating the condition here. Restating it is
        # how the loss path acquired the bug its docstring records: hierarchical
        # forwards were excluded only by a swallowed AttributeError, and threading
        # silently turned on for a topology that mis-broadcasts the galaxy axis
        # against the SFH grid (see tests/contract/test_loss_ssp_threading.py).
        # Passing nothing keeps the call shape byte-for-byte what it was.
        threaded = {}
        if (ssp_data is not None or template_data is not None) and self._supports_jit_threading():
            threaded = {"ssp_data": ssp_data, "template_data": template_data}

        for pop in self.populations:
            full_params = self._params_for_population(params, pop)
            per_pop_params[pop.name] = full_params
            init_state = ForwardState(wave=jnp.zeros(1))
            state = pop.sed.run(init_state, full_params, **threaded)
            if pop.spatial is not None:
                state = pop.spatial.run(state, full_params)
            per_pop_states[pop.name] = state
            # Snapshot this population's derived bundle for cross-pop reads.
            per_pop_derived[pop.name] = dict(state.derived)

        # ── Pass 2 (multi-pop only): inject every other population's
        # namespaced derived keys into each state's derived bundle so
        # downstream observation models can read e.g. ``agn.L_bolometric``.
        if is_multipop:
            namespaced_extras: dict[str, Any] = {}
            for pop_name, pop_derived in per_pop_derived.items():
                for key, value in pop_derived.items():
                    namespaced_extras[f"{pop_name}.{key}"] = value
            for name, state in list(per_pop_states.items()):
                # Use _extras for namespaced keys (typed bundle rejects them).
                merged_extras = {**state.derived._extras, **namespaced_extras}
                new_derived = DerivedState(
                    **{
                        field: getattr(state.derived, field)
                        for field in DerivedState.field_names()
                        if field != "_extras"
                    },
                    _extras=merged_extras,
                )
                per_pop_states[name] = state.with_(derived=new_derived)

        # ── Pass 3: hand to observation.
        # Merge Fixed values back for observation.predict() (#2296)
        per_pop_params_full = {}
        for pop, params in zip(self.populations, per_pop_params.values()):
            spec = getattr(pop.sed, "spec", None)
            if spec is not None and hasattr(spec, "get_fixed_values"):
                inner = getattr(pop.sed, "sed", pop.sed)
                per_pop_params_full[pop.name] = merge_fixed_params(
                    spec, params, getattr(inner, "_runtime_keys", ())
                )
            else:
                per_pop_params_full[pop.name] = dict(params)

        if not is_multipop:
            (only_state,) = per_pop_states.values()
            (only_params,) = per_pop_params_full.values()
            (only_pop,) = self.populations
            return _predict_observation(self.observation, only_pop.sed, only_state, only_params)

        reference = _resample_reference(pop.sed for pop in self.populations)
        if hasattr(self.observation, "predict_summed"):
            return self.observation.predict_summed(
                per_pop_states,
                per_pop_params_full,
                **accepted_predict_kwargs(self.observation.predict_summed, reference),
            )

        # Fallback: synthesize predict_summed by summing per-population
        # observation.predict outputs in linear flux, key-by-key.
        kwargs = accepted_predict_kwargs(self.observation.predict, reference)
        per_pop_pred = {
            name: self.observation.predict(state, per_pop_params_full[name], **kwargs)
            for name, state in per_pop_states.items()
        }
        return _linear_flux_sum(per_pop_pred)

    @property
    def approx(self):
        """The effective approximation state of the wrapped SED.

        Delegates to :attr:`SEDModel.approx`, so the question "is a LUT live?"
        has the same answer whether it is asked of a
        :class:`~tengri.forward.sed_model.SEDModel` or of the
        :class:`ForwardModel` wrapping it. Reaching past this for an inner attribute
        (``model._approx``) reads a detail the wrapper does not carry and silently reports "exact".

        Returns
        -------
        ApproxState
            Frozen summary of the active LUTs; falsy for an exact model.
        """
        from tengri.forward.sed_model import ApproxState

        inner = self._inner_sed_for_delegation()
        state = getattr(inner, "approx", None)
        return state if isinstance(state, ApproxState) else ApproxState()

    @property
    def approx_configs(self) -> tuple:
        """The wrapped SED's active precompute **configs**, in ``approx=`` form.

        Delegates to :attr:`SEDModel.approx_configs`, so the answer is the same
        whether asked of the SED or of the wrapper. Lets a caller add a LUT family
        without discarding another's settings.

        Returns
        -------
        tuple
            Active config objects; empty for an exact model.
        """
        inner = self._inner_sed_for_delegation()
        configs = getattr(inner, "approx_configs", ())
        return tuple(configs)

    @property
    def _band_tables(self) -> dict:
        """The wrapped SED's one band-table memo, so a gate's refusal reads the same either way."""
        return self._inner_sed_for_delegation()._band_tables

    def record_decline(self, name: str, slot: str, reason: str):
        """Record a table gate's refusal on the wrapped SED.

        Delegates to :meth:`SEDModel.record_decline`.
        """
        return self._inner_sed_for_delegation().record_decline(name, slot, reason)

    def band_table_decline(self, name: str, slot: str):
        """The wrapped SED's recorded refusal of one slot, or ``None``."""
        return self._inner_sed_for_delegation().band_table_decline(name, slot)

    def _resample_z_ref(self) -> float:
        """Redshift at which the wrapped SED decides ``resample="auto"`` (#3701)."""
        return self._inner_sed_for_delegation()._resample_z_ref()

    def _has_modern_approx(self) -> bool:
        """Whether the wrapped SED carries a build-time ``approx=`` LUT."""
        inner = self._inner_sed_for_delegation()
        fn = getattr(inner, "_has_modern_approx", None)
        return bool(fn()) if callable(fn) else False

    def with_approx(self, approx):
        """Return a copy of this forward model with a different ``approx`` policy.

        Clones the wrapped SED via :meth:`SEDModel.with_approx` and re-wraps it,
        preserving the observation. For a hierarchical forward the template SED
        inside the :class:`PopulationSEDModel` is cloned. Multi-population and
        spatial forwards are returned unchanged, as is any request that resolves
        to a no-op.

        Parameters
        ----------
        approx : WavePrecomp or SpectrumPrecomp or FeaturePrecomp or tuple or None
            Approximation policy for the clone (same grammar as ``approx=`` on
            :class:`SEDModel`).

        Returns
        -------
        ForwardModel
            A new forward model on the requested approximation path, or ``self``
            when the request is a no-op or the topology is not a plain
            single-population SED forward.
        """
        if len(self.populations) != 1 or self.populations[0].spatial is not None:
            return self
        import dataclasses

        (pop,) = self.populations
        sub = pop.sed
        inner = getattr(sub, "sed", sub)
        if not hasattr(inner, "with_approx"):
            return self
        if inner is not sub:
            new_pop = self._population_rebuilt(pop, "with_approx", approx)
            return self if new_pop is pop else dataclasses.replace(self, populations=(new_pop,))
        new_inner = inner.with_approx(approx)
        if new_inner is inner:
            return self
        return ForwardModel.build(sed=new_inner, observation=self.observation)

    def with_fixed_redshift(self, redshift):
        """Return a copy of this forward model built at a different Fixed redshift.

        Rebuilds the SED of **every** population via
        :meth:`SEDModel.with_fixed_redshift` and re-wraps them with the same population
        names, spatial submodels, observation and mode. A bare ``redshift`` is
        the galaxy's redshift and flows to every population (see
        :meth:`predict_observables`), so the rebuild pins all of them.

        Parameters
        ----------
        redshift : float
            The new constant redshift.

        Returns
        -------
        ForwardModel
            The rebuilt forward model, or ``self`` when every population is
            already at that redshift.

        Raises
        ------
        tengri.config.exceptions.ParameterError
            If any population's redshift is free: a free redshift is fit, not
            pinned, so an override cannot address it and the galaxy would have
            populations at different redshifts.

        Notes
        -----
        Hierarchical populations rebuild their template SED and keep the
        galaxies, shared names, priors and data type. Spatial submodels are
        kept as they are: they describe a profile in physical kpc and read no
        redshift.
        """
        import dataclasses

        new_pops = tuple(
            self._population_rebuilt(pop, "with_fixed_redshift", redshift)
            for pop in self.populations
        )
        if all(new is old for new, old in zip(new_pops, self.populations, strict=True)):
            return self
        return dataclasses.replace(self, populations=new_pops)

    def with_fixed_values(self, values):
        """Return a copy of this single-population model with Fixed parameters at other values.

        Parameters
        ----------
        values : dict of str to float
            New constants, as in :meth:`SEDModel.with_fixed_values`.

        Returns
        -------
        ForwardModel
            The rebuilt forward model, or ``self`` when every value already
            equals this model's.

        Raises
        ------
        NotImplementedError
            If the model has several populations: a bare parameter name does not
            say which population it belongs to.
        tengri.config.exceptions.ParameterError
            If a name is unknown or is a free parameter.
        """
        import dataclasses

        if len(self.populations) != 1:
            raise NotImplementedError(
                f"with_fixed_values({sorted(values)}) needs a single-population model; "
                "rebuild the populations with the new Fixed values instead."
            )
        (old,) = self.populations
        new = self._population_rebuilt(old, "with_fixed_values", values)
        return self if new is old else dataclasses.replace(self, populations=(new,))

    def with_runtime_redshift(self, z_range=None):
        """Return a copy whose populations all read redshift at call time.

        Promotes the SED of **every** population via
        :meth:`SEDModel.with_runtime_redshift` and re-wraps them as
        :meth:`with_fixed_redshift` does, so a bare ``redshift`` in ``params`` (or
        the fitter's per-galaxy value) reaches every population.

        Parameters
        ----------
        z_range : tuple of float or None, optional
            ``(z_lo, z_hi)`` table range [dimensionless]. Tabulated populations
            take it; exact populations have no table and ignore it.

        Returns
        -------
        ForwardModel
            The promoted forward model, or ``self`` when every population already
            reads redshift at call time.

        Notes
        -----
        **JIT-compatible** after construction.
        """
        import dataclasses

        new_pops = tuple(
            self._population_rebuilt(
                pop,
                "with_runtime_redshift",
                lambda inner: z_range if inner._approx["wave_precomp"] else None,
            )
            for pop in self.populations
        )
        if all(new is old for new, old in zip(new_pops, self.populations, strict=True)):
            return self
        return dataclasses.replace(self, populations=new_pops)

    @property
    def _z_runtime(self) -> bool:
        """Whether every population reads redshift at call time (#3505)."""
        return all(
            bool(getattr(getattr(pop.sed, "sed", pop.sed), "_z_runtime", False))
            for pop in self.populations
        )

    @staticmethod
    def _population_rebuilt(pop, method, arg):
        """``pop`` with its inner SED rebuilt by ``SEDModel.<method>(arg)``."""
        import dataclasses

        sub = pop.sed
        inner = getattr(sub, "sed", sub)
        if not hasattr(inner, method):
            raise NotImplementedError(
                f"population {pop.name!r}: {type(inner).__name__} has no {method}, "
                "so a parameter override cannot rebuild its precomputed tables."
            )
        new_inner = getattr(inner, method)(arg(inner) if callable(arg) else arg)
        if new_inner is inner:
            return pop
        if inner is sub:
            return dataclasses.replace(pop, sed=new_inner)
        new_sub = type(sub)(
            new_inner,
            sub.galaxies,
            shared=sub.shared,
            priors=sub.priors or None,
            data_type=sub.data_type,
        )
        return dataclasses.replace(pop, sed=new_sub)

    def fit(
        self,
        data: Any = None,
        noise: Any = None,
        method: str = DEFAULT_METHOD,
        data_type: str | None = None,
        *,
        photometry: tuple | None = None,
        spectrum: tuple | None = None,
        init: str | None = None,
        approx: Any = "auto",
        key: Any = None,
        params: dict[str, Any] | None = None,
        **kwargs: Any,
    ):
        """Run inference. Canonical convenience entry point.

        Equivalent to ``Fitter(self, data, noise, approx=approx).run(method,
        **kwargs)``.

        Parameters
        ----------
        data : array_like or Data, optional
            Observed flux (photometry / spectroscopy) or a :class:`Data`
            record. Optional for hierarchical fits where the per-galaxy data
            lives on the :class:`PopulationSEDModel`.
        noise : array, optional
            1-sigma uncertainties matching ``data``. Must be ``None`` if
            ``data`` is a :class:`Data` record.
        method : str, default ``"mcmc_nuts"``
            Inference method. Any value accepted by
            :meth:`Fitter.run` (``"vi"``, ``"mcmc_nuts"``, ``"map"``,
            …).
        data_type : str, optional
            ``"photometry"``, ``"spectroscopy"`` or ``"joint"``. Inferred from
            ``photometry=`` / ``spectrum=`` when those are given, else from the
            model. Redundant (and rejected) with a :class:`Data` record, which
            declares its own channels.
        photometry, spectrum : tuple, optional
            ``(flux, noise)`` shorthand for one channel [erg/s/cm^2/Hz]; give both
            for a joint fit (photometry first). Mutually exclusive with ``data``
            and with a :class:`Data` record.
        init : {"map", None}, optional
            ``"map"`` runs a MAP fit first and warm-starts ``method`` from it.
        approx : {"auto", None} or WavePrecomp or SpectrumPrecomp or tuple, default ``"auto"``
            Approximation policy for the fit. ``"auto"`` (default) routes the
            fit through the fast precompute LUT selected by data type
            (``WavePrecomp`` for photometry, ``SpectrumPrecomp`` for
            spectroscopy/joint, plus ``FeaturePrecomp`` when emission lines are
            fit); ``None`` forces the exact wave-grid path; an explicit config
            (or tuple) overrides. Model **prediction** stays exact regardless;
            only the fit is accelerated. The user's model object is left
            unchanged; the returned posterior references the fit clone.
        key : jax.random.PRNGKey, optional
            Inference seed.
        params : dict, optional
            Per-fit parameter override dict. Keys that name fixed parameters
            (not free) will override their values for this fit only; the model
            object is left unchanged. Useful for catalog-fitting with per-galaxy
            fixed values (e.g. ``params={"redshift": z_i}``). Keys must name
            valid parameters (raise ``ValueError`` if not); keys naming free
            parameters raise ``ValueError`` (you cannot pin a parameter being fit).
            Default ``None`` (no override).
        **kwargs : Any
            Forwarded to :meth:`Fitter.run` (e.g. ``prewarm=``, JIT-compile the
            loss/sampler/predict surface before the fit loop, default ``True``).

        Returns
        -------
        Posterior
            Same return as :meth:`Fitter.run`.

        Notes
        -----
        Prefer this entry over :meth:`SEDModel.fit` for new code.
        ``Fitter(forward, data, noise).run(method)`` remains the
        low-level path; ``forward.fit(...)`` is just the shortcut.
        """
        from tengri.inference.fitter import Fitter, split_fitter_kwargs
        from tengri.observation.data import Data as _Data

        # Constructor-owned kwargs (calibration_marginalize, likelihood, ...)
        # go to Fitter(...); the rest to run(), spec §7's fit-time flags (#1378).
        ctor_kwargs, kwargs = split_fitter_kwargs(kwargs)

        data_mask = None
        presence = None
        if isinstance(data, _Data):
            if photometry is not None or spectrum is not None:
                raise TypeError(
                    "fit(Data, photometry=... / spectrum=...) is ambiguous: the Data "
                    "record already carries every channel. Pass the record alone."
                )
            if data_type is not None:
                raise TypeError(
                    "fit(Data, data_type=...) is redundant: the Data record already "
                    "declares its channels (photometry=, spectrum=, lines=). Drop "
                    "data_type."
                )
            if noise is not None:
                raise TypeError(
                    "fit(Data, noise=...) is ambiguous: the Data "
                    "record already carries its uncertainties."
                )
            if "presence" in ctor_kwargs or "presence" in kwargs:
                raise TypeError(
                    "fit(Data, presence=...) is ambiguous: the Data record "
                    "already carries presence=/spectrum_presence=. Pass them "
                    "on the record alone, or drop presence= from the fit call."
                )
            v = data.validate_against(self.observation)
            data_mask = v.censor
            if v.spec_flux is not None and v.flux is not None:
                # Joint: the Fitter takes ONE concatenated vector plus
                # ``data_type="joint"`` -- photometry first, then spectrum, the
                # order the joint likelihood splits on. Handing it
                # ``photometry=``/``spectrum=`` instead names ``SEDModel.fit``
                # parameters that ``Fitter`` does not have: they fell through to
                # ``run()`` while ``data=None`` tripped the constructor's
                # "requires data and noise" guard, so every joint Data record
                # raised. ``data_type`` cannot ride ``**kwargs`` here -- it is
                # in ``_FIT_SURFACE_MANAGED``, so ``split_fitter_kwargs`` keeps
                # it out of ``ctor_kwargs`` for the surface to set (#1366).
                data = jnp.concatenate([jnp.asarray(v.flux), jnp.asarray(v.spec_flux)])
                noise = jnp.concatenate([jnp.asarray(v.noise), jnp.asarray(v.spec_noise)])
                if data_mask is not None:
                    # The mask has to follow the data it masks. ``Data.censor``
                    # is per-photometric-band by contract, and
                    # ``validate_against`` refuses any other length, but
                    # ``censored_neg_log_likelihood`` applies the mask to this
                    # concatenated vector. Extending it here was missing, so a
                    # joint fit carrying any censored band raised
                    # ``Incompatible shapes for broadcasting`` from inside a
                    # ``jnp.where`` three frames below ``fit()``, and no value of
                    # ``censor`` satisfied both ends (#2432).
                    #
                    # Spectral pixels are detections. A censored pixel would be a
                    # limit on one resolution element, which no instrument
                    # reports and ``Data`` has no vocabulary for; line limits go
                    # through ``Data.lines``, not here.
                    mask_arr = jnp.asarray(data_mask)
                    data_mask = jnp.concatenate(
                        [
                            mask_arr,
                            jnp.full(
                                jnp.asarray(v.spec_flux).shape,
                                _DETECTED,
                                dtype=mask_arr.dtype,
                            ),
                        ]
                    )
                ctor_kwargs.setdefault("data_type", "joint")
            elif v.spec_flux is not None:
                data, noise = v.spec_flux, v.spec_noise
            else:
                data, noise = v.flux, v.noise
            # The Fitter takes one mask over its data vector: bands, then pixels.
            if v.presence is not None or v.spectrum_presence is not None:
                presence = jnp.concatenate(
                    [
                        jnp.ones(values.shape) if mask is None else mask
                        for values, mask in (
                            (v.flux, v.presence),
                            (v.spec_flux, v.spectrum_presence),
                        )
                        if values is not None
                    ]
                )
            if v.line_values is not None:
                # Route Data.lines through to the Fitter using schema wavelengths
                # and per-galaxy values. Create a temporary Observation with the
                # line_fluxes populated, keeping all wavelengths from schema.
                # The cache key uses wavelengths (constant across fits), not values,
                # so fits with the same schema reuse the compiled program.
                lines_schema = getattr(self.observation, "lines", None)
                if lines_schema is None:
                    raise ValueError(
                        "Data has lines but Observation.lines is not declared. "
                        "Declare which lines with lines=LineList.from_names([...]) "
                        "in the schema."
                    )
                # Extract wavelengths from schema for matching line names
                line_names = tuple(sorted(v.line_values.keys()))
                wavelengths = []
                for name in line_names:
                    # Find the wavelength in the schema
                    try:
                        idx = lines_schema.names.index(name)
                        wavelengths.append(float(lines_schema.wavelengths[idx]))
                    except (ValueError, AttributeError, TypeError) as e:
                        raise ValueError(
                            f"Line '{name}' in Data.lines not found in Observation.lines"
                        ) from e
                wavelengths_arr = jnp.asarray(wavelengths)

                # Build LineFluxData with schema wavelengths and per-galaxy values
                line_fluxes_arr = jnp.array([v.line_values[n][0] for n in line_names])
                line_errors_arr = jnp.array([v.line_values[n][1] for n in line_names])

                import dataclasses

                from tengri.observation.line_flux_data import LineFluxData

                # Censoring rides with the value it belongs to, so a limit
                # cannot drift out of alignment with its line. Reading only
                # [0] and [1] here is what silently turned a non-detection
                # into a measurement (#1460).
                markers = [
                    (v.line_values[n][2] if len(v.line_values[n]) > 2 else None)
                    for n in line_names
                ]
                upper = [m == "upper" for m in markers]
                lower = [m == "lower" for m in markers]

                # This rebuild replaces the schema's ``line_fluxes`` wholesale.
                # If the user declared limits there and supplied none here,
                # dropping them would be silent and would bias the fit, so say
                # so instead. The deprecation on ``Observation(line_fluxes=...)``
                # points at ``Data``, and limits have to make that trip too.
                declared = getattr(self.observation, "line_fluxes", None)
                declared_mask = getattr(declared, "limit_mask", None)
                if declared_mask is not None and not any(upper) and not any(lower):
                    flagged = [
                        nm
                        for nm, flag in zip(getattr(declared, "names", ()), declared_mask)
                        if float(flag) != 0.0
                    ]
                    raise ValueError(
                        f"Observation.line_fluxes marks {flagged} as censored "
                        "limits, but Data.lines supplies no limit markers, "
                        "those flags would be dropped and the lines fit as "
                        "detections. Pass them with the values instead: "
                        "Data(lines={'<line>': (flux, err, 'upper')})."
                    )

                temp_line_flux_data = LineFluxData(
                    names=line_names,
                    wavelengths=wavelengths_arr,
                    fluxes=line_fluxes_arr,
                    errors=line_errors_arr,
                    is_upper_limit=jnp.asarray(upper) if any(upper) else None,
                    is_lower_limit=jnp.asarray(lower) if any(lower) else None,
                    mw_corrected=(
                        v.lines_mw_corrected
                        if v.lines_mw_corrected is not None
                        else getattr(declared, "mw_corrected", None)
                    ),
                )

                # Use dataclasses.replace to create a new Observation with the
                # LineFluxData, keeping all other fields (including schema wavelengths).
                obs_with_lines = dataclasses.replace(
                    self.observation, line_fluxes=temp_line_flux_data
                )

                # Create a ForwardModel wrapper that overrides only the observation
                # This avoids rebuilding the model, only changing the observation's data.
                fwd_with_lines = dataclasses.replace(self, observation=obs_with_lines)

                fitter = Fitter(
                    fwd_with_lines,
                    data=data,
                    noise=noise,
                    data_mask=data_mask,
                    presence=presence,
                    approx=approx,
                    params_override=params,
                    **ctor_kwargs,
                )
                return _run_fitter(fitter, method, init, key, kwargs)

        if not isinstance(data, _Data) and (photometry is not None or spectrum is not None):
            data, noise, data_type = _resolve_channel_tuples(
                data, noise, data_type, photometry, spectrum
            )
        if data_type is not None:
            ctor_kwargs.setdefault("data_type", data_type)
        # A user-supplied presence= for a non-Data fit rides in ctor_kwargs;
        # pull it out so it is passed explicitly (avoids a duplicate keyword).
        presence = ctor_kwargs.pop("presence", presence)

        fitter = Fitter(
            self,
            data=data,
            noise=noise,
            data_mask=data_mask,
            presence=presence,
            approx=approx,
            params_override=params,
            **ctor_kwargs,
        )
        return _run_fitter(fitter, method, init, key, kwargs)

    def prewarm(self, *, data_shape=None, method: str = "mcmc_nuts", **kwargs):
        """Pre-compile the JIT kernels for ``method`` against this model's shape.

        After this returns, a subsequent :meth:`fit` call with the same
        ``method`` skips XLA compilation. It still runs its own sampler warmup
        adaptation on the real data.

        Parameters
        ----------
        data_shape : tuple of int or None, optional
            Shape of the data to pre-warm against. If ``None``, uses the
            observation's photometry shape. Dummy data (zeros) of this shape
            are created internally.
        method : str, default ``"mcmc_nuts"``
            Inference method to pre-warm. Any name accepted by
            :meth:`fit`.
        **kwargs
            Forwarded to the underlying :meth:`Fitter.prewarm` call
            (e.g. ``n_chains=4`` for multichain compilation).

        Returns
        -------
        None

        Notes
        -----
        Pre-warm is idempotent: a second call with the same method is a
        no-op, reusing the compiled kernels from the first call.
        The persistent XLA cache (``~/.cache/tengri_jax_cache``) also
        captures the compile, so a fresh Python process sees a warm
        XLA cache too.

        See Also
        --------
        Fitter.prewarm : Low-level pre-warm interface

        Examples
        --------
        >>> fwd = ForwardModel.build(sed=sed, observation=obs)
        >>> fwd.prewarm(method="mcmc_nuts", n_chains=4)
        >>> posterior = fwd.fit(flux, flux_err, method="mcmc_nuts", n_chains=4)
        """
        from tengri.inference.fitter import Fitter

        # Determine the observation shape for dummy data
        obs = self.observation
        if data_shape is None:
            # Use photometry shape if available, else None (hierarchical fit)
            if obs is not None and hasattr(obs, "photometry") and obs.photometry is not None:
                n_filters = obs.photometry.n_filters
                data_shape = (n_filters,)
            else:
                data_shape = None

        # Without a data shape (e.g. a hierarchical model with no top-level
        # photometry) there is nothing to build a dummy Fitter against, passing
        # data=None would crash. Skip rather than raise: prewarm is a best-effort
        # optimization.
        if data_shape is None:
            return

        # Dummy data (zeros). The XLA compile is value-independent, but the
        # sampler *adaptation* (step size + mass matrix) is NOT, a warmup on
        # zeros produces geometry tuned to a meaningless posterior. We keep the
        # compile and DROP that adaptation below so a real fit re-adapts.
        data = jnp.zeros(data_shape)
        noise = jnp.ones(data_shape)

        # Build Fitter with dummy data and call its prewarm (compiles kernels
        # AND writes a per-model adaptation entry keyed structurally on shape).
        fitter = Fitter(self, data=data, noise=noise)
        fitter.prewarm(method=method, **kwargs)

        # Discard the zeros-data adaptation so a subsequent real fit with the same
        # shape does not silently reuse it (wrong mass matrix → degraded sampling,
        # divergence risk). The XLA compile persists in the JAX cache; only the
        # value-dependent adaptation half is dropped.
        from tengri.inference._model_cache import _default_owner

        _default_owner.get_or_compile_model(self).get("adaptation", {}).clear()

    def _params_for_population(
        self,
        params: Mapping[str, Any],
        pop: Population,
    ) -> dict[str, Any]:
        """Build the parameter dict this population's SubModel sees.

        Strips the ``"<pop.name>."`` namespace from any namespaced
        params; passes bare names (no ``.``) through unchanged.
        Cross-population namespaced reads (e.g. ``"agn.L_bol"`` in a
        component's ``reads`` dict) are NOT stripped, they flow
        through to the component's ``apply``, which looks them up in
        ``state.derived`` after the cross-pop merge.

        Then merges the population's spec fixed values so the
        downstream projection has everything (redshift, calibration
        coefficients, etc.).
        """
        prefix = f"{pop.name}."
        sliced: dict[str, Any] = {}
        for k, v in params.items():
            if k.startswith(prefix):
                sliced[k[len(prefix) :]] = v
            elif "." not in k:
                sliced[k] = v

        # Return only free parameters; run() and predict_state() handle
        # merging Fixed values internally (#2296)
        return sliced


def _resample_reference(sub_models: Iterable[Any]) -> dict[str, float]:
    """The redshift at which ``resample="auto"`` is decided for these sub-models (#3701).

    Each :class:`SEDModel` gives its fixed redshift, or the lower end of its
    redshift prior (:meth:`SEDModel._resample_z_ref`). Several populations share
    one observation, so the lowest reference (the coarsest rest-frame pixels)
    decides for all of them.

    Returns
    -------
    dict
        ``{"resample_z_ref": z}``, or ``{}`` when no sub-model has a reference.
    """
    refs = [
        sed._resample_z_ref()
        for sed in (getattr(m, "sed", m) for m in sub_models)
        if hasattr(sed, "_resample_z_ref")
    ]
    return {"resample_z_ref": min(refs)} if refs else {}


def _predict_observation(
    observation: Any,
    sub_model: Any,
    state: ForwardState,
    params: Mapping[str, Any],
) -> Mapping[str, jnp.ndarray]:
    """Run ``observation.predict``, vmapping over any axes the SubModel published.

    SubModels publish their batched axes via :attr:`batched_axes`
    (``{name: axis_position}``, default ``{}``). When non-empty, the
    SubModel's :meth:`run` has already returned a batched
    :class:`ForwardState` along those axes. This helper vmaps
    ``observation.predict`` once per batched axis so the predicted
    observables, the channel dict :math:`\\hat{\\mathbf{d}}` that
    enters the data term of the information Hamiltonian, carry
    matching leading axes.

    The shape-consistency contract: regardless of which SubModel is
    held, the prediction dict's keys and per-channel array shapes
    line up with whatever data array the likelihood is fed. For a
    single-galaxy fit, ``phot_fnu`` has shape ``(n_filters,)``; for
    a hierarchical fit with :class:`PopulationSEDModel`,
    ``phot_fnu`` has shape ``(N_gal, n_filters)`` and broadcasts
    against per-galaxy data and noise in the χ² term of
    :math:`\\mathcal{H}_{\\rm hier}` (see paper §4 hierarchical
    inference).

    Composability: ``observation.predict`` is the un-batched
    primitive. Callers wanting outer ``pmap`` / ``shard_map`` can
    wrap this helper (or just ``observation.predict``) themselves;
    the hidden batching here is the default, not the only path.
    """
    import jax

    reference = _resample_reference([sub_model])
    batched_axes = getattr(sub_model, "batched_axes", {}) or {}
    if not batched_axes:
        return observation.predict(
            state, params, **accepted_predict_kwargs(observation.predict, reference)
        )

    # The pixel-integral decision needs the concrete model grid, which is a
    # tracer inside the vmap below: make it here, once (#2530), at the
    # sub-model's reference redshift (#3701).
    conserving = None
    if getattr(observation, "can_do_spectroscopy", False):
        spectroscopy = observation.spectroscopy
        if "resample_z_ref" not in reference and spectroscopy.resample == "auto":
            from tengri.config.exceptions import ParameterError

            raise ParameterError(
                "resample='auto' is decided at a reference redshift, but the sub-model "
                f"{type(sub_model).__name__} has no _resample_z_ref. Give it one, or set "
                "resample='point' or 'conserving'."
            )
        wave = np.asarray(state.wave)
        conserving = spectroscopy.resolve_conserving(
            wave.reshape(-1, wave.shape[-1])[0], reference.get("resample_z_ref", 0.0)
        )

    # Vmap once per batched axis. ``params`` axes are inferred from
    # the SubModel's parameter_axes when available; otherwise broadcast.
    predict_fn = functools.partial(
        observation.predict,
        **accepted_predict_kwargs(observation.predict, {"conserving": conserving}),
    )
    if hasattr(sub_model, "parameter_axes"):
        params_axes = sub_model.parameter_axes(params)
    else:
        params_axes = {name: None for name in params}
    for axis_pos in batched_axes.values():
        predict_fn = jax.vmap(predict_fn, in_axes=(axis_pos, params_axes))
    return predict_fn(state, params)


def _linear_flux_sum(
    per_pop_pred: dict[str, Mapping[str, jnp.ndarray]],
) -> dict[str, jnp.ndarray]:
    """Sum a per-population prediction-dict in linear flux, key-by-key."""
    all_keys: set[str] = set()
    for pred in per_pop_pred.values():
        all_keys.update(pred.keys())
    summed: dict[str, jnp.ndarray] = {}
    for key in all_keys:
        contributions = [pred[key] for pred in per_pop_pred.values() if key in pred]
        if not contributions:
            continue
        total = contributions[0]
        for c in contributions[1:]:
            total = total + c
        summed[key] = total
    return summed


def _install_inner_sed_delegations() -> None:
    """Attach the method delegations named in ``ForwardModel._DELEGATED_TO_INNER_SED``.

    Generated from the tuple rather than written out thirteen times, so the
    declared list and the installed methods cannot drift apart, that drift is
    what produced #1300 in the first place. ``_has_line_catalog`` and
    ``available_properties`` are defined explicitly on the class (one coerces to
    bool, the other is a property) and are skipped here.
    """
    explicit = {"_has_line_catalog", "available_properties"}

    def _make(name: str):
        def _delegated(self, *args, **kwargs):
            return getattr(self._single_inner_sed(name), name)(*args, **kwargs)

        _delegated.__name__ = name
        _delegated.__qualname__ = f"ForwardModel.{name}"
        _delegated.__doc__ = (
            f"Same as ``SEDModel.{name}`` on the model this ForwardModel wraps.\n\n"
            "Raises for a multi-population ForwardModel."
        )
        return _delegated

    for name in ForwardModel._DELEGATED_TO_INNER_SED:
        if name in explicit or name in vars(ForwardModel):
            continue
        setattr(ForwardModel, name, _make(name))


_install_inner_sed_delegations()

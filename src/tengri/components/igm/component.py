# SPDX-License-Identifier: BSD-3-Clause
"""IGMSEDComponent: intergalactic-medium transmission as a SEDComponent.

A thin wrapper around :func:`tengri.components.igm.igm.igm_transmission`
(Inoue et al. 2014) that satisfies the
:class:`tengri.protocols.SEDComponent` contract.

Design choices (mirrored in :mod:`tengri.components.radio.component`):

- ``parameter_prefix = "igm_"`` for the patchy-reionization extras
  (``igm_x_HI``, ``igm_bubble_mpc``, ``igm_z_mid``, ``igm_dz``,
  ``igm_log_nhi``). The bare ``redshift`` is read via
  :data:`tengri.protocols.component.BARE_NAME_ALLOWLIST`; IGM is the
  canonical reason that allowlist exists.
- IGM is *transmissive*: it multiplies :attr:`ForwardState.sed_observed`
  in place. If ``sed_observed`` is ``None`` the component is a no-op
  (useful in unit tests run before the rest→observed redshifting step).
- :meth:`precompute` is a no-op (Inoue's piecewise-power-law fit is
  evaluated lazily inside :func:`igm_transmission`; no redshift-dependent
  grid needs caching).

"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, ClassVar

import jax
import jax.numpy as jnp

from tengri.components.igm._models import DEFAULT_IGM_MODEL
from tengri.components.igm._params import (
    PARAMS as _IGM_PARAMS,
)
from tengri.components.igm.edge_nodes import edge_node_transmission, mean_igm_node_transmission
from tengri.components.igm.igm import (
    igm_absorption,
    igm_mean_transmission,
    igm_parametric_factor,
)
from tengri.components.igm.parametric_fold import (
    SubbandGeometry,
    subband_factor_mean,
    subband_geometry,
)
from tengri.components.template_threading import TemplateThreading
from tengri.protocols.component import (
    DerivedKey,
    ForwardState,
    ParamDeclaration,
    SEDComponentConfig,
    SEDComponentState,
)
from tengri.utils.band_projection import BandSpec, project_bands
from tengri.utils.batching import vmap_chunked

__all__ = ["IGMSEDComponent", "IGMSEDComponentConfig", "igm_absorption_for_component"]

#: Floor on the number of redshift nodes for the IGM transmission tables.
#:
#: The IGM table is far cheaper per node than the SSP×filter ztable; a handful of
#: numbers per redshift, against a full SSP block; so it has no business inheriting
#: the SSP grid's ``n_z``. Linear-interpolation error falls as h², and the IGM factor
#: is the steepest function of z in the model (the Lyman forest thickens rapidly),
#: so the coarse default was the dominant interpolation error: 3.0e-3 in sdss_u at
#: z=3.98 with n_z=100 over z∈[0,4]. Densifying the IGM grid alone cuts that to the
#: 1e-4 level for a few hundred kB.
_IGM_MIN_N_Z = 400


def _igm_n_z(n_z: int) -> int:
    """Redshift nodes for the IGM tables: at least :data:`_IGM_MIN_N_Z`."""
    return max(int(n_z), _IGM_MIN_N_Z)


@dataclass(frozen=True)
class IGMSEDComponentConfig(SEDComponentConfig):
    r"""Frozen knobs for :class:`IGMSEDComponent`.

    Attributes
    ----------
    name : str
        Diagnostic identifier. Default ``"igm"``.
    igm_model : str
        Mean-IGM transmission model resolved from the registry: ``"inoue"``
        (Inoue+2014), ``"madau"`` (Madau+1995), ``"meiksin06"``
        (Meiksin 2006), or ``"asada25"`` (default: Inoue + Asada+2025 CGM damping
        wing). Threaded from ``spec.igm_model`` so the observed-frame
        photometry and spectroscopy honor the configured model rather than
        always falling back to Inoue.
    igm_patchy : bool
        Use the patchy-reionization damping-wing model instead of the mean
        IGM. Default ``False``.
    igm_cgm_logistic : bool
        Multiply by a CGM damping wing whose column density follows the logistic
        :math:`N_{\rm HI}(z)` of ``igm_log_nhi``, ``igm_z_mid`` and ``igm_dz``
        (read at apply time). Default ``False``.
    use_dla : bool
        Multiply by a damped-Lyman-α absorber (params read at apply time),
        so photometry/spectroscopy see the DLA: not only
        ``pred.obs_sed()``. Default ``False``.
    """

    name: str = "igm"
    igm_model: str = DEFAULT_IGM_MODEL
    igm_patchy: bool = False
    igm_cgm_logistic: bool = False
    use_dla: bool = False

    @property
    def reads_free_parameters(self) -> bool:
        """Whether the transmission depends on more than wavelength and redshift."""
        return self.igm_patchy or self.igm_cgm_logistic or self.use_dla


@dataclass(frozen=True)
class IGMSEDComponentState(SEDComponentState):
    r"""Precomputed per-filter IGM band factors for the WavePrecomp LUT path.

    Attributes
    ----------
    band_zgrid : ndarray, shape (n_z,) or None
        Redshift nodes at which ``band_table`` was evaluated. A single node
        for a fixed-redshift model (then the lookup is exact).
    band_table : ndarray, shape (n_z, n_filters) or None
        Filter-averaged IGM transmission :math:`\langle T \rangle_f(z)`,
        dimensionless. ``None`` when the factors cannot be precomputed
        (patchy reionization or a DLA: both carry free parameters, so the
        factor is not a function of redshift alone).
    rest_n_wave, rest_n_blue : int or None
        Length of the model's rest grid, and of its absorbed (blue) end: the
        nodes up to and including the first unabsorbed one. ``T = 1`` redward.
    rest_table : ndarray, shape (n_z, rest_n_blue) or None
        :math:`T(\lambda_{\rm rest}(1+z), z)` on that blue end, on ``band_zgrid``.
        ``None`` when no filter can meet an absorbed wavelength in the model's
        redshift range, which is then the whole story for the IGM.
    reach_filters : ndarray, shape (n_reach,) or None
        Indices of the filters that can.
    subbands : SubbandGeometry or None
        Sub-band partition over which a patchy or DLA factor is averaged per call.
    """

    name: str = "igm"
    band_zgrid: Any | None = None
    band_table: Any | None = None
    spec_zgrid: Any | None = None
    spec_table: Any | None = None
    rest_n_wave: int | None = None
    rest_n_blue: int | None = None
    rest_table: Any | None = None
    reach_filters: Any | None = None
    subbands: SubbandGeometry | None = None


@dataclass(frozen=True)
class IGMSEDComponent(TemplateThreading):
    r"""SEDComponent adapter around :func:`igm_transmission`.

    Parameters
    ----------
    config : IGMSEDComponentConfig, optional
        Frozen structural settings. Default :class:`IGMSEDComponentConfig`.

    Notes
    -----
    **JIT-compatible**: yes, :meth:`apply` is pure JAX.
    **Transmissive**: writes ``sed_observed = sed_observed * T(λ)``.
    Components are no-ops when ``sed_observed is None``.
    """

    #: The component carries its SED as hat = L_nu / U in float32 (#1388).
    supports_sed_unit: ClassVar[bool] = True

    config: IGMSEDComponentConfig = field(default_factory=IGMSEDComponentConfig)
    name: str = "igm"
    parameter_prefix: str = "igm_"
    #: The DLA keys this component reads besides the ``igm_`` ones.
    extra_parameter_prefixes: ClassVar[tuple[str, ...]] = ("dla_",)
    _state: IGMSEDComponentState | None = None

    def citations(self) -> tuple[str, ...]:
        """IGM transmission backend (Inoue+2014 / Madau+1995) is config-driven;
        see :data:`tengri.citations.associations.IGM_CITATIONS`."""
        return ()

    def declared_parameters(self) -> list[ParamDeclaration]:
        r"""Free parameters this component owns.

        Returns the canonical :data:`PARAMS` tuple from
        ``tengri.components.igm._params``: the CGM damping-wing
        knobs read by :func:`igm_transmission`. The bare ``redshift``
        parameter is read via :data:`BARE_NAME_ALLOWLIST` and not
        declared here.
        """
        return list(_IGM_PARAMS)

    def outputs(self) -> tuple[DerivedKey, ...]:
        """Cross-component derived keys this IGM component publishes.

        See :func:`tengri.forward.orchestrator.validate_pipeline`.
        """
        keys = [
            DerivedKey(
                "igm_transmission",
                "",
                "Inoue+2014 transmission T(lambda) on observed-frame grid",
            ),
            DerivedKey(
                "igm_band_transmission",
                "",
                "IGM transmission as node weights of a band integral, exact across Ly-alpha",
            ),
        ]
        if self._state is not None and self._state.band_table is not None:
            keys.append(
                DerivedKey(
                    "igm_phot_factor",
                    "",
                    "Filter-averaged IGM transmission <T>_f, one per filter "
                    "(WavePrecomp path; frees the full-grid curve for DCE)",
                )
            )
        if self._state is not None and self._state.rest_table is not None:
            keys.append(
                DerivedKey(
                    "igm_rest_transmission_precomp",
                    "",
                    "IGM transmission on the rest grid at the runtime z, from a "
                    "build-time table (WavePrecomp; spectrum-weighted band factors)",
                )
            )
            keys.append(
                DerivedKey(
                    "igm_reach_filters_precomp",
                    "",
                    "Indices of the filters the IGM can reach in the redshift range",
                )
            )
        return tuple(keys)

    def precompute(
        self,
        ssp_data: Any | None = None,
        wave_grid: jnp.ndarray | None = None,
        approx: Mapping[str, bool] | None = None,
        filters: tuple[tuple[jnp.ndarray, jnp.ndarray], ...] | None = None,
    ) -> IGMSEDComponentState:
        r"""No-op precompute. IGM transmission is evaluated at apply time.

        The WavePrecomp band factors are built by
        :meth:`precompute_band_factors`, which needs the filter *convention*
        and padded curves: model-level knowledge this signature does not carry.
        """
        del ssp_data, wave_grid, approx, filters
        return IGMSEDComponentState(name=self.name)

    def precompute_band_factors(
        self,
        wave_rest: jnp.ndarray,
        bands: BandSpec | None,
        redshift_spec: Mapping[str, Any] | None = None,
    ) -> IGMSEDComponentState:
        r"""Tabulate the filter-averaged IGM transmission against redshift.

        The LUT photometry path needs one number per filter,
        :math:`\langle T \rangle_f`, yet the runtime evaluated the full
        Inoue+2014 curve on the whole model grid every call and then averaged
        it down; a 5994-point transmission to produce five numbers, which
        cost 12.1 MFLOPs and pinned the full-resolution grid alive, defeating
        the dead-code elimination that *is* the WavePrecomp speedup (#932).

        The band factor depends only on :math:`(z, f)`:

        .. math::

            \langle T \rangle_f(z) =
            \frac{\int T(\lambda_{\rm obs}, z)\, R_f(\lambda)\, w(\lambda)\,
            {\rm d}\lambda}{\int R_f(\lambda)\, w(\lambda)\, {\rm d}\lambda}

        where :math:`T` is the IGM transmission [dimensionless], :math:`R_f`
        the filter response, and :math:`w` the convention weight (ADR-0017:
        :math:`1/\lambda` photon-counting, :math:`1/\lambda^2` energy). The SED
        does *not* enter (the transmission is averaged alone) so the whole
        table moves to build time.

        Evaluated with the same :func:`lnu_filter_integral_batch` quadrature
        the runtime uses, so the result is **bit-identical at the nodes**;
        a fixed-redshift model gets a single node and is therefore exact.

        Parameters
        ----------
        wave_rest : array_like, shape (n_wave,)
            Rest-frame model wavelength grid [Angstrom].
        bands : BandSpec or None
            The observation's band spec: the filter curves and the convention.
        redshift_spec : mapping or None
            ``{'mode': 'fixed', 'value': z}`` or
            ``{'mode': 'free', 'z_min':, 'z_max':, 'n_z':}``.

        Returns
        -------
        IGMSEDComponentState
            Carrying ``band_zgrid`` / ``band_table``, or a bare marker when
            the factors are not precomputable.

        Notes
        -----
        **JIT-compatible**: build-time only; call outside any trace.

        **Not precomputable** when ``igm_patchy``, ``igm_cgm_logistic`` or ``use_dla`` is
        set: they read free parameters (``igm_x_HI``, ``dla_log_n_hi``, …), so the full
        :math:`T` is no longer a function of redshift alone. Those configs still
        get the build-time fold of the mean transmission at the sub-band nodes
        (:meth:`subband_node_transmission`); the parametric factor is multiplied
        in per call by :meth:`_fold_transmission_into_subbands`.
        """
        import numpy as np

        if self.config.reads_free_parameters:
            split = bands is not None and bands.subbands > 0 and wave_rest is not None
            return IGMSEDComponentState(
                name=self.name, subbands=subband_geometry(bands, wave_rest) if split else None
            )

        if bands is None or bands.n_filters == 0 or wave_rest is None:
            return IGMSEDComponentState(name=self.name)

        # The runtime band average integrates with the same spec, so the tabulated
        # factor is bit-identical to it at the nodes.
        fws, _ = bands.filters
        n_filters = bands.n_filters

        spec = dict(redshift_spec or {"mode": "fixed", "value": 0.0})
        if spec.get("mode") == "free":
            zgrid = np.linspace(
                float(spec.get("z_min", 0.001)),
                float(spec.get("z_max", 3.0)),
                _igm_n_z(int(spec.get("n_z", 100))),
            )
        else:
            zgrid = np.asarray([float(spec.get("value", 0.0))])

        wave_rest = jnp.asarray(wave_rest)

        # Same build-time-constant story as the sub-band node table: one
        # `igm_absorption` call per redshift, re-paid on every build. This half
        # is the larger one once the node table is cached (#1453). Its key
        # carries the filter curves and the convolution convention too, because
        # unlike the node table this integrates against the bandpass.
        from tengri.components.igm import _subband_cache

        key = _subband_cache.band_factor_key(wave_rest, bands, zgrid, self.config.igm_model)
        cached = _subband_cache.memo_get(key)
        if cached is None:
            cached = _subband_cache.load(key, expected_shape=(len(zgrid), n_filters))
            if cached is not None:
                _subband_cache.memo_put(key, cached)
        rest = self._rest_transmission_state(wave_rest, zgrid, fws)
        if cached is not None and cached.shape == (len(zgrid), n_filters):
            return IGMSEDComponentState(
                name=self.name,
                band_zgrid=jnp.asarray(zgrid),
                band_table=jnp.asarray(cached),
                **rest,
            )

        igm_model = self.config.igm_model

        def _band_row(z, wave):
            trans = mean_igm_node_transmission(wave, z, igm_model)
            # The IGM transmission carries no Lyman-limit step: ordinary quadrature.
            return project_bands(trans, wave, bands.replace(lyc_gate=False), z)

        # One jitted program over the whole z grid: the eager per-z loop paid
        # hundreds of op-by-op dispatches per redshift (#2769).
        band_table = vmap_chunked(_band_row, shared=wave_rest)(jnp.asarray(zgrid))
        _subband_cache.memo_put(key, np.asarray(band_table))
        _subband_cache.store(key, np.asarray(band_table))
        return IGMSEDComponentState(
            name=self.name,
            band_zgrid=jnp.asarray(zgrid),
            band_table=band_table,
            **rest,
        )

    def _rest_transmission_state(self, wave_rest, zgrid, filter_waves) -> dict:
        r"""Tabulate :math:`T` on the absorbed end of the rest grid, for :meth:`apply`.

        ``igm_phot_factor`` averages :math:`T` alone over each band; the LUT
        projector weights this table by each non-stellar component's own
        spectrum instead (``predict_via_precomp``). Only the blue end is stored:
        :math:`T = 1` redward of Ly-alpha at every redshift, so the bound comes
        from the transmission itself at the highest node rather than from a
        hardcoded wavelength. Content-cached beside the node table.

        Returns ``{}`` (nothing published) when no filter's support reaches an
        absorbed wavelength anywhere in the redshift range: the projector then
        has nothing to weight, and a low-redshift model pays nothing at runtime.
        """
        import numpy as np

        from tengri.components.igm import _subband_cache

        wave = np.asarray(wave_rest, dtype=np.float64)
        zs = np.asarray(zgrid, dtype=np.float64)
        z_hi = float(zs.max())
        t_hi = np.asarray(
            igm_absorption(
                jnp.asarray(wave * (1.0 + z_hi)),
                z_hi,
                igm_patchy=False,
                igm_model=self.config.igm_model,
                use_dla=False,
            )
        )
        absorbed = np.nonzero(t_hi < 1.0)[0]
        if absorbed.size == 0:
            return {}
        # Through the second unabsorbed node. The first one carries part of the cell that
        # holds the Ly-alpha step (``edge_node_transmission``), and the band integral
        # interpolates linearly between nodes, so the segment beyond it has T < 1 too.
        n_blue = int(min(absorbed[-1] + 3, wave.size))
        bound_obs = wave[n_blue - 1] * (1.0 + z_hi)
        reach = [i for i, fw in enumerate(filter_waves) if float(np.min(fw)) < bound_obs]
        if not reach:
            return {}

        blue = wave[:n_blue]
        key = _subband_cache.cache_key(blue, zs, self.config.igm_model)
        table = _subband_cache.memo_get(key)
        if table is None:
            table = _subband_cache.load(key, prefix="igm_rest", expected_shape=(zs.size, n_blue))
        if table is None or table.shape != (zs.size, n_blue):
            igm_model = self.config.igm_model

            def _blue_row(z, blue_waves):
                return mean_igm_node_transmission(blue_waves, z, igm_model)

            table = np.asarray(vmap_chunked(_blue_row, shared=jnp.asarray(blue))(jnp.asarray(zs)))
            _subband_cache.store(key, table, prefix="igm_rest")
        _subband_cache.memo_put(key, table)
        return {
            "rest_n_wave": int(wave.size),
            "rest_n_blue": n_blue,
            "rest_table": jnp.asarray(table),
            "reach_filters": jnp.asarray(reach, dtype=jnp.int32),
        }

    def precompute_spec_factors(
        self,
        wave_rest: jnp.ndarray,
        spec_lattice: tuple[float, int] | None,
        redshift_spec: Mapping[str, Any] | None = None,
    ) -> IGMSEDComponentState:
        r"""Tabulate the IGM transmission on the spectrum lattice against redshift.

        The SpectrumPrecomp twin of :meth:`precompute_band_factors`. Each row is the mean
        over every lattice cell of the rest-grid curve
        :math:`T(\lambda_{\rm rest}(1+z), z)`, the factor the exact projection applies on
        the same lattice (:func:`tengri.observation.spectrum.lattice_cell_transmission`).
        The lattice is in the rest frame, where the Lyman edges do not move with
        redshift, so the rows interpolate smoothly in :math:`z`.

        Parameters
        ----------
        wave_rest : array_like, shape (n_wave,)
            Rest-frame model wavelength grid [Angstrom].
        spec_lattice : tuple of (float, int) or None
            Static ln-lambda lattice ``(origin, n_cells)`` of the spectrum table.
        redshift_spec : mapping or None
            ``{'mode': 'fixed', 'value': z}`` or ``{'mode': 'free', ...}``.

        Returns
        -------
        IGMSEDComponentState
            Carrying ``spec_zgrid`` / ``spec_table``, shape (n_z, n_cells).

        Notes
        -----
        **JIT-compatible**: build-time only. Patchy reionization and DLAs read
        free parameters, so the full factor is not a function of redshift alone;
        those keep the full-grid curve, averaged over the cells per draw.
        """
        import numpy as np

        from tengri.observation.spectrum import lattice_cell_transmission

        if self.config.reads_free_parameters:
            return IGMSEDComponentState(name=self.name)
        if wave_rest is None or spec_lattice is None:
            return IGMSEDComponentState(name=self.name)
        spec = dict(redshift_spec or {"mode": "fixed", "value": 0.0})
        if spec.get("mode") == "free":
            zgrid = np.linspace(
                float(spec.get("z_min", 0.001)),
                float(spec.get("z_max", 3.0)),
                _igm_n_z(int(spec.get("n_z", 100))),
            )
        else:
            zgrid = np.asarray([float(spec.get("value", 0.0))])
        wave_rest = jnp.asarray(wave_rest)
        origin, n_cells = float(spec_lattice[0]), int(spec_lattice[1])
        igm_model = self.config.igm_model

        def _spec_row(z, wave_rest):
            trans = igm_absorption(
                wave_rest * (1.0 + z),
                z,
                igm_patchy=False,
                igm_model=igm_model,
                use_dla=False,
            )
            return lattice_cell_transmission(wave_rest, trans, origin, n_cells)

        # One jitted program over the whole z grid, not one eager call per z
        # (#2769), as in precompute_band_factors.
        spec_table = vmap_chunked(_spec_row, shared=wave_rest)(jnp.asarray(zgrid))
        return IGMSEDComponentState(
            name=self.name,
            spec_zgrid=jnp.asarray(zgrid),
            spec_table=spec_table,
        )

    def subband_node_transmission(
        self,
        subband_waves_rest: Any,
        z_grid: Any,
    ) -> Any | None:
        r"""Evaluate the IGM transmission at the sub-band quadrature nodes.

        The photometry LUT integrates each filter as a K-point sub-band
        quadrature (#1122), and :meth:`precompute_band_factors` averages
        :math:`T` *alone* over the bandpass: forming
        :math:`\langle S \rangle \langle T \rangle` where the flux needs
        :math:`\langle S T \rangle`. Across GALEX FUV at :math:`z \approx 0.8`
        the transmission runs from ~1 to ~0 *inside* the band, so that
        covariance term reaches −9.5 %. Evaluating :math:`T` at the same nodes
        the dust screen uses folds it into one contraction:

        .. math::

            F_b = \sum_a \sum_k \Phi[a, b, k]\;
                  A_{\rm dust}(\lambda^*[a, b, k])\;
                  T_{\rm IGM}(\lambda^*[a, b, k])

        where :math:`\lambda^*` is the sub-band's flux-weighted centroid [Å].

        The nodes are supplied **metallicity-resolved**, before the SSP grid is
        contracted. That is not incidental: the node published at runtime is a
        metallicity-weighted average whose weights move with the free parameter
        ``met_logzsol``, so :math:`T` at "the node" is a function of
        :math:`(z, Z)`: not of :math:`z` alone. Across the SSP metallicity grid
        the node shifts by up to 68 % of a sub-band width and :math:`T` there by
        up to 1.3 % in GALEX FUV. Evaluating on the met axis and folding *before*
        the contraction is exact, and costs nothing at runtime: the product is a
        build-time constant of the same shape as the tensor it multiplies.

        Parameters
        ----------
        subband_waves_rest : array_like
            Rest-frame quadrature nodes [Angstrom], shape
            ``(n_met, n_age, n_filters, n_subbands)`` for a fixed-redshift model
            or ``(n_z, n_met, n_age, n_filters, n_subbands)`` for the free-z
            z-table.
        z_grid : array_like
            The redshift(s) the nodes were tabulated at; a single value for a
            fixed-redshift model, else the z-table's own grid, whose length must
            match the leading axis of ``subband_waves_rest``.

        Returns
        -------
        ndarray or None
            The mean-IGM transmission :math:`T_{\rm mean}` at each node,
            dimensionless, same shape as ``subband_waves_rest``. ``None`` when the
            nodes or the redshifts are missing or their shapes disagree.

        Notes
        -----
        **JIT-compatible**: build-time only; call outside any trace.

        Only the part of :math:`T` that is a function of :math:`(\lambda, z)`
        alone is tabulated (:func:`~tengri.components.igm.igm.igm_mean_transmission`).
        Patchy reionization and DLAs read free parameters (``igm_x_HI``,
        ``igm_bubble_mpc``, ``dla_log_n_hi``, …); their factor
        (:func:`~tengri.components.igm.igm.igm_parametric_factor`) is multiplied
        in at every call by :meth:`_fold_transmission_into_subbands`, so a live
        transmission is never frozen here.
        """
        import numpy as np

        if subband_waves_rest is None or z_grid is None:
            return None

        waves = np.asarray(subband_waves_rest)
        zs = np.atleast_1d(np.asarray(z_grid, dtype=float))

        if zs.shape[0] == 1 and waves.ndim == 4:
            # Fixed redshift: one constant, no z axis.
            z = float(zs[0])
            trans = igm_mean_transmission(
                jnp.asarray(waves.reshape(-1) * (1.0 + z)),
                z,
                igm_patchy=self.config.igm_patchy,
                igm_model=self.config.igm_model,
            )
            return jnp.asarray(trans).reshape(waves.shape)

        if waves.ndim != 5 or waves.shape[0] != zs.shape[0]:
            # Shapes disagree with the z-table contract: refuse rather than
            # broadcast something plausible into the forward model.
            return None

        # The loop below is one `igm_absorption` call per redshift and is a
        # build-time constant, so it is re-paid on every `SEDModel.build`;
        # ~9 s on a free-redshift model, three identical builds in one process
        # each paying in full (#1453). Cache it on content, the way the
        # photometry z-table computed in the same call already is.
        from tengri.components.igm import _subband_cache

        key = _subband_cache.cache_key(
            waves,
            zs,
            self.config.igm_model,
            igm_patchy=self.config.igm_patchy,
            use_dla=self.config.use_dla,
        )
        cached = _subband_cache.memo_get(key)
        if cached is None:
            cached = _subband_cache.load(key, expected_shape=tuple(waves.shape))
            if cached is not None:
                _subband_cache.memo_put(key, cached)
        if cached is not None and cached.shape == waves.shape:
            return jnp.asarray(cached)

        igm_model = self.config.igm_model
        igm_patchy = self.config.igm_patchy

        def _node_row(nodes, z):
            # Per-redshift slice of the z-table: `nodes` is one (n_met, n_age,
            # n_filters, n_subbands) block, `z` its redshift.
            trans = igm_mean_transmission(
                nodes.reshape(-1) * (1.0 + z),
                z,
                igm_patchy=igm_patchy,
                igm_model=igm_model,
            )
            return trans.reshape(nodes.shape)

        # One jitted program over the whole z-table, not one eager call per z (#2769).
        table = np.asarray(jax.jit(jax.vmap(_node_row))(jnp.asarray(waves), jnp.asarray(zs)))
        _subband_cache.memo_put(key, table)
        _subband_cache.store(key, table)
        return jnp.asarray(table)

    def _interp_table(self, z, zgrid, table):
        """Interpolate a (n_z, n_col) table at ``z``; exact for a single node."""
        if zgrid.shape[0] == 1:  # fixed-redshift model: no interpolation at all
            return table[0]
        return jax.vmap(lambda col: jnp.interp(z, zgrid, col), in_axes=1, out_axes=0)(table)

    def _band_factor(self, z: jnp.ndarray) -> jnp.ndarray | None:
        """Interpolate the precomputed per-filter band factors at ``z``."""
        if self._state is None or self._state.band_table is None:
            return None
        return self._interp_table(z, self._state.band_zgrid, self._state.band_table)

    def _rest_transmission(self, z: jnp.ndarray, wave: jnp.ndarray) -> jnp.ndarray | None:
        """``T`` on the rest grid at ``z`` from the build-time table, ones redward."""
        st = self._state
        if st is None or st.rest_table is None:
            return None
        if wave.shape[0] != st.rest_n_wave:
            # The table was built on the model's own rest grid; a different grid
            # here is a build/runtime mismatch, and falling back to <T>_b would
            # hide it as a quiet accuracy loss.
            raise ValueError(
                f"IGM rest-grid table was built on {st.rest_n_wave} wavelengths but the "
                f"forward state carries {wave.shape[0]}; rebuild the model."
            )
        blue = self._interp_table(z, st.band_zgrid, st.rest_table)
        return jnp.concatenate([blue, jnp.ones(st.rest_n_wave - st.rest_n_blue, blue.dtype)])

    def _spec_factor(self, z: jnp.ndarray) -> jnp.ndarray | None:
        """Interpolate the precomputed per-pixel transmission at ``z``."""
        if self._state is None or self._state.spec_table is None:
            return None
        return self._interp_table(z, self._state.spec_zgrid, self._state.spec_table)

    def apply(
        self,
        state: ForwardState,
        params: Mapping[str, jnp.ndarray],
        ssp_data: Any | None = None,
        template_data: Any | None = None,
        ztable_data: Any | None = None,
    ) -> ForwardState:
        r"""Multiply ``state.sed_observed`` by the Inoue+2014 transmission.

        Parameters
        ----------
        state : ForwardState
            Must carry rest-frame ``wave`` (Å). If ``sed_observed`` is
            ``None`` this returns ``state`` unchanged.
        params : mapping
            Receives ``igm_*`` keys plus the bare ``redshift`` from the
            allowlist.

        Returns
        -------
        ForwardState
            New state with ``sed_observed *= T_IGM(λ_obs, z)``.

        Notes
        -----
        Observed-frame wavelength is :math:`\lambda_{\rm obs} = (1 + z)\,\lambda_{\rm rest}`.
        The transmission curve from Inoue+2014 takes observed-frame Å.
        """
        if state.sed_observed is None:
            return state

        z = jnp.asarray(params["redshift"])
        wave_obs = state.wave * (1.0 + z)

        # Single flat dispatch honoring the configured mean-IGM model and DLA
        # (was hardcoded to Inoue with no DLA, so the observed-frame
        # photometry/spectroscopy projection silently ignored both: #932).
        T = igm_absorption_for_component(self, params, wave_obs, z)

        # The LUT photometry path consumes ``igm_phot_factor`` (n_filters,) rather
        # than band-averaging ``T`` (n_wave,) at runtime. Publishing the precomputed
        # factor leaves the full-grid curve (and the SED it multiplies) as dead
        # code, which is what XLA must be able to eliminate for WavePrecomp to be
        # fast at all (#932 regressed this: 108 us -> 1764 us).
        band_factor = self._band_factor(z)
        spec_factor = self._spec_factor(z)
        derived = state.derived.with_(
            igm_transmission=T,
            igm_band_transmission=edge_node_transmission(
                T,
                state.wave,
                lambda wave: igm_absorption_for_component(self, params, wave * (1.0 + z), z),
            ),
        )
        derived = derived.with_(**self._line_transmissions(derived, params, z))
        if band_factor is not None:
            derived = derived.with_(igm_phot_factor=band_factor)
        if spec_factor is not None:
            derived = derived.with_(igm_spec_factor=spec_factor)
        rest_t = self._rest_transmission(z, state.wave)
        if rest_t is not None:
            derived = derived.with_(
                igm_rest_transmission_precomp=rest_t,
                igm_reach_filters_precomp=self._state.reach_filters,
            )
        derived = self._fold_transmission_into_subbands(derived, params, z, state.wave)

        return state.with_(sed_observed=state.sed_observed * T, derived=derived)

    def _line_transmissions(self, derived, params, z) -> dict:
        """Profile-averaged transmission at the rendered lines the emitters published (#4255).

        The exact band projection reads each line through the IGM at the line, not through the
        node-grid curve: Lyman alpha sits on the step of the mean-IGM curve, which a rest grid
        nodes ~30 A apart cannot resolve. Returns an empty dict when no line was published.
        """
        out = {}
        for waves_key, sigma_key, out_key in (
            ("line_band_waves", "line_sigma_kms", "line_igm_transmission"),
            ("shock_line_band_waves", "shock_line_sigma_kms", "shock_line_igm_transmission"),
            (
                "nebular_line_phot_band_waves",
                "nebular_line_phot_sigma_kms",
                "nebular_line_phot_igm_transmission",
            ),
            (
                "nebular_uv_line_waves",
                "nebular_uv_line_sigma_kms",
                "nebular_uv_line_igm_transmission",
            ),
        ):
            waves, sigma = derived.get(waves_key), derived.get(sigma_key)
            if waves is not None and sigma is not None:
                out[out_key] = igm_line_transmission(self, params, waves, sigma, z)
        return out

    def _fold_transmission_into_subbands(self, derived, params, z, wave):
        r"""Fold the parameter-dependent IGM factor at the photometry sub-band nodes (#1149).

        The WavePrecomp photometry path integrates the stellar continuum as a
        K-point sub-band quadrature (#1122) and consumes
        ``stellar_phot_lnu_per_age_subband_igm_precomp``: the same tensor with
        :math:`T` folded in at each node, so the projection captures
        :math:`\langle S T \rangle` rather than :math:`\langle S \rangle
        \langle T \rangle`. The mean-IGM part of :math:`T` is folded at build
        time on the metallicity axis, before the SSP grid is contracted
        (``tengri.forward.sed_model._fold_igm_into_subbands``), which is exact.

        Patchy reionization and DLAs multiply that mean part by a factor that
        reads free parameters (:func:`~tengri.components.igm.igm.igm_parametric_factor`).
        Here that factor is averaged over each sub-band on **every call**, weighted
        by the filter, the mean IGM and each age's own spectrum
        (:func:`~tengri.components.igm.parametric_fold.subband_factor_mean`), and
        multiplied into the folded tensor: next to Lyman-alpha it varies too much
        inside one sub-band for its value at a single node. At ``igm_x_HI = 0``
        with no DLA the factor is exactly 1 and the photometry equals the mean IGM's.

        When no build-time fold exists (the stellar state published sub-band
        tensors without one), the whole :math:`T` is folded at the contracted
        nodes instead.

        No-op for a mean-IGM model with its build-time fold, and on the exact
        path, which publishes no sub-band tensors.

        Notes
        -----
        **JIT-compatible**: yes, pure array ops on published derived tensors.
        """
        parametric = self.config.reads_free_parameters
        folded = derived.get("stellar_phot_lnu_per_age_subband_igm_precomp")
        if folded is not None and not parametric:
            return derived  # the build-time fold is the whole transmission
        node_waves = derived.get("stellar_subband_waves_rest_precomp")
        if node_waves is None:
            return derived  # exact path publishes no sub-band tensors
        wave_obs = node_waves.reshape(-1) * (1.0 + z)
        if folded is not None:
            kwargs = _igm_kwargs(self, params)
            igm_nodes = derived.get("stellar_subband_waves_rest_igm_precomp", node_waves)
            factor = igm_parametric_factor(igm_nodes.reshape(-1) * (1.0 + z), z, **kwargs)
            factor = factor.reshape(node_waves.shape)
            spectra = derived.get("lnu_age")
            geometry = None if self._state is None else self._state.subbands
            if spectra is not None and geometry is not None:
                n = geometry.n_resolved

                def mean_part(w):
                    return igm_mean_transmission(
                        w * (1.0 + z),
                        z,
                        igm_patchy=self.config.igm_patchy,
                        igm_model=self.config.igm_model,
                    )

                def whole(w):
                    return mean_part(w) * igm_parametric_factor(w * (1.0 + z), z, **kwargs)

                blue = wave[:n]
                mean_nodes = edge_node_transmission(mean_part(blue), blue, mean_part)
                whole_nodes = edge_node_transmission(whole(blue), blue, whole)
                lit = mean_nodes > 0.0
                factor = subband_factor_mean(
                    geometry,
                    z,
                    blue,
                    spectra[:, :n],
                    mean_nodes,
                    jnp.where(lit, whole_nodes / jnp.where(lit, mean_nodes, 1.0), 0.0),
                    factor,
                )
            return derived.with_(stellar_phot_lnu_per_age_subband_igm_precomp=folded * factor)
        sub_per_age = derived.get("stellar_phot_lnu_per_age_subband_precomp")
        if sub_per_age is None:
            return derived
        t_nodes = igm_absorption_for_component(self, params, wave_obs, z).reshape(node_waves.shape)
        return derived.with_(stellar_phot_lnu_per_age_subband_igm_precomp=sub_per_age * t_nodes)


def igm_absorption_for_component(
    component: IGMSEDComponent,
    params: Mapping[str, jnp.ndarray],
    wave_obs: jnp.ndarray,
    z: jnp.ndarray,
) -> jnp.ndarray:
    r"""Evaluate :func:`igm_absorption` with one ``IGMSEDComponent``'s knobs.

    Factors the exact parameter list :meth:`IGMSEDComponent.apply` builds
    (mean-IGM model + patchy/DLA modifiers) so a consumer outside the
    continuum path -- :meth:`SEDModel.predict_line_fluxes` /
    :meth:`SEDModel.measure_line_fluxes` profile-averaging the transmission
    across an emission line (#2520) -- dispatches through the identical seam
    rather than re-deriving a parallel copy that could drift from it.

    Parameters
    ----------
    component : IGMSEDComponent
        The model's IGM component (its ``config`` supplies the static
        ``igm_model`` / ``igm_patchy`` / ``use_dla`` structural choice).
    params : mapping
        Evaluation parameters; reads the same ``igm_*`` / ``dla_*`` keys
        :meth:`IGMSEDComponent.apply` reads, with the same defaults.
    wave_obs : ndarray, shape (...,)
        Observed-frame wavelength(s) [Angstrom].
    z : ndarray, shape ()
        Source redshift.

    Returns
    -------
    ndarray, shape (...,)
        Transmission fraction [dimensionless, 0-1], matching ``wave_obs``'s
        shape.

    Notes
    -----
    **JIT-compatible**: yes -- identical contract to :func:`igm_absorption`.
    """
    return igm_absorption(wave_obs, z, **_igm_kwargs(component, params))


#: Lines per call that get the Gaussian-stencil average: the shortest-wavelength ones, the
#: only lines a Lyman-series step of the IGM curve can fall on. Every other line reads the
#: curve at its center, which is smooth there.
_STENCIL_LINES = 12
_STENCIL_POINTS = 2001
_STENCIL_SIGMA = 3.0


def igm_line_transmission(
    component: IGMSEDComponent,
    params: Mapping[str, jnp.ndarray],
    waves_rest: jnp.ndarray,
    sigma_kms: jnp.ndarray,
    z: jnp.ndarray,
) -> jnp.ndarray:
    r"""IGM transmission averaged over each line's Gaussian profile.

    The curve is read at the line center, and for the ``_STENCIL_LINES`` shortest-wavelength
    lines it is averaged over :math:`\pm 3\sigma` in 2001 points (trapezoid, Gaussian
    weight): the mean-IGM curve steps at Lyman alpha, where a center read is a discontinuous
    function of redshift. The same stencil as ``SEDModel._line_igm_transmission``.

    Parameters
    ----------
    component : IGMSEDComponent
        The model's IGM component.
    params : mapping
        Evaluation parameters, as :func:`igm_absorption_for_component` reads them.
    waves_rest : ndarray, shape (n_lines,)
        Rendered rest-frame line centers [Angstrom].
    sigma_kms : ndarray, shape (n_lines,)
        Line velocity dispersion [km/s].
    z : ndarray, shape ()
        Source redshift.

    Returns
    -------
    ndarray, shape (n_lines,)
        Transmission [dimensionless, 0-1].

    Notes
    -----
    **JIT/grad/vmap-safe.**
    """
    from tengri.utils.physics_constants import C_KM_S

    waves_rest = jnp.asarray(waves_rest)
    obs = waves_rest * (1.0 + z)
    center = igm_absorption_for_component(component, params, obs, z)
    k = min(_STENCIL_LINES, waves_rest.shape[0])
    short = jnp.argsort(waves_rest)[:k]
    offsets = jnp.linspace(-_STENCIL_SIGMA, _STENCIL_SIGMA, _STENCIL_POINTS)
    sigma_obs = jnp.asarray(sigma_kms)[short] / C_KM_S * obs[short]
    stencil = obs[short][:, None] + offsets[None, :] * sigma_obs[:, None]
    grid = igm_absorption_for_component(component, params, stencil.reshape(-1), z)
    profile = jnp.exp(-0.5 * offsets**2)
    averaged = jnp.trapezoid(grid.reshape(stencil.shape) * profile[None, :], offsets, axis=1)
    averaged = averaged / jnp.trapezoid(profile, offsets)
    return center.at[short].set(averaged)


def _igm_kwargs(component: IGMSEDComponent, params: Mapping[str, jnp.ndarray]) -> dict:
    """The structural flags and absorber parameters :func:`igm_absorption` takes.

    The keys of an active branch are indexed, so a missing one raises. A default here
    hid that no ``dla_*`` value reached this component.
    """
    names: tuple[str, ...] = ()
    if component.config.igm_patchy:
        names += ("igm_x_HI", "igm_bubble_mpc")
    if component.config.igm_cgm_logistic:
        names += ("igm_z_mid", "igm_dz", "igm_log_nhi")
    if component.config.use_dla:
        names += ("dla_z", "dla_log_n_hi", "dla_temp", "dla_b_turb")
    return {
        "igm_patchy": component.config.igm_patchy,
        "igm_model": component.config.igm_model,
        "igm_cgm_logistic": component.config.igm_cgm_logistic,
        "use_dla": component.config.use_dla,
        **{name: params[name] for name in names},
    }


# Register in the unified component dispatch table so build_components resolves
# the IGM component via _resolve_registry_component (single dispatch, #845)
# instead of importing the class directly.
from tengri.components.sed_model_component import _REGISTRY

_REGISTRY["igm"] = IGMSEDComponent

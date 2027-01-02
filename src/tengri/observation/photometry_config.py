# SPDX-License-Identifier: BSD-3-Clause
"""Photometric observation configuration.

Wraps filter transmission curves into a frozen, immutable container
with convenient factory methods for common filter sets.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence

import jax.numpy as jnp

from tengri._cache_keys import KeyPolicy, content, derive_key, exclude
from tengri.observation.photometry import FilterCurve
from tengri.observation.zero_points import ZeroPoints, check_zero_points
from tengri.utils.filter_convention import FilterConvention


@dataclasses.dataclass(frozen=True)
class Photometry:
    """Photometric observation configuration, filter set, not the fluxes.

    This class holds *which bands* the model should evaluate.  Measured
    fluxes and uncertainties are passed separately to
    :class:`tengri.Fitter` (``data=`` and ``noise=``).

    Don't call ``Photometry(...)`` directly, use the factory:

        >>> phot = tengri.Photometry.from_names(["sdss_g", "sdss_r", "sdss_i"])

    or browse the bundled set:

        >>> bandset = tengri.list_filters(survey="SDSS").names()
        >>> phot = tengri.Photometry.from_names(bandset)

    Then the full fit pattern::

        obs = tengri.Observation(photometry=phot)
        sed = tengri.SEDModel.build(
            ssp_data=ssp_data,
            observation=obs,
            sfh={"type": "dpl", "all_params": tengri.FREE},
            redshift=tengri.Fixed(0.1),
        )
        forward = tengri.ForwardModel.build(sed=sed, observation=obs)

        # Your measured fluxes and sigmas go in here, not into Photometry.
        posterior = forward.fit(measured_fluxes, measured_errors, method="mcmc_nuts")

    Parameters
    ----------
    filters : tuple of FilterCurve
        Filter transmission curves.
    names : tuple of str
        Human-readable filter names (e.g. ``("sdss_r", "sdss_i")``).
    calibration : ZeroPoints or None, optional
        Fractional zero-point error of each band, sampled or marginalized
        (:class:`~tengri.ZeroPoints`). Default None: the zero points are exact. Filters
        passed at prediction time (``filters=[...]``) carry no zero-point error.

    Returns
    -------
    Photometry
        Photometry instance with derived fields populated.

    Attributes
    ----------
    filters : tuple[FilterCurve, ...]
        Filter transmission curves.
    names : tuple[str, ...]
        Human-readable filter names.
    filter_waves : tuple[ndarray, ...]
        Wavelength arrays for each filter [Angstrom].
    filter_trans : tuple[ndarray, ...]
        Transmission curves for each filter [dimensionless].
    n_filters : int
        Number of filters.

    Notes
    -----
    A frozen dataclass that encapsulates filter metadata and transmission
    curves. Provides factory methods (from_names, from_filter_set) for
    convenient construction. The derived fields (filter_waves,
    filter_trans, n_filters) are set at initialization.

    Examples
    --------
    >>> from tengri import Photometry
    >>> phot = Photometry.from_names(["sdss_r", "sdss_i"])
    >>> phot.n_filters
    2

    """

    filters: tuple[FilterCurve, ...] = dataclasses.field(hash=False)
    names: tuple[str, ...] = ()

    # Photometric filter-convolution convention (ADR-0017). ``bessell``
    # (default, photon-counting 1/lambda; matches DSPS/FSPS) or ``energy``
    # (1/lambda^2; matches CIGALE). Flows into the exact predict path.
    convention: FilterConvention = FilterConvention.BESSELL

    calibration: ZeroPoints | None = None

    # Derived fields, set in __post_init__
    filter_waves: tuple[jnp.ndarray, ...] = dataclasses.field(default=(), hash=False, repr=False)
    filter_trans: tuple[jnp.ndarray, ...] = dataclasses.field(default=(), hash=False, repr=False)
    n_filters: int = 0

    # Precomputed padded arrays for the batched, JIT-friendly projection
    # path. n_filters axis is padded to FILTER_COUNT_BUCKETS so different
    # Photometry instances with similar counts share an XLA cache key.
    _fw_padded: jnp.ndarray | None = dataclasses.field(default=None, hash=False, repr=False)
    _ft_padded: jnp.ndarray | None = dataclasses.field(default=None, hash=False, repr=False)
    _n_valid: jnp.ndarray | None = dataclasses.field(default=None, hash=False, repr=False)

    def __post_init__(self):
        if len(self.filters) == 0:
            raise ValueError("Photometry requires at least one filter.")

        self._reject_non_filter_curves()

        # Normalize a string convention (e.g. "energy") to the enum so the
        # JIT static-argument cache key is stable.
        if not isinstance(self.convention, FilterConvention):
            object.__setattr__(self, "convention", FilterConvention(self.convention))

        # Derive names from FilterCurve.name if not provided
        if not self.names:
            object.__setattr__(
                self,
                "names",
                tuple(f.name for f in self.filters),
            )

        # Materialize wave/trans arrays for direct NumPy-level access
        object.__setattr__(
            self,
            "filter_waves",
            tuple(f.wave for f in self.filters),
        )
        object.__setattr__(
            self,
            "filter_trans",
            tuple(f.trans for f in self.filters),
        )
        object.__setattr__(self, "n_filters", len(self.filters))
        check_zero_points(self)

        # Padded arrays for the batched projection path. n_filters_real is
        # equal to n_filters (the unpadded count); padded-out rows contribute
        # zero via the integrand. Lazy-import to avoid a top-level cycle.
        from tengri.observation.photometry import pad_filters_to_bucket

        fw_p, ft_p, n_v, _ = pad_filters_to_bucket(self.filter_waves, self.filter_trans)
        object.__setattr__(self, "_fw_padded", fw_p)
        object.__setattr__(self, "_ft_padded", ft_p)
        object.__setattr__(self, "_n_valid", n_v)

    def _reject_non_filter_curves(self) -> None:
        """Refuse anything that is not a FilterCurve, naming the remedy (#1735).

        ``filters`` is the first positional parameter and ``list_filters()``
        hands out exactly the strings a new user then passes here, so
        ``Photometry(["sdss_g", ...])`` is the obvious first guess. Without this
        the strings were accepted, stored, and only failed partway through
        ``__post_init__`` with ``'str' object has no attribute 'name'``, a
        message naming neither filters, nor ``from_names``, nor what was
        expected.
        """
        from tengri.config.exceptions import ConfigError

        # A bare string is a sequence of characters, so it passes the length
        # check and then reports one failure per letter.
        if isinstance(self.filters, str):
            raise ConfigError(
                f"Photometry(filters=...) expects FilterCurve objects, got a bare "
                f"string {self.filters!r}. To build from filter names use "
                f'Photometry.from_names(["{self.filters}"]); '
                f"tengri.list_filters() lists the available names."
            )

        bad = [(i, f) for i, f in enumerate(self.filters) if not isinstance(f, FilterCurve)]
        if not bad:
            return

        index, value = bad[0]
        got = type(value).__name__
        if got == "str":
            names = ", ".join(repr(f) for f in self.filters if isinstance(f, str))
            raise ConfigError(
                f"Photometry(filters=...) expects FilterCurve objects, got str at "
                f"index {index} ({value!r}). To build from filter names use "
                f"Photometry.from_names([{names}]); "
                f"tengri.list_filters() lists the available names."
            )
        raise ConfigError(
            f"Photometry(filters=...) expects FilterCurve objects, got {got} at "
            f"index {index}. Build from filter names with "
            f'Photometry.from_names(["sdss_g", ...]), or pass FilterCurve '
            f"objects directly; tengri.list_filters() lists the available names."
        )

    @staticmethod
    def from_names(
        names: Sequence[str],
        cache_dir: str | None = None,
        convention: FilterConvention | str = FilterConvention.BESSELL,
        calibration: ZeroPoints | None = None,
    ) -> Photometry:
        """Create Photometry from filter registry short names.

        Parameters
        ----------
        names : sequence[str]
            Short names from ``FILTER_REGISTRY`` (e.g. ``"sdss_r"``,
            ``"jwst_f200w"``).
        cache_dir : str or None, optional
            Directory for cached SVO filter files. ``None`` (default) resolves
            through :func:`tengri.observation.filters.default_filter_cache_dir`,
            which is independent of the working directory.
        convention : FilterConvention or str, optional
            Filter-convolution convention: ``"bessell"`` (default,
            photon-counting 1/lambda; DSPS/FSPS) or ``"energy"`` (1/lambda^2;
            CIGALE). See :func:`tengri.list_filter_conventions`.
        calibration : ZeroPoints or None, optional
            Fractional zero-point error of each band. Default None.

        Returns
        -------
        Photometry
            Configured photometry with loaded filter transmission curves.
            Filters are validated against the global registry.

        Notes
        -----
        Loads filter transmission curves from the SVO filter service or
        local cache. Filter names are validated against the registry;
        unrecognized names raise a KeyError.

        Examples
        --------
        >>> phot = Photometry.from_names(["sdss_u", "sdss_g", "sdss_r"])
        >>> phot.n_filters
        3

        """
        from tengri.observation.filters import load_filter_set

        _waves, _trans, curves = load_filter_set(list(names), cache_dir=cache_dir)
        return Photometry(
            filters=tuple(curves),
            names=tuple(names),
            convention=convention,
            calibration=calibration,
        )

    @staticmethod
    def from_filter_set(
        filter_set: (
            tuple[list[jnp.ndarray], list[jnp.ndarray], list[FilterCurve]]
            | list[FilterCurve]
            | tuple
        ),
        convention: FilterConvention | str = FilterConvention.BESSELL,
        calibration: ZeroPoints | None = None,
    ) -> Photometry:
        """Create Photometry from existing filter data.

        Accepts the 3-tuple returned by ``load_filter_set()`` or a list
        of ``FilterCurve`` objects.

        Parameters
        ----------
        filter_set : tuple | list
            Either a 3-tuple ``(filter_waves, filter_trans, filter_curves)``
            from ``load_filter_set()``, or a list/tuple of ``FilterCurve``
            objects.
        convention : FilterConvention or str, optional
            Filter-convolution convention, as in :meth:`from_names`.
        calibration : ZeroPoints or None, optional
            Fractional zero-point error of each band. Default None.

        Returns
        -------
        Photometry
            Configured photometry with precomputed field (filter curves,
            wavelengths, transmissions, and filter count).

        Notes
        -----
        Flexible constructor that accepts pre-loaded filter data. Useful
        when filters are already loaded or constructed by external code.

        Examples
        --------
        >>> from tengri.observation.filters import load_filter_set
        >>> waves, trans, curves = load_filter_set(["sdss_r", "sdss_i"])
        >>> phot = Photometry.from_filter_set((waves, trans, curves))

        """
        if isinstance(filter_set, (list, tuple)):
            # 3-tuple from load_filter_set()
            if (
                len(filter_set) == 3
                and isinstance(filter_set[0], list)
                and isinstance(filter_set[2], list)
            ):
                curves = filter_set[2]
                return Photometry(
                    filters=tuple(curves), convention=convention, calibration=calibration
                )

            # List/tuple of FilterCurve
            if all(isinstance(f, FilterCurve) for f in filter_set):
                return Photometry(
                    filters=tuple(filter_set), convention=convention, calibration=calibration
                )

        raise TypeError(
            f"Expected 3-tuple from load_filter_set() or list of FilterCurve, "
            f"got {type(filter_set)}"
        )

    def cache_key(self) -> tuple:
        """Return a hashable cache key for this photometry configuration.

        Returns
        -------
        tuple
            Cache key derived from filters, names, convention and, when set, the
            zero-point calibration.

        Notes
        -----
        Derived fields (filter_waves, filter_trans, n_filters) are excluded as
        they are computed from filters.
        """
        tail = () if self.calibration is None else (("calibration", self.calibration),)
        return derive_key(self, _PHOTOMETRY_CACHE_KEY_POLICY, tail=tail)

    def summary(self) -> str:
        """Return a one-line summary of the photometry configuration.

        Returns
        -------
        str
            Filter count and comma-separated filter names.

        Notes
        -----
        Provides concise string representation for logging and diagnostics.

        """
        return f"{self.n_filters} filters: {', '.join(self.names)}"


_PHOTOMETRY_CACHE_KEY_POLICY: KeyPolicy = {
    "filters": content("filter transmission curves define the bandpasses"),
    "names": content("filter names identify the bandpass set"),
    "convention": content("photon-counting vs energy convention changes the integral"),
    "calibration": exclude("keyed through the tail of cache_key(), only when set"),
    "filter_waves": exclude("derived from filters in __post_init__"),
    "filter_trans": exclude("derived from filters in __post_init__"),
    "n_filters": exclude("derived from filters in __post_init__"),
    "_fw_padded": exclude("derived from filters in __post_init__"),
    "_ft_padded": exclude("derived from filters in __post_init__"),
    "_n_valid": exclude("derived from filters in __post_init__"),
}


def resolve_runtime_photometry(filters, build_time=None):
    r"""Build a :class:`Photometry` from user-supplied filters at predict time.

    The single normalizer behind every ``filters=[...]`` argument on the public
    surface, :meth:`Prediction.photometry`, :meth:`Prediction.magnitudes`, and
    :meth:`Posterior.observables`. They shared a concept and not an
    implementation, so ``filters=`` meant *filter names* on one and *a Photometry
    object* on the other (#1129); routing them all through here is what keeps the
    two spellings from drifting again.

    Parameters
    ----------
    filters : sequence of str or FilterCurve, or Photometry
        Filter names (``["jwst_f356w", ...]``), filter curves, or an
        already-built :class:`Photometry` (returned unchanged).
    build_time : Photometry or None, optional
        The model's build-time photometry. Its **convention** is inherited.

    Returns
    -------
    Photometry
        Ready for the exact projector.

    Notes
    -----
    The convention (Bessell photon-counting vs energy, ADR-0017) belongs to the
    filter *integral*, not to the filter. ``Photometry.from_names`` defaults to
    Bessell, so resolving runtime filters without the model's own convention
    silently answers a different question than the model's own photometry does:
    the same filters, two numbers, ~0.5% apart on an energy-convention model.
    Inheriting it is therefore a correctness requirement, not a convenience.
    """
    if isinstance(filters, Photometry):
        return filters

    convention = build_time.convention if build_time is not None else FilterConvention.BESSELL
    names = [f if isinstance(f, str) else f.name for f in filters]
    return Photometry.from_names(names, convention=convention)

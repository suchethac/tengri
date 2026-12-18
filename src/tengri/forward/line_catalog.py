# SPDX-License-Identifier: BSD-3-Clause
"""One emission-line list from the nebular backend and every component that owns lines.

A component that publishes lines of its own (a molecular component, for example) is a
*line contributor*. It declares two methods and one flag::

    class MyLines(LineContributor, SEDModelComponent):
        line_catalog_needs_state = False

        def line_catalog_waves(self) -> np.ndarray:
            '''Static vacuum wavelengths [Angstrom], concrete at build time.'''

        def line_catalog_log_lums(self, params, state=None, *, redden=True):
            '''log10(L / [erg/s]), after the component's own extinction if ``redden``.'''

:meth:`~tengri.SEDModel.predict_line_fluxes` joins the contributors' lines to the nebular
catalog through :func:`join_line_catalog`, so a contributor needs no edit in ``sed_model.py``
to reach line fluxes, line ratios and ``pred.lines``. The contributor's lines never enter
the nebular catalog (``state.derived["line_waves"]`` has one publisher), never pass the
nebular dust screen and are not part of the published ``log_line_lums_attenuated``.
"""

from __future__ import annotations

from typing import ClassVar

import jax
import jax.numpy as jnp
import numpy as np

__all__ = [
    "DEFAULT_TOLERANCE_AA",
    "LineContributor",
    "contributor_only",
    "join_line_catalog",
    "line_contributors",
    "line_match_tolerance",
    "needs_state",
]

#: Match distance used for a contributor when the caller disabled the check
#: (``tolerance_aa=None``) [Angstrom]. Without it the nearest contributor line would be
#: added to every target however far away. The default of ``predict_line_fluxes``.
DEFAULT_TOLERANCE_AA: float = 5.0

#: Relative line-match tolerance: 30 km/s, which stays under 5 Angstrom for every wavelength
#: below 5 um, so optical matching is set by ``tolerance_aa`` alone.
LINE_MATCH_REL_TOL = 1.0e-4


def line_match_tolerance(targets_aa, tolerance_aa):
    """Per-target match tolerance [Angstrom]: ``max(tolerance_aa, 1e-4 * wavelength)``.

    Works on host arrays and on traced JAX arrays alike.
    """
    xp = jnp if isinstance(targets_aa, jax.Array) else np
    return xp.maximum(
        float(tolerance_aa), LINE_MATCH_REL_TOL * xp.asarray(targets_aa, dtype=float)
    )


#: Derived keys that every contributor adds into rather than overwrites: the summed
#: rest-frame line SED and its band and pixel tables.
_ACCUMULATED_KEYS = (
    "sed_line_contrib",
    "line_contrib_phot_lnu_precomp",
    "line_contrib_restband_lnu_precomp",
    "line_contrib_spec_lnu_precomp",
)


class LineContributor:
    """Mixin for a :class:`~tengri.SEDModelComponent` that owns emission lines.

    Put it before ``SEDModelComponent`` in the bases. It publishes under the shared
    ``line_contrib`` domain (``sed_line_contrib`` and the ``line_contrib_*_lnu_precomp``
    band tables), summed over the contributors in the chain, so two contributors never
    overwrite each other's light.

    Attributes
    ----------
    line_catalog_needs_state : bool
        True when :meth:`line_catalog_log_lums` reads the forward state. The nebular
        grid path then runs the forward instead of reconstructing lines without it.

    Notes
    -----
    **JIT-compatible**: :meth:`line_catalog_log_lums` must be pure JAX;
    :meth:`line_catalog_waves` is host-side NumPy.
    """

    line_catalog_needs_state: ClassVar[bool] = False
    publish_name: ClassVar[str] = "line_contrib"

    def line_catalog_waves(self) -> np.ndarray:
        """Rest-frame vacuum wavelengths of the component's lines.

        Returns
        -------
        ndarray, shape (n_lines,)
            Wavelengths [Angstrom], concrete at build time.
        """
        raise NotImplementedError(f"{type(self).__name__} must define line_catalog_waves")

    def line_catalog_log_lums(self, params, state=None, *, redden=True):
        """Line luminosities of the component.

        Parameters
        ----------
        params : mapping
            Complete parameter dict (Fixed values merged), prefixed names.
        state : ForwardState, optional
            The forward state; ``None`` when :attr:`line_catalog_needs_state` is False
            and no state was computed.
        redden : bool, optional
            Apply the component's own extinction. Default True.

        Returns
        -------
        ndarray, shape (n_lines,)
            ``log10(L / [erg/s])``, aligned with :meth:`line_catalog_waves`, ``-inf``
            for a dark line.
        """
        raise NotImplementedError(f"{type(self).__name__} must define line_catalog_log_lums")

    @staticmethod
    def _merge_published(derived, published):
        """Add the shared line-contributor keys to what an earlier contributor published."""
        from tengri.components.sed_model_component import SEDModelComponent

        summed = {
            k: derived[k] + v
            for k, v in published.items()
            if k in _ACCUMULATED_KEYS and k in derived
        }
        return SEDModelComponent._merge_published(derived, {**published, **summed})


def line_contributors(model) -> tuple:
    """The components of ``model``'s chain that own emission lines, in chain order.

    Parameters
    ----------
    model : SEDModel
        Model whose component chain is searched; built on first use.

    Returns
    -------
    tuple
        Components that define ``line_catalog_waves``.

    Notes
    -----
    **JIT-compatible**: host-side lookup of static structure.
    """
    chain = getattr(model, "_cached_component_chain", None)
    if chain is None:
        build = getattr(model, "_build_component_chain", None)
        if build is None:  # an object with no component chain has no contributors
            return ()
        chain = model._cached_component_chain = build()
    return tuple(c for c in chain if hasattr(c, "line_catalog_waves"))


def needs_state(contributors) -> bool:
    """Whether any contributor reads the forward state in ``line_catalog_log_lums``."""
    return any(getattr(c, "line_catalog_needs_state", False) for c in contributors)


def _nearest_within(waves, targets, tolerance_aa):
    """Index of each target's nearest line in ``waves`` and whether it is within tolerance."""
    if waves.size == 0:
        return np.zeros(targets.shape, dtype=int), np.zeros(targets.shape, dtype=bool)
    offsets = np.abs(waves[None, :] - targets[:, None])
    nearest = np.argmin(offsets, axis=1)
    hit = np.ones(targets.shape, dtype=bool)
    if tolerance_aa is not None:
        hit = offsets[np.arange(targets.size), nearest] <= line_match_tolerance(
            targets, tolerance_aa
        )
    return nearest, hit


def contributor_only(model, targets, tolerance_aa=DEFAULT_TOLERANCE_AA) -> np.ndarray:
    """Targets that a contributor owns: matched by a contributor, by no nebular line.

    Parameters
    ----------
    model : SEDModel
        Model whose nebular catalog and contributors are read.
    targets : array_like, shape (n_target,)
        Rest-frame vacuum wavelengths [Angstrom].
    tolerance_aa : float or None, optional
        Match distance [Angstrom]; ``None`` takes :data:`DEFAULT_TOLERANCE_AA`.

    Returns
    -------
    ndarray of bool, shape (n_target,)
        True where a contributor line is within ``tolerance_aa`` and no line of the
        nebular catalog is.

    Notes
    -----
    **JIT-compatible**: no, host-side NumPy.
    """
    from tengri.forward.properties import _published_line_wavelengths_static

    targets = np.asarray(targets, dtype=np.float64).reshape(-1)
    tolerance_aa = DEFAULT_TOLERANCE_AA if tolerance_aa is None else tolerance_aa
    owned = np.zeros(targets.shape, dtype=bool)
    for contributor in line_contributors(model):
        waves = np.asarray(contributor.line_catalog_waves(), dtype=np.float64)
        owned |= _nearest_within(waves, targets, tolerance_aa)[1]
    backend = model._nebular_backend
    nebular = None if backend is None else _published_line_wavelengths_static(model, backend)
    if nebular is not None:
        owned &= ~_nearest_within(np.asarray(nebular, dtype=np.float64), targets, tolerance_aa)[1]
    return owned


def join_line_catalog(
    contributors,
    waves,
    lums,
    params,
    state,
    *,
    log_domain,
    targets,
    tolerance_aa,
    redden,
):
    """Join the contributors' lines to the nebular catalog, in log space.

    With ``targets=None`` the result is the nebular lines followed by each contributor's
    lines. With targets, each target is matched within each catalog separately and the
    matches are added in log10 space, so two lines at one wavelength sum instead of one
    of them being the "nearest" and the other dropped.

    Parameters
    ----------
    contributors : sequence
        Line contributors, from :func:`line_contributors`.
    waves : ndarray, shape (n_nebular,)
        Concrete nebular catalog wavelengths [Angstrom]; empty when the model has none.
    lums : ndarray, shape (n_nebular,)
        Nebular line luminosities, after the nebular dust screen: ``log10(L / [erg/s])``
        when ``log_domain``, else ``L`` [erg/s].
    params : mapping
        Complete parameter dict, passed to the contributors.
    state : ForwardState or None
        Passed to the contributors.
    log_domain : bool
        Whether ``lums`` is a log10 catalog.
    targets : array_like, shape (n_target,) or None
        Rest-frame vacuum wavelengths [Angstrom] to evaluate.
    tolerance_aa : float or None
        Match distance [Angstrom]. ``None`` keeps the nearest nebular line whatever its
        distance, as :meth:`~tengri.SEDModel.predict_line_fluxes` does, and takes
        :data:`DEFAULT_TOLERANCE_AA` for the contributors.
    redden : bool
        Passed to the contributors: apply their own extinction.

    Returns
    -------
    waves : ndarray
        Wavelength of each returned line [Angstrom]: the catalogs' concatenation, or for
        a target the matched line (the nebular one when both catalogs match).
    log_lums : ndarray
        ``log10(L / [erg/s])`` of each returned line.

    Raises
    ------
    ValueError
        If a target matches no line of any catalog, or ``log_lums`` carries a per-age
        axis (a table build, which takes ``contributors=False``).

    Notes
    -----
    **JIT-compatible**: yes, also for traced ``targets`` (a fit's line wavelengths); the
    no-match ``ValueError`` is raised only for concrete targets.
    Contributor lines are not tabulated per Q_H: a table builder passes
    ``contributors=False``.
    """
    from tengri.utils.scale import log10_add, log10_magnitude

    log_lums = jnp.asarray(lums) if log_domain else log10_magnitude(jnp.asarray(lums))
    if jnp.ndim(log_lums) != 1:
        raise ValueError(
            "predict_line_fluxes: the per-age line catalog of a table build cannot be joined "
            "with line contributors; pass contributors=False."
        )
    sources = [(np.asarray(waves, dtype=np.float64), log_lums)]
    for contributor in contributors:
        sources.append(
            (
                np.asarray(contributor.line_catalog_waves(), dtype=np.float64),
                jnp.asarray(contributor.line_catalog_log_lums(params, state, redden=redden)),
            )
        )
    if targets is None:
        return (
            jnp.asarray(np.concatenate([w for w, _ in sources])),
            jnp.concatenate([jnp.atleast_1d(lum) for _, lum in sources]),
        )
    traced = any(isinstance(x, jax.core.Tracer) for x in jax.tree.leaves(targets))
    target_arr = jnp.asarray(targets).reshape(-1)
    contributor_tolerance = DEFAULT_TOLERANCE_AA if tolerance_aa is None else tolerance_aa
    total = jnp.full(target_arr.shape, -jnp.inf)
    matched_waves = target_arr
    found = jnp.zeros(target_arr.shape, dtype=bool)
    for i, (source_waves, source_lums) in enumerate(sources):
        if source_waves.size == 0:
            continue
        # Matched in JAX: a fit passes its line wavelengths as traced data.
        offsets = jnp.abs(jnp.asarray(source_waves)[None, :] - target_arr[:, None])
        index = jnp.argmin(offsets, axis=1)
        tol = tolerance_aa if i == 0 else contributor_tolerance
        hit = (
            jnp.ones(target_arr.shape, dtype=bool)
            if tol is None
            else jnp.min(offsets, axis=1) <= line_match_tolerance(target_arr, tol)
        )
        total = log10_add(total, jnp.where(hit, source_lums[index], -jnp.inf))
        matched_waves = jnp.where(~found & hit, jnp.asarray(source_waves)[index], matched_waves)
        found = found | hit
    if not traced and not bool(jnp.all(found)):
        targets = np.asarray(targets, dtype=np.float64).reshape(-1)
        found = np.asarray(found)
        every = np.concatenate([w for w, _ in sources])
        nearest = np.argmin(np.abs(every[None, :] - targets[:, None]), axis=1)
        misses = "\n".join(
            f"  target={targets[i]:.3f} Aa  closest={every[nearest[i]]:.3f} Aa  "
            f"delta={abs(every[nearest[i]] - targets[i]):.3f} Aa"
            for i in np.flatnonzero(~found)
        )
        raise ValueError(
            f"predict_line_fluxes: {int((~found).sum())} target line(s) have no match "
            f"within tolerance_aa={tolerance_aa} Aa in the nebular catalog or any line "
            f"contributor.\n{misses}\n"
            f"Pass tolerance_aa=None to disable, or pick a backend "
            f"that publishes the missing line(s)."
        )
    return matched_waves, total

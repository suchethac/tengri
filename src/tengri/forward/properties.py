# SPDX-License-Identifier: BSD-3-Clause
"""Property registry for computed derived quantities.

Provides a mechanism to declare, register, and query derived quantities
(properties) that are computed from the orchestrator :class:`ForwardState`.
Properties are grouped (e.g., ``"sfh"``, ``"sed"``) and each has a pure
function that reads from ``state.derived`` and returns a scalar.

Examples
--------
Define properties on a component::

    class StellarSEDComponent(SEDModelComponent):
        properties = {
            "stellar_mass": Property(
                units="Msun",
                group="sfh",
                doc="Total formed stellar mass.",
                fn=lambda state, params: 10 ** state.derived["log_mstar_formed"],
            ),
        }

Access properties on a model::

    model = SEDModel.build(...)
    props = model.predict_properties(params, names=("stellar_mass",))
    # or
    pred = model.predict(params)
    stellar_mass = pred.stellar_mass

Notes
-----
**Collision semantics**: The global registry maps name → list[PropertyEntry].
A collision error fires only when TWO SIMULTANEOUSLY-ACTIVE components in a
built model declare the same property name. This is checked at
``SEDModel.available_properties`` assembly.

**JIT-compatible**: Property functions must be pure JAX, as they are called
with the ``ForwardState`` during forward passes.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from tengri.components.dust.emission._component_base import _log_dust_mass_fn
from tengri.config.settings import CUE_FULL_CATALOG_DEFAULT

__all__ = [
    "PROPERTY_REGISTRY",
    "Property",
    "PropertyEntry",
    "assemble_available_properties",
    "missing_property_message",
    "register_properties",
    "warn_if_lines_are_unavailable",
    "warn_if_lines_lack_pdr",
]

# Module-level registry: name → list[PropertyEntry]
PROPERTY_REGISTRY: dict[str, list[PropertyEntry]] = {}


@dataclass(frozen=True)
class Property:
    """A derived quantity computed from :class:`ForwardState`.

    Parameters
    ----------
    units : str
        Physical units of the quantity (e.g., ``"Msun"``, ``"1/yr"``).
    group : str
        Group name for related properties (e.g., ``"sfh"``, ``"sed"``).
    doc : str
        One-line description of the quantity.
    fn : Callable, optional
        Pure function ``fn(state, params) -> scalar`` that reads
        ``state.derived[...]`` and returns a JAX scalar.
    bundle : Callable, optional
        For a property computed only on request, in place of ``fn``:
        ``bundle(state, params, model, template_data) -> dict`` returning this property
        and its siblings, evaluated once per request for every property that names the same
        ``bundle`` (the composable AGN's energy ledger, which re-evaluates the chain at many
        sightlines and so is not part of the forward pass).
    available : Callable, optional
        ``available(component) -> bool``: whether the declaring component, as configured,
        provides the property; ``None`` means always.

    Notes
    -----
    The callables are not compared or hashed (marked ``compare=False``)
    so frozen dataclasses can store them.
    """

    units: str
    group: str
    doc: str
    fn: Callable | None = field(default=None, compare=False, hash=False)
    bundle: Callable | None = field(default=None, compare=False, hash=False)
    available: Callable | None = field(default=None, compare=False, hash=False)


@dataclass(frozen=True)
class PropertyEntry:
    """Registered entry pairing a property name to its metadata and function.

    Parameters
    ----------
    name : str
        Canonical name of the property (e.g., ``"stellar_mass"``).
    units : str
        Physical units (e.g., ``"Msun"``).
    group : str
        Group name (e.g., ``"sfh"``).
    doc : str
        Short description.
    component_name : str
        Name of the component that declared this property.
    fn : Callable, optional
        Pure function ``fn(state, params) -> scalar``.
    bundle : Callable, optional
        See :class:`Property`.
    available : Callable, optional
        See :class:`Property`.
    """

    name: str
    units: str
    group: str
    doc: str
    component_name: str
    fn: Callable | None = field(default=None, compare=False, hash=False)
    bundle: Callable | None = field(default=None, compare=False, hash=False)
    available: Callable | None = field(default=None, compare=False, hash=False)

    def evaluate(self, state, params, model=None, template_data=None, cache=None):
        """The property's value: ``fn``, or its entry of the (cached) ``bundle``.

        Parameters
        ----------
        state : ForwardState
            The forward state.
        params : mapping
            The parameters ``state`` was computed from.
        model : SEDModel, optional
            The model, for a ``bundle`` property.
        template_data : Any, optional
            The JIT-threading channel, for a ``bundle`` property.
        cache : dict, optional
            ``{bundle: result}`` shared across the properties of one request.

        Returns
        -------
        scalar
            The property value.
        """
        if self.bundle is None:
            return self.fn(state, params)
        cache = {} if cache is None else cache
        if self.bundle not in cache:
            cache[self.bundle] = self.bundle(state, params, model, template_data)
        return cache[self.bundle][self.name]


def register_properties(component_name: str, props: dict[str, Property]) -> None:
    """Register properties declared by a component.

    Called by :meth:`SEDModelComponent.__init_subclass__` during class definition.

    Parameters
    ----------
    component_name : str
        Name of the component (e.g., ``"stellar"``).
    props : dict[str, Property]
        Mapping of property name to :class:`Property` instance.

    Notes
    -----
    This function populates :data:`PROPERTY_REGISTRY` by appending
    :class:`PropertyEntry` instances. Multiple components may declare
    the same property name (e.g., if they are conditional variants);
    the collision check happens at model build time in
    :func:`assemble_available_properties`.
    """
    for name, prop in props.items():
        entry = PropertyEntry(
            name=name,
            units=prop.units,
            group=prop.group,
            doc=prop.doc,
            component_name=component_name,
            fn=prop.fn,
            bundle=prop.bundle,
            available=prop.available,
        )
        if name not in PROPERTY_REGISTRY:
            PROPERTY_REGISTRY[name] = []
        PROPERTY_REGISTRY[name].append(entry)


#: Dust mass is published by the dust-emission backends that carry a mass
#: scale from their own source tables
#: (``log10 M = log10 L_IR - log10 P0 - log10(U)``: astrodust from the file's
#: per-H tables; Draine & Li 2007/2014 from ``_dl07_mass_scale`` /
#: ``_dl14_mass_scale``, P0 interpolated in q_PAH; THEMIS from its DustEM
#: per-H tables, the dust-to-H mass ratio chosen by ``md_over_mh``).
#: Registered at module load,
#: the same house way radio and X-ray register theirs. It lives here, not in
#: ``_component_base``: that module is imported early
#: (parameters.groups -> components.dust), and importing this module from there
#: cycles through forward.component_factory -> agn.component -> agn.reddening
#: while ``tengri.components`` is still initializing.
register_properties(
    "dust_emission",
    {
        "log_dust_mass": Property(
            units="dex",
            group="sed",
            doc=(
                "log10 dust mass [dex re Msun] from the model's own tables; "
                "astrodust, draine_li2007, draine_li2014 and themis publish one "
                "(themis: the mass depends on md_over_mh), other dust models raise."
            ),
            fn=_log_dust_mass_fn,
        )
    },
)


def assemble_available_properties(
    active_component_names: set[str], components=None
) -> dict[str, PropertyEntry]:
    """Assemble properties available in a built model.

    Filters :data:`PROPERTY_REGISTRY` to only entries whose component
    is active in the model. Raises :exc:`ValueError` if two active
    components declare the same property name.

    Parameters
    ----------
    active_component_names : set[str]
        Set of component names present in the model
        (e.g., ``{"stellar", "dust", "neb"}``).
    components : sequence, optional
        The active component objects, against which an entry's ``available`` predicate is
        evaluated; entries with a predicate are dropped when ``None``.

    Returns
    -------
    dict[str, PropertyEntry]
        Mapping of property name to its entry, filtered to active components.

    Raises
    ------
    ValueError
        If two active components declare the same property name.
    """
    by_name = {getattr(c, "name", None): c for c in (components or ())}

    def _provided(entry: PropertyEntry) -> bool:
        if entry.component_name not in active_component_names:
            return False
        if entry.available is None:
            return True
        component = by_name.get(entry.component_name)
        return component is not None and bool(entry.available(component))

    catalog: dict[str, PropertyEntry] = {}
    for name, entries in PROPERTY_REGISTRY.items():
        active_entries = [e for e in entries if _provided(e)]
        if len(active_entries) > 1:
            component_list = ", ".join(e.component_name for e in active_entries)
            raise ValueError(
                f"Property {name!r} declared by multiple active components: {component_list}. "
                f"Remove the collision or use a model variant with only one of them."
            )
        if active_entries:
            catalog[name] = active_entries[0]
    return catalog


def _grammar_hint(component_name: str) -> str:
    """How to add the missing component, naming only things that exist.

    Two things are checked rather than assumed. The component name is *not*
    always the grammar group, ``nebular`` declares the line properties but the
    group is ``neb``, so the group is named only when the grammar accepts it.
    And the menu verb is named only when it is actually exported. Advice that
    does not resolve is worse than no advice.
    """
    from tengri.parameters.groups import _GROUP_STRUCTURAL_KEYS

    if component_name not in _GROUP_STRUCTURAL_KEYS:
        return ""
    hint = f" Add the {component_name!r} group when you build the model"
    import tengri

    lister = f"list_{component_name}_models"
    if hasattr(tengri, lister):
        hint += f", tengri.{lister}() lists the choices"
    return hint + "."


#: Properties retired with no alias (pre-v1.0 breaking changes, #1206 §C), mapped
#: to their one-line translation. A retired name is not a misspelling and is not
#: in :data:`PROPERTY_REGISTRY`, so without this the generic path would either
#: report it as merely "unknown" or rely on ``difflib`` happening to suggest the
#: replacement -- neither names the unit conversion a caller needs to migrate.
_RETIRED_PROPERTIES: dict[str, str] = {
    "q_h": (
        "'q_h' was retired with no alias (#1206): it returned photons/s "
        "(~1e56), which overflows float32 at every physical ionizing rate. "
        "Use 'log_q_h' (log10(photons/s)) instead; the linear value is "
        "10**log_q_h."
    ),
}


def _diagnose(name: str, known: list[str]) -> str:
    """One property's diagnosis, without the shared list of what *is* available."""
    if name in _RETIRED_PROPERTIES:
        return _RETIRED_PROPERTIES[name]
    if name in PROPERTY_REGISTRY:
        components = sorted({e.component_name for e in PROPERTY_REGISTRY[name]})
        owner = " or ".join(repr(c) for c in components)
        hint = _grammar_hint(components[0]) if len(components) == 1 else ""
        return (
            f"{name!r} comes from the {owner} component, which this model does "
            f"not include, so it cannot be computed.{hint} It is a real "
            f"property, tengri.describe_property({name!r}) documents it."
        )
    import difflib

    close = difflib.get_close_matches(name, known, n=3, cutoff=0.6)
    suggestion = f" Did you mean {close}?" if close else ""
    return f"Unknown property {name!r}.{suggestion}"


def missing_property_message(*names: str, available: dict | set | list) -> str:
    """Why a property lookup failed, misspelling, or a component not built?

    Parameters
    ----------
    *names : str
        The properties the caller asked for that could not be served.
    available : dict | set | list
        The names this model can compute.

    Returns
    -------
    str
        Message body for the raised :exc:`KeyError`. One diagnosis per name,
        then the available list **once**, repeating 43 names per bad name
        turned a two-name mistake into a 1600-character wall.

    Notes
    -----
    ``list_properties()`` advertises every registered property regardless of
    what any one model contains, so "not available here" is the *common* case
    and "you misspelled it" is the rare one. Reporting both as ``Unknown
    property`` sent readers hunting for a typo in a name they had just copied
    off the menu, the component was simply not in their model.
    """
    known = sorted(available)
    diagnoses = [_diagnose(name, known) for name in names]
    body = "\n".join(diagnoses) if len(diagnoses) > 1 else diagnoses[0]
    return f"{body}\nAvailable on this model: {known}"


def line_property_names() -> frozenset[str]:
    """Registered properties that need a per-line luminosity catalog.

    Returns
    -------
    frozenset of str
        Every registered property in the ``lines`` group.

    Notes
    -----
    Read off the registry rather than listed by hand, so a new line diagnostic
    is covered by :func:`warn_if_lines_are_unavailable` the moment it is
    registered.
    """
    return frozenset(
        name
        for name, entries in PROPERTY_REGISTRY.items()
        if any(entry.group == "lines" for entry in entries)
    )


def _headline_line_target_waves(name: str):
    """The :data:`~tengri.utils.sed_quantities.KEY_LINES` wavelengths a line
    property depends on, if any.

    Parameters
    ----------
    name : str
        A property name from the ``lines`` group.

    Returns
    -------
    tuple of float or None
        Rest-frame target wavelengths [Angstrom], read from ``KEY_LINES``
        under ``name`` itself or, for a log companion, under ``name`` with
        its ``log_`` prefix stripped. ``None`` for a property this check does
        not cover -- a ratio diagnostic (``bpt_nii``, ``o32``, ...) combines
        several ``KEY_LINES`` entries rather than owning one wavelength, so
        it is left to the coarser catalog-publishes-nothing check above.
    """
    from tengri.utils.sed_quantities import KEY_LINES

    key = name[4:] if name.startswith("log_") else name
    return KEY_LINES.get(key)


def _published_line_wavelengths_static(model, backend):
    """The catalog wavelengths ``backend`` publishes, read from a source that
    can never be a JAX tracer.

    Parameters
    ----------
    model : SEDModel
        The model being queried; only used to resolve ``cue_full_catalog``
        for :class:`~tengri.components.nebular.cue.CueBackend`, since that
        backend's catalog choice is per-call, not stored on the backend.
    backend : object
        The active nebular backend.

    Returns
    -------
    ndarray or None
        Rest-frame vacuum wavelengths [Angstrom], plain ``numpy`` -- the
        same array :class:`~tengri.components.nebular.component.NebularSEDComponent`
        publishes to ``state.derived["line_waves"]``, bit-for-bit (measured:
        ``assert_allclose(rtol=1e-12, atol=0.0)`` over both the default and
        the legacy-subset cue catalog, see the #2239 regression test). ``None``
        when no static source is known for this backend (skip, rather than
        guess). The nebular backend's lines only: a line contributor's lines are
        joined at :func:`tengri.forward.line_catalog.join_line_catalog`, and every
        caller of this function (the nebular grid's target snap, the kinematic-group
        check, the headline-line warning) asks about the nebular catalog.

    Notes
    -----
    **Trace-safe by construction.** Every attribute read here
    (``CueBackend.published_line_wavelengths``; each grid backend's
    ``grid.line_wavelengths``) is a plain ``numpy`` or concrete array loaded
    once at backend construction from a weights/grid file and is never a
    function of any traced parameter. It is returned through ``numpy`` only,
    so no ``jax.numpy`` primitive runs and the result stays concrete under
    any ambient ``jax.jit`` trace.

    Every backend ingests vacuum wavelengths (its loader converts air labels
    once, at load), so this reads the ingested catalog as-is: there is no
    conversion here and no air/vacuum vote. It is the same array
    :class:`~tengri.components.nebular.component.NebularSEDComponent`
    publishes (#2239's I5: comparing a different-frame catalog against a
    vacuum ``KEY_LINES`` target shrank every optical headline line's margin
    from the true ~0.1 A to ~1.9 A against the 5 A tolerance).
    """
    return static_line_wavelengths(
        backend,
        bool(getattr(getattr(model, "spec", None), "cue_full_catalog", CUE_FULL_CATALOG_DEFAULT)),
    )


def static_line_wavelengths(backend, cue_full_catalog):
    """The catalog wavelengths ``backend`` publishes, concrete (see the model-level reader).

    Parameters
    ----------
    backend : object
        The active nebular backend.
    cue_full_catalog : bool
        Which Cue catalog is published (ignored by every other backend).

    Returns
    -------
    ndarray or None
        Rest-frame vacuum wavelengths [Angstrom]; ``None`` when no static source is known.
    """
    import numpy as np

    if hasattr(backend, "published_line_wavelengths"):
        raw = backend.published_line_wavelengths(cloudyfsps_only=not cue_full_catalog)
    else:
        grid = getattr(backend, "grid", None)
        raw = getattr(grid, "line_wavelengths", None)
        if raw is None:
            return None
    return np.asarray(raw)


def _warn_if_headline_line_uncovered(model, backend, requested) -> None:
    """Warn when a requested headline line has no catalog match within tolerance.

    Parameters
    ----------
    model : SEDModel
        The model being queried; passed through to
        :func:`_published_line_wavelengths_static` and used to read
        ``model.spec.cue_full_catalog`` for the remedy text.
    backend : object
        The active nebular backend. Already confirmed (by the caller) to
        publish a per-line catalog at all -- this checks whether it carries
        the *specific* requested line.
    requested : set of str
        Property names from the ``lines`` group the caller asked for.

    Notes
    -----
    **JIT/vmap-safe unconditionally**: reads only
    :func:`_published_line_wavelengths_static`, never ``state``, so this
    function cannot see a JAX tracer no matter what transform surrounds the
    caller. If a backend has no known static source, the helper returns
    ``None`` and this is a no-op for that backend (documented there, not
    guessed here).

    The tolerance check (``min over targets of nearest distance > TOL``) is
    exactly :func:`~tengri.utils.sed_quantities.extract_line_luminosity`'s
    ``any_match`` false condition (``sed_quantities._CROSS_CATALOG_LINE_TOL_AA``,
    the same ``<=`` on both sides), so this warns exactly when (and only
    when) that NaN is about to happen -- true only because
    :func:`_published_line_wavelengths_static` returns the vacuum-frame
    array ``extract_line_luminosity`` actually compares against (#2239's I5:
    comparing the backend's pre-ingestion air frame against a vacuum
    ``KEY_LINES`` target moved every optical headline line's margin from
    ~0.1 A to ~1.9 A against the 5 A tolerance, close enough to risk a
    false warning or a missed one). An empty published catalog (size 0)
    is the same shape as "no catalog line within tolerance" for every
    requested name, so it takes the same warning rather than passing
    through silently.
    """
    import warnings

    import numpy as np

    from tengri.config.exceptions import warn_measured
    from tengri.observation.eline_marginalization import _match_to_catalog
    from tengri.utils.sed_quantities import _CROSS_CATALOG_LINE_TOL_AA

    line_waves = _published_line_wavelengths_static(model, backend)
    if line_waves is None:
        return

    backend_name = type(backend).__name__
    is_cue_subset = backend_name == "CueBackend" and not bool(
        getattr(getattr(model, "spec", None), "cue_full_catalog", CUE_FULL_CATALOG_DEFAULT)
    )
    remedy = (
        "Rebuild the model with neb={'type': 'cue', 'full_catalog': True} "
        "to reach the full catalog."
        if is_cue_subset
        else "Select a different nebular backend or grid that carries this line."
    )

    for name in sorted(requested):
        target_waves = _headline_line_target_waves(name)
        if target_waves is None:
            continue
        if line_waves.size == 0:
            warnings.warn(
                f"{name!r}: the {backend_name!r} catalog is empty (no lines "
                f"published), so {name!r} will be NaN. {remedy} See #2239.",
                UserWarning,
                stacklevel=4,
            )
            continue
        nearest, matched, _ = _match_to_catalog(
            np.asarray(target_waves), line_waves, _CROSS_CATALOG_LINE_TOL_AA
        )
        if bool(matched.any()):
            continue
        nearest = np.asarray(nearest)
        offsets = np.abs(line_waves[nearest] - np.asarray(target_waves))
        best = int(np.argmin(offsets))
        best_offset = float(offsets[best])
        nearest_line_aa = float(line_waves[nearest[best]])
        warn_measured(
            f"{name!r} has no catalog line within {_CROSS_CATALOG_LINE_TOL_AA:.0f} "
            f"Angstrom of its target wavelength on this {backend_name!r} "
            f"catalog (nearest catalog line {nearest_line_aa:.2f} Å, "
            f"{best_offset:.1f} Å away), so {name!r} will be NaN. "
            f"{remedy} See #2239.",
            UserWarning,
            stacklevel=4,
            nearest_catalog_line_aa=nearest_line_aa,
            offset_aa=best_offset,
        )


def warn_if_lines_are_unavailable(model, names) -> None:
    """Warn when a requested line property can only come back NaN.

    Parameters
    ----------
    model : SEDModel
        The model whose nebular backend is inspected.
    names : iterable of str
        Property names the caller asked for.

    Notes
    -----
    ``BakedInBackend`` and the shock backends publish no per-line catalog, so
    every ``lines`` property is NaN. ``Prediction._ensure_lines`` has warned
    about that since #361, but only on the ``pred.lines.*`` route. The dict
    accessor and :meth:`~tengri.SEDModel.predict_properties`, the documented
    jit/vmap surface for derived quantities, returned the same NaN in silence.
    One helper, called by all three, is what keeps them from drifting again.

    A backend can publish *a* catalog and still not carry *this* line --
    cue's legacy 128-line subset has no C IV entry (#2239). That is a
    narrower, per-line question than "does this backend publish lines at
    all", so it is checked separately, by
    :func:`_warn_if_headline_line_uncovered`, which reads only static
    (never-traced) backend state -- see
    :func:`_published_line_wavelengths_static` -- so it is always safe to
    call, including at trace time under ``jax.jit``/``jax.vmap``.

    Fires at trace time under ``jax.jit``, like the accessor's warning.
    """
    import warnings

    requested = line_property_names().intersection(names)
    if not requested:
        return
    backend = getattr(model, "_nebular_backend", None)
    if backend is None or not hasattr(backend, "predict_nebular_line_luminosities"):
        backend_name = type(backend).__name__ if backend is not None else "None"
        warnings.warn(
            f"Nebular backend {backend_name!r} does not publish a per-line "
            f"luminosity catalog, so {sorted(requested)[:4]} and the other "
            f"'lines' properties will be NaN. To get discrete line luminosities, "
            f"rebuild the model with neb={{'type': 'cue'}}, 'cloudy', or 'cb19' "
            f"(each requires a compatible SSP and any backing grid; see "
            f"tengri.list_nebular_backends() for details). See #361.",
            UserWarning,
            stacklevel=3,
        )
        return
    _warn_if_headline_line_uncovered(model, backend, requested)


#: Relative wavelength window that matches a target to a PDR line. Catalog values sit up to
#: 306 km/s (1.02e-3) from the laboratory ones.
_PDR_MATCH_RTOL = 1.5e-3


def pdr_lines_in(wavelengths) -> list[str]:
    """Names of the PDR-sensitive lines among ``wavelengths``.

    Parameters
    ----------
    wavelengths : array-like or None
        Rest-frame vacuum wavelengths [Angstrom]. ``None`` or a traced array gives ``[]``.

    Returns
    -------
    list of str
        Keys of :data:`~tengri.observation.line_list.PDR_SENSITIVE_LINES` that have a target
        within a relative offset of 1.5e-3.
    """
    import jax
    import numpy as np

    from tengri.observation.line_list import PDR_SENSITIVE_LINES

    if wavelengths is None or any(
        isinstance(x, jax.core.Tracer) for x in jax.tree.leaves(wavelengths)
    ):
        return []
    waves = np.asarray(wavelengths, dtype=float).ravel()
    return [
        name
        for name, wave in PDR_SENSITIVE_LINES.items()
        if np.any(np.abs(waves / wave - 1.0) < _PDR_MATCH_RTOL)
    ]


def observation_line_wavelengths(observation):
    """Rest-frame wavelengths [Angstrom] of every line an ``Observation`` fits.

    Parameters
    ----------
    observation : Observation or None
        The observation. Only ``lines``, ``line_fluxes`` and ``line_ratios`` are read.

    Returns
    -------
    ndarray, shape (n,)
        The ``LineList`` and ``LineFluxData`` wavelengths, then the ratio numerator and denominator
        wavelengths; empty when the observation declares no lines.
    """
    import numpy as np

    parts = []
    for channel in ("lines", "line_fluxes"):
        declared = getattr(observation, channel, None)
        if declared is not None:
            parts.append(np.asarray(declared.wavelengths, dtype=float))
    line_ratios = getattr(observation, "line_ratios", None)
    if line_ratios is not None:
        parts.append(np.asarray(line_ratios.numerator_waves, dtype=float))
        parts.append(np.asarray(line_ratios.denominator_waves, dtype=float))
    return np.concatenate(parts) if parts else np.empty(0)


def warn_if_lines_lack_pdr(model, wavelengths, announced=frozenset()) -> None:
    """Warn when a requested line is also emitted by PDRs, which the model omits.

    Parameters
    ----------
    model : SEDModel
        The model whose nebular backend is inspected.
    wavelengths : array-like or None
        Rest-frame vacuum wavelengths [Angstrom] of the requested lines.
    announced : collection of str, optional
        Line names already warned about at build; these stay silent.

    Notes
    -----
    Every backend that publishes per-line luminosities models ionized gas only, so
    [C II] 158 um, [O I] 63 and 145 um, [C I] 370 and 609 um and [Si II] 35 um come back
    as a lower limit on the observed flux (:class:`~tengri.config.exceptions.PDRLineWarning`).
    Nothing is returned and no value changes.

    Returns without a warning when ``wavelengths`` is ``None`` or traced, when the model
    has no line-publishing backend, or when the model sets ``_has_pdr_lines`` (a backend
    that does model PDR emission). Reads no traced value, so it is safe under ``jax.jit``.
    """
    import warnings

    from tengri.config.exceptions import PDRLineWarning

    backend = getattr(model, "_nebular_backend", None)
    if backend is None or not hasattr(backend, "predict_nebular_line_luminosities"):
        return
    if getattr(model, "_has_pdr_lines", False):
        return
    names = [name for name in pdr_lines_in(wavelengths) if name not in announced]
    if not names:
        return
    warnings.warn(
        f"{', '.join(names)}: the {type(backend).__name__} nebular backend models ionized "
        f"gas only, so the predicted value omits photodissociation-region emission and is a "
        f"lower limit on the observed flux. Compare it with data only as a lower limit, or "
        f"drop the line from the fit.",
        PDRLineWarning,
        stacklevel=3,
    )

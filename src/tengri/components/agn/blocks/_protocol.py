# SPDX-License-Identifier: BSD-3-Clause
"""AGN block protocol, the contract each pluggable AGN sub-component obeys.

Tengri's existing AGN registry (:data:`tengri.components.agn.AGN_MODELS`)
holds *monolithic* models (qsogen, skirtor, kubota_done, GRAHSP) each one
a complete recipe (disc + lines + torus + attenuation) bundled into a single
function. Picking ``agn_model="qsogen"`` means inheriting *all* of qsogen's
pieces; users cannot mix QSOgen's BBB with SKIRTOR's torus without writing
custom glue code.

This module introduces a finer-grained registry for pluggable **blocks**,
the natural spectral decomposition of an AGN SED::

    disc → nlr → blr → feii → torus → attenuation

Each *category* (`disc`, `nlr`, `blr`, `feii`, `torus`, `attenuation`) hosts a
named registry of implementations. A user composes an AGN by picking one
implementation per category, and :func:`composable_agn` runs them in the
canonical order above.

This coexists with the legacy :data:`AGN_MODELS`: monolithic recipes stay
addressable by their old name (``"qsogen"``, ``"grahsp"``, …) while users
who want mix-and-match can opt into ``agn_model="composable"`` plus
per-category selectors.

Block signature
---------------
Each block is a pure JAX function with one of three signatures, depending
on its category::

    # disc: produces the AGN UV/optical continuum.
    disc(wavelength, agn_log_lbol, **params) -> L_lambda  [erg/s/Å]

    # nlr / blr / feii / torus: additive contributions, normalized to the
    # disc-side λL_λ(5100Å) already computed by the disc block.
    nlr (wavelength, agn_log_lbol, l5100_disc, **params) -> L_lambda or (L_maskable, L_isotropic)
    blr (wavelength, agn_log_lbol, l5100_disc, **params) -> L_lambda or (L_maskable, L_isotropic)
    feii(wavelength, agn_log_lbol, l5100_disc, **params) -> L_lambda
    torus(wavelength, agn_log_lbol, l5100_disc, **params) -> L_lambda

    # attenuation: multiplicative wavelength factor in [0, 1].
    attenuation(wavelength, **params) -> factor  [dimensionless]

Why ``L_λ`` rather than ``L_ν``? Because every AGN piece in tengri's
existing codebase is naturally written in :math:`L_\\lambda` (the
GRAHSP, qsogen, and Mullaney models all live there); converting once at
the runner output (``L_ν = L_λ λ²/c``) is cheaper and less error-prone
than per-block conversions.

Why ``l5100_disc`` shared state? The lines / feii / torus normalizations
in upstream GRAHSP are tied to :math:`\\lambda L_\\lambda(5100\\,\\mathrm{\\AA})`
of the disc; extracting it once and threading it through is more efficient
than each block recomputing.

Parameter contract
------------------
Each block-impl owns its own parameter prefix (e.g. ``agn_grahsp_*``,
``agn_qsogen_*``, ``agn_torus_simple_*``), exactly as today. The runner
forwards ``**params`` to every block; each block is responsible for
extracting its own keys (and ignoring the rest).

Block names should be unique across categories so they can be inferred
from the first selector hit (``agn_disc_block="grahsp_sbpl"``,
``agn_torus_block="grahsp"`` etc.).

Notes
-----
**JIT-compatible**: yes, registry lookups happen at trace-time on Python
strings (static); the dispatched callables are pure JAX.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

import jax.numpy as jnp
from jax import Array

__all__ = [
    "AGN_BLOCKS",
    "AGN_BLOCK_META",
    "AGN_NORM_POLICIES",
    "BLOCK_CATEGORIES",
    "DISC_POWER_BLOCKS",
    "DISC_SPLIT_BLOCKS",
    "DISC_STATE_BLOCKS",
    "LINE_ENERGY_BLOCKS",
    "SPECTRAL_EDGE_BLOCKS",
    "TORUS_ANISOTROPY_BLOCKS",
    "BlockCategory",
    "BlockTemplates",
    "collect_block_templates",
    "disc_emits_xray",
    "register_agn_block",
    "register_disc_power",
    "register_disc_split",
    "register_disc_state",
    "register_line_energy",
    "register_spectral_edges",
    "register_torus_anisotropy",
    "resolve_agn_block",
]

BlockCategory = Literal["disc", "nlr", "blr", "feii", "torus", "attenuation"]
BLOCK_CATEGORIES: tuple[str, ...] = ("disc", "nlr", "blr", "feii", "torus", "attenuation")
"""Fixed canonical pipeline order; do not reorder without updating runner."""

# Two-level dict: category -> name -> callable.
AGN_BLOCKS: dict[str, dict[str, Callable]] = {cat: {} for cat in BLOCK_CATEGORIES}

# Parallel dict: (category, name) -> metadata dict
# Stores citation, status, short_doc alongside the callable in AGN_BLOCKS.
# Enables introspection (list_agn_blocks, describe_agn_block) while keeping
# resolve_agn_block() returning a bare callable for backward compatibility.
AGN_BLOCK_META: dict[tuple[str, str], dict[str, str]] = {}

# Parallel dict: (category, name) -> zero-arg callable returning the block's
# template library as a JAX pytree.
#
# This is the threading registry. A block backed by a template library MUST
# declare its loader here (via ``register_agn_block(template_loader=...)``),
# because that is the only thing that tells the forward model which grids to
# hoist out of the trace and hand to ``jax.jit`` as arguments. A block that
# omits it and instead calls its module-level cached loader from inside the
# trace freezes the entire library into the graph as ``Constant`` ops: 31 MB
# for SKIRTOR, 17 MB for Fritz. See ``collect_block_templates``.
AGN_BLOCK_TEMPLATE_LOADERS: dict[tuple[str, str], Callable[[], object]] = {}

# Closed-form line energies: (category, name) -> callable returning the block's
# bolometric emission-line power [erg/s]. The conserving ledger debits the line power
# from the disc; a block that registers one here is not evaluated on a wavelength grid
# for it. The callable takes the block's own keyword arguments
# ``(agn_log_lbol, l5100_disc, **params)`` and returns the integral of the block's
# L_lambda over all wavelengths, which for a line block is set by its normalization.
LINE_ENERGY_BLOCKS: dict[tuple[str, str], Callable] = {}

# Closed-form disc power: disc name -> callable returning the bolometric power of the
# block's spectrum, as a fraction of ``L_acc = 10**agn_log_lbol L_sun`` [dimensionless],
# at the reference inclination ``cos i = 0.5``, where a
# ``2 cos i`` disc radiates its angle-integrated power. The conserving line debit reads
# it instead of integrating the disc on a wavelength grid. The callable takes the
# block's own keyword arguments ``(agn_log_lbol, **params)``.
DISC_POWER_BLOCKS: dict[str, Callable] = {}

# Wavelength-independent state of a disc, solved once per composition: disc name -> callable
# ``fn(agn_log_lbol, *, dtype, **params) -> state``. The runner evaluates the disc block on the
# caller's grid, at the anchors, at 5100 A and on the budget grids; a disc whose scalar solve
# (e.g. the ADAF electron temperature) does not depend on the wavelength registers it here and
# the runner hands the result to every one of those evaluations as ``disc_state=``.
DISC_STATE_BLOCKS: dict[str, Callable] = {}

# Disc and corona apart: disc name -> callable
# ``fn(wavelength, agn_log_lbol, **params) -> (L_lambda_disc, L_lambda_corona, corona_fraction)``
# [erg/s/Angstrom] x2 and a dimensionless power share. The two spectra sum to the block's
# own output; ``corona_fraction`` is ``P_H / (P_D + P_H)`` of the angle-integrated powers, in
# closed form. A disc with no corona registers nothing: the runner treats it as all disc.
DISC_SPLIT_BLOCKS: dict[str, Callable] = {}

# Library anisotropy of a torus block: torus name -> callable
# ``fn(templates, dtype, **params) -> log10(a(mu) / a_bar)`` [dex], the torus power along the
# model's sightline over its sphere mean (``_torus_inclination.log10_anisotropy``). A torus whose
# library keeps its flux ratio between sightlines registers it here, so the energy ledger takes
# the angle-integrated torus power as the sightline power minus this; a torus that registers
# nothing carries the same power along every sightline.
TORUS_ANISOTROPY_BLOCKS: dict[str, Callable] = {}

# Spectral edges of a block: (category, name) -> zero-argument callable returning the
# wavelengths [Angstrom] where the block's spectrum is discontinuous (a band cut, a template's
# first or last node, a tabulated curve's domain). A fixed-grid integral is first order across a
# discontinuity and second order once a node sits on each side of it, so the energy ledger puts a
# node pair at every registered edge of the selected blocks. Host floats; structural (they do not
# depend on fitted parameters).
SPECTRAL_EDGE_BLOCKS: dict[tuple[str, str], Callable[[], tuple[float, ...]]] = {}

# Cross-block normalization policies (``agn_norm``). Single source of truth
# shared by the runner (``compose_l_nu``) and the grammar validator
# (``parameters/groups.py``) so the two can never drift, the repo's recurring
# "wired in one layer but not the other" footgun. Each value is a one-line
# description for the ``describe``/``list`` surfaces. ``name -> description``.
AGN_NORM_POLICIES: dict[str, str] = {
    "cigale_joint": (
        "Single agn_power reference; disc/torus/polar tied by the SKIRTOR "
        "template ratio R (X-CIGALE, Yang+2020). Energy-conserving for the "
        "SKIRTOR torus. Current default."
    ),
    "conserving": (
        "Disc debited by the reprocessed fraction so disc(1-f)+torus(f) "
        "conserves L_bol for every torus. Reproduces the monolithic models. "
        "A GRAHSP disc with its GRAHSP lines is debited from its recipe share "
        "instead: disc (s - t) L_bol, lines (1 - s) L_bol, torus t L_bol."
    ),
    "independent": (
        "Each component on its own luminosity scale; no cross-block energy "
        "tie (AGNfitter-style). For cross-code comparison, not conserving."
    ),
}


def register_agn_block(
    category: BlockCategory,
    name: str,
    citation: str = "",
    status: str = "production",
    short_doc: str = "",
    template_loader: Callable[[], object] | None = None,
    emits_xray: bool = False,
) -> Callable:
    """Decorator factory: register a block implementation in
    :data:`AGN_BLOCKS`.

    Parameters
    ----------
    category : {"disc", "nlr", "blr", "feii", "torus", "attenuation"}
        Pipeline stage this block implements.
    name : str
        Unique identifier within the category. Examples: ``"grahsp"``,
        ``"powerlaw"``, ``"none"``, ``"smc_prevot"``.
    citation : str, optional
        Academic citation (e.g., paper title, authors, journal reference).
        Default ``""``.
    status : str, optional
        Block maturity: ``"production"``, ``"experimental"``, ``"demo"``,
        or ``"deprecated"``. Default ``"production"``.
    short_doc : str, optional
        One-line description (e.g., "Power-law continuum with 2 free params").
        Default ``""``.
    template_loader : callable, optional
        Zero-argument callable returning this block's template library as a
        JAX pytree (e.g. :func:`~tengri.components.agn.silva04.load_silva04_default_grid`).
        Declaring it makes the forward model load the library **outside** the
        JIT trace and pass it to the block as a traced argument. Blocks with
        no template library leave this ``None`` (default). The block must
        then accept the library via its ``templates`` keyword.
    emits_xray : bool, optional
        ``category="disc"`` only: whether this disc template already carries
        its own intrinsic X-ray emission (a hot corona baked into the SED,
        rather than a separate additive ``xray`` group component). Default
        ``False``. Read by
        ``check_disc_xray_double_count``,
        which refuses to compose such a disc with an AGN-corona ``xray``
        variant (double-counted corona).

    Returns
    -------
    decorator : callable
        Inner decorator that registers the function and returns it
        unchanged.

    Raises
    ------
    KeyError
        If ``category`` is not a valid :data:`BLOCK_CATEGORIES` value.
    ValueError
        If ``(category, name)`` is already registered.

    Examples
    --------
    >>> @register_agn_block(
    ...     "torus",
    ...     "example_torus",
    ...     citation="Nenkova et al. 2008",
    ...     short_doc="Clumpy toroidal dust model",
    ... )
    ... def grahsp_torus_block(wavelength, agn_log_lbol, l5100_disc, **params): ...
    """
    if category not in AGN_BLOCKS:
        raise KeyError(f"Unknown block category {category!r}; expected one of {BLOCK_CATEGORIES}.")

    def decorator(fn: Callable) -> Callable:
        if name in AGN_BLOCKS[category]:
            raise ValueError(
                f"AGN block {category}/{name!r} is already registered "
                f"(by {AGN_BLOCKS[category][name].__module__})."
            )
        AGN_BLOCKS[category][name] = fn
        AGN_BLOCK_META[(category, name)] = {
            "citation": citation,
            "status": status,
            "short_doc": short_doc,
            "emits_xray": emits_xray,
        }
        if template_loader is not None:
            AGN_BLOCK_TEMPLATE_LOADERS[(category, name)] = template_loader
        return fn

    return decorator


def register_line_energy(category: BlockCategory, name: str) -> Callable:
    """Decorator factory: register the closed-form line power of a block.

    Parameters
    ----------
    category : {"nlr", "blr", "feii"}
        Emission-line stage.
    name : str
        Block name within the category; the block must be registered separately with
        :func:`register_agn_block`.

    Returns
    -------
    decorator : callable
        Registers ``fn(agn_log_lbol, l5100_disc, **params) -> energy [erg/s]``, the
        integral of the block's ``L_lambda`` over all wavelengths, and returns it
        unchanged.

    Raises
    ------
    KeyError
        If ``category`` is not an emission-line stage.
    ValueError
        If ``(category, name)`` already has a registered line energy.

    Notes
    -----
    **JIT-compatible**: not applicable -- registration only; the registered
    function must be pure ``jnp`` and traceable.
    """
    if category not in ("nlr", "blr", "feii"):
        raise KeyError(f"Line energies exist for nlr/blr/feii only, got {category!r}.")

    def decorator(fn: Callable) -> Callable:
        if (category, name) in LINE_ENERGY_BLOCKS:
            raise ValueError(f"Line energy {category}/{name!r} is already registered.")
        LINE_ENERGY_BLOCKS[(category, name)] = fn
        return fn

    return decorator


def register_disc_power(name: str) -> Callable:
    """Decorator factory: register the closed-form bolometric power of a disc block.

    Parameters
    ----------
    name : str
        Disc block name; the block must be registered separately with
        :func:`register_agn_block`.

    Returns
    -------
    decorator : callable
        Registers ``fn(agn_log_lbol, **params) -> power / L_acc`` [dimensionless], the integral
        of the block's ``L_lambda`` over all wavelengths in units of ``L_acc``, at
        ``cos i = 0.5`` (the reference
        inclination at which a ``2 cos i`` disc radiates its angle-integrated power), and
        returns it unchanged.

    Raises
    ------
    ValueError
        If ``name`` already has a registered disc power.

    Notes
    -----
    **JIT-compatible**: not applicable -- registration only; the registered function must
    be pure ``jnp`` and traceable.
    """

    def decorator(fn: Callable) -> Callable:
        if name in DISC_POWER_BLOCKS:
            raise ValueError(f"Disc power {name!r} is already registered.")
        DISC_POWER_BLOCKS[name] = fn
        return fn

    return decorator


def register_disc_state(name: str) -> Callable:
    """Decorator factory: register the wavelength-independent solve of a disc block.

    Parameters
    ----------
    name : str
        Disc block name; the block must be registered separately with
        :func:`register_agn_block` and accept a ``disc_state`` keyword.

    Returns
    -------
    decorator : callable
        Registers ``fn(agn_log_lbol, *, dtype, **params) -> state`` (``dtype`` is the dtype of
        the wavelength arrays the state is evaluated on) and returns it unchanged.

    Raises
    ------
    ValueError
        If ``name`` already has a registered disc state.

    Notes
    -----
    **JIT-compatible**: not applicable -- registration only; the registered function must be
    pure ``jnp`` and traceable.
    """

    def decorator(fn: Callable) -> Callable:
        if name in DISC_STATE_BLOCKS:
            raise ValueError(f"Disc state {name!r} is already registered.")
        DISC_STATE_BLOCKS[name] = fn
        return fn

    return decorator


def register_disc_split(name: str) -> Callable:
    """Decorator factory: register the disc/corona split of a disc block.

    Parameters
    ----------
    name : str
        Disc block name; the block must be registered separately with
        :func:`register_agn_block`.

    Returns
    -------
    decorator : callable
        Registers ``fn(wavelength, agn_log_lbol, **params) ->
        (L_lambda_disc, L_lambda_corona, corona_fraction)`` and returns it unchanged. The two
        spectra [erg/s/Angstrom] sum to the block's own output at the same arguments;
        ``corona_fraction`` is the corona's share of the angle-integrated power, in closed
        form [dimensionless].

    Raises
    ------
    ValueError
        If ``name`` already has a registered split.

    Notes
    -----
    **JIT-compatible**: not applicable -- registration only; the registered function must
    be pure ``jnp`` and traceable.
    """

    def decorator(fn: Callable) -> Callable:
        if name in DISC_SPLIT_BLOCKS:
            raise ValueError(f"Disc split {name!r} is already registered.")
        DISC_SPLIT_BLOCKS[name] = fn
        return fn

    return decorator


def register_torus_anisotropy(name: str) -> Callable:
    """Decorator factory: register the library anisotropy of a torus block.

    Parameters
    ----------
    name : str
        Torus block name; the block must be registered separately with
        :func:`register_agn_block`.

    Returns
    -------
    decorator : callable
        Registers ``fn(templates, dtype, **params) -> log10(a/a_bar)`` [dex], the block's torus
        power along ``agn_cos_inc`` over its angle-integrated power, and returns it unchanged.

    Raises
    ------
    ValueError
        If ``name`` already has a registered anisotropy.

    Notes
    -----
    **JIT-compatible**: not applicable -- registration only; the registered function must be
    pure ``jnp`` and traceable.
    """

    def decorator(fn: Callable) -> Callable:
        if name in TORUS_ANISOTROPY_BLOCKS:
            raise ValueError(f"Torus anisotropy {name!r} is already registered.")
        TORUS_ANISOTROPY_BLOCKS[name] = fn
        return fn

    return decorator


def register_spectral_edges(category: BlockCategory, name: str) -> Callable:
    """Decorator factory: register where a block's spectrum is discontinuous.

    Parameters
    ----------
    category : str
        Block category.
    name : str
        Block name; the block must be registered separately with :func:`register_agn_block`.

    Returns
    -------
    decorator : callable
        Registers ``fn() -> tuple[float, ...]``, the edge wavelengths [Angstrom], and returns
        it unchanged.

    Raises
    ------
    ValueError
        If ``(category, name)`` already has registered edges.

    Notes
    -----
    **JIT-compatible**: not applicable -- registration and host values only.
    """

    def decorator(fn: Callable) -> Callable:
        if (category, name) in SPECTRAL_EDGE_BLOCKS:
            raise ValueError(f"Spectral edges {category}/{name!r} are already registered.")
        SPECTRAL_EDGE_BLOCKS[(category, name)] = fn
        return fn

    return decorator


def disc_emits_xray(name: str) -> bool:
    """Whether a registered disc block's template carries its own hot corona.

    Parameters
    ----------
    name : str
        Disc block name, e.g. ``"kubota_done"``, ``"kd18_agnfitter"``.

    Returns
    -------
    bool
        ``True`` if the disc was registered with ``emits_xray=True``.
        ``False`` for an unregistered name, matching the default a disc
        declares by omitting the keyword.

    Notes
    -----
    **JIT-compatible**: not applicable -- composition-time only.
    """
    return bool(AGN_BLOCK_META.get(("disc", name), {}).get("emits_xray", False))


@dataclass(frozen=True)
class BlockTemplates:
    """The outcome of :func:`collect_block_templates`: the libraries and the refusals.

    Attributes
    ----------
    templates : dict
        Maps ``"<category>/<name>"`` to that block's template pytree.
    declines : tuple of (str, str)
        One ``("template_loader:<category>/<name>", reason)`` pair per loader that
        could not read its data file. The block then falls back to its on-disk load.
    """

    templates: dict[str, object] = field(default_factory=dict)
    declines: tuple[tuple[str, str], ...] = ()


#: Exceptions a template loader raises when its data file is missing or unreadable
#: (``FileNotFoundError`` from the data locator, ``OSError`` from ``h5py.File``). Any
#: other exception is a bug in the loader and propagates.
_MISSING_DATA_ERRORS = (OSError,)


def collect_block_templates(recipe: dict[str, str]) -> BlockTemplates:
    """Load the template libraries a block recipe needs, outside any trace.

    Parameters
    ----------
    recipe : dict
        Maps block category to selected block name, e.g.
        ``{"torus": "skirtor", "disc": "multicolor"}``. Unknown categories
        and unregistered names are ignored.

    Returns
    -------
    BlockTemplates
        ``templates`` maps ``"<category>/<name>"`` to each block's template pytree;
        blocks that declare no loader, or whose loader returned None, are absent.
        ``declines`` records every loader whose data file was missing or unreadable.

    Notes
    -----
    **JIT-compatible**: no, deliberately; this performs the HDF5 I/O that
    must happen *before* tracing so the arrays can be passed in as
    arguments. Calling it inside a trace defeats its entire purpose.

    A loader that raises ``OSError`` (missing data file, unreadable grid) is
    declined rather than propagated: the block will then fall back to its own
    on-disk load and merely bake, which is slow but still correct. Failing
    the whole model build here would turn a performance regression into an
    outage. Any other exception propagates.
    """
    templates: dict[str, object] = {}
    declines: list[tuple[str, str]] = []
    for category, name in recipe.items():
        loader = AGN_BLOCK_TEMPLATE_LOADERS.get((category, name))
        if loader is None:
            continue
        key = f"{category}/{name}"
        try:
            bundle = loader()
        except _MISSING_DATA_ERRORS as exc:
            declines.append((f"template_loader:{key}", f"{key} template library: {exc}"))
            continue
        # A loader may legitimately return None when its library is absent in a
        # given install (e.g. the v2 SKIRTOR grid has no separate disc column,
        # and nthcomp templates are optional). Storing the None would put a key
        # in the dict that reads as "threaded" to anything doing a membership
        # test, so leave it out entirely.
        if bundle is not None:
            templates[key] = bundle
    return BlockTemplates(templates=templates, declines=tuple(declines))


def resolve_agn_block(category: BlockCategory, name: str) -> Callable:
    """Look up a registered block by (category, name).

    Parameters
    ----------
    category : str
    name : str

    Returns
    -------
    block_fn : callable

    Raises
    ------
    ValueError
        If ``name`` is not registered in ``category``.
    """
    if category not in AGN_BLOCKS:
        raise KeyError(f"Unknown category {category!r}; expected {BLOCK_CATEGORIES}.")
    if name not in AGN_BLOCKS[category]:
        available = sorted(AGN_BLOCKS[category])
        raise ValueError(f"Unknown {category} block {name!r}. Available: {available}.")
    return AGN_BLOCKS[category][name]


# ──────────────────────────────────────────────────────────────────────
# Built-in "none" blocks: return zeros / identity factor. Useful as
# defaults when the user wants to skip a stage.
# ──────────────────────────────────────────────────────────────────────


@register_agn_block("disc", "none")
def _disc_none(wavelength: Array, agn_log_lbol: float, **_params) -> Array:
    r"""Skip the disc stage: emit zero L_lambda."""
    return jnp.zeros_like(jnp.asarray(wavelength))


@register_agn_block("nlr", "none")
def _nlr_none(wavelength: Array, agn_log_lbol: float, l5100_disc: Array, **_params) -> Array:
    r"""Skip the NLR stage: emit zero L_lambda."""
    return jnp.zeros_like(jnp.asarray(wavelength))


@register_agn_block("blr", "none")
def _blr_none(wavelength: Array, agn_log_lbol: float, l5100_disc: Array, **_params) -> Array:
    r"""Skip the BLR stage: emit zero L_lambda."""
    return jnp.zeros_like(jnp.asarray(wavelength))


@register_agn_block("feii", "none")
def _feii_none(wavelength: Array, agn_log_lbol: float, l5100_disc: Array, **_params) -> Array:
    r"""Skip the FeII stage: emit zero L_lambda."""
    return jnp.zeros_like(jnp.asarray(wavelength))


@register_agn_block("torus", "none")
def _torus_none(wavelength: Array, agn_log_lbol: float, l5100_disc: Array, **_params) -> Array:
    r"""Skip the torus stage: emit zero L_lambda."""
    return jnp.zeros_like(jnp.asarray(wavelength))


@register_agn_block("attenuation", "none")
def _attenuation_none(wavelength: Array, **_params) -> Array:
    r"""Skip attenuation: return identity factor (1.0 everywhere)."""
    return jnp.ones_like(jnp.asarray(wavelength))

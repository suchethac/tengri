# SPDX-License-Identifier: BSD-3-Clause
"""Group transforms: one seam between sampled latents and physical parameter names (#4299).

A *group transform* is a bijection between a few sampled latent parameters and the physical
parameters they stand for, declared once per SFH family. Every consumer that needs physical
values (the SFR kwargs, the publish sites, ``predict`` with user-given values, init from a
posterior) goes through :func:`apply_group_transforms` and :func:`invert_group_transforms`
instead of carrying a private map.

The prior is stated on the latents, and every transform must push it forward to the physical
prior exactly (a Rosenblatt map onto Uniform(0, 1) latents), so no Jacobian enters the posterior.
A transform whose prior is defined on the physical names would need a log-determinant in the
prior term; nothing wires that term yet, so a transform that declares ``log_det`` is refused.

Every function here is one ``jnp`` path with no dtype branches, so float32 and float64 share it.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from tengri.config.exceptions import ConfigError
from tengri.parameters.timing import gyr_supplies_fraction, timing_frac_params

__all__ = [
    "GroupTransform",
    "TransformContext",
    "active_physical_names",
    "all_latent_names",
    "apply_group_transforms",
    "flat_latent_exclusions",
    "invert_group_transforms",
    "kernel_param_map",
    "latent_mode_on",
    "latents_from_physical",
    "physical_given_for_latent",
    "physical_params",
    "publish_physical",
    "register_group_transform",
    "transforms_for_family",
]


@dataclass(frozen=True)
class TransformContext:
    """Per-draw quantities a transform may read besides its own parameters.

    Parameters
    ----------
    age_universe_gyr : float or jnp array
        Age of the universe at the draw's redshift. [Gyr] May be traced.
    """

    age_universe_gyr: Any


@dataclass(frozen=True, eq=False)
class GroupTransform:
    """A bijection from sampled latents to the physical names of one parameter group.

    Parameters
    ----------
    name : str
        Identifier, unique across the registered transforms.
    family : str
        The SFH family (registry name) whose model the transform serves.
    latent_names : tuple of str
        Public names of the sampled latents.
    physical_names : tuple of str
        Public names of the physical parameters the latents map to.
    forward : callable
        ``forward(latents, ctx) -> {physical_name: value}``; ``latents`` maps every latent name
        to its value.
    inverse : callable
        ``inverse(physical, ctx) -> {latent_name: value}``, the exact inverse of ``forward``.
    log_det : None
        Must be ``None``: the latent prior pushes forward to the physical prior exactly, so no
        Jacobian enters the posterior. A log-determinant is not wired into the prior term, so
        declaring one raises ``NotImplementedError`` rather than sampling the wrong prior.
    physical_bounds : tuple of (float, float), optional
        ``(lo, hi)`` of each physical name in ``physical_names`` order, the declared prior
        support. :func:`latents_from_physical` refuses a value outside it.
    """

    name: str
    family: str
    latent_names: tuple[str, ...]
    physical_names: tuple[str, ...]
    forward: Callable[[Mapping, TransformContext], dict]
    inverse: Callable[[Mapping, TransformContext], dict]
    log_det: None = None
    physical_bounds: tuple[tuple[float, float], ...] | None = None

    def __post_init__(self):
        if self.log_det is not None:
            raise NotImplementedError(
                f"{self.name}: a group transform with a log-determinant is not supported; "
                "the prior term does not read it, so the posterior would use the wrong prior. "
                "Use a transform whose latent prior pushes forward to the physical prior exactly."
            )


_REGISTRY: dict[str, GroupTransform] = {}


def register_group_transform(transform):
    """Register ``transform`` under its ``name``; a second registration of a name raises.

    Parameters
    ----------
    transform : GroupTransform
        The transform to add.

    Returns
    -------
    GroupTransform
        ``transform``, so a declaration can register in place.

    Raises
    ------
    ValueError
        If the transform name, or any latent or physical name, is already registered.
    """
    if transform.name in _REGISTRY:
        raise ValueError(f"group transform '{transform.name}' is already registered")
    taken = {
        name: other.name
        for other in _REGISTRY.values()
        for name in (*other.latent_names, *other.physical_names)
    }
    clash = sorted(n for n in (*transform.latent_names, *transform.physical_names) if n in taken)
    if clash:
        raise ValueError(
            f"group transform '{transform.name}' reuses parameter names already owned by another "
            f"transform: {[(n, taken[n]) for n in clash]}"
        )
    _REGISTRY[transform.name] = transform
    return transform


def transforms_for_family(families):
    """The registered transforms of the given SFH families, in registration order.

    Parameters
    ----------
    families : iterable of str
        SFH family names (registry names, e.g. ``"delayed"``).

    Returns
    -------
    tuple of GroupTransform
        Empty when no family has one.
    """
    wanted = set(families)
    return tuple(t for t in _REGISTRY.values() if t.family in wanted)


def all_latent_names():
    """Every latent name of every registered transform, as a frozenset."""
    return frozenset(n for t in _REGISTRY.values() for n in t.latent_names)


def active_physical_names(spec):
    """The physical names that stand for the free latents of ``spec``, as a frozenset.

    These are valid keys for a start or a prediction although the spec holds no distribution
    for them.
    """
    free = set(getattr(spec, "free_params", ()))
    return frozenset(
        name
        for t in _REGISTRY.values()
        if all(n in free for n in t.latent_names)
        for name in t.physical_names
    )


def latent_mode_on(transform, sfh_type, library_free, user_named):
    """Whether a model samples the latents of ``transform``: the one rule of both constructors.

    Latent mode is ON iff the SFH is the plain family the transform belongs to and ALL its
    physical names are free with the library default prior.

    Parameters
    ----------
    transform : GroupTransform
        The transform to decide.
    sfh_type : str or sequence of str
        The model's SFH type.
    library_free : callable
        ``library_free(name) -> bool``: the name is free with the library default prior. Each
        constructor reads it from its own record of what the caller typed, never from the
        prior's value.
    user_named : callable
        ``user_named(name) -> bool``: the caller named this parameter.

    Returns
    -------
    bool
        ``True`` for latent mode.

    Raises
    ------
    ValueError
        If the caller named a latent and latent mode is OFF.
    """
    plain = sfh_type == transform.family or (
        isinstance(sfh_type, (list, tuple)) and list(sfh_type) == [transform.family]
    )
    is_on = plain and all(library_free(n) for n in transform.physical_names)
    if not is_on:
        for name in transform.latent_names:
            if user_named(name):
                raise ValueError(
                    f"Unknown parameter '{name}': the {transform.family} latents exist only "
                    f"in latent mode, which needs {list(transform.physical_names)} all free "
                    "with the library default prior (all_params FREE, or named FREE)"
                )
    return is_on


def flat_latent_exclusions(sfh_type, named, valid, defaults):
    """The names a flat ``Parameters(...)`` spec leaves out after the latent decision.

    A flat spec records what the caller named. A name it did not mention keeps the library
    default, so it is free by the library default when that default is not Fixed.

    Parameters
    ----------
    sfh_type : sequence of str
        The spec's SFH type.
    named : Mapping
        The parameters the caller named.
    valid : collection of str
        The names the spec would otherwise declare.
    defaults : Mapping
        ``name -> Distribution`` library defaults.

    Returns
    -------
    frozenset of str
        In latent mode the physical names, otherwise the latent names.

    Raises
    ------
    ValueError
        If the caller named a latent and latent mode is OFF.
    """
    dropped = set()
    for transform in _REGISTRY.values():
        if not set(transform.latent_names) <= set(valid):
            continue
        is_on = latent_mode_on(
            transform,
            sfh_type,
            library_free=lambda n: n in valid and n not in named and not defaults[n].is_fixed,
            user_named=named.__contains__,
        )
        dropped.update(transform.physical_names if is_on else transform.latent_names)
    return frozenset(dropped)


def _supplied(name, params):
    """True when ``params`` gives ``name`` under its own name or its absolute-Gyr spelling."""
    return name in params or gyr_supplies_fraction(name, params)


def physical_given_for_latent(name, params):
    """True when ``name`` is a transform latent whose physical names are all in ``params``.

    Parameters
    ----------
    name : str
        Parameter name.
    params : Mapping
        Public parameter dict; a physical name may be given in its Gyr spelling.

    Returns
    -------
    bool
        ``True`` when the latent needs no value of its own.
    """
    return any(
        name in t.latent_names and all(_supplied(p, params) for p in t.physical_names)
        for t in _REGISTRY.values()
    )


def kernel_param_map(param_map):
    """The part of an SFH ``internal_param_map`` that becomes SFR-function kwargs.

    Latent names stay in the map so the parameter map validates them, but they never reach an
    SFR function: the physical names they map to replace them first. Every consumer that turns
    the map into kernel kwargs goes through this.

    Parameters
    ----------
    param_map : Mapping
        ``public name -> (internal name, scale, offset)``.

    Returns
    -------
    dict
        ``param_map`` without the registered latent names.
    """
    latents = all_latent_names()
    return {k: v for k, v in param_map.items() if k not in latents}


def _refuse_partial_physical(params, transform, error):
    """Raise ``error`` naming the missing partner when only some physical names are given.

    The physical names of a group are one draw. Used by :func:`apply_group_transforms`
    (predict) and :func:`latents_from_physical` (starts), so the two cannot drift.
    """
    present = [_supplied(name, params) for name in transform.physical_names]
    if any(present) and not all(present):
        missing = [n for n, ok in zip(transform.physical_names, present) if not ok]
        raise error(
            f"{transform.name}: give all of {list(transform.physical_names)} or the latents "
            f"{list(transform.latent_names)}, not part of the physical names; "
            f"missing {missing}"
        )


def _present(names, params):
    return [name in params for name in names]


def apply_group_transforms(params, transforms, ctx):
    """Add the physical names of every transform whose latents are in ``params``.

    Physical values win: a transform whose physical names are all present leaves ``params``
    as they are, latents included. Exactly some of the physical names next to the latents is
    refused, since the group is one draw and a mixed dict has no meaning.

    Parameters
    ----------
    params : Mapping
        Public parameter dict, possibly holding latent and/or physical names.
    transforms : iterable of GroupTransform
        The transforms active for the model.
    ctx : TransformContext
        Per-draw context. [age_universe_gyr in Gyr]

    Returns
    -------
    dict
        A new dict; ``params`` is not modified.

    Raises
    ------
    ConfigError
        If some but not all physical names of a transform are given next to its latents.

    Notes
    -----
    **JIT-compatible**: yes; the presence tests are static dict-key checks.
    """
    out = dict(params)
    for transform in transforms:
        if not all(_present(transform.latent_names, out)):
            continue
        if all(_supplied(n, out) for n in transform.physical_names):
            continue
        _refuse_partial_physical(out, transform, ConfigError)
        out.update(transform.forward({n: out[n] for n in transform.latent_names}, ctx))
    return out


def invert_group_transforms(params, transforms, ctx):
    """Add the latent names of every transform whose physical names are in ``params``.

    Used to start a fit from physical values (``init_from``, MAP init). Latents already
    present are kept.

    Parameters
    ----------
    params : Mapping
        Public parameter dict holding physical names.
    transforms : iterable of GroupTransform
        The transforms active for the model.
    ctx : TransformContext
        Per-draw context. [age_universe_gyr in Gyr]

    Returns
    -------
    dict
        A new dict with the latent names added where the physical names were all given.

    Notes
    -----
    **JIT-compatible**: yes.
    """
    out = dict(params)
    for transform in transforms:
        if all(_present(transform.latent_names, out)):
            continue
        if not all(_present(transform.physical_names, out)):
            continue
        out.update(transform.inverse({n: out[n] for n in transform.physical_names}, ctx))
    return out


def physical_params(params, age_universe_gyr):
    """Apply every registered transform to ``params`` for a model at ``age_universe_gyr``.

    The one entry point of the predict side: each transform acts only where its latents are
    present, so the caller needs no knowledge of which SFH family is in use.

    Parameters
    ----------
    params : Mapping
        Public parameter dict.
    age_universe_gyr : float or jnp array
        Age of the universe at the model redshift. [Gyr] May be traced.

    Returns
    -------
    dict
        ``params`` with the physical names added where latents were given.

    Notes
    -----
    **JIT-compatible**: yes.
    """
    return apply_group_transforms(
        params, tuple(_REGISTRY.values()), TransformContext(age_universe_gyr)
    )


def publish_physical(samples, spec):
    """Return ``samples`` with the physical names of every active transform added.

    The one entry point of the publish side (single-galaxy, batched and hierarchical draws).
    A dict without any registered latent set is returned as a copy. The redshift is the draw's
    own ``redshift`` when it is sampled; the Fixed redshift of ``spec`` is read only when the
    draw lacks one, so a free-redshift fit never reaches ``fixed_value``.

    Parameters
    ----------
    samples : Mapping
        Physical-space draws, one entry per parameter name; arrays broadcast per draw.
    spec : Parameters
        The model's spec, read for its Fixed redshift when ``samples`` has none.

    Returns
    -------
    dict
        ``samples`` plus the physical names of each transform whose latents are present.
    """
    active = tuple(t for t in _REGISTRY.values() if all(_present(t.latent_names, samples)))
    if not active:
        return dict(samples)
    from tengri.cosmology import age_at_z

    z = samples["redshift"] if "redshift" in samples else spec.fixed_value("redshift")
    return apply_group_transforms(samples, active, TransformContext(age_at_z(z)))


def _replace_gyr(out, frac_name, spec):
    """Turn the Gyr spelling of ``frac_name`` in ``out`` into the fraction, in place.

    ``out`` is the caller's private copy of a start.
    """
    from tengri.config.exceptions import ParameterError
    from tengri.cosmology import age_at_z

    gyr_name = timing_frac_params([frac_name])[frac_name]
    if frac_name in out:
        raise ParameterError(f"give one of {gyr_name!r} or {frac_name!r}, not both")
    if "redshift" in out:
        z = out["redshift"]
    elif spec is not None and "redshift" not in spec.free_params:
        z = spec.fixed_value("redshift")
    else:
        raise ParameterError(
            f"{gyr_name!r} is converted with the age of the universe at the start's "
            "redshift; add 'redshift' to the starting point"
        )
    out[frac_name] = out.pop(gyr_name) / age_at_z(z)


def latents_from_physical(params, spec=None):
    """Return ``params`` with the latents of every transform whose physical names are all given.

    The init side of :func:`publish_physical`: a fit started from physical values
    (``init_from`` a result, a ``dict(result.params)`` or physical names only) needs the latents
    the sampler moves. Physical values win over latents already present, as at predict time. A
    transform acts only when its latents are free parameters of ``spec``. An age may be given in
    Gyr; it is converted with the age of the universe at the start's redshift and the Gyr key is
    left out of the returned dict.

    Parameters
    ----------
    params : Mapping
        Physical-space dict.
    spec : Parameters or None
        The model's spec, read for its free latents and its Fixed redshift (the age of the
        universe in Gyr, ``ctx.age_universe_gyr``, is only read by a transform that needs it).

    Returns
    -------
    Mapping
        A new dict with the latents set, or ``params`` itself (the same object) when no
        transform applies.

    Raises
    ------
    ParameterError
        If only some physical names are given, if a value is given both in Gyr and as a
        fraction, if a Gyr value has no redshift to convert with, or if a physical value is
        non-finite or outside the transform's declared bounds (beyond the rounding tolerance of
        ``_check_start_values``).
    """
    import numpy as np

    from tengri.config.exceptions import ParameterError

    free = set(getattr(spec, "free_params", ()))
    active = tuple(
        t for t in _REGISTRY.values() if spec is None or all(n in free for n in t.latent_names)
    )
    for transform in active:
        _refuse_partial_physical(params, transform, ParameterError)
    pending = tuple(t for t in active if all(_supplied(n, params) for n in t.physical_names))
    if not pending:
        return params
    out = dict(params)
    for transform in pending:
        for name in transform.physical_names:
            if gyr_supplies_fraction(name, out):
                _replace_gyr(out, name, spec)
    for transform in pending:
        for name, (lo, hi) in zip(transform.physical_names, transform.physical_bounds or ()):
            value = np.asarray(out[name], dtype=float)
            slack = 1e-5 * max(abs(lo), abs(hi))  # the tolerance of _check_start_values
            if (
                not np.all(np.isfinite(value))
                or np.any(value < lo - slack)
                or np.any(value > hi + slack)
            ):
                raise ParameterError(
                    f"init_from starts {name!r} at {out[name]}, but the prior allows finite "
                    f"values in [{lo:g}, {hi:g}]. Choose a starting value inside the prior."
                )
    for transform in pending:
        physical = {n: out[n] for n in transform.physical_names}
        if transform.physical_bounds is not None:
            physical = {
                n: np.clip(physical[n], lo, hi)
                for n, (lo, hi) in zip(transform.physical_names, transform.physical_bounds)
            }
        out.update(transform.inverse(physical, TransformContext(None)))
    return out

# SPDX-License-Identifier: BSD-3-Clause
"""Group transforms: one seam between sampled latents and physical parameter names (#4299).

A *group transform* is a bijection between a few sampled latent parameters and the physical
parameters they stand for, declared once per SFH family. Every consumer that needs physical
values (the SFR kwargs, the publish sites, ``predict`` with user-given values, init from a
posterior) goes through :func:`apply_group_transforms` and :func:`invert_group_transforms`
instead of carrying a private map.

The prior is stated on the latents. A transform whose latents have the physical prior exactly
(a Rosenblatt map onto Uniform(0, 1) latents) declares ``log_det=None`` and needs no Jacobian;
a transform whose prior is defined on the physical names supplies ``log_det``, the
log |d physical / d latent| that :func:`total_log_det` adds to the log prior.

Every function here is one ``jnp`` path with no dtype branches, so float32 and float64 share it.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from tengri.config.exceptions import ConfigError

__all__ = [
    "GroupTransform",
    "TransformContext",
    "all_latent_names",
    "apply_group_transforms",
    "invert_group_transforms",
    "kernel_param_map",
    "latents_from_physical",
    "physical_params",
    "publish_physical",
    "register_group_transform",
    "total_log_det",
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
    log_det : callable or None
        ``log_det(latents, ctx)``, the log absolute Jacobian determinant of ``forward``
        [dimensionless]. ``None`` declares that the latent prior pushes forward to the physical
        prior exactly, so no Jacobian enters the posterior.
    """

    name: str
    family: str
    latent_names: tuple[str, ...]
    physical_names: tuple[str, ...]
    forward: Callable[[Mapping, TransformContext], dict]
    inverse: Callable[[Mapping, TransformContext], dict]
    log_det: Callable[[Mapping, TransformContext], Any] | None = None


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
        If the name is taken.
    """
    if transform.name in _REGISTRY:
        raise ValueError(f"group transform '{transform.name}' is already registered")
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
        present = _present(transform.physical_names, out)
        if all(present):
            continue
        if any(present):
            raise ConfigError(
                f"{transform.name}: give all of {list(transform.physical_names)} or the latents "
                f"{list(transform.latent_names)}, not part of the physical names"
            )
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


def total_log_det(latents, transforms, ctx):
    """Sum of ``log_det`` over the transforms that declare one and have their latents given.

    Parameters
    ----------
    latents : Mapping
        Dict holding the latent names.
    transforms : iterable of GroupTransform
        The transforms active for the model.
    ctx : TransformContext
        Per-draw context.

    Returns
    -------
    float or jnp array
        The log Jacobian to add to the log prior; 0.0 when no transform declares one.

    Notes
    -----
    **JIT-compatible**: yes.
    """
    total = 0.0
    for transform in transforms:
        if transform.log_det is None or not all(_present(transform.latent_names, latents)):
            continue
        total = total + transform.log_det({n: latents[n] for n in transform.latent_names}, ctx)
    return total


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


def latents_from_physical(params, spec):
    """Return ``params`` with the latents of every transform whose physical names are all given.

    The init side of :func:`publish_physical`: a fit started from physical values
    (``init_from`` a posterior or dict that carries only the physical names) needs the latents
    the sampler actually moves. Latents already present are kept.

    Parameters
    ----------
    params : Mapping
        Physical-space dict.
    spec : Parameters
        The model's spec, read for its Fixed redshift when ``params`` has none.

    Returns
    -------
    dict
        A copy of ``params`` with the missing latents added.
    """
    pending = tuple(
        t
        for t in _REGISTRY.values()
        if all(_present(t.physical_names, params)) and not all(_present(t.latent_names, params))
    )
    if not pending:
        return dict(params)
    from tengri.cosmology import age_at_z

    z = params["redshift"] if "redshift" in params else spec.fixed_value("redshift")
    return invert_group_transforms(params, pending, TransformContext(age_at_z(z)))

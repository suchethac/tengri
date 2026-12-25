# SPDX-License-Identifier: BSD-3-Clause
"""Compiled programs that live as long as the log density they were compiled for.

``jax.jit`` with a static argument, ``functools.cache`` and ``functools.lru_cache`` hold
that argument for as long as the decorated function exists. For a module-level function
that is the whole process, so every log density, with the model it closes over and the
programs compiled for it, would stay in memory after the model is deleted.

The decorators here store the programs on the log density itself (the *owner*). The owner
and its programs then refer only to each other, and Python's garbage collector frees them
together. No module-level container may hold an owner or a program, not even a
``WeakKeyDictionary``: its values refer to their own key and would keep it alive.
"""

from __future__ import annotations

import functools
import inspect
from types import MethodType, SimpleNamespace
from typing import Any

import jax

_ATTRIBUTE = "_tengri_programs"


def _programs(owner) -> dict:
    """The programs stored on ``owner``."""
    if isinstance(owner, MethodType):
        # shortcut: a bound method shares the attributes of its class's function, so it stores
        # nothing and compiles on every call. No tengri log density is one.
        return {}
    try:
        stored = owner.__dict__.get(_ATTRIBUTE)
        # ``functools.wraps`` and the JAX transforms copy attributes, so the entry may be
        # that of the function ``owner`` wraps.
        if stored is None or stored[0] is not owner:
            stored = owner.__dict__[_ATTRIBUTE] = (owner, {})
    except (AttributeError, TypeError):  # no attributes, or read-only ones
        return {}
    return stored[1]


def _key(name, values) -> tuple:
    """Dictionary key that keeps ``1``, ``1.0`` and ``True`` apart, as ``jax.jit`` does."""
    return name, tuple(type(value) for value in values), tuple(values)


def memo_owned(owner_argnum: int = 0):
    """Return a decorator that memoizes a function on one of its arguments.

    Parameters
    ----------
    owner_argnum : int, default 0
        Position of the argument that stores the result. The others must be hashable.

    Returns
    -------
    callable
        Decorator for a function called with positional arguments only.
    """

    def decorate(fn) -> Any:
        name = f"{fn.__module__}.{fn.__qualname__}"

        @functools.wraps(fn)
        def wrapper(*args):
            others = args[:owner_argnum] + args[owner_argnum + 1 :]
            programs, key = _programs(args[owner_argnum]), _key(name, others)
            if key not in programs:
                programs[key] = fn(*args)
            return programs[key]

        return wrapper

    return decorate


def jit_owned(owner_argnum: int, static_argnums: tuple[int, ...] = ()):
    """Return a ``jax.jit`` decorator that stores each program on the owner argument.

    Parameters
    ----------
    owner_argnum : int
        Position of the function the program is compiled for. It is static.
    static_argnums : tuple of int, optional
        Positions of the other static arguments, which must be hashable.

    Returns
    -------
    callable
        Decorator. The decorated function binds arguments as the original does and has
        ``lower``, ``_cache_size`` and ``_jit_info.static_argnums`` like a jitted function.
        The size counts the programs of every owner and does not fall when an owner is
        deleted.

    Notes
    -----
    Every argument not named here is traced, so arrays never become constants of the
    program. JIT/vmap/grad-compatible, like ``jax.jit`` with ``static_argnums``.
    """

    def decorate(fn) -> Any:
        name = f"{fn.__module__}.{fn.__qualname__}"
        signature = inspect.signature(fn)
        fixed = {owner_argnum, *static_argnums}
        n_programs = 0

        def resolve(args, kwargs):
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            values = bound.args
            owner = values[owner_argnum]
            statics = tuple(values[i] for i in static_argnums)
            traced = tuple(v for i, v in enumerate(values) if i not in fixed)
            programs, key = _programs(owner), _key(name, statics)
            if key not in programs:
                constants = {
                    owner_argnum: owner,
                    **dict(zip(static_argnums, statics, strict=True)),
                }
                n_values = len(values)

                @functools.wraps(fn)
                def program(*traced):
                    rest = iter(traced)
                    return fn(
                        *(constants[i] if i in constants else next(rest) for i in range(n_values))
                    )

                # jax.jit reads the signature, which ``wraps`` would report as fn's own.
                del program.__wrapped__
                programs[key] = jax.jit(program)
            return programs[key], traced

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            nonlocal n_programs
            program, traced = resolve(args, kwargs)
            before = program._cache_size()
            out = program(*traced)
            n_programs += program._cache_size() - before
            return out

        jitted: Any = wrapper

        def lower(*args, **kwargs):
            program, traced = resolve(args, kwargs)
            return program.lower(*traced)

        jitted.lower = lower
        jitted._cache_size = lambda: n_programs
        jitted._jit_info = SimpleNamespace(static_argnums=tuple(sorted(fixed)))
        return jitted

    return decorate

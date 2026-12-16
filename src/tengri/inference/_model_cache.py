# SPDX-License-Identifier: BSD-3-Clause
"""Model-owned runtime programs and bounded, shared structural kernels."""

from __future__ import annotations

import os
import threading
import warnings
import weakref
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

_MODEL_CACHE_LOCK = threading.Lock()


class _ModelNamespaces:
    """Hold one namespace per cache owner, without extending the owner's lifetime."""

    def __init__(self):
        self.by_owner: weakref.WeakKeyDictionary[_ModelCacheIndex, dict] = (
            weakref.WeakKeyDictionary()
        )


class _ModelCacheIndex:
    """Track model-owned namespaces weakly so an explicit clear can find them."""

    def __init__(self):
        self._live: weakref.WeakSet[_ModelNamespaces] = weakref.WeakSet()

    def __getitem__(self, model):
        return object.__getattribute__(model, "_inference_caches").by_owner[self]

    def __contains__(self, model):
        try:
            self[model]
        except (AttributeError, KeyError):
            return False
        return True

    def __len__(self):
        return len(self._live)

    def get_or_create(self, model):
        try:
            namespaces = object.__getattribute__(model, "_inference_caches")
        except AttributeError:
            namespaces = _ModelNamespaces()
            try:
                object.__setattr__(model, "_inference_caches", namespaces)
            except AttributeError:
                # A foreign slotted object without a runtime slot can still run uncached.
                return {}
        self._live.add(namespaces)
        return namespaces.by_owner.setdefault(self, {})

    def discard(self, model):
        try:
            namespaces = object.__getattribute__(model, "_inference_caches")
        except AttributeError:
            return
        namespaces.by_owner.pop(self, None)
        self._live.discard(namespaces)

    def clear(self):
        for namespaces in self._live:
            namespaces.by_owner.pop(self, None)
        self._live.clear()


@dataclass(frozen=True)
class ModelCacheOwner:
    """Explicit owner of per-model and structural kernel cache state.

    Indexes model-owned namespaces without retaining their contents. The model
    owns the namespace because its programs can close over it. A separate
    bounded LRU shares prediction kernels across models with matching signatures.

    Parameters
    ----------
    max_kernel_entries : int, optional
        Maximum number of structural kernel cache entries to hold before
        evicting oldest. Default 4; tune via TENGRI_STRUCTURAL_CACHE_MAXSIZE.
    _model_caches : _ModelCacheIndex
        Weak index of the runtime namespaces held by the models.
    _kernel_cache : OrderedDict
        Structural kernel cache for JIT functions keyed on compile signature.
        Do not access directly; use get_structural_kernel().
    _lock : threading.Lock
        Protects the shared structural kernel cache.

    Attributes
    ----------
    max_kernel_entries : int
    """

    max_kernel_entries: int = field(
        default_factory=lambda: int(os.environ.get("TENGRI_STRUCTURAL_CACHE_MAXSIZE", "4"))
    )
    _model_caches: _ModelCacheIndex = field(default_factory=_ModelCacheIndex)
    _kernel_cache: OrderedDict[Any, Any] = field(default_factory=OrderedDict)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def get_or_compile_model(self, model: Any, build_fn=None) -> dict:
        """Get or create the shared namespace dict for *model*.

        Parameters
        ----------
        model : SEDModel
            Model instance (key identity).
        build_fn : callable, optional
            Unused; present for API symmetry with CompileCache.get_or_compile().
            The model cache is always created empty and populated lazily by consumers.

        Returns
        -------
        dict
            The mutable namespace dict for this model.
        """
        with _MODEL_CACHE_LOCK:
            return self._model_caches.get_or_create(model)

    def get_structural_kernel(self, signature: tuple, build_fn=None) -> dict:
        """Get or create the shared kernel namespace for this signature.

        Two SEDModel instances with the same compile_signature() will return
        the same kernel dictionary, enabling sharing of JIT-compiled prediction
        functions. Touching an entry promotes it to MRU; LRU eviction occurs
        at max_kernel_entries.

        Parameters
        ----------
        signature : tuple
            Structural fingerprint from SEDModel.compile_signature().
        build_fn : callable, optional
            Unused; present for API symmetry with CompileCache.get_or_compile().
            The kernel cache is always created empty and populated lazily.

        Returns
        -------
        dict
            Mutable namespace for storing kernel functions keyed on signature.
        """
        with self._lock:
            if signature in self._kernel_cache:
                self._kernel_cache.move_to_end(signature)
                return self._kernel_cache[signature]
            if len(self._kernel_cache) >= self.max_kernel_entries:
                self._kernel_cache.popitem(last=False)
            self._kernel_cache[signature] = {}
            return self._kernel_cache[signature]

    def retire_structural_kernel(self, signature: tuple) -> None:
        """Drop the kernel namespace filed under ``signature``, if any.

        A structural kernel reads the model that built it when it is traced. A
        model mutated in place no longer has the structure its old signature
        names, so the kernel filed there must not be traced (or retraced) over
        it for another model. The next model with that signature builds its own.
        """
        with self._lock:
            self._kernel_cache.pop(signature, None)

    def clear(self) -> None:
        """Clear all cached entries (both model and kernel caches)."""
        with _MODEL_CACHE_LOCK, self._lock:
            self._model_caches.clear()
            self._kernel_cache.clear()


# Module-level singleton for backward compatibility.
_default_owner = ModelCacheOwner()


def get_model_cache(model: Any) -> dict:
    """Return the shared mutable namespace dict for *model*.

    .. deprecated::
        Use ModelCacheOwner.get_or_compile_model() instead.
    """
    warnings.warn(
        "get_model_cache() is deprecated; use ModelCacheOwner.get_or_compile_model() instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return _default_owner.get_or_compile_model(model)


def clear_model_cache(model: Any) -> None:
    """Drop *model*'s cached compiled functions (loss fns, JIT engines, etc.).

    Use after a state mutation that invalidates compiled artefacts
    (none on the build path: a rebuild returns a new model). The cache is
    repopulated lazily on next inference call. The cached artefacts are
    JIT-compiled functions; recomputing them is a one-time first-call cost.

    .. deprecated::
        Use ModelCacheOwner.get_or_compile_model() then manually pop the model,
        or construct a fresh ModelCacheOwner instance for isolation.
    """
    warnings.warn(
        "clear_model_cache() is deprecated; use a ModelCacheOwner instance instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    with _MODEL_CACHE_LOCK:
        _default_owner._model_caches.discard(model)


def get_structural_kernel_cache(signature: tuple) -> dict:
    """Return the shared kernel namespace for any model with this signature.

    Two SEDModel instances with the same compile_signature() will return
    the same kernel dictionary, enabling sharing of JIT-compiled prediction
    functions. Touching an entry promotes it to MRU; LRU eviction occurs
    at maxsize.

    Parameters
    ----------
    signature : tuple
        Structural fingerprint from SEDModel.compile_signature().

    Returns
    -------
    dict
        Mutable namespace for storing kernel functions keyed on signature.

    .. deprecated::
        Use ModelCacheOwner.get_structural_kernel() instead.
    """
    warnings.warn(
        "get_structural_kernel_cache() is deprecated; "
        "use ModelCacheOwner.get_structural_kernel() instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return _default_owner.get_structural_kernel(signature)


def clear_structural_kernel_cache() -> None:
    """Drop all cached prediction kernels.

    Called by clear_shared_caches(scope="all") and tengri.gc().

    .. deprecated::
        Use ModelCacheOwner.clear() instead.
    """
    warnings.warn(
        "clear_structural_kernel_cache() is deprecated; use ModelCacheOwner.clear() instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    _default_owner.clear()

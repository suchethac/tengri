# SPDX-License-Identifier: BSD-3-Clause
"""Transient inference state on model instances."""


class _ModelRuntime:
    """Provide a runtime slot outside the model's declared fields and serialized state."""

    __slots__ = ("_inference_caches",)

    def __getstate__(self):
        """Serialize model state without its compiled programs."""
        state = object.__getstate__(self)
        if isinstance(state, tuple):
            attrs, slots = state
            slots.pop("_inference_caches", None)
            return (attrs, slots) if slots else attrs
        return state

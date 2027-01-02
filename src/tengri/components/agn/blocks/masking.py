# SPDX-License-Identifier: BSD-3-Clause
r"""Normalization of NLR/BLR block returns for the composable AGN runner.

The composable AGN runner sums disc + lines + FeII + torus and masks only the
central-engine (disc + BLR) pieces; the spatially-extended narrow-line region
stays visible at all inclinations. This module normalizes an NLR or BLR block
return to a fixed ``(anisotropic, isotropic)`` ``L_lambda`` pair so the runner
can mask only the anisotropic central engine.
"""

from __future__ import annotations

import jax.numpy as jnp
from jax import Array

__all__ = ["split_lines_result"]


def split_lines_result(result: Array | tuple[Array, Array]) -> tuple[Array, Array]:
    """Normalize an NLR/BLR block return to ``(anisotropic, isotropic)`` L_lambda.

    An NLR or BLR block may return either a single ``L_lambda`` array (treated as
    fully anisotropic / maskable, the back-compatible default) or a
    ``(L_maskable, L_isotropic)`` tuple (e.g. BLR maskable, NLR isotropic). This
    collapses both forms to a fixed ``(aniso, iso)`` pair so the runner can mask
    only the anisotropic central engine. The branch is on the Python return type,
    which is static per block name; JIT-safe.

    Parameters
    ----------
    result : Array or tuple of (Array, Array)
        A lines block's return value.

    Returns
    -------
    tuple of (Array, Array)
        ``(L_anisotropic, L_isotropic)`` [erg/s/Å].
    """
    if isinstance(result, tuple):
        aniso, iso = result
        return jnp.asarray(aniso), jnp.asarray(iso)
    arr = jnp.asarray(result)
    return arr, jnp.zeros_like(arr)

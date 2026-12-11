# SPDX-License-Identifier: BSD-3-Clause
"""The Cue continuum sorts its wavelength grid with a precomputed index (no per-call sort).

``predict_continuum`` used to call ``jnp.argsort(cont_wav)`` on every evaluation, although
the continuum grid is a fixed property of the emulator. The index now travels with the
weights as ``CueWeights.cont_sort_idx`` (computed once at load, like ``batched_sort_idx``).
These tests pin the seam:

1. The lowered program, with the weights as a jit argument, holds no ``sort`` op.
2. The continuum output equals, exactly, the output from an explicit ``jnp.argsort`` of
   the same wavelength array.
"""

from __future__ import annotations

import os
import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest

pytestmark = pytest.mark.contract


def _weights_or_skip():
    from tengri.components.nebular import _DEFAULT_CUE_WEIGHTS_PATH
    from tengri.components.nebular.cue import load_cue_weights

    if not os.path.exists(_DEFAULT_CUE_WEIGHTS_PATH):
        pytest.skip(f"Cue weights file not found at {_DEFAULT_CUE_WEIGHTS_PATH}")
    return load_cue_weights(str(_DEFAULT_CUE_WEIGHTS_PATH))


_NN_PARAMS = jnp.array(
    [19.7, 5.3, 1.6, 0.6, 3.9, 0.01, 0.2, 48.5, 2.0, 0.0, 0.0, 0.0],
    dtype=jnp.float32,
)
_GAS_LOGQ = jnp.asarray(48.5)
_GAS_LOGQION = jnp.asarray(52.0)


_SORT_OP = re.compile(r'"?stablehlo\.sort"?[\s(]')


def test_cue_continuum_program_has_no_sort_op():
    from tengri.components.nebular.cue import predict_continuum

    weights = _weights_or_skip()

    def fn(w, nn_params, gas_logq, gas_logqion):
        return predict_continuum(nn_params, w, gas_logq, gas_logqion)

    text = jax.jit(fn).lower(weights, _NN_PARAMS, _GAS_LOGQ, _GAS_LOGQION).as_text()

    # Control: an explicit argsort of the same grid must show the sort op, so the
    # pattern below is known to match this JAX version's lowering.
    control = jax.jit(lambda c: jnp.argsort(c)).lower(jnp.asarray(weights.cont_wav)).as_text()
    if not _SORT_OP.search(control):
        ops = sorted(set(re.findall(r"stablehlo\.(\w+)", control)))
        print(f"control ops (no sort found): {ops}")
    assert _SORT_OP.search(control), "control argsort lowering has no stablehlo.sort op"
    assert _SORT_OP.search(text) is None


def test_cue_continuum_matches_explicit_argsort_exactly():
    from tengri.components.nebular.cue import predict_continuum

    weights = _weights_or_skip()
    explicit_idx = np.asarray(jnp.argsort(jnp.asarray(weights.cont_wav)))
    reference_weights = weights._replace(cont_sort_idx=explicit_idx)

    wav, lum = predict_continuum(_NN_PARAMS, weights, _GAS_LOGQ, _GAS_LOGQION)
    ref_wav, ref_lum = predict_continuum(_NN_PARAMS, reference_weights, _GAS_LOGQ, _GAS_LOGQION)

    np.testing.assert_array_equal(np.asarray(wav), np.asarray(ref_wav))
    np.testing.assert_array_equal(np.asarray(lum), np.asarray(ref_lum))

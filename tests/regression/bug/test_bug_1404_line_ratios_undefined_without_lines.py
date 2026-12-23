# SPDX-License-Identifier: BSD-3-Clause
"""A line ratio is NaN when a line it needs is not emitted (#1404).

Both lines were clamped to the same floor, so a galaxy with no line emission
(``neb_fesc=1``) reported ``log10(floor / floor) = 0``: a measured ratio of one.
"""

from __future__ import annotations

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri.components.nebular import component as neb
from tengri.utils.sed_quantities import KEY_LINES

pytestmark = pytest.mark.regression_bug

#: property function, numerator lines, denominator line, whether it is a log10
_RATIOS = [
    (neb._bpt_nii_fn, ("nii_6584",), "halpha", True),
    (neb._bpt_sii_fn, ("sii_6717", "sii_6731"), "halpha", True),
    (neb._o3hb_fn, ("oiii_5007",), "hbeta", True),
    (neb._r23_fn, ("oii", "oiii_4959", "oiii_5007"), "hbeta", True),
    (neb._o32_fn, ("oiii_5007",), "oii", True),
    (neb._balmer_decrement_fn, ("halpha",), "hbeta", False),
]
_IDS = [fn.__name__ for fn, *_ in _RATIOS]
_NAMES = sorted({n for _, nums, den, _ in _RATIOS for n in (*nums, den)})
_WAVES = jnp.asarray([KEY_LINES[n][0] for n in _NAMES])
_LUMS = {n: 1e7 * (i + 1.0) for i, n in enumerate(_NAMES)}


def _state(lums):
    values = jnp.stack([jnp.asarray(lums[n], dtype=float) for n in _NAMES])
    return SimpleNamespace(derived={"line_waves": _WAVES, "line_lums": values})


@pytest.mark.parametrize(("fn", "nums", "den", "is_log"), _RATIOS, ids=_IDS)
def test_ratio_is_nan_when_a_needed_line_is_absent(fn, nums, den, is_log):
    """No lines at all, no numerator, and no denominator each give NaN, also under jit."""
    for absent in (_NAMES, nums, (den,)):
        state = _state({**_LUMS, **dict.fromkeys(absent, 0.0)})
        assert jnp.isnan(fn(state, {})), f"{fn.__name__} without {absent}"
        jitted = jax.jit(lambda lums, fn=fn: fn(_state(lums), {}))
        assert jnp.isnan(jitted({**_LUMS, **dict.fromkeys(absent, 0.0)}))


@pytest.mark.parametrize(("fn", "nums", "den", "is_log"), _RATIOS, ids=_IDS)
def test_ratio_of_emitted_lines_is_the_plain_ratio(fn, nums, den, is_log):
    """Emitted lines give the plain ratio, with the analytic gradient in the denominator."""
    ratio = sum(_LUMS[n] for n in nums) / _LUMS[den]
    np.testing.assert_allclose(
        fn(_state(_LUMS), {}), np.log10(ratio) if is_log else ratio, rtol=1e-12
    )
    grad = jax.grad(lambda x: fn(_state({**_LUMS, den: x}), {}))(_LUMS[den])
    expected = -1.0 / (_LUMS[den] * np.log(10.0)) if is_log else -ratio / _LUMS[den]
    np.testing.assert_allclose(grad, expected, rtol=1e-10)

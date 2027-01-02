# SPDX-License-Identifier: BSD-3-Clause
"""The two-screen dust functions take a young-star share, and refuse ages in years (#4792)."""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri.components.dust._apply import (
    resolve_dust_law,
    two_component_dust,
    two_component_dust_fast,
    two_component_dust_separable,
)

pytestmark = pytest.mark.contract

WAVE = jnp.linspace(1000.0, 30000.0, 50)
POWER_LAW = resolve_dust_law("power_law")
SCREENS = {
    "two_component_dust": partial(two_component_dust, law_bc="power_law", law_diff="power_law"),
    "separable": partial(two_component_dust_separable, law_bc_fn=POWER_LAW, law_diff_fn=POWER_LAW),
    "fast": partial(two_component_dust_fast, law_bc="power_law", law_diff="power_law"),
}


@pytest.mark.parametrize("screen", SCREENS.values(), ids=SCREENS.keys())
@pytest.mark.parametrize("bad", [[1e6, 1e8, 1e10], [0.0, np.nan, 1.0], [0.0, -0.1, 1.0]])
def test_a_value_that_is_not_a_share_raises(screen, bad):
    with pytest.raises(ValueError, match="share"):
        screen(WAVE, jnp.array(bad), 1.0, 0.3)


@pytest.mark.parametrize("screen", SCREENS.values(), ids=SCREENS.keys())
def test_a_share_passes_eagerly_and_under_jit(screen):
    """Both a traced share and a fixed share inside a jitted function still work."""
    share = jnp.array([1.0, 0.4, 0.0])
    eager = screen(WAVE, share, 1.0, 0.3)
    traced = jax.jit(lambda y: screen(WAVE, y, 1.0, 0.3))(share)
    fixed = jax.jit(lambda tau: screen(WAVE, share, tau, 0.3))(1.0)
    np.testing.assert_allclose(traced, eager, rtol=1e-12)
    np.testing.assert_allclose(fixed, eager, rtol=1e-12)
    assert float(eager[0, 0]) < float(eager[1, 0]) < float(eager[2, 0])

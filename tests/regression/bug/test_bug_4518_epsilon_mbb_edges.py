# SPDX-License-Identifier: BSD-3-Clause
"""The dust emission is linear in ``epsilon_mbb`` on [0, 1], edges included (#4518)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri.components.dust.emission.analytic import _closures
from tengri.components.dust.emission.analytic.graybody import GraybodyIRSEDComponent
from tengri.components.dust.emission.analytic.modified_blackbody import (
    ModifiedBlackbodyIRSEDComponent,
)

pytestmark = pytest.mark.regression_bug

_WAVE = jnp.geomspace(1e4, 1e8, 400)


def _closure(name):
    def total(eps):
        return jnp.sum(getattr(_closures, name)(_WAVE, 1e10, dust_epsilon_mbb=eps))

    return total


def _table(cls):
    amplitude = object.__new__(cls).lookup_amplitude
    return lambda eps: amplitude({"epsilon_mbb": eps})


@pytest.mark.parametrize(
    "total",
    [
        pytest.param(_closure("modified_blackbody"), id="modified_blackbody"),
        pytest.param(_closure("graybody"), id="graybody"),
        pytest.param(_table(ModifiedBlackbodyIRSEDComponent), id="modified_blackbody_table"),
        pytest.param(_table(GraybodyIRSEDComponent), id="graybody_table"),
    ],
)
def test_epsilon_mbb_gradient_is_whole_at_the_edges(total):
    full = float(total(jnp.asarray(1.0)))
    for eps in (0.0, 0.5, 1.0):
        assert float(total(jnp.asarray(eps))) == pytest.approx(eps * full, rel=1e-12, abs=0.0)
        np.testing.assert_allclose(jax.grad(total)(eps), full, rtol=1e-10)
    assert float(total(jnp.asarray(-0.1))) == 0.0
    assert float(total(jnp.asarray(1.1))) == full

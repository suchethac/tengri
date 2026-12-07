# SPDX-License-Identifier: BSD-3-Clause
"""Regression (#3431): the tabulated DL07 template must not clip out-of-grid inputs.

The DL07 callable clipped ``dust_umin`` and ``dust_qpah`` onto their grid edges with
``jnp.clip``, so ``q_PAH = 6`` and ``q_PAH = 4.58`` returned bit-identical SEDs, and a
negative ``dust_gamma_dl`` integrated to a non-positive template that ``safe_ratio``
turned into an all-zero SED. Build and flat-parameter paths already refuse explicit
out-of-grid values (``grid_support``) and out-of-range ``dust_gamma_dl`` (the declared
``bound_check``); this module pins the component itself. Concrete inputs are checked at
the callable, using the same containment test as ``grid_support``; traced inputs cannot
raise under ``jit``, so they are governed by the build-time check.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri._data_setup import find_data_str
from tengri.components.dust.emission_templates import create_dl07_from_grid
from tengri.config.exceptions import ParameterError

pytestmark = pytest.mark.regression_bug

_WAVE = np.geomspace(1.0e4, 1.0e8, 300)  # Angstrom
_L_ABS = 1.0e45


@pytest.fixture(scope="module")
def dl07():
    path = find_data_str("dl07_templates.h5")
    if path is None:
        pytest.skip("data/dl07_templates.h5 not installed")
    return create_dl07_from_grid(path)


def _sed(dl07, **params):
    return np.asarray(dl07(jnp.asarray(_WAVE), _L_ABS, **params))


@pytest.mark.parametrize(
    ("name", "value"),
    [("dust_qpah", 6.0), ("dust_qpah", -1.0), ("dust_umin", 50.0), ("dust_umin", 0.01)],
)
def test_out_of_grid_value_is_refused_not_clipped(dl07, name, value):
    kwargs = {"dust_umin": 1.0, "dust_qpah": 2.5, "dust_gamma_dl": 0.01}
    kwargs[name] = value
    with pytest.raises(ParameterError, match=name):
        _sed(dl07, **kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"dust_umin": 25.0, "dust_qpah": 4.58, "dust_gamma_dl": 0.01},
        {"dust_umin": 0.1, "dust_qpah": 0.47, "dust_gamma_dl": 0.0},
        {"dust_umin": 1.0, "dust_qpah": 2.5, "dust_gamma_dl": 1.0},
    ],
)
def test_grid_edges_are_accepted(dl07, kwargs):
    sed = _sed(dl07, **kwargs)
    assert np.all(np.isfinite(sed))
    assert sed.max() > 0.0


@pytest.mark.parametrize("gamma", [-0.1, 1.5])
def test_gamma_outside_unit_interval_is_refused_not_zero(dl07, gamma):
    with pytest.raises(ParameterError, match="dust_gamma_dl"):
        _sed(dl07, dust_umin=1.0, dust_qpah=2.5, dust_gamma_dl=gamma)


def test_traced_in_grid_inputs_match_eager(dl07):
    eager = _sed(dl07, dust_umin=3.0, dust_qpah=2.0, dust_gamma_dl=0.05)

    @jax.jit
    def traced(umin):
        return dl07(jnp.asarray(_WAVE), _L_ABS, dust_umin=umin, dust_qpah=2.0, dust_gamma_dl=0.05)

    np.testing.assert_allclose(np.asarray(traced(3.0)), eager, rtol=1e-10)


def test_build_path_still_refuses_explicit_out_of_grid_umin():
    # The build-time mechanism this fix defers to: an explicit Fixed value past the grid.
    from tengri import DEFAULT
    from tengri.parameters import parse_groups
    from tengri.parameters.priors import Fixed

    with pytest.raises(ParameterError, match="dust_umin"):
        parse_groups(
            sfh={"type": "dpl"},
            redshift=0.1,
            dust_emission={"type": "dl07", "umin": Fixed(50.0), "all_params": Fixed(DEFAULT)},
        )

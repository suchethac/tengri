# SPDX-License-Identifier: BSD-3-Clause
"""Build-time warning for redshift priors beyond narayanan_z support (#3470 item 6)."""

from __future__ import annotations

import warnings

import jax
import jax.numpy as jnp
import pytest

from tengri.components.dust.attenuation import narayanan_z
from tengri.config.exceptions import GridSupportWarning
from tengri.parameters import Fixed, Uniform, parse_groups

pytestmark = pytest.mark.regression_bug


def _build(z, law="narayanan_z", match="narayanan_z"):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        parse_groups(
            sfh={"type": "dpl"},
            dust_attenuation={"type": "two_component", "law": law},
            redshift=z,
        )
    return [
        item.message
        for item in caught
        if isinstance(item.message, GridSupportWarning) and match in str(item.message)
    ]


def test_prior_above_the_table_warns():
    found = _build(Uniform(0.0, 8.0))
    assert len(found) == 1
    assert found[0].redshift_hi == 8.0
    assert found[0].support_hi == 6.0


def test_prior_inside_the_table_is_silent():
    assert _build(Uniform(0.0, 5.0)) == []
    assert _build(Fixed(2.0)) == []


def test_a_law_that_reads_no_redshift_is_silent():
    assert _build(Uniform(0.0, 8.0), law="calzetti", match="dust law") == []


def test_gradient_above_six_is_zero_and_below_is_live():
    wave = jnp.asarray([3000.0, 5500.0, 10000.0])

    def f(z):
        return jnp.sum(narayanan_z(wave, z))

    assert abs(float(jax.grad(f)(3.5))) > 1e-4
    assert float(jax.grad(f)(7.5)) == 0.0

# SPDX-License-Identifier: BSD-3-Clause
"""AGN gradients are right where a line factor or the black hole spin is exactly 0.

A line luminosity is linear in its covering fraction and efficiency, so the slope at 0 is the
luminosity at 1. The innermost stable orbit of Bardeen, Press and Teukolsky (1972, ApJ, 178, 347)
falls as ``6 - 4 sqrt(2/3) a`` at small spin. Both slopes used to be lost, one to ``log10`` of the
factor and the other to a clip and a square root of round-off.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri import DEFAULT, Fixed, SEDModel, Uniform
from tengri.components.agn._nt_emissivity import A_MAX, isco_radius, nt_rt
from tengri.components.agn.blocks.blr import blr_analytic_block, blr_analytic_line_power
from tengri.components.agn.blocks.feii import (
    boroson_green_feii_block,
    boroson_green_feii_line_power,
)
from tengri.components.agn.blocks.nlr import nlr_analytic_block
from tengri.components.agn.nlr_cloudy import _lines_to_lnu
from tengri.utils.sed_quantities import LOG10_L_SUN

pytestmark = pytest.mark.regression_bug

_WAVE = np.linspace(4000.0, 7000.0, 400)
_BLOCKS = {
    "blr": (blr_analytic_block, ("agn_blr_cf", "agn_blr_line_efficiency")),
    "feii": (boroson_green_feii_block, ("agn_blr_cf", "agn_blr_line_efficiency")),
    "nlr": (nlr_analytic_block, ("agn_nlr_cf", "agn_nlr_line_efficiency")),
}
_CASES = [(block, name) for block, (_, names) in _BLOCKS.items() for name in names]


def _build(ssp, obs, agn):
    return SEDModel.build(
        ssp_data=ssp,
        observation=obs,
        sfh={"type": "dpl", "all_params": Fixed(DEFAULT)},
        redshift=Fixed(0.1),
        agn={"type": "composable", "other_params": Fixed(DEFAULT), **agn},
    )


def _gradient_and_one_sided_slope(model, name, at, step):
    reference = model.predict_photometry({name: at + 10.0 * step})

    def scaled_flux(value):
        return jnp.sum(model.predict_photometry({name: value}) / reference)

    flux = [float(scaled_flux(at + k * step)) for k in range(3)]
    one_sided = (-3.0 * flux[0] + 4.0 * flux[1] - flux[2]) / (2.0 * step)
    return float(jax.grad(scaled_flux)(at)), one_sided


@pytest.mark.parametrize("norm", ["cigale_joint", "conserving", "independent"])
@pytest.mark.parametrize(("block", "name"), _CASES)
def test_line_factor_gradient_at_zero_matches_the_one_sided_slope(
    synthetic_ssp_wide, synthetic_tophat_obs, block, name, norm
):
    kind = "boroson_green" if block == "feii" else "analytic"
    factor = {name.removeprefix("agn_"): Uniform(0.0, 1.0)}
    agn = {"norm": norm, "disc": {"type": "multicolor"}}
    if block == "feii":
        agn["feii"] = {"type": kind, "fe2_strength": 1.0, "other_params": Fixed(DEFAULT)}
        agn["blr"] = {"type": "analytic", **factor, "other_params": Fixed(DEFAULT)}
    else:
        agn[block] = {"type": kind, **factor, "other_params": Fixed(DEFAULT)}
    model = _build(synthetic_ssp_wide, synthetic_tophat_obs, agn)
    gradient, one_sided = _gradient_and_one_sided_slope(model, name, 0.0, 1e-4)
    assert abs(one_sided) > 1e-6
    assert gradient == pytest.approx(one_sided, rel=1e-4)


@pytest.mark.parametrize(("block", "name"), _CASES)
def test_line_factor_slope_at_zero_is_the_spectrum_at_one(block, name):
    function, _ = _BLOCKS[block]

    def spectrum(value):
        # A disc of 1 erg/s keeps the derivative of the sum in the range of both precisions.
        strength = {"agn_fe2_strength": 1.0} if block == "feii" else {}
        disc = (-LOG10_L_SUN, jnp.asarray(1.0))
        out = function(jnp.asarray(_WAVE), *disc, **strength, **{name: value})
        return jnp.sum(out[1] if isinstance(out, tuple) else out)

    at_one = float(spectrum(1.0))
    assert at_one > 0.0
    assert float(jax.grad(spectrum)(0.0)) == pytest.approx(at_one, rel=1e-12)
    with jax.enable_x64(False):
        # Against float32 itself: rounded wavelengths shift a narrow line by more than 1e-5.
        at_one = float(spectrum(jnp.float32(1.0)))
        assert at_one > 0.0
        assert float(jax.grad(spectrum)(jnp.float32(0.0))) == pytest.approx(at_one, rel=1e-5)


@pytest.mark.parametrize("power", [blr_analytic_line_power, boroson_green_feii_line_power])
def test_line_power_slope_at_zero_is_the_power_at_one(power):
    def of(value):
        return power(0.0, jnp.asarray(1e44), agn_blr_cf=value)

    assert float(of(0.0)) == 0.0
    assert float(jax.grad(of)(0.0)) == pytest.approx(float(of(1.0)), rel=1e-12)


def test_tabulated_lines_are_linear_in_the_covering_fraction():
    def spectrum(covering_fraction):
        return _lines_to_lnu(
            jnp.asarray(_WAVE),
            jnp.asarray([4862.68, 5008.24]),
            jnp.asarray([8.0, 9.0]),
            500.0,
            covering_fraction,
        )

    unit = spectrum(1.0)
    np.testing.assert_allclose(jax.jacfwd(spectrum)(0.0), unit, rtol=1e-12)
    np.testing.assert_allclose(spectrum(0.3), 0.3 * unit, rtol=1e-12)
    with jax.enable_x64(False):
        dark = np.asarray(spectrum(jnp.float32(0.0)))
    assert np.all(dark == 0.0)


@pytest.mark.parametrize("x64", [True, False], ids=["float64", "float32"])
def test_isco_radius_slope_at_zero_spin(x64):
    with jax.enable_x64(x64):
        radius, slope = jax.value_and_grad(isco_radius)(jnp.asarray(0.0))
        assert float(radius) == pytest.approx(6.0, rel=1e-6)
        assert float(slope) == pytest.approx(-4.0 * math.sqrt(2.0 / 3.0), rel=1e-6)


@pytest.mark.parametrize("x64", [True, False], ids=["float64", "float32"])
def test_disc_emissivity_slope_at_zero_spin(x64):
    with jax.enable_x64(True):
        flux = [float(nt_rt(3.0, k * 1e-4)) for k in range(3)]
    one_sided = (-3.0 * flux[0] + 4.0 * flux[1] - flux[2]) / 2e-4
    with jax.enable_x64(x64):
        slope = float(jax.grad(nt_rt, argnums=1)(jnp.asarray(3.0), jnp.asarray(0.0)))
    # The spin floor of 1e-9 moves the first difference by 1.5e-5 of the slope.
    assert slope == pytest.approx(one_sided, rel=1e-4)


@pytest.mark.parametrize("disc", ["kubota_done", "multicolor"])
@pytest.mark.parametrize(("spin", "step"), [(0.0, 1e-4), (A_MAX, -1e-6)], ids=["zero", "maximum"])
def test_spin_gradient_matches_the_one_sided_slope_at_both_ends(
    synthetic_ssp_wide, synthetic_tophat_obs, disc, spin, step
):
    agn = {"disc": {"type": disc, "a_spin": Uniform(0.0, A_MAX), "other_params": Fixed(DEFAULT)}}
    model = _build(synthetic_ssp_wide, synthetic_tophat_obs, agn)
    gradient, one_sided = _gradient_and_one_sided_slope(model, "agn_a_spin", spin, step)
    assert abs(one_sided) > 1e-6
    assert gradient == pytest.approx(one_sided, rel=1e-3)

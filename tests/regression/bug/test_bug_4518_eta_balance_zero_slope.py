# SPDX-License-Identifier: BSD-3-Clause
"""``dust_eta_balance`` has a live slope at zero on every dust attenuation path.

``L_IR = eta * L_absorbed`` is linear in eta for eta >= 0, so the photometry slope at eta = 0 is
the one-sided finite difference. Negative eta is unphysical: it must give the photometry of eta = 0
and a zero slope.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri import DEFAULT, Fixed, Observation, Photometry, SEDModel, Uniform, WavePrecomp
from tengri.components.dust.emission.analytic.modified_blackbody import (
    ModifiedBlackbodyIRSEDComponent,
)
from tengri.observation.photometry import FilterCurve

pytestmark = pytest.mark.regression_bug

_DATA_DIR = Path(__file__).resolve().parents[3] / "data"
_DALE_FILE = _DATA_DIR / "dale2014_templates.h5"
_BOSA_FILE = _DATA_DIR / "bosa_templates.h5"
_DH02_FILE = _DATA_DIR / "dh02_ce01_grid.h5"
_WG00_FILE = _DATA_DIR / "wg00_attenuation_grid.h5"

TWO_COMPONENT = {
    "type": "two_component",
    "law": "calzetti",
    "all_params": Fixed(DEFAULT),
    "tau_bc": 0.5,
    "tau_diff": 0.3,
}
SINGLE_COMPONENT = {
    "type": "single_component",
    "law": "calzetti",
    "all_params": Fixed(DEFAULT),
    "tau_v": 0.5,
}
AGE_BINNED = {
    "type": "age_binned",
    "screens": [
        {"law": "calzetti", "window_log_yr": (None, 7.0)},
        {"law": "calzetti", "window_log_yr": (None, None)},
    ],
    "all_params": Fixed(DEFAULT),
}
WG00 = {"type": "wg00", "all_params": Fixed(DEFAULT), "tau_v": 0.5}

_ATTENUATIONS = [
    pytest.param(TWO_COMPONENT, id="two_component"),
    pytest.param(SINGLE_COMPONENT, id="single_component"),
    pytest.param(AGE_BINNED, id="age_binned"),
    pytest.param(
        WG00,
        id="wg00",
        marks=pytest.mark.skipif(not _WG00_FILE.is_file(), reason="WG00 grid data not present"),
    ),
]

_EMISSIONS = [
    pytest.param("modified_blackbody", id="modified_blackbody"),
    pytest.param(
        "dale2014",
        id="dale2014",
        marks=pytest.mark.skipif(
            not _DALE_FILE.is_file(), reason="Dale 2014 templates not present"
        ),
    ),
]

# These apply the infrared luminosity inside their own predict.
_OWN_SCALE_EMISSIONS = [
    pytest.param("energy_balance_split", id="energy_balance_split"),
    pytest.param(
        "bosa",
        id="bosa",
        marks=pytest.mark.skipif(not _BOSA_FILE.is_file(), reason="BOSA templates not present"),
    ),
    pytest.param(
        "dh02_ce01",
        id="dh02_ce01",
        marks=pytest.mark.skipif(not _DH02_FILE.is_file(), reason="DH02 templates not present"),
    ),
]


BANDS = (3500.0, 6200.0, 3.0e5, 5.0e6)


def _tophat(center: float, frac: float = 0.16, n: int = 40) -> FilterCurve:
    wave = jnp.linspace(center * (1.0 - frac), center * (1.0 + frac), n)
    trans = jnp.sin(jnp.linspace(0.0, jnp.pi, n)) * 0.6
    return FilterCurve(wave=wave, trans=trans, name=f"b{int(center)}")


def _obs(centers) -> Observation:
    # The synthetic_tophat_obs fixture has no infrared band, so the re-emitted
    # luminosity would not reach the photometry. The 30 and 500 micron bands do.
    return Observation(photometry=Photometry(filters=tuple(_tophat(c) for c in centers)))


def _emission(engine: str, eta) -> dict:
    return {"type": engine, "eta_balance": eta, "other_params": Fixed(DEFAULT)}


def _build(
    ssp, dust_attenuation: dict, dust_emission: dict, *, approx=None, bands=BANDS
) -> SEDModel:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return SEDModel.build(
            ssp_data=ssp,
            observation=_obs(bands),
            approx=approx,
            sfh={"type": "const", "all_params": Fixed(DEFAULT)},
            dust_attenuation=dust_attenuation,
            dust_emission=dust_emission,
            neb={"type": "none"},
            redshift=Fixed(0.5),
        )


def _gradient_and_one_sided_slope(model, name, at, step):
    reference = model.predict_photometry({name: at + 10.0 * step})

    def scaled_flux(value):
        return jnp.sum(model.predict_photometry({name: value}) / reference)

    flux = [float(scaled_flux(at + k * step)) for k in range(3)]
    one_sided = (-3.0 * flux[0] + 4.0 * flux[1] - flux[2]) / (2.0 * step)
    return float(jax.grad(scaled_flux)(at)), one_sided


@pytest.mark.parametrize("emission", _EMISSIONS)
@pytest.mark.parametrize("attenuation", _ATTENUATIONS)
def test_eta_slope_at_zero_matches_the_one_sided_slope(synthetic_ssp_wide, attenuation, emission):
    model = _build(synthetic_ssp_wide, attenuation, _emission(emission, Uniform(0.0, 2.0)))
    gradient, one_sided = _gradient_and_one_sided_slope(model, "dust_eta_balance", 0.0, 1e-4)
    assert abs(one_sided) > 1e-6
    assert gradient == pytest.approx(one_sided, rel=1e-4)


@pytest.mark.parametrize("approx", [None, WavePrecomp()], ids=["exact", "wave_precomp"])
@pytest.mark.parametrize("emission", _OWN_SCALE_EMISSIONS)
def test_eta_slope_at_zero_where_the_model_sets_its_own_scale(
    synthetic_ssp_wide, emission, approx
):
    model = _build(
        synthetic_ssp_wide, TWO_COMPONENT, _emission(emission, Uniform(0.0, 2.0)), approx=approx
    )
    gradient, one_sided = _gradient_and_one_sided_slope(model, "dust_eta_balance", 0.0, 1e-4)
    assert abs(one_sided) > 1e-6
    assert gradient == pytest.approx(one_sided, rel=1e-4)


def test_agn_infrared_slope_at_zero(synthetic_ssp_wide):
    emission = _emission("energy_balance_split", Fixed(1.0)) | {"L_agn_ir": Uniform(0.0, 1e44)}
    model = _build(synthetic_ssp_wide, TWO_COMPONENT, emission)
    gradient, one_sided = _gradient_and_one_sided_slope(model, "dust_L_agn_ir", 0.0, 1e40)
    assert abs(one_sided) > 0.0
    assert gradient == pytest.approx(one_sided, rel=1e-4)


@pytest.mark.parametrize("emission", _EMISSIONS)
def test_eta_slope_at_zero_with_wave_precomp(synthetic_ssp_wide, emission):
    model = _build(
        synthetic_ssp_wide,
        TWO_COMPONENT,
        _emission(emission, Uniform(0.0, 2.0)),
        approx=WavePrecomp(),
    )
    gradient, one_sided = _gradient_and_one_sided_slope(model, "dust_eta_balance", 0.0, 1e-4)
    assert abs(one_sided) > 1e-6
    assert gradient == pytest.approx(one_sided, rel=1e-4)


@pytest.mark.parametrize("attenuation", _ATTENUATIONS)
def test_zero_eta_matches_a_model_without_ir_reemission(synthetic_ssp_wide, attenuation):
    dark = _build(synthetic_ssp_wide, attenuation, {"type": "none"})
    live = _build(
        synthetic_ssp_wide, attenuation, _emission("modified_blackbody", Uniform(0.0, 2.0))
    )
    without_ir = np.asarray(dark.predict_photometry({}))
    at_zero = np.asarray(live.predict_photometry({"dust_eta_balance": 0.0}))
    at_one = np.asarray(live.predict_photometry({"dust_eta_balance": 1.0}))
    at_two = np.asarray(live.predict_photometry({"dust_eta_balance": 2.0}))
    assert np.all(at_one[2:] > 10.0 * at_zero[2:])
    # A dust template adds wavelength nodes, which moves the infrared starlight by about 1e-5.
    np.testing.assert_allclose(at_zero, without_ir, rtol=1e-4)
    np.testing.assert_allclose(at_two - at_zero, 2.0 * (at_one - at_zero), rtol=1e-10)


@pytest.mark.parametrize("attenuation", _ATTENUATIONS)
def test_negative_eta_matches_zero_eta_with_zero_slope(synthetic_ssp_wide, attenuation):
    model = _build(
        synthetic_ssp_wide, attenuation, _emission("modified_blackbody", Uniform(0.0, 2.0))
    )
    at_zero = np.asarray(model.predict_photometry({"dust_eta_balance": 0.0}))
    at_negative = np.asarray(model.predict_photometry({"dust_eta_balance": -0.5}))
    np.testing.assert_allclose(at_negative, at_zero, rtol=1e-12)

    def scaled_flux(value):
        return jnp.sum(model.predict_photometry({"dust_eta_balance": value}))

    slope = float(jax.grad(scaled_flux)(-0.5))
    assert np.isfinite(slope)
    assert slope == 0.0


@pytest.mark.parametrize("emission", _EMISSIONS)
def test_float32_slope_at_zero_matches_float64(synthetic_ssp_wide, emission):
    # Without the 500 micron band: this faint source gives 1e-38 there, below the float32 range.
    model = _build(
        synthetic_ssp_wide,
        TWO_COMPONENT,
        _emission(emission, Uniform(0.0, 2.0)),
        bands=BANDS[:3],
    )
    gradient64, one_sided64 = _gradient_and_one_sided_slope(model, "dust_eta_balance", 0.0, 1e-4)
    assert abs(one_sided64) > 1e-6

    # The reference is computed in float64 and divided out in float32, as in the helper.
    reference = np.asarray(model.predict_photometry({"dust_eta_balance": 1e-3}))
    with jax.enable_x64(False):

        def scaled_flux(value):
            return jnp.sum(model.predict_photometry({"dust_eta_balance": value}) / reference)

        gradient32 = float(jax.grad(scaled_flux)(jnp.float32(0.0)))
    assert np.isfinite(gradient32)
    assert gradient32 != 0.0
    assert gradient32 == pytest.approx(gradient64, rel=1e-3)


@pytest.mark.parametrize("attenuation", _ATTENUATIONS)
def test_published_infrared_luminosity_has_a_live_slope(synthetic_ssp_wide, attenuation):
    model = _build(
        synthetic_ssp_wide, attenuation, _emission("modified_blackbody", Uniform(0.0, 2.0))
    )

    def luminosity(eta):
        return model.predict_state({"dust_eta_balance": eta}).derived["L_ir"]

    unit = float(luminosity(1.0))
    assert unit > 0.0
    assert float(luminosity(0.0)) == 0.0
    assert float(jax.grad(luminosity)(0.0)) == pytest.approx(unit, rel=1e-12)


@pytest.mark.parametrize("factor", [0.0, 1e-3, 1.0])
def test_float32_reverse_gradient_in_the_factor_does_not_overflow(factor):
    """A factor applied before the scale needs 10**43.5 in reverse mode: inf in float32."""
    component = ModifiedBlackbodyIRSEDComponent()
    shape = [3e-13, 1e-13, 5e-14]
    with jax.enable_x64(False):
        sed = jnp.asarray(shape, dtype=jnp.float32)

        def total(x):
            return jnp.sum(component._restore_l_ir_scale(sed, {}, jnp.float32(43.5), x)[0])

        gradient = float(jax.grad(total)(jnp.float32(factor)))
    assert gradient == pytest.approx(sum(shape) * 10**43.5, rel=1e-4)

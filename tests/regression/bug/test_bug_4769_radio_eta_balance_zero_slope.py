# SPDX-License-Identifier: BSD-3-Clause
"""The star-forming radio flux has a live slope in ``dust_eta_balance`` at zero.

``L_IR = eta * L_absorbed`` and every star-forming radio term is proportional to ``L_IR`` (Bell
2003, ApJ 586, 794 and the calibrations built on it), so a radio band is linear in eta and its
slope at eta = 0 is the flux gained between eta = 0 and eta = 1.
"""

from __future__ import annotations

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri import DEFAULT, Fixed, Observation, Photometry, SEDModel, Uniform, WavePrecomp
from tengri.components.radio.component import RadioSEDComponent, RadioSEDComponentConfig
from tengri.observation.photometry import FilterCurve

pytestmark = pytest.mark.regression_bug

_SF_TYPES = ("bell2003", "bell2003_split", "delvecchio2021", "mccheyne2022")
_WINDOWS = ("total", "tir", "fir")
_PATHS = [pytest.param(None, id="exact"), pytest.param(WavePrecomp(), id="wave_precomp")]


def _build(ssp, sf_type, window, approx, *, temperature=None):
    wave = jnp.linspace(2.5e9, 3.5e9, 40)  # 30 cm
    band = FilterCurve(wave=wave, trans=jnp.sin(jnp.linspace(0.0, jnp.pi, 40)), name="b30cm")
    emission = {"type": "modified_blackbody", "eta_balance": Uniform(0.0, 2.0)}
    if temperature is not None:
        emission["T"] = temperature
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return SEDModel.build(
            ssp_data=ssp,
            observation=Observation(photometry=Photometry(filters=(band,))),
            approx=approx,
            sfh={"type": "const", "all_params": Fixed(DEFAULT)},
            dust_attenuation={
                "type": "two_component",
                "law": "calzetti",
                "all_params": Fixed(DEFAULT),
                "tau_bc": 0.5,
                "tau_diff": 0.3,
            },
            dust_emission={**emission, "other_params": Fixed(DEFAULT)},
            radio={"sf": {"type": sf_type, "ir_window": window}, "agn": {"type": "none"}},
            neb={"type": "none"},
            redshift=Fixed(0.5),
        )


def _slope_and_gain(model, params=None):
    """Gradient at eta = 0 and the flux gained from eta = 0 to 1, both over the flux at 1."""
    params = params or {}

    def flux(eta):
        return model.predict_photometry({**params, "dust_eta_balance": eta})[0]

    reference = np.asarray(flux(1.0))
    gain = float((flux(1.0) - flux(0.0)) / reference)
    return float(jax.grad(lambda eta: flux(eta) / reference)(0.0)), gain, reference


@pytest.mark.parametrize("approx", _PATHS)
@pytest.mark.parametrize("window", _WINDOWS)
@pytest.mark.parametrize("sf_type", _SF_TYPES)
def test_radio_slope_at_zero_is_the_flux_per_unit_eta(synthetic_ssp_wide, sf_type, window, approx):
    slope, gain, reference = _slope_and_gain(_build(synthetic_ssp_wide, sf_type, window, approx))
    assert reference > 0.0
    assert gain == pytest.approx(1.0, abs=1e-3)  # the radio carries this band
    assert slope == pytest.approx(gain, rel=1e-10)


def test_radio_slope_at_zero_with_a_free_dust_shape(synthetic_ssp_wide):
    """A free dust temperature leaves no tabulated window share: the SED itself is integrated."""
    model = _build(
        synthetic_ssp_wide, "bell2003", "fir", WavePrecomp(), temperature=Uniform(20.0, 60.0)
    )
    slope, gain, _ = _slope_and_gain(model, {"dust_T": 35.0})
    assert gain == pytest.approx(1.0, abs=1e-3)
    assert slope == pytest.approx(gain, rel=1e-10)


@pytest.mark.parametrize("approx", _PATHS)
@pytest.mark.parametrize("window", _WINDOWS)
def test_float32_radio_slope_at_zero_matches_float64(synthetic_ssp_wide, window, approx):
    model = _build(synthetic_ssp_wide, "bell2003", window, approx)
    slope64, _, reference = _slope_and_gain(model)
    with jax.enable_x64(False):

        def flux(eta):
            return model.predict_photometry({"dust_eta_balance": eta})[0] / reference

        slope32 = float(jax.grad(flux)(jnp.float32(0.0)))
    assert slope32 == pytest.approx(slope64, rel=1e-3)


@pytest.mark.parametrize("window", _WINDOWS)
def test_published_radio_infrared_input(synthetic_ssp_wide, window):
    """``radio_L_ir_input`` [Lsun] is linear in eta and agrees with its log companion."""
    model = _build(synthetic_ssp_wide, "bell2003", window, None)

    def read(eta, key="radio_L_ir_input"):
        return model.predict_state({"dust_eta_balance": eta}).derived[key]

    unit = float(read(1.0))
    assert unit > 0.0
    assert float(read(0.0)) == 0.0
    assert float(jax.grad(read)(0.0)) == pytest.approx(unit, rel=1e-10)
    assert float(read(1.0, "radio_log_L_ir_input")) == pytest.approx(np.log10(unit), abs=1e-10)
    assert float(read(0.0, "radio_log_L_ir_input")) == -np.inf


@pytest.mark.parametrize("window", _WINDOWS)
def test_precomputed_radio_band_holds_the_windowed_luminosity(synthetic_ssp_wide, window):
    """The tabulated window share enters the factored luminosity as it does the exact one."""
    exact, table = (
        _build(synthetic_ssp_wide, "bell2003", window, approx).predict_photometry(
            {"dust_eta_balance": 1.0}
        )
        for approx in (None, WavePrecomp())
    )
    np.testing.assert_allclose(table, exact, rtol=1e-3)


@pytest.mark.parametrize("agn_model", ["none", "powerlaw", "dpl"])
def test_only_the_star_forming_terms_carry_the_factor(agn_model):
    component = RadioSEDComponent(
        config=RadioSEDComponentConfig(agn_radio_model=agn_model, include_freefree=True)
    )
    params = {d.name: jnp.asarray(d.prior.default) for d in component.declared_parameters()}
    params |= {"redshift": jnp.asarray(0.1), "radio_loudness": jnp.asarray(1.0)}
    wave = jnp.geomspace(1e8, 1e10, 5)
    inputs = {**component.EMITTER_PROBE_INPUTS[0], "log_L_agn_bol": 45.0}
    direct = component.emission_terms(params, wave, **inputs, log_L_ir=44.0)
    split = component.emission_terms(
        params, wave, **inputs, log_L_ir_offset=jnp.asarray(43.0), L_ir_factor=jnp.asarray(10.0)
    )
    for name in ("sf", "ff", "agn"):
        assert np.any(np.asarray(direct[name]) > 0.0) or (name, agn_model) == ("agn", "none")
        np.testing.assert_allclose(split[name], direct[name], rtol=1e-12)

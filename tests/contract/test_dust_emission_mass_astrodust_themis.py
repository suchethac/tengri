# SPDX-License-Identifier: BSD-3-Clause
r"""Contract: dust mass ``log_dust_mass`` [log10 Msun] for dust emission.

Astrodust (Hensley & Draine 2023) carries its own mass scale in
``data/astrodust_templates.h5`` (the per-H grain and PAH masses recorded as
table attributes) and derives

.. math::

    \log_{10}(M_{\rm dust}/{\rm M}_\odot)
        = \log_{10}(L_{\rm IR}) - \log_{10}(P_0) - \log_{10}(U),

with ``P0`` the tabulated per-H spectrum's frequency integral at ``U = 1``
(the power per unit dust mass at the reference field, integrated over the
full Astrodust grid, 0.1-30 000 um -- the same wavelength range tengri
integrates the emitted SED over for ``L_IR``) divided by the dust mass per
H atom, and ``U = 10**dust_lgU`` the model's radiation-field parameter
(Hensley & Draine 2023's sole continuous axis, ``log10(U)`` in local-ISRF
units). THEMIS (Jones et al. 2017) ships no mass scale in
``data/themis_templates.h5`` and raises when asked.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import tengri
from tengri import DEFAULT, Fixed, SEDModel, Uniform
from tengri.components.dust.emission.templates.astrodust import (
    AstrodustIRSEDComponent,
    load_astrodust_hd23_or_raise,
)
from tengri.config.exceptions import ConfigError
from tengri.utils.physics_constants import C_AA, M_PROTON, M_SUN

pytestmark = pytest.mark.contract

_ATTENUATION = {
    "type": "two_component",
    "law_bc": "calzetti",
    "law_diff": "calzetti",
    "tau_bc": Fixed(0.2),
    "tau_diff": Fixed(0.5),
    "all_params": Fixed(DEFAULT),
}

_BASE_EMISSION: dict = {"all_params": Fixed(DEFAULT)}


def _build(ssp, emission):
    return SEDModel.build(
        ssp_data=ssp,
        sfh={
            "type": "delayed",
            "tau_gyr": Fixed(1.0),
            "age_gyr": Fixed(5.0),
            "log_total_mass": Fixed(10.0),
            "all_params": Fixed(DEFAULT),
        },
        dust_attenuation=_ATTENUATION,
        dust_emission=dict(emission),
        neb={"type": "none"},
        redshift=Fixed(0.0),
    )


def _astrodust(ssp, lgU: float = 1.0, eta: float = 1.0):
    emission = dict(_BASE_EMISSION)
    emission["lgU"] = Fixed(lgU)
    emission["eta_balance"] = Fixed(eta)
    return _build(ssp, {"type": "astrodust", **emission})


def test_log_dust_mass_available_and_sed_bit_identical(synthetic_ssp_wide):
    model = _astrodust(synthetic_ssp_wide)
    assert "log_dust_mass" in model.available_properties
    params = {}
    pred = model.predict(params)
    sed_before = np.asarray(pred.rest_sed())
    _ = pred.properties["log_dust_mass"]  # requesting the mass must not touch the SED
    sed_after = np.asarray(pred.rest_sed())
    assert np.array_equal(sed_before, sed_after)
    assert np.array_equal(sed_before, np.asarray(model.predict(params).rest_sed()))
    mass = float(pred.properties["log_dust_mass"])
    assert jnp.isfinite(mass)


def test_doubling_l_ir_adds_log10_2(synthetic_ssp_wide):
    # L_IR = eta_balance x L_absorbed: doubling the budget doubles the mass.
    m1 = _astrodust(synthetic_ssp_wide, eta=1.0)
    m2 = _astrodust(synthetic_ssp_wide, eta=2.0)
    mass1 = float(m1.predict_properties({}, names=("log_dust_mass",))["log_dust_mass"])
    mass2 = float(m2.predict_properties({}, names=("log_dust_mass",))["log_dust_mass"])
    assert mass2 - mass1 == pytest.approx(np.log10(2.0), abs=1e-12)


def test_u_times_ten_lowers_mass_by_one_dex(synthetic_ssp_wide):
    # Astrodust is linear in U (the tabulated power scales as P propto U),
    # so at fixed L_IR the mass scales as U^-1: U x10 -> -1 dex.
    m1 = _astrodust(synthetic_ssp_wide, lgU=1.0)

    m2 = _astrodust(synthetic_ssp_wide, lgU=2.0)
    mass1 = float(m1.predict_properties({}, names=("log_dust_mass",))["log_dust_mass"])
    mass2 = float(m2.predict_properties({}, names=("log_dust_mass",))["log_dust_mass"])
    assert mass2 - mass1 == pytest.approx(-1.0, abs=1e-12)


def test_stored_mass_scale_matches_the_template_file(synthetic_ssp_wide):
    # The value the code uses equals one recomputed from the file's raw
    # per-H data, to 1e-3 dex.
    model = _astrodust(synthetic_ssp_wide, lgU=1.0)
    state = model.predict_state({})
    log_l_ir = float(state.derived["log_L_ir"])
    log_dust_mass = float(model.predict_properties({}, names=("log_dust_mass",))["log_dust_mass"])
    log_p0_code = log_l_ir - 1.0 - log_dust_mass  # log10(P0 [erg/s per Msun])

    templates = load_astrodust_hd23_or_raise(None)
    i0 = int(np.argmin(np.abs(np.asarray(templates.lgU))))  # the U = 1 node (lgU == 0 exactly)
    wave_aa = np.asarray(templates.wavelength_um) * 1.0e4
    nu = C_AA / wave_aa  # Hz, descending along the ascending wavelength grid
    power_per_h = -float(np.trapezoid(np.asarray(templates.L_nu_total)[i0], nu))
    mass_per_h = (float(templates.M_Ad_over_M_H) + float(templates.M_PAH_over_M_H)) * float(
        M_PROTON
    )  # g per H atom
    power_per_msun = power_per_h / mass_per_h * float(M_SUN)  # erg/s per Msun of dust
    log_p0_file = float(np.log10(power_per_msun))

    assert abs(log_p0_code - log_p0_file) < 1e-3


def test_themis_raises_the_named_error(synthetic_ssp_wide):
    # THEMIS carries no mass scale: asking for log_dust_mass raises ConfigError
    # and names the models that have one.
    model = _build(synthetic_ssp_wide, {"type": "themis"})
    assert "log_dust_mass" in model.available_properties
    with pytest.raises(ConfigError, match="astrodust"):
        model.predict_properties({}, names=("log_dust_mass",))
    pred = model.predict({})
    with pytest.raises(ConfigError, match="astrodust"):
        _ = pred.properties["log_dust_mass"]


def test_mass_uses_linear_luminosity_when_log_input_is_absent():
    component = AstrodustIRSEDComponent()
    wave = jnp.geomspace(1.0e3, 1.0e7, 256)
    templates = component.load(wave)
    inputs = {"L_ir": jnp.array(1.0e35), "templates": templates}
    _, linear_only = component.predict(
        {"lgU": jnp.array(1.0)}, jnp.zeros_like(wave), wave, **inputs
    )
    _, with_log = component.predict(
        {"lgU": jnp.array(1.0)},
        jnp.zeros_like(wave),
        wave,
        **inputs,
        log_L_ir=jnp.log10(inputs["L_ir"]),
    )
    np.testing.assert_allclose(
        linear_only["log_dust_mass"], with_log["log_dust_mass"], rtol=0, atol=1e-12
    )


def test_astrodust_p0_cache_is_lazy_and_predict_jit_matches_eager():
    from tengri.components.dust.emission.templates import astrodust

    astrodust._cached_log_p0_msun.cache_clear()
    assert astrodust._cached_log_p0_msun.cache_info().currsize == 0
    component = AstrodustIRSEDComponent()
    wave = jnp.geomspace(1.0e3, 1.0e7, 256)
    inputs = {"L_ir": jnp.array(1.0e35), "log_L_ir": jnp.array(35.0)}

    def predict_mass(lgU):
        _, published = component.predict({"lgU": lgU}, jnp.zeros_like(wave), wave, **inputs)
        return published["log_dust_mass"]

    eager = predict_mass(jnp.array(1.0))
    compiled = jax.jit(predict_mass)(jnp.array(1.0))
    np.testing.assert_allclose(compiled, eager, rtol=0, atol=1e-12)


def test_astrodust_import_opens_no_h5_file():
    # Importing the templates module must not open the HDF5 grid: the per-H
    # mass scale is resolved lazily and cached on first load (#1738).
    import os
    import subprocess
    import sys
    from pathlib import Path

    src = Path(__file__).resolve().parents[2] / "src"
    code = (
        "import tengri.components.dust.emission.templates.astrodust as a\n"
        "print(a._cached_log_p0_msun.cache_info().currsize)\n"
    )
    env = dict(os.environ)
    env["JAX_PLATFORMS"] = "cpu"
    env["PYTHONPATH"] = str(src)
    result = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr or result.stdout
    assert result.stdout.strip() == "0", result.stdout


def test_log_dust_mass_float32_value_and_gradient():
    # A dim galaxy: the absorbed-luminosity integral is formed in linear
    # space, so a 1e10 Msun galaxy's budget (~1e43 erg/s) overflows float32
    # upstream of this component; the mass itself is log-space and is fine in
    # float32 once the budget is in range (float32 tops out near 3.4e38
    # erg/s).
    ssp = tengri.load_ssp()
    model = SEDModel.build(
        ssp_data=ssp,
        sfh={
            "type": "delayed",
            "tau_gyr": Fixed(1.0),
            "age_gyr": Fixed(5.0),
            "log_total_mass": Fixed(6.0),
            "all_params": Fixed(DEFAULT),
        },
        dust_attenuation=_ATTENUATION,
        dust_emission={
            "type": "astrodust",
            "lgU": Fixed(1.0),
            "eta_balance": Uniform(0.5, 2.0),
            "all_params": Fixed(DEFAULT),
        },
        neb={"type": "none"},
        redshift=Fixed(0.0),
    )

    def mass_at(eta):
        return model.predict_properties({"dust_eta_balance": eta}, names=("log_dust_mass",))[
            "log_dust_mass"
        ]

    with jax.enable_x64(False):
        val = mass_at(jnp.array(1.0))
        grad = jax.grad(mass_at)(jnp.array(1.0))
    assert jnp.isfinite(val) and float(val) != 0.0
    assert jnp.isfinite(grad) and float(grad) != 0.0

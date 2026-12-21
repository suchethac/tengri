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
units). THEMIS (Jones et al. 2017) takes its scale from the power per H
recorded in ``data/themis_templates.h5`` and the ``md_over_mh`` ratio.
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


def test_astrodust_mass_uses_the_clipped_field():
    # dust_lgU above the template grid top is clipped to the grid edge for the
    # emitted SED; log_dust_mass must use the same clipped field, so a lgU one
    # dex above the grid top gives the same mass as the grid top itself at the
    # same L_IR. (A model build refuses a Fixed lgU outside the grid extent,
    # so this drives the component directly, as
    # test_mass_uses_linear_luminosity_when_log_input_is_absent does.)
    component = AstrodustIRSEDComponent()
    wave = jnp.geomspace(1.0e3, 1.0e7, 256)
    inputs = {"L_ir": jnp.array(1.0e35), "templates": component.load(wave)}
    lgU_max = float(inputs["templates"]["lgU_grid"][-1])
    _, edge = component.predict({"lgU": jnp.array(lgU_max)}, jnp.zeros_like(wave), wave, **inputs)
    _, over = component.predict(
        {"lgU": jnp.array(lgU_max + 1.0)}, jnp.zeros_like(wave), wave, **inputs
    )
    np.testing.assert_allclose(over["log_dust_mass"], edge["log_dust_mass"], rtol=1e-6)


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


def _themis(ssp, md_over_mh: str | None = None, eta: float = 1.0, qhac: float = 0.17):
    emission = {"type": "themis", **_BASE_EMISSION, "qhac": Fixed(qhac), "eta_balance": Fixed(eta)}
    if md_over_mh is not None:
        emission["md_over_mh"] = md_over_mh
    return _build(ssp, emission)


def _mass(model) -> float:
    return float(model.predict_properties({}, names=("log_dust_mass",))["log_dust_mass"])


def test_themis_mass_is_the_file_power_per_h_over_the_jones2017_ratio(synthetic_ssp_wide):
    # log M = log L - log P0(qhac) - log <U>, P0 = P_H / (M_d/M_H m_H), with P_H read
    # from the template file here and interpolated linearly in qhac (CIGALE units:
    # the file's axis x 2.2/100), M_d/M_H = 7.4e-3 (Jones et al. 2017 Table 1).
    import h5py

    from tengri._data_setup import find_data_str

    with h5py.File(find_data_str("themis_templates.h5"), "r") as f:
        qhac_axis = f["qhac_grid"][()] * 2.2 / 100.0
        power_per_h = f["power_per_h_u1"][()]
    for qhac in (0.17, 0.25):  # a node-free value and the default
        model = _themis(synthetic_ssp_wide, qhac=qhac)
        derived = model.predict_state({}).derived
        p0 = np.interp(qhac, qhac_axis, power_per_h) / (7.4e-3 * M_PROTON) * M_SUN
        want = float(derived["log_L_ir"]) - np.log10(p0) - np.log10(float(derived["dust_umean"]))
        assert _mass(model) == pytest.approx(want, abs=1e-10)


def test_themis_md_over_mh_moves_only_the_mass(synthetic_ssp_wide):
    default = _themis(synthetic_ssp_wide)
    jones = _themis(synthetic_ssp_wide, "jones2017")
    hd23 = _themis(synthetic_ssp_wide, "hensley_draine2023")
    sed = np.asarray(jones.predict({}).rest_sed())
    assert np.array_equal(sed, np.asarray(hd23.predict({}).rest_sed()))
    assert np.array_equal(sed, np.asarray(default.predict({}).rest_sed()))
    assert _mass(default) == _mass(jones)
    # M_d = N_H m_H (M_d/M_H), and the luminosity fixes N_H: the smaller ratio gives
    # the smaller mass.
    assert _mass(hd23) - _mass(jones) == pytest.approx(np.log10(6.6e-3 / 7.4e-3), abs=1e-12)


def test_themis_doubling_l_ir_adds_log10_2(synthetic_ssp_wide):
    mass1 = _mass(_themis(synthetic_ssp_wide, eta=1.0))
    mass2 = _mass(_themis(synthetic_ssp_wide, eta=2.0))
    assert mass2 - mass1 == pytest.approx(np.log10(2.0), abs=1e-12)


def test_themis_md_over_mh_round_trips_and_refuses_bad_values(synthetic_ssp_wide):
    model = _themis(synthetic_ssp_wide, "hensley_draine2023")
    assert model.spec.to_groups()["dust_emission"]["md_over_mh"] == "hensley_draine2023"
    with pytest.raises((ValueError, ConfigError), match="hensley_draine2023"):
        _themis(synthetic_ssp_wide, "draine2007")
    with pytest.raises((ValueError, ConfigError), match=r"(?i)themis"):
        _build(
            synthetic_ssp_wide, {"type": "astrodust", **_BASE_EMISSION, "md_over_mh": "jones2017"}
        )


def test_themis_file_with_power_but_no_ratios_is_refused(tmp_path):
    import h5py

    from tengri.components.dust.emission.templates.themis import _mass_scale

    path = tmp_path / "themis_no_ratios.h5"
    with h5py.File(path, "w") as f:
        f["power_per_h_u1"] = np.ones(11)
    with pytest.raises(ConfigError, match="md_over_mh_jones2017"):
        _mass_scale(str(path))


def test_a_model_without_a_mass_scale_raises_the_named_error(synthetic_ssp_wide):
    # Dale 2014 has no mass scale: asking for log_dust_mass raises and names the
    # models that publish one; THEMIS is now among them.
    model = _build(synthetic_ssp_wide, {"type": "dale2014", **_BASE_EMISSION})
    with pytest.raises(ConfigError, match="themis"):
        model.predict_properties({}, names=("log_dust_mass",))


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


def test_themis_md_over_mh_is_keyed_in_the_compile_signature(synthetic_ssp_wide):
    """The two dust-to-H ratios publish different masses, so they are two programs (#4243)."""
    jones = _themis(synthetic_ssp_wide, md_over_mh="jones2017")
    hd23 = _themis(synthetic_ssp_wide, md_over_mh="hensley_draine2023")
    assert jones.compile_signature() != hd23.compile_signature()
    assert _themis(synthetic_ssp_wide).compile_signature() == jones.compile_signature()


def test_md_over_mh_stays_out_of_a_non_themis_signature(synthetic_ssp_wide):
    """Only a THEMIS model keys the ratio in the signature tail (#4243)."""
    tail = _astrodust(synthetic_ssp_wide).compile_signature()[-1]
    assert not [entry for entry in tail if entry[0] == "dust_ir_md_over_mh"]
    themis_tail = _themis(synthetic_ssp_wide).compile_signature()[-1]
    assert ("dust_ir_md_over_mh", "jones2017") in themis_tail

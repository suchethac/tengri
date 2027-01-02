# SPDX-License-Identifier: BSD-3-Clause
"""Shock lines reach the emission-line catalog (#927, #3924).

``ShockNebular`` adds MAPPINGS V shock emission to the SED (``sed_shock``) and,
since #3924, its line luminosities to the discrete catalog the nebular backend
publishes, so ``pred.lines``, ``predict_line_fluxes`` and line-flux fits see the
shock as the photometry does. Before, ``shock_frac`` moved the SED and left every
line ratio bit-identical (#3924), and line-flux fits had zero gradient in the
shock parameters (#927).
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

pytestmark = pytest.mark.contract

HALPHA = 6564.61  # vacuum [Å]
HBETA = 4862.68
OIII = 5008.24
NII = 6585.28
C_AA = 2.99792458e18


def _model(**dust):
    from tengri import DEFAULT, FREE, Fixed, Observation, Photometry, SEDModel, load_ssp

    ssp = load_ssp("fsps_prsc_miles_chabrier")
    return SEDModel.build(
        ssp_data=ssp,
        observation=Observation(photometry=Photometry.from_names(["sdss_g", "sdss_r", "sdss_i"])),
        sfh={
            "type": "delayed",
            "all_params": Fixed(DEFAULT),
            "tau_gyr": 1.0,
            "log_total_mass": 10.0,
        },
        dust_attenuation=dust
        or {"law": "power_law", "type": "two_component", "all_params": Fixed(DEFAULT)},
        neb={"type": "cue", "ionizing_combine": "per_age", "all_params": Fixed(DEFAULT)},
        shock={"type": "mappings", "frac": FREE, "all_params": Fixed(DEFAULT)},
        redshift=Fixed(0.1),
    )


@pytest.fixture(scope="module")
def model():
    return _model()


@pytest.mark.regression_bug
def test_shock_frac_moves_line_fluxes_monotonically(model):
    """Hα flux grows with shock_frac, and the [N II]/Hα and [O III]/Hβ ratios move."""
    flux = [
        np.asarray(
            model.predict_line_fluxes(
                {"shock_frac": f}, target_wavelengths=[HBETA, OIII, HALPHA, NII]
            )
        )
        for f in (0.0, 0.5, 0.9)
    ]
    ha = [f[2] for f in flux]
    assert ha[0] < ha[1] < ha[2], f"Hα must grow with shock_frac: {ha}"
    nii_ha = [f[3] / f[2] for f in flux]
    oiii_hb = [f[1] / f[0] for f in flux]
    assert abs(nii_ha[2] - nii_ha[0]) > 1e-3 * nii_ha[0], nii_ha
    assert abs(oiii_hb[2] - oiii_hb[0]) > 1e-3 * oiii_hb[0], oiii_hb


@pytest.mark.regression_bug
def test_catalog_shock_halpha_equals_the_sed_shock_line(model):
    """The catalog's shock Hα is the Hα line in sed_shock: same anchor, same units [erg/s]."""
    state = model.predict_state({"shock_frac": jnp.float64(0.5)})
    d = state.derived
    wave = np.asarray(state.wave)
    i = int(np.argmin(np.abs(np.asarray(d["line_waves"]) - HALPHA)))
    catalog = 10.0 ** float(np.asarray(d["log_shock_line_lums"])[i])
    win = (wave > HALPHA - 8.0) & (wave < HALPHA + 8.0)  # [N II] doublet is 15 Å away
    nu = C_AA / wave[win]
    integral = -np.trapezoid(np.asarray(d["sed_shock"])[win], nu)
    assert catalog > 0.0
    # Measured 0.12 %: the 0.85 Å pipeline grid samples the Gaussian line.
    np.testing.assert_allclose(integral, catalog, rtol=5e-3)


@pytest.mark.regression_bug
def test_shock_lines_take_the_shock_screen():
    """Two-component dust: the photoionized lines take nebular_screen, the shock lines
    shock_screen (default 'diffuse'). With only a birth-cloud column, the shock part
    passes unattenuated while the photoionized part is dimmed."""
    from tengri import DEFAULT, Fixed

    m = _model(
        type="two_component",
        law="power_law",
        all_params=Fixed(DEFAULT),
        tau_bc=Fixed(2.0),
        tau_diff=Fixed(0.0),
    )
    d = m.predict_state({"shock_frac": jnp.float64(0.5)}).derived
    lw = np.asarray(d["line_waves"])
    i = int(np.argmin(np.abs(lw - HALPHA)))
    log_shock = float(np.asarray(d["log_shock_line_lums"])[i])
    log_neb = float(np.asarray(d["log_line_lums_nebular"])[i])
    log_att = float(np.asarray(d["log_line_lums_attenuated"])[i])
    assert np.isfinite(log_shock)
    attenuated = 10.0**log_att
    # The shock part alone is a floor; the unreddened nebular part is a ceiling on the rest.
    assert attenuated >= 10.0**log_shock * (1 - 1e-9)
    assert attenuated - 10.0**log_shock < 10.0**log_neb


@pytest.mark.gradient
def test_line_flux_gradient_in_shock_frac_is_finite_and_nonzero(model):
    """A line-flux fit sees the shock: d F(Hα) / d shock_frac is finite and non-zero."""
    g = jax.grad(
        lambda f: model.predict_line_fluxes({"shock_frac": f}, target_wavelengths=[HALPHA])[0]
    )(jnp.float64(0.3))
    assert np.isfinite(float(g)), "non-finite gradient of the Hα flux in shock_frac"
    assert float(g) != 0.0, "the Hα flux does not respond to shock_frac"


@pytest.mark.regression_bug
def test_explicit_none_shock_leaves_the_catalog_photoionized():
    """With shock={'type': 'none'} no shock part is published."""
    from tengri import DEFAULT, Fixed, Observation, Photometry, SEDModel, load_ssp

    m = SEDModel.build(
        ssp_data=load_ssp("fsps_prsc_miles_chabrier"),
        observation=Observation(photometry=Photometry.from_names(["sdss_g", "sdss_r"])),
        sfh={"type": "delayed", "all_params": Fixed(DEFAULT)},
        neb={"type": "cue", "ionizing_combine": "per_age", "all_params": Fixed(DEFAULT)},
        shock={"type": "none"},
        redshift=Fixed(0.1),
    )
    d = m.predict_state({}).derived
    assert d.get("log_shock_line_lums") is None


@pytest.mark.regression_bug
def test_float32_shock_lines_match_float64():
    """The float32 path (reference-scale anchor) gives the float64 attenuated lines."""
    targets = [HBETA, OIII, HALPHA, NII]

    def attenuated():
        d = _model().predict_state({"shock_frac": jnp.asarray(0.5)}).derived
        waves = np.asarray(d["line_waves"], dtype=float)
        idx = [int(np.argmin(np.abs(waves - t))) for t in targets]
        return np.asarray(d["log_line_lums_attenuated"], dtype=float)[idx]

    ref = attenuated()
    with jax.enable_x64(False):
        f32 = attenuated()
    assert np.all(np.isfinite(f32))
    # Measured 4.4e-6 dex.
    np.testing.assert_allclose(f32, ref, atol=1e-4)

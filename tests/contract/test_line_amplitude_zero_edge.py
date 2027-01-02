# SPDX-License-Identifier: BSD-3-Clause
"""A line amplitude of exactly zero keeps its slope in the band projection (#4255).

The exact and ``WavePrecomp`` paths add emission lines analytically. At the edge of an
amplitude's prior (``shock_frac = 0``, an ionizing escape or dust fraction of 1, a Lyman-alpha
escape fraction of 0) every affected line is dark while the derivative of the band flux with
respect to the amplitude is not: it must equal the one-sided finite difference.

The two ionizing-loss fractions act through ``lyc_dust_escape_factor`` alone, in which the band
flux is linear. Their reference is the finite difference times that helper's own ratio of
derivative to one-sided difference at the edge, so the helper's clamp cancels and the test
measures the line route only.
"""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

pytestmark = pytest.mark.contract

FILTERS = ["galex_fuv", "sdss_g", "sdss_r", "sdss_i"]

# name -> (edge of the prior, one-sided step into it)
EDGES = {
    "shock_frac": (0.0, 1e-6),
    "neb_fesc": (1.0, -1e-6),
    "neb_fdust_frac": (1.0, -1e-6),
    "neb_fesc_lya": (0.0, 1e-6),
}


@functools.cache
def _model(name, dust, approx, neb_type="cue"):
    from tengri import (
        DEFAULT,
        FREE,
        Fixed,
        Observation,
        Photometry,
        SEDModel,
        Uniform,
        WavePrecomp,
        load_ssp,
    )

    neb = {
        "type": neb_type,
        **({"ionizing_combine": "per_age"} if neb_type == "cue" else {}),
        "all_params": Fixed(DEFAULT),
    }
    extra = {}
    if name == "shock_frac":
        extra["shock"] = {"type": "mappings", "frac": FREE, "all_params": Fixed(DEFAULT)}
    else:
        neb[name.removeprefix("neb_")] = Uniform(0.0, 1.0)
    if dust != "none":
        law = {
            "type": dust,
            "law": "calzetti",
        }
        if dust == "two_component":
            law.update(other_params=Fixed(DEFAULT), tau_diff=0.3, tau_bc=0.5)
        else:
            law["tau_v"] = Fixed(0.3)
        extra["dust_attenuation"] = law
    return SEDModel.build(
        ssp_data=load_ssp("fsps_prsc_miles_chabrier"),
        observation=Observation(photometry=Photometry.from_names(FILTERS)),
        sfh={
            "type": "delayed",
            "all_params": Fixed(DEFAULT),
            "tau_gyr": 1.0,
            "log_total_mass": 10.0,
        },
        neb=neb,
        # z = 0.3 puts Lyman alpha inside GALEX FUV.
        redshift=Fixed(0.3 if name == "neb_fesc_lya" else 0.1),
        approx=WavePrecomp() if approx == "wave_precomp" else None,
        **extra,
    )


def _flux(model, name):
    return lambda x: model.predict_photometry({name: x}) * 1e27


def _helper_derivative_ratio(name, x, step):
    """Derivative over one-sided difference of the escape factor at the edge (else 1)."""
    if name not in ("neb_fesc", "neb_fdust_frac"):
        return 1.0
    from tengri.components.nebular._recombination_coeffs import lyc_dust_escape_factor

    def factor(f):
        return lyc_dust_escape_factor(f, 0.0)

    return float(jax.grad(factor)(x) / ((factor(x + step) - factor(x)) / step))


@pytest.mark.gradient
@pytest.mark.parametrize(
    "name,dust,approx",
    [
        ("shock_frac", "none", "exact"),
        ("shock_frac", "two_component", "exact"),
        ("shock_frac", "single_component", "exact"),
        ("shock_frac", "two_component", "wave_precomp"),
        ("neb_fesc", "none", "exact"),
        ("neb_fesc", "none", "wave_precomp"),
        ("neb_fesc", "two_component", "exact"),
        ("neb_fesc", "two_component", "wave_precomp"),
        ("neb_fesc", "single_component", "exact"),
        ("neb_fdust_frac", "none", "exact"),
        ("neb_fdust_frac", "two_component", "wave_precomp"),
        ("neb_fesc_lya", "none", "exact"),
        ("neb_fesc_lya", "two_component", "exact"),
        ("neb_fesc_lya", "none", "wave_precomp"),
    ],
)
def test_gradient_at_a_dark_line_edge_matches_the_one_sided_difference(name, dust, approx):
    """Forward and reverse derivatives at the edge follow the one-sided finite difference."""
    _check_edge_gradient(name, _model(name, dust, approx))


@pytest.mark.gradient
@pytest.mark.parametrize("approx", ["exact", "wave_precomp"])
@pytest.mark.parametrize("dust", ["none", "two_component"])
@pytest.mark.parametrize("name", ["neb_fesc", "neb_fdust_frac"])
def test_gutkin16_gradient_where_all_ionizing_photons_are_lost(name, dust, approx):
    """Gutkin16 carries the same edge slope, with no NaN from the log of a zero share (#4427)."""
    _check_edge_gradient(name, _model(name, dust, approx, neb_type="gutkin16"))


def _check_edge_gradient(name, model):
    """Compare both derivative modes at the edge of ``name`` with the one-sided difference."""
    edge, step = EDGES[name]
    flux = _flux(model, name)
    x = jnp.float64(edge)
    want = np.asarray((flux(x + step) - flux(x)) / step)
    assert np.max(np.abs(want)) > 0.0, "the probe does not move any band"
    want = want * _helper_derivative_ratio(name, x, step)
    got = np.asarray(jax.jacfwd(flux)(x))
    np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-4 * np.max(np.abs(want)))
    reverse = float(jax.grad(lambda v: jnp.sum(flux(v)))(x))
    np.testing.assert_allclose(reverse, got.sum(), rtol=1e-10)


@pytest.mark.gradient
@pytest.mark.parametrize("dust", ["none", "two_component"])
def test_float32_tangent_at_zero_shock_frac_matches_float64(dust):
    """Pure float32 carries the same slope at frac = 0, without forming erg/s values."""
    x = jnp.float64(0.0)
    want = np.asarray(jax.jacfwd(_flux(_model("shock_frac", dust, "exact"), "shock_frac"))(x))
    assert np.max(np.abs(want)) > 0.0, "the float64 reference does not move any band"
    with jax.enable_x64(False):
        _model.cache_clear()
        model = _model("shock_frac", dust, "exact")
        got = np.asarray(jax.jacfwd(_flux(model, "shock_frac"))(jnp.float32(0.0)))
    _model.cache_clear()
    np.testing.assert_allclose(got, want, rtol=5e-3, atol=5e-3 * np.max(np.abs(want)))


@pytest.mark.gradient
def test_apply_log10_scale_keeps_the_slope_of_an_all_zero_array():
    """A zero array scaled by 10**s has value 0 and derivative 10**s."""
    from tengri.utils.scale import (
        ZERO_PEAK_DIMMING,
        ZERO_PEAK_PER_LUMINOSITY,
        ZERO_PEAK_UNDIMMING,
        apply_log10_scale,
    )

    zeros = jnp.zeros(3)
    out, tangent = jax.jvp(lambda a: apply_log10_scale(a, -55.0), (zeros,), (jnp.ones(3),))
    np.testing.assert_array_equal(np.asarray(out), 0.0)
    np.testing.assert_allclose(np.asarray(tangent), 1e-55, rtol=1e-12)
    with jax.enable_x64(False):
        zeros, ones = jnp.zeros(3, jnp.float32), jnp.ones(3, jnp.float32)
        # Luminosity scale (30 dex): exact slope.
        out, tangent = jax.jvp(lambda a: apply_log10_scale(a, 30.0), (zeros,), (ones,))
        np.testing.assert_array_equal(np.asarray(out), 0.0)
        np.testing.assert_allclose(np.asarray(tangent), 1e30, rtol=1e-5)
        # A 10**43 past float32 keeps the value at 0, not NaN (#1206).
        out = apply_log10_scale(zeros, 43.0)
        np.testing.assert_array_equal(np.asarray(out), 0.0)
        # Flux dimming: the tangent of a 1e30 luminosity survives the -55 dex scale.
        _, tangent = jax.jvp(
            lambda a: apply_log10_scale(a, -55.0, zero_peak=ZERO_PEAK_DIMMING),
            (zeros,),
            (1e30 * ones,),
        )
        np.testing.assert_allclose(np.asarray(tangent), 1e-25, rtol=1e-5)
        # Flux back to luminosity (+55 dex): value 0, not NaN.
        out = apply_log10_scale(zeros, 55.0, zero_peak=ZERO_PEAK_UNDIMMING)
        np.testing.assert_array_equal(np.asarray(out), 0.0)
        # A per-unit-luminosity quantity at a 50 dex dust luminosity: value 0, and the
        # tangent of a 1e-13 /Hz shape is its product with 10**50.
        out, tangent = jax.jvp(
            lambda a: apply_log10_scale(a, 50.0, zero_peak=ZERO_PEAK_PER_LUMINOSITY),
            (zeros,),
            (1e-13 * ones,),
        )
        np.testing.assert_array_equal(np.asarray(out), 0.0)
        np.testing.assert_allclose(np.asarray(tangent), 1e37, rtol=1e-5)
        # A non-zero array whose product overflows stays inf, never a finite number.
        assert np.all(np.isposinf(np.asarray(apply_log10_scale(ones, 45.0))))


def test_bright_dust_band_below_the_template_stays_zero_in_float32():
    """A dark dust band scaled by a 48 dex luminosity is 0, not NaN (z = 10, FUV)."""
    from tengri import (
        DEFAULT,
        Fixed,
        Observation,
        Photometry,
        SEDModel,
        WavePrecomp,
        load_ssp,
    )

    with jax.enable_x64(False):
        model = SEDModel.build(
            ssp_data=load_ssp("fsps_prsc_miles_chabrier"),
            observation=Observation(photometry=Photometry.from_names(FILTERS)),
            sfh={"type": "delayed", "all_params": Fixed(DEFAULT), "log_total_mass": 13.0},
            dust_attenuation={
                "type": "two_component",
                "law": "calzetti",
                "all_params": Fixed(DEFAULT),
            },
            dust_emission={"type": "mbb", "all_params": Fixed(DEFAULT)},
            redshift=Fixed(10.0),
            approx=WavePrecomp(),
        )
        flux = np.asarray(model.predict_photometry({}))
        # predict_photometry carries the SED in the float32 unit; predict_state does not,
        # so it is the chain that reaches the full 48 dex.
        state = model.predict_state({})
    assert np.all(np.isfinite(flux))
    assert np.any(flux > 0.0)
    # Every band sits in the rest-frame UV at z = 10, where the dust emits nothing a float32
    # holds (float64: below 1e-161 erg/s/Hz).
    dust = np.asarray(state.derived["dust_emission_phot_lnu_precomp"])
    np.testing.assert_array_equal(dust, 0.0)


def test_dark_two_temperature_shape_stays_zero_in_float32():
    """An all-zero two-temperature shape (UV-only grid) at 48 dex is 0, not NaN."""
    from tengri.components.dust.emission.analytic.energy_balance_split import (
        EnergyBalanceSplitIRSEDComponent,
    )

    with jax.enable_x64(False):
        params = {"T_warm": 60.0, "T_cold": 20.0, "f_cold": 0.5, "beta_warm": 1.5}
        params.update(beta_cold=2.0, L_agn_ir=0.0, redshift=0.1)
        wave = jnp.linspace(900.0, 1200.0, 8, dtype=jnp.float32)
        sed, _ = EnergyBalanceSplitIRSEDComponent().predict(
            {k: jnp.float32(v) for k, v in params.items()},
            jnp.zeros_like(wave),
            wave,
            log_L_ir=jnp.float32(48.4),
        )
    np.testing.assert_array_equal(np.asarray(sed), 0.0)

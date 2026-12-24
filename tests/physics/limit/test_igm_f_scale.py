# SPDX-License-Identifier: BSD-3-Clause
"""Mean-IGM opacity scale properties and parity with its optical-depth definition."""

from __future__ import annotations

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri import DEFAULT, FREE, Fixed, Gaussian, SEDModel, Uniform
from tengri.components.igm.igm import (
    has_mean_igm,
    igm_absorption,
    igm_mean_transmission,
    igm_parametric_factor,
    igm_transmission,
)

_MODELS = ("inoue14", "madau", "meiksin06", "asada25")


@pytest.mark.contract
@pytest.mark.parametrize("model", _MODELS)
@pytest.mark.parametrize("z", (3.0, 6.0, 9.0))
def test_scale_limits_gradients_and_unit_identity(model, z):
    """Scaling preserves the identity and has finite, useful gradients."""
    wave = jnp.asarray(np.geomspace(500, 20000, 4000) * (1 + z) / 4)
    base = igm_mean_transmission(wave, z, igm_model=model)
    assert np.array_equal(
        np.asarray(base),
        np.asarray(igm_mean_transmission(wave, z, igm_model=model, igm_f_scale=1.0)),
    )
    for f in (0.0, 0.7, 1.0, 1.3):
        scaled = igm_mean_transmission(wave, z, igm_model=model, igm_f_scale=f)
        grad = jax.grad(
            lambda x: jnp.sum(igm_mean_transmission(wave, z, igm_model=model, igm_f_scale=x))
        )(f)
        assert np.isfinite(np.asarray(grad)) and np.any(np.asarray(grad) != 0.0)
        assert np.all(np.asarray(scaled)[np.asarray(base) == 0.0] == 0.0)
    if z == 6.0:
        grad = jax.grad(
            lambda x: jnp.sum(igm_mean_transmission(wave, z, igm_model=model, igm_f_scale=x))
        )(1.0)
        assert float(grad) < 0.0


@pytest.mark.contract
@pytest.mark.parametrize("model", ("inoue14", "madau"))
def test_power_law_closed_form(model):
    """The f scale multiplies optical depth as in Tacchella et al. (2022), arXiv:2111.05351."""
    wave = jnp.asarray(np.geomspace(500, 20000, 4000))
    one = np.asarray(igm_mean_transmission(wave, 6.0, igm_model=model))
    scaled = np.asarray(igm_mean_transmission(wave, 6.0, igm_model=model, igm_f_scale=0.7))
    valid = one > 1e-300
    np.testing.assert_allclose(scaled[valid], one[valid] ** 0.7, rtol=1e-12)


@pytest.mark.contract
def test_asada_wing_unscaled_and_parametric_factor_unchanged():
    """Only the Inoue forest changes; patchy and DLA factors remain separate."""
    wave = jnp.asarray(np.geomspace(500, 20000, 4000))
    one = np.asarray(igm_mean_transmission(wave, 6.0, igm_model="asada25"))
    scaled = np.asarray(igm_mean_transmission(wave, 6.0, igm_model="asada25", igm_f_scale=0.7))
    inoue = np.asarray(igm_transmission(wave, 6.0))
    valid = (one > 1e-300) & (inoue > 1e-300)
    np.testing.assert_allclose(scaled[valid] / one[valid], inoue[valid] ** -0.3, rtol=1e-12)
    assert not np.allclose(scaled[valid], one[valid] ** 0.7, rtol=1e-12)
    kwargs = dict(igm_patchy=True, use_dla=True)
    factor = igm_parametric_factor(wave, 6.0, **kwargs)
    absorption = igm_absorption(wave, 6.0, igm_model="asada25", **kwargs)
    assert np.array_equal(
        np.asarray(absorption),
        np.asarray(
            igm_mean_transmission(wave, 6.0, igm_model="asada25", igm_patchy=True) * factor
        ),
    )
    assert np.array_equal(
        np.asarray(igm_absorption(wave, 6.0, igm_model="asada25", igm_f_scale=1.0, **kwargs)),
        np.asarray(absorption),
    )


@pytest.mark.contract
@pytest.mark.parametrize(
    ("patchy", "model", "expected"),
    [
        (False, "inoue14", True),
        (False, "asada25", True),
        (True, "madau", True),
        (False, "none", False),
        (True, "none", False),
        (False, None, False),
    ],
)
def test_has_mean_igm_follows_the_selected_mean_model(patchy, model, expected):
    """``igm_f_scale`` is declared exactly when a mean forest is selected."""
    assert has_mean_igm(patchy, model) is expected


@pytest.mark.contract
def test_jit_and_vmap_match_eager():
    """Compiled and batched scales agree with eager evaluation."""
    wave = jnp.asarray(np.geomspace(500, 20000, 1000))
    fs = jnp.asarray((0.0, 0.7, 1.0, 1.3))

    def fn(f):
        return igm_mean_transmission(wave, 6.0, igm_model="asada25", igm_f_scale=f)

    expected = np.stack([np.asarray(fn(f)) for f in fs])
    np.testing.assert_allclose(
        np.asarray(jax.jit(jax.vmap(fn))(fs)), expected, rtol=3e-13, atol=0.0
    )


def _build(ssp, obs, igm, approx=None):
    return SEDModel.build(
        ssp_data=ssp,
        observation=obs,
        sfh={"type": "dpl", "all_params": Fixed(DEFAULT)},
        dust_attenuation={
            "type": "two_component",
            "law": "calzetti",
            "all_params": Fixed(DEFAULT),
        },
        neb={"type": "none"},
        redshift=Fixed(6.0),
        approx=approx,
        igm=igm,
    )


def _blue_band(obs):
    centers = [float(jnp.mean(curve.wave)) for curve in obs.photometry.filters]
    return int(np.argmin(centers))


@pytest.mark.limit
def test_default_build_declares_a_fixed_unit_scale(synthetic_ssp_wide, synthetic_tophat_obs):
    model = _build(synthetic_ssp_wide, synthetic_tophat_obs, {"type": "inoue"})
    assert "igm_f_scale" in model.spec.all_params
    assert "igm_f_scale" not in model.spec.free_params
    dist = model.spec.get_distribution("igm_f_scale")
    assert dist.is_fixed
    assert dist.value == 1.0


@pytest.mark.limit
def test_free_scale_moves_the_blue_band_and_has_a_gradient(
    synthetic_ssp_wide, synthetic_tophat_obs
):
    igm = {"type": "inoue", "f_scale": Uniform(0.5, 1.5)}
    model = _build(synthetic_ssp_wide, synthetic_tophat_obs, igm)
    assert "igm_f_scale" in model.spec.free_params
    p = model.spec.sample(jax.random.PRNGKey(0))
    band = _blue_band(synthetic_tophat_obs)

    def blue_flux(f):
        params = dict(p)
        params["igm_f_scale"] = jnp.asarray(f)
        return model.predict_photometry(params)[band]

    values = [blue_flux(f) for f in (0.7, 1.0, 1.3)]
    assert float(values[0]) > float(values[1]) > float(values[2])
    fixed_model = _build(synthetic_ssp_wide, synthetic_tophat_obs, {"type": "inoue"})
    fixed_params = fixed_model.spec.sample(jax.random.PRNGKey(0))
    fixed_flux = fixed_model.predict_photometry(fixed_params)[band]
    np.testing.assert_array_equal(np.asarray(values[1]), np.asarray(fixed_flux))
    grad = float(jax.grad(blue_flux)(jnp.asarray(1.0)))
    assert np.isfinite(grad) and grad != 0.0
    assert grad < 0.0


@pytest.mark.limit
def test_no_mean_igm_declares_no_scale(synthetic_ssp_wide, synthetic_tophat_obs):
    model = _build(synthetic_ssp_wide, synthetic_tophat_obs, {"type": "none"})
    assert "igm_f_scale" not in model.spec.all_params


@pytest.mark.limit
def test_named_free_scale_uses_the_declared_gaussian(synthetic_ssp_wide, synthetic_tophat_obs):
    model = _build(synthetic_ssp_wide, synthetic_tophat_obs, {"type": "inoue", "f_scale": FREE})
    assert model.spec.free_params == ["igm_f_scale"]
    dist = model.spec.get_distribution("igm_f_scale")
    assert isinstance(dist, Gaussian)
    assert (dist._mu, dist._sigma, dist._lo, dist._hi) == (1.0, 0.3, 0.0, 2.0)


@pytest.mark.limit
@pytest.mark.parametrize(
    ("igm", "expected_free"),
    [
        ({"type": "inoue", "patchy": True, "all_params": FREE}, {"igm_bubble_mpc", "igm_x_HI"}),
        (
            {"type": "inoue", "patchy": True, "all_params": FREE, "f_scale": FREE},
            {"igm_bubble_mpc", "igm_x_HI", "igm_f_scale"},
        ),
    ],
)
def test_group_wildcard_never_frees_the_scale(
    synthetic_ssp_wide, synthetic_tophat_obs, igm, expected_free
):
    """``all_params: FREE`` frees what it freed before the scale; naming it frees it."""
    model = _build(synthetic_ssp_wide, synthetic_tophat_obs, igm)
    assert set(model.spec.free_params) == expected_free


@pytest.mark.limit
def test_wildcard_on_a_scale_only_group_still_frees_nothing(
    synthetic_ssp_wide, synthetic_tophat_obs
):
    """A plain mean IGM has no wildcard-freeable parameter, as before the scale existed."""
    from tengri.config.exceptions import ParameterError

    with pytest.raises(ParameterError, match="covers no parameters"):
        _build(synthetic_ssp_wide, synthetic_tophat_obs, {"type": "inoue", "all_params": FREE})


@pytest.mark.limit
def test_a_bare_igm_group_does_not_warn_about_the_scale(synthetic_ssp_wide, synthetic_tophat_obs):
    from tengri.config.exceptions import DefaultFixedParametersWarning

    with warnings.catch_warnings():
        warnings.simplefilter("error", DefaultFixedParametersWarning)
        model = _build(synthetic_ssp_wide, synthetic_tophat_obs, {"type": "inoue"})
    assert "igm_f_scale" in model.spec.all_params


@pytest.mark.limit
@pytest.mark.parametrize("table", ["wave", "spectrum"])
@pytest.mark.parametrize("scale", [FREE, Fixed(0.7)], ids=["free", "fixed_0.7"])
def test_precompute_tables_refuse_a_non_unit_scale(
    synthetic_ssp_wide, synthetic_tophat_obs, table, scale
):
    from tengri import SpectrumPrecomp, WavePrecomp
    from tengri.config.exceptions import PrecomputeRefusal

    approx = WavePrecomp() if table == "wave" else SpectrumPrecomp()
    with pytest.raises(PrecomputeRefusal, match="igm_f_scale"):
        _build(
            synthetic_ssp_wide,
            synthetic_tophat_obs,
            {"type": "inoue", "f_scale": scale},
            approx=approx,
        )


@pytest.mark.limit
@pytest.mark.parametrize(
    "igm",
    [
        {"type": "inoue", "patchy": True, "all_params": Fixed(DEFAULT)},
        {"type": "inoue", "dla": True, "all_params": Fixed(DEFAULT)},
    ],
    ids=["patchy", "dla"],
)
def test_unit_scale_lut_matches_exact_with_a_parametric_factor(
    synthetic_ssp_wide, synthetic_tophat_obs, igm
):
    """The LUT fold of the patchy and DLA factors still builds and agrees with exact.

    Bands below 1e-3 of the brightest sit in the Lyman continuum at z = 6, where
    the table and the exact path differ by ~6% of an effectively zero flux on
    main as well; the comparison covers the bands that carry flux.
    """
    from tengri import WavePrecomp

    exact = _build(synthetic_ssp_wide, synthetic_tophat_obs, dict(igm))
    lut = _build(synthetic_ssp_wide, synthetic_tophat_obs, dict(igm), approx=WavePrecomp())
    params = exact.spec.sample(jax.random.PRNGKey(1))
    want = np.asarray(exact.predict_photometry(params))
    got = np.asarray(lut.predict_photometry(params))
    lit = want > 1e-3 * want.max()
    assert lit.sum() >= 3
    np.testing.assert_allclose(got[lit], want[lit], rtol=5e-3)


@pytest.mark.limit
@pytest.mark.parametrize("scale", [FREE, Fixed(0.7)], ids=["free", "fixed_0.7"])
def test_auto_approx_stays_exact_for_a_non_unit_scale(
    synthetic_ssp_wide, synthetic_tophat_obs, scale
):
    from tengri.inference.fitter import Fitter, _resolve_batch_fit_approx

    model = _build(synthetic_ssp_wide, synthetic_tophat_obs, {"type": "inoue", "f_scale": scale})
    # Resolved up front, not by catching the table's refusal: that fallback warns.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        resolved = _resolve_batch_fit_approx(model, "auto", "photometry")
    assert resolved.approx.wave_precomp is False
    resolved.predict_photometry(resolved.spec.sample(jax.random.PRNGKey(0)))

    bare_fitter = Fitter.__new__(Fitter)
    bare_fitter.data_type = "photometry"
    assert bare_fitter._auto_approx_config(model) is None


@pytest.mark.limit
def test_auto_approx_keeps_the_lut_at_the_unit_scale(synthetic_ssp_wide, synthetic_tophat_obs):
    from tengri.inference.fitter import _resolve_batch_fit_approx

    model = _build(synthetic_ssp_wide, synthetic_tophat_obs, {"type": "inoue"})
    resolved = _resolve_batch_fit_approx(model, "auto", "photometry")
    assert resolved.approx.wave_precomp is True

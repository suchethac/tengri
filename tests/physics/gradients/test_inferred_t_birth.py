# SPDX-License-Identifier: BSD-3-Clause
"""The inferred birth-cloud age split (``infer_t_birth``, #2904).

Opt-in: ``dust_attenuation={"infer_t_birth": True}`` declares
``dust_log_t_birth`` [log10 yr] and ``dust_t_birth_width_dex`` [dex], Fixed at
``t_birth_yr`` and ``transition_width_dex``. Fixed there, the model is the
static one bit for bit; freed, photometry is differentiable in both and the
gradient matches central finite differences. A young SFH (age 12 Myr) keeps
most of the mass near the 10 Myr boundary, so the boundary moves the photometry.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri import DEFAULT, Fixed, SEDModel, Uniform

pytestmark = pytest.mark.gradient

_BASE = {
    "sfh_delayed_tau_gyr": jnp.asarray(0.02),
    "sfh_delayed_age_gyr": jnp.asarray(0.012),
}


def _model(ssp, obs, width, **split):
    return SEDModel.build(
        ssp_data=ssp,
        observation=obs,
        met={"logzsol": Fixed(0.0), "all_params": Fixed(DEFAULT)},
        sfh={
            "type": "delayed",
            "tau_gyr": Uniform(0.005, 0.05),
            "age_frac": Uniform(0.000435196, 0.00145065),
            "log_total_mass": Fixed(10.0),
            "all_params": Fixed(DEFAULT),
        },
        dust_attenuation={
            "law": "power_law",
            "type": "two_component",
            "tau_bc": Fixed(1.0),
            "tau_diff": Fixed(0.3),
            "transition_width_dex": width,
            "all_params": Fixed(DEFAULT),
            **split,
        },
        neb={"type": "none"},
        redshift=Fixed(0.05),
    )


def _objective(model, p):
    return jnp.sum(jnp.log10(model.predict_photometry(p)))


def test_default_model_declares_no_split_parameter(synthetic_ssp_wide, synthetic_tophat_obs):
    model = _model(synthetic_ssp_wide, synthetic_tophat_obs, 0.0)
    names = set(model.spec.free_params) | set(model.spec.fixed_params)
    assert not names & {"dust_log_t_birth", "dust_t_birth_width_dex"}


@pytest.mark.parametrize("width", [0.0, 0.3])
def test_fixed_inferred_split_is_the_static_model(synthetic_ssp_wide, synthetic_tophat_obs, width):
    static = _model(synthetic_ssp_wide, synthetic_tophat_obs, width)
    inferred = _model(synthetic_ssp_wide, synthetic_tophat_obs, width, infer_t_birth=True)
    assert {"dust_log_t_birth", "dust_t_birth_width_dex"} <= set(inferred.spec.fixed_params)
    a = np.asarray(static.predict_photometry(_BASE))
    b = np.asarray(inferred.predict_photometry(_BASE))
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("width", [0.0, 0.2])
def test_split_gradient_matches_central_difference(
    synthetic_ssp_wide, synthetic_tophat_obs, width
):
    model = _model(
        synthetic_ssp_wide,
        synthetic_tophat_obs,
        width,
        infer_t_birth=True,
        log_t_birth=Uniform(6.0, 8.0),
        t_birth_width_dex=Uniform(0.05, 0.5),
    )
    base = dict(
        _BASE,
        dust_log_t_birth=jnp.asarray(7.0),
        dust_t_birth_width_dex=jnp.asarray(0.2),
    )
    moved = dict(base, dust_log_t_birth=jnp.asarray(6.5))
    assert abs(float(_objective(model, moved)) - float(_objective(model, base))) > 1e-3, (
        "the boundary parameter is not read"
    )
    grad = jax.grad(lambda p: _objective(model, p))(base)
    for name, step in (("dust_log_t_birth", 1e-3), ("dust_t_birth_width_dex", 1e-3)):
        hi = dict(base, **{name: base[name] + step})
        lo = dict(base, **{name: base[name] - step})
        fd = (float(_objective(model, hi)) - float(_objective(model, lo))) / (2.0 * step)
        g = float(grad[name])
        assert np.isfinite(g), name
        assert g != 0.0, f"{name}: zero gradient"
        np.testing.assert_allclose(g, fd, rtol=2e-3, atol=1e-8, err_msg=name)


def test_free_width_needs_a_positive_lower_bound(synthetic_ssp_wide, synthetic_tophat_obs):
    with pytest.raises(ValueError, match="dust_t_birth_width_dex"):
        _model(
            synthetic_ssp_wide,
            synthetic_tophat_obs,
            0.2,
            infer_t_birth=True,
            t_birth_width_dex=Uniform(0.0, 0.5),
        )


def test_infer_t_birth_needs_two_component(synthetic_ssp_wide, synthetic_tophat_obs):
    with pytest.raises(ValueError, match="infer_t_birth"):
        SEDModel.build(
            ssp_data=synthetic_ssp_wide,
            observation=synthetic_tophat_obs,
            dust_attenuation={"type": "single_component", "infer_t_birth": True},
            neb={"type": "none"},
            redshift=Fixed(0.05),
        )


def test_age_window_binds_free_priors_only(synthetic_ssp_wide, synthetic_tophat_obs):
    # A static t_birth_yr outside [1e5, 10**9.5] yr builds with the flag on (Fixed there).
    model = _model(
        synthetic_ssp_wide, synthetic_tophat_obs, 0.0, t_birth_yr=3e4, infer_t_birth=True
    )
    assert "dust_log_t_birth" in set(model.spec.fixed_params)
    with pytest.raises(ValueError, match="dust_log_t_birth"):
        _model(
            synthetic_ssp_wide,
            synthetic_tophat_obs,
            0.0,
            infer_t_birth=True,
            log_t_birth=Uniform(4.0, 8.0),
        )

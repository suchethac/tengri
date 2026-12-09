# SPDX-License-Identifier: BSD-3-Clause
"""Direct call to composable runner in float32 (#2321).

The composable runner is a public entry point (`tengri.components.agn.blocks.runner`).
When called directly, it must apply float32 reference evaluation: evaluate blocks at
_AGN_LBOL_REF (low enough to stay finite), then rescale in log space.
"""

from unittest.mock import patch

import jax
import jax.numpy as jnp
import pytest

from tengri import DEFAULT, Fixed, Observation, Photometry, SEDModel, Uniform
from tengri.components.agn.blocks.runner import compose_l_nu

pytestmark = pytest.mark.regression_bug


def test_powerlaw_disc_float32_finite():
    """Wave/inputs built in float32 must stay finite when guard is active."""
    with jax.enable_x64(False):
        wave = jnp.logspace(1.5, 4.5, 256)
        assert wave.dtype == jnp.float32, f"wave must be float32, got {wave.dtype}"

        L_nu = compose_l_nu(
            wave,
            agn_log_lbol=12.0,
            agn_disc_block="powerlaw",
            agn_nlr_block="none",
            agn_blr_block="none",
            agn_feii_block="none",
            agn_torus_block="none",
            agn_attenuation_block="none",
        )

    inf_count = jnp.sum(~jnp.isfinite(L_nu))
    assert jnp.all(jnp.isfinite(L_nu)), f"Expected finite; got inf count {inf_count}"
    assert float(jnp.max(jnp.abs(L_nu))) > 0.0


def test_skirtor_torus_float32_finite():
    """SKIRTOR torus with inputs in float32 must stay finite."""
    with jax.enable_x64(False):
        wave = jnp.logspace(1.5, 4.5, 256)
        assert wave.dtype == jnp.float32

        L_nu = compose_l_nu(
            wave,
            agn_log_lbol=12.0,
            agn_disc_block="none",
            agn_nlr_block="none",
            agn_blr_block="none",
            agn_feii_block="none",
            agn_torus_block="skirtor",
            agn_attenuation_block="none",
        )

    inf_count = jnp.sum(~jnp.isfinite(L_nu))
    assert jnp.all(jnp.isfinite(L_nu)), f"Expected finite; got inf count {inf_count}"
    assert float(jnp.max(jnp.abs(L_nu))) > 0.0


def test_reference_evaluation_is_load_bearing():
    """RED mutation: bypass reference guard implies inf (proves guard active)."""
    with jax.enable_x64(False):
        wave = jnp.logspace(1.5, 4.5, 256)

        # Monkeypatch: disable the reference evaluation guard
        def fake_eval(agn_log_lbol, wave):
            return agn_log_lbol, False, 0.0  # use_ref=False disables guard

        module_path = "tengri.components.agn.blocks.runner"
        eval_func = "reference_evaluation"
        with patch(f"{module_path}.{eval_func}", fake_eval):
            L_nu_red = compose_l_nu(
                wave,
                agn_log_lbol=12.0,
                agn_disc_block="powerlaw",
                agn_nlr_block="none",
                agn_blr_block="none",
                agn_feii_block="none",
                agn_torus_block="none",
                agn_attenuation_block="none",
            )

    # RED: without guard, should overflow to inf
    inf_count = jnp.sum(~jnp.isfinite(L_nu_red))
    assert inf_count > 0, f"Mutation must produce inf; got {inf_count} infs"


def test_monolithic_agn_float32_finite(synthetic_ssp):
    """Monolithic AGN in float32 must stay finite with the reference factoring."""
    with jax.enable_x64(False):
        model = SEDModel.build(
            ssp_data=synthetic_ssp,
            observation=Observation(
                photometry=Photometry.from_names(["sdss_r", "wise_w3", "wise_w4"])
            ),
            sfh={
                "type": "delayed",
                "all_params": Fixed(DEFAULT),
                "tau_gyr": 1.0,
                "age_gyr": 5.0,
                # Free: every key the params dict below carries must be free
                # in the build (#2296 made params dicts free-only).
                "log_total_mass": Uniform(8.0, 12.0),
            },
            agn={
                "type": "skirtor_stalevski",
                "all_params": Fixed(DEFAULT),
                "log_lbol": Uniform(10.0, 13.0),
            },
            redshift=Fixed(0.1),
        )
        params = {
            "sfh_delayed_log_total_mass": jnp.float32(10.0),
            "agn_log_lbol": jnp.float32(12.0),
        }
        state = model.predict_state(params)

    # Monolithic path must produce finite SED in float32
    assert jnp.all(jnp.isfinite(state.derived["sed_agn"])), "Expected finite; got infs in sed_agn"
    assert float(jnp.max(jnp.abs(state.derived["sed_agn"]))) > 0.0

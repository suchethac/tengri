# SPDX-License-Identifier: BSD-3-Clause
"""A population shares only parameters its template has, and says so when it shares none."""

import warnings

import jax.numpy as jnp
import pytest

from tengri import DEFAULT, FREE, Fixed, SEDModel
from tengri.config.exceptions import ParameterError
from tengri.forward.population_sed_model import PopulationSEDModel

pytestmark = pytest.mark.contract


def _template(ssp, obs):
    return SEDModel.build(
        ssp_data=ssp,
        observation=obs,
        sfh={"type": "declining_exp", "all_params": FREE},
        dust_attenuation={
            "type": "two_component",
            "law": "calzetti",
            "all_params": Fixed(DEFAULT),
        },
        neb={"type": "none"},
        redshift=Fixed(0.05),
    )


def _galaxies():
    return [{"flux_obs": jnp.ones(1), "noise": jnp.ones(1)}]


def test_default_shared_warns_when_the_template_has_none(synthetic_ssp_wide, synthetic_tophat_obs):
    template = _template(synthetic_ssp_wide, synthetic_tophat_obs)
    with pytest.warns(UserWarning, match="fitted independently"):
        population = PopulationSEDModel(sed=template, galaxies=_galaxies())
    assert population.shared == ()


def test_default_shared_keeps_the_psd_parameters_the_template_has(
    synthetic_ssp_wide, synthetic_tophat_obs
):
    template = SEDModel.build(
        ssp_data=synthetic_ssp_wide,
        observation=synthetic_tophat_obs,
        sfh={"type": ["dpl", "field"], "all_params": Fixed(DEFAULT)},
        neb={"type": "none"},
        redshift=Fixed(0.05),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        population = PopulationSEDModel(sed=template, galaxies=_galaxies())
    assert population.shared == ("sfh_field_psd_sigma", "sfh_field_psd_tau_myr")


def test_empty_shared_builds(synthetic_ssp_wide, synthetic_tophat_obs):
    template = _template(synthetic_ssp_wide, synthetic_tophat_obs)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        population = PopulationSEDModel(sed=template, galaxies=_galaxies(), shared=())
    assert population.shared == ()


def test_present_shared_name_builds(synthetic_ssp_wide, synthetic_tophat_obs):
    template = _template(synthetic_ssp_wide, synthetic_tophat_obs)
    name = "sfh_declining_exp_log_total_mass"
    population = PopulationSEDModel(sed=template, galaxies=_galaxies(), shared=(name,))
    assert population.shared == (name,)


def test_only_absent_name_is_reported(synthetic_ssp_wide, synthetic_tophat_obs):
    template = _template(synthetic_ssp_wide, synthetic_tophat_obs)
    present = "sfh_declining_exp_log_total_mass"
    absent = "sfh_field_psd_sigma"
    with pytest.raises(ParameterError) as exc_info:
        PopulationSEDModel(sed=template, galaxies=_galaxies(), shared=(present, absent))
    assert f"no parameter ['{absent}']" in str(exc_info.value)

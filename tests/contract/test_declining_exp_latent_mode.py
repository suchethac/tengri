# SPDX-License-Identifier: BSD-3-Clause
import pytest

from tengri.parameters import FREE, Fixed, Uniform, parse_groups

pytestmark = pytest.mark.contract


def get_params_info(sfh_config, redshift=0.05):
    params = parse_groups(
        sfh={sfh_config} if not isinstance(sfh_config, dict) else sfh_config, redshift=redshift
    )
    return params.free_params, {k: repr(v) for k, v in params._distributions.items()}


def test_latent_mode_on():
    # Case 1: all_params=FREE
    sfh_free = {"type": "declining_exp", "all_params": FREE}
    fp, dists = get_params_info(sfh_free)
    assert "sfh_declining_exp_u_w" in fp
    assert "sfh_declining_exp_u_age" in fp
    assert "sfh_declining_exp_tau_gyr" not in fp
    assert "sfh_declining_exp_age_frac" not in fp
    assert "sfh_declining_exp_tau_gyr" not in dists
    assert "sfh_declining_exp_age_frac" not in dists
    assert dists["sfh_declining_exp_u_w"].startswith("Uniform(0.0, 1.0")
    assert dists["sfh_declining_exp_u_age"].startswith("Uniform(0.0, 1.0")

    # Case 2: explicit FREE markers
    sfh_explicit_free = {
        "type": "declining_exp",
        "tau_gyr": FREE,
        "age_frac": FREE,
    }
    fp, dists = get_params_info(sfh_explicit_free)
    assert "sfh_declining_exp_u_w" in fp
    assert "sfh_declining_exp_u_age" in fp
    assert "sfh_declining_exp_tau_gyr" not in fp
    assert "sfh_declining_exp_age_frac" not in fp


def test_latent_mode_off():
    # Expected values for OFF cases (excluding latents)
    # These are taken from the capture run, but without the latents.

    # Case 1: Plain declining_exp
    sfh_plain = {"type": "declining_exp"}
    fp, dists = get_params_info(sfh_plain)
    assert "sfh_declining_exp_u_w" not in dists
    assert "sfh_declining_exp_u_age" not in dists
    assert "sfh_declining_exp_tau_gyr" in dists
    assert "sfh_declining_exp_age_frac" in dists
    assert fp == []

    # Case 2: Fixed tau
    sfh_fixed_tau = {"type": "declining_exp", "all_params": FREE, "tau_gyr": Fixed(2.0)}
    fp, dists = get_params_info(sfh_fixed_tau)
    assert "sfh_declining_exp_u_w" not in dists
    assert "sfh_declining_exp_u_age" not in dists
    assert "sfh_declining_exp_tau_gyr" in dists
    assert "sfh_declining_exp_tau_gyr" not in fp

    # Case 3: Custom tau Uniform
    sfh_custom_tau = {"type": "declining_exp", "all_params": FREE, "tau_gyr": Uniform(0.5, 5.0)}
    fp, dists = get_params_info(sfh_custom_tau)
    assert "sfh_declining_exp_u_w" not in dists
    assert "sfh_declining_exp_u_age" not in dists
    assert "sfh_declining_exp_tau_gyr" in fp

    # Case 4: Explicit default tau (value equal to registry default, but explicit)
    sfh_explicit_tau = {"type": "declining_exp", "all_params": FREE, "tau_gyr": Uniform(0.1, 10.0)}
    fp, dists = get_params_info(sfh_explicit_tau)
    assert "sfh_declining_exp_u_w" not in dists
    assert "sfh_declining_exp_u_age" not in dists

    # Case 5: Only tau free
    sfh_only_tau_free = {"type": "declining_exp", "tau_gyr": FREE}
    fp, dists = get_params_info(sfh_only_tau_free)
    assert "sfh_declining_exp_u_w" not in dists
    assert "sfh_declining_exp_u_age" not in dists
    assert "sfh_declining_exp_tau_gyr" in fp
    assert "sfh_declining_exp_age_frac" not in fp

    # Case 6: Only age_frac free
    sfh_only_age_free = {"type": "declining_exp", "age_frac": FREE}
    fp, dists = get_params_info(sfh_only_age_free)
    assert "sfh_declining_exp_u_w" not in dists
    assert "sfh_declining_exp_u_age" not in dists
    assert "sfh_declining_exp_age_frac" in fp
    assert "sfh_declining_exp_tau_gyr" not in fp

    # Case 7: age_gyr=Fixed(5.0)
    sfh_age_gyr_fixed = {"type": "declining_exp", "all_params": FREE, "age_gyr": Fixed(5.0)}
    fp, dists = get_params_info(sfh_age_gyr_fixed)
    assert "sfh_declining_exp_u_w" not in dists
    assert "sfh_declining_exp_u_age" not in dists

    # Case 8: Composite containing declining_exp
    sfh_composite = {"type": ["declining_exp", "burst"], "all_params": FREE}
    fp, dists = get_params_info(sfh_composite)
    assert "sfh_declining_exp_u_w" not in dists
    assert "sfh_declining_exp_u_age" not in dists


def test_invalid_latent_names_when_off():
    # If latent mode is OFF, the latent names should be invalid in the spec.
    # parse_groups should raise ValueError if they are provided.
    with pytest.raises(ValueError, match="Unknown"):
        parse_groups(sfh={"type": "declining_exp", "u_w": 0.5}, redshift=0.05)
    with pytest.raises(ValueError, match="Unknown"):
        parse_groups(sfh={"type": "declining_exp", "u_age": 0.5}, redshift=0.05)

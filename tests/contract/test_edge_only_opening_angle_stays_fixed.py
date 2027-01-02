# SPDX-License-Identifier: BSD-3-Clause
"""A FREE wildcard leaves an opening angle that only moves the hard Type-1/2 edge fixed (#4093)."""

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import tengri
from tengri.config.exceptions import DeadGradientParameterWarning, WildcardPartialFreeWarning
from tengri.observation import Observation, Photometry
from tengri.parameters.priors import Fixed, Uniform

pytestmark = pytest.mark.contract

FREE = tengri.FREE
_PINNED = Fixed(tengri.DEFAULT)
EDGE_ONLY = ("cat3d_wind", "cat3d_wind_lowfwd", "simple", "two_temperature")
WITH_AXIS = ("skirtor", "nenkova_agnfitter_2p", "nenkova_agnfitter_3p", "fritz")


def _agn(torus, disc="multicolor", group=_PINNED, torus_wildcard=_PINNED, **torus_keys):
    return {
        "type": "composable",
        "all_params": group,
        "disc": {"type": disc, "all_params": _PINNED},
        "torus": {"type": torus, "all_params": torus_wildcard, **torus_keys},
    }


def _spec(agn):
    """The parsed spec and its messages about the opening angle."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        spec = tengri.parse_groups(
            sfh={"type": "const", "all_params": _PINNED}, agn=agn, redshift=Fixed(0.5)
        )
    messages = [
        str(w.message)
        for w in caught
        if issubclass(w.category, WildcardPartialFreeWarning) and "agn_oa_deg" in str(w.message)
    ]
    return spec, messages


def _model(ssp, agn):
    return tengri.SEDModel.build(
        ssp_data=ssp,
        observation=Observation(photometry=Photometry.from_names(["sdss_u", "wise_w1"])),
        sfh={"type": "const", "all_params": _PINNED},
        agn=agn,
        redshift=Fixed(0.5),
    )


def _by_torus(torus, **kwargs):
    return _agn(torus, torus_wildcard=FREE, **kwargs)


def _by_group(torus, **kwargs):
    agn = _agn(torus, group=FREE, **kwargs)
    return {**agn, "torus": {"type": torus}}


@pytest.mark.parametrize("wildcard", [_by_torus, _by_group])
@pytest.mark.parametrize("torus", EDGE_ONLY)
def test_wildcard_leaves_it_at_the_default_and_says_so(torus, wildcard):
    spec, messages = _spec(wildcard(torus))
    assert "agn_oa_deg" not in spec.free_params
    assert float(spec.get_distribution("agn_oa_deg").value) == 30.0
    assert spec.free_params, "the wildcard still frees the other parameters"
    assert len(messages) == 1
    assert "hard edge" in messages[0]


@pytest.mark.parametrize("torus", WITH_AXIS)
def test_wildcard_frees_it_on_a_torus_with_an_axis(torus):
    spec, messages = _spec(_by_torus(torus))
    assert "agn_oa_deg" in spec.free_params
    assert not messages


def test_wildcard_frees_it_when_the_disc_reads_a_torus_library():
    spec, messages = _spec(_by_torus("cat3d_wind", disc="schartmann2005_skirtor_atten"))
    assert "agn_oa_deg" in spec.free_params
    assert not messages


@pytest.mark.parametrize("torus", EDGE_ONLY)
def test_round_trip_keeps_it_fixed(torus):
    spec, _ = _spec(_by_torus(torus))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", WildcardPartialFreeWarning)
        again = tengri.parse_groups(**spec.to_groups())
    assert again.free_params == spec.free_params
    assert float(again.get_distribution("agn_oa_deg").value) == 30.0


@pytest.mark.parametrize(
    ("value", "n_warnings"), [(Uniform(20.0, 60.0), 1), (FREE, 1), (Fixed(40.0), 0)]
)
def test_an_explicit_prior_is_accepted_with_a_warning(synthetic_ssp_wide, value, n_warnings):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = _model(synthetic_ssp_wide, _agn("simple", oa_deg=value))
    dead = [w for w in caught if issubclass(w.category, DeadGradientParameterWarning)]
    assert len(dead) == n_warnings
    assert ("agn_oa_deg" in model.spec.free_params) == bool(n_warnings)


def _with_polar_dust(agn, **atten_keys):
    return {**agn, "atten": {"type": "polar_dust", "all_params": _PINNED, **atten_keys}}


@pytest.mark.parametrize("torus", EDGE_ONLY)
def test_wildcard_frees_it_when_polar_dust_follows_the_torus(torus):
    spec, messages = _spec(_with_polar_dust(_by_torus(torus)))
    assert "agn_oa_deg" in spec.free_params
    assert not messages


@pytest.mark.parametrize(("atten_keys", "n_warnings"), [({}, 0), ({"polar_oa": Fixed(40.0)}, 1)])
def test_polar_dust_with_its_own_angle_leaves_the_torus_angle_dead(
    synthetic_ssp_wide, atten_keys, n_warnings
):
    agn = _with_polar_dust(_agn("simple", oa_deg=Uniform(20.0, 60.0)), **atten_keys)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _model(synthetic_ssp_wide, agn)
    dead = [w for w in caught if issubclass(w.category, DeadGradientParameterWarning)]
    assert len(dead) == n_warnings


@pytest.mark.filterwarnings("ignore::tengri.config.exceptions.DeadGradientParameterWarning")
@pytest.mark.parametrize("polar", ["none", "follows", "own_angle"])
@pytest.mark.parametrize("torus", EDGE_ONLY)
def test_its_gradient_is_zero_exactly_when_the_rule_says_so(synthetic_ssp_wide, torus, polar):
    """The reason for the rule: the angle acts only as a step, unless polar dust follows it."""
    agn = _agn(torus, oa_deg=Uniform(10.0, 80.0))
    agn = {**agn, "log_lbol": Fixed(12.0), "inc_deg": Fixed(45.0)}
    if polar != "none":
        keys = {"polar_oa": Fixed(40.0)} if polar == "own_angle" else {}
        agn = _with_polar_dust(agn, polar_ebv=Fixed(0.1), **keys)
    model = _model(synthetic_ssp_wide, agn)

    def flux(oa):
        return model.predict_photometry({"agn_oa_deg": oa})

    for oa in (jnp.asarray(30.0), jnp.asarray(60.0)):
        value, slope = np.asarray(flux(oa)), np.asarray(jax.jacfwd(flux)(oa))
        if polar == "follows":
            assert np.isfinite(slope).all()
            assert abs(10.0 * slope[-1] / value[-1]) > 0.03, "3% per 10 deg in W1"
        else:
            np.testing.assert_array_equal(slope, 0.0)
            np.testing.assert_array_equal(np.asarray(flux(oa + 5.0)), value)
    if polar != "own_angle":
        assert flux(jnp.asarray(30.0))[0] > 1.5 * flux(jnp.asarray(60.0))[0], "Type 1 vs 2"

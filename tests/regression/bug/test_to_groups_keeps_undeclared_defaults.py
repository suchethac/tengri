# SPDX-License-Identifier: BSD-3-Clause
"""A model rebuilt from ``to_groups()`` predicts what the original predicts.

Some parameters act by being declared: ``dust_log_L_ir`` replaces the energy-balance budget
``L_IR = eta * L_absorbed``, and a shared attenuation-curve shape replaces the law's own
published default. ``to_groups()`` wrote their untouched defaults out as explicit values, so
the rebuilt model read them as declared and predicted a different galaxy without a warning.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import tengri
from tengri import DEFAULT, FREE, Fixed, Observation, Parameters, Photometry, SEDModel, Uniform
from tengri.components.dust.attenuation import DUST_LAWS
from tengri.components.stellar.sps.dsps_wrapper import SSPData
from tengri.forward.sed_model import _param_requested
from tengri.parameters import parse_groups
from tengri.parameters.groups import _law_shape_params

pytestmark = pytest.mark.regression_bug

_SFH = {"type": "delayed", "all_params": Fixed(DEFAULT)}
_ATTENUATION = {
    "type": "two_component",
    "law": "calzetti",
    "tau_bc": Fixed(0.5),
    "tau_diff": Fixed(0.3),
    "other_params": Fixed(DEFAULT),
}
#: Laws a two-component model accepts on both screens.
_TWO_SCREEN_LAWS = sorted(set(DUST_LAWS) - {"chevallard13"})


@pytest.fixture(scope="module")
def ssp():
    wave = jnp.logspace(2.0, 7.0, 1600)
    flux = jnp.broadcast_to((5000.0 / wave) ** 2, (3, 25, 1600)) + 1e-12
    return SSPData(
        ssp_wave=wave,
        ssp_flux=flux,
        ssp_lg_age_gyr=jnp.linspace(-3.0, 1.14, 25),
        ssp_lgmet=jnp.array([-4.0, -2.65, -1.3]),
    )


@pytest.fixture(scope="module")
def observation():
    return Observation(photometry=Photometry.from_names(["sdss_u", "sdss_r", "wise_w4"]))


def _draw(model):
    draw = model.spec.sample(jax.random.PRNGKey(1))
    return {name: jnp.asarray(draw[name]) for name in model.spec.free_params}


def _photometry(model, params):
    return np.asarray(model.predict_photometry(params))


@pytest.mark.parametrize("emission", ["dale2014", "dl07"])
@pytest.mark.parametrize("eta", [Fixed(1.0), Uniform(0.5, 1.5)], ids=["eta_fixed", "eta_free"])
def test_rebuilt_model_keeps_energy_balance(ssp, observation, emission, eta):
    """An untouched ``log_L_ir`` default is not read back as a declared luminosity."""
    model = SEDModel.build(
        ssp_data=ssp,
        observation=observation,
        redshift=Fixed(0.1),
        sfh=_SFH,
        dust_attenuation=_ATTENUATION,
        dust_emission={"type": emission, "eta_balance": eta, "other_params": FREE},
    )
    params = _draw(model)
    groups = model.spec.to_groups()
    rebuilt = SEDModel.build(ssp_data=ssp, observation=observation, **groups)

    assert "log_L_ir" not in groups["dust_emission"]
    assert rebuilt.spec.free_params == model.spec.free_params
    np.testing.assert_allclose(
        _photometry(rebuilt, params), _photometry(model, params), rtol=1e-12
    )


def test_declared_infrared_luminosity_round_trips():
    """A declared ``log_L_ir`` is still emitted, so the rebuilt model keeps the override."""
    spec = parse_groups(
        sfh=_SFH,
        redshift=Fixed(0.1),
        dust_attenuation=_ATTENUATION,
        dust_emission={"type": "dale2014", "log_L_ir": Fixed(11.0), "other_params": FREE},
    )
    rebuilt = parse_groups(**spec.to_groups())
    assert _param_requested(rebuilt, "dust_log_L_ir")
    assert float(rebuilt.get_distribution("dust_log_L_ir").value) == 11.0


@pytest.mark.parametrize("law", _TWO_SCREEN_LAWS)
def test_flat_spec_rebuild_declares_the_same_curve_shapes(law):
    """A flat spec's rebuild declares the shapes the flat call named, and no others."""
    shapes = sorted(_law_shape_params(law) - {"redshift"})
    common = dict(
        mean_sfh_type="delayed",
        dust_law_bc=law,
        dust_law_diff=law,
        dust_tau_bc=Fixed(1.0),
        dust_tau_diff=Fixed(0.5),
        redshift=Fixed(0.1),
    )
    untouched = parse_groups(**Parameters(**common).to_groups())
    assert [s for s in shapes if _param_requested(untouched, s)] == []

    if shapes:
        flat = Parameters(**common)
        named = {shapes[0]: Fixed(float(flat.get_distribution(shapes[0]).value))}
        declared = parse_groups(**Parameters(**common, **named).to_groups())
        assert [s for s in shapes if _param_requested(declared, s)] == shapes[:1]


def test_flat_spec_rebuild_keeps_the_law_own_curve(ssp, observation):
    """Conroy+2010 has its own 2175 A bump, unlike the shared default of no bump."""
    spec = Parameters(
        mean_sfh_type="delayed",
        dust_law_bc="conroy2010",
        dust_law_diff="conroy2010",
        dust_tau_bc=Fixed(1.0),
        dust_tau_diff=Fixed(0.5),
        redshift=Fixed(0.1),
    )
    model = tengri.SEDModel(spec, ssp, observation=observation)
    rebuilt = SEDModel.build(ssp_data=ssp, observation=observation, **spec.to_groups())
    params = _draw(model)
    np.testing.assert_allclose(
        _photometry(rebuilt, params), _photometry(model, params), rtol=1e-12
    )


def test_untouched_agn_luminosity_does_not_block_the_rebuild(ssp, observation):
    """With ``ir_frac`` set, an untouched ``agn_log_lbol`` is not read back as a declared one.

    The dust luminosity sets the torus power there, so a declared ``agn_log_lbol`` cannot act
    and the build refuses it; the rebuilt model carried only the registry default.
    """
    model = SEDModel.build(
        ssp_data=ssp,
        observation=observation,
        redshift=Fixed(0.1),
        sfh=_SFH,
        dust_attenuation=_ATTENUATION,
        dust_emission={"type": "dale2014", "all_params": Fixed(DEFAULT)},
        agn={"type": "composable", "torus": {"type": "skirtor"}, "ir_frac": Fixed(0.3)},
    )
    groups = model.spec.to_groups()
    rebuilt = SEDModel.build(ssp_data=ssp, observation=observation, **groups)

    assert "log_lbol" not in groups["agn"]
    np.testing.assert_allclose(_photometry(rebuilt, {}), _photometry(model, {}), rtol=1e-12)


def test_declared_agn_luminosity_round_trips():
    """A declared ``agn_log_lbol`` is still emitted."""
    spec = parse_groups(
        sfh=_SFH,
        redshift=Fixed(0.1),
        agn={"type": "composable", "disc": {"type": "powerlaw"}, "log_lbol": Fixed(11.0)},
    )
    assert float(spec.to_groups()["agn"]["log_lbol"].value) == 11.0


def test_flat_spec_keeps_its_free_agn_luminosity():
    """A flat AGN spec frees ``agn_log_lbol`` without naming it; the rebuild keeps it free."""
    spec = Parameters(
        mean_sfh_type="delayed",
        redshift=Fixed(0.1),
        agn_model="composable",
        agn_torus_block="skirtor",
    )
    assert "agn_log_lbol" in spec.free_params
    assert "agn_log_lbol" in parse_groups(**spec.to_groups()).free_params

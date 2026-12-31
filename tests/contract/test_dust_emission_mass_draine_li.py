# SPDX-License-Identifier: BSD-3-Clause
r"""Contract: dust mass ``log_dust_mass`` [log10 Msun] for Draine & Li 2007/2014.

Both tabulated Draine & Li engines publish the derived key ``log_dust_mass``,
computed from the *same* luminosity the SED is normalized to (the
``log_L_ir`` input when the pipeline supplies it, else log10 of the ``L_ir``
input) and the tabulated mass-power scale P0(q_PAH):

.. math::

    \log_{10}(M_{\rm dust}/{\rm M}_\odot)
        = \log_{10} L_{\rm IR} - \log_{10} P_0(q_{\rm PAH}) - \log_{10}\langle U\rangle

with :math:`\langle U\rangle = ` ``dust_umean`` and P0 the power radiated per
solar mass of dust at :math:`U = 1`, interpolated in q_PAH with the same
searchsorted/clip linear scheme the template spectrum uses over its q_PAH
grid.  The node tables (_dl07_mass_scale.py / _dl14_mass_scale.py) were
computed offline from the original Draine & Li source tables.

Source headers cited in the tests:

* DL07, MW3.1_00 (q_PAH = 0.47): ``4.469E-24 = power/H (erg s-1)``
* DL14, MW3.1_000 (q_PAH = 0.47): ``4.830E-24 ... = P(tot)`` (erg/s/H)

with M_dust/M_H = 0.0100 for both (Draine & Li 2007, ApJ 657, 810, Table 3).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import tengri
from tengri import DEFAULT, Fixed, SEDModel, Uniform
from tengri.builders.dust import emission as emission_builders
from tengri.components.dust.emission._component_base import DUST_MODELS_WITH_MASS
from tengri.components.dust.emission.templates._dl07_mass_scale import (
    DL07_LOG10_P0,
    DL07_QPAH,
)
from tengri.components.dust.emission.templates._dl14_mass_scale import (
    DL14_LOG10_P0,
    DL14_QPAH,
)
from tengri.components.sed_model_component import _REGISTRY
from tengri.config.exceptions import ConfigError
from tengri.utils.physics_constants import M_PROTON, M_SUN
from tests._data_skip import PAHSPEC_EMISSION_TYPES, requires_pahspec

#: Component classes that publish a dust-mass scale, resolved from the
#: registry so the sweep keys off the component, not the grammar spelling
#: (aliases such as ``dl07``/``dl14`` resolve to the draine_li classes).
_MASS_CLASSES = frozenset(_REGISTRY[name] for name in DUST_MODELS_WITH_MASS)

pytestmark = pytest.mark.contract

_MODELS = ("draine_li2007", "draine_li2014")

_ATTENUATION = {
    "type": "two_component",
    "law_bc": "calzetti",
    "law_diff": "calzetti",
    "tau_bc": Fixed(0.2),
    "tau_diff": Fixed(0.5),
    "all_params": Fixed(DEFAULT),
}

#: q_PAH value strictly between two nodes of both shipped grids (nodes
#: bracket it: 1.77 < 2.00 < 2.50).
_QPAH_BETWEEN_NODES = 2.00
#: U_min grid nodes of both shipped DL grids, differing by exactly a factor 10.
_UMIN_NODES = (1.0, 10.0)


def _build(ssp, model_name, umin, gamma, qpah, eta=1.0, alpha=2.0):
    emission = {
        "type": model_name,
        "umin": Fixed(umin),
        "gamma_dl": Fixed(gamma),
        "qpah": Fixed(qpah),
        "eta_balance": Fixed(eta),
        "all_params": Fixed(DEFAULT),
    }
    if model_name == "draine_li2014":
        emission["alpha_dl14"] = Fixed(alpha)
    return SEDModel.build(
        ssp_data=ssp,
        met={"logzsol": Fixed(0.0), "all_params": Fixed(DEFAULT)},
        sfh={
            "type": "delayed",
            "tau_gyr": Fixed(1.0),
            "age_gyr": Fixed(5.0),
            "log_total_mass": Fixed(10.0),
            "all_params": Fixed(DEFAULT),
        },
        dust_attenuation=_ATTENUATION,
        dust_emission=emission,
        neb={"type": "none"},
        redshift=Fixed(0.0),
    )


def _flat_model(ssp, model_name, **emission_extra):
    """Flat Parameters hatch: works for standalone engines and building blocks alike."""
    kwargs = {
        "mean_sfh_type": "delayed",
        "sfh_delayed_tau_gyr": Fixed(1.0),
        "sfh_delayed_age_gyr": Fixed(5.0),
        "sfh_delayed_log_total_mass": Fixed(10.0),
        "met_logzsol": Fixed(0.0),
        "dust_tau_bc": Fixed(1.0),
        "dust_tau_diff": Fixed(0.7),
        "dust_emission": model_name,
        "dust_eta_balance": Fixed(1.0),
        "redshift": Fixed(0.0),
    }
    kwargs.update({f"dust_{k}": v for k, v in emission_extra.items()})
    return SEDModel(tengri.Parameters(**kwargs), ssp)


def _dust_emission_component(model):
    chain = model._build_component_chain()
    for c in chain:
        if getattr(c, "template_namespace", None) == "dust_ir":
            return c
    raise AssertionError("no dust_emission component in the chain")


_EMISSION_NAMES = [
    pytest.param(name, marks=(requires_pahspec,) if name in PAHSPEC_EMISSION_TYPES else ())
    for name in sorted(emission_builders.available())
]


@pytest.mark.parametrize("model_name", _MODELS)
def test_log_dust_mass_available_and_sed_bit_identical(synthetic_ssp_wide, model_name):
    model = _build(synthetic_ssp_wide, model_name, 1.0, 0.1, 2.5)
    assert "log_dust_mass" in model.available_properties
    pred = model.predict({})
    sed_before = np.asarray(pred.rest_sed())
    # Requesting the mass must not touch the SED.
    mass = float(pred.properties["log_dust_mass"])
    sed_after = np.asarray(pred.rest_sed())
    assert np.array_equal(sed_before, sed_after)
    assert np.array_equal(sed_before, np.asarray(model.predict({}).rest_sed()))
    assert jnp.isfinite(mass)


@pytest.mark.parametrize("model_name", _MODELS)
def test_doubling_l_ir_adds_log10_2(synthetic_ssp_wide, model_name):
    # L_IR = eta_balance x L_absorbed: doubling the budget doubles the mass.
    m1 = _build(synthetic_ssp_wide, model_name, 1.0, 0.1, 2.5, eta=1.0)
    m2 = _build(synthetic_ssp_wide, model_name, 1.0, 0.1, 2.5, eta=2.0)
    mass1 = float(m1.predict_properties({}, properties=("log_dust_mass",))["log_dust_mass"])
    mass2 = float(m2.predict_properties({}, properties=("log_dust_mass",))["log_dust_mass"])
    assert mass2 - mass1 == pytest.approx(np.log10(2.0), abs=1e-12)


@pytest.mark.parametrize("model_name", _MODELS)
def test_gamma_zero_umin_x10_lowers_mass_by_one_dex(synthetic_ssp_wide, model_name):
    # gamma = 0: <U> = U_min exactly, so at fixed L_IR the mass scales as
    # U_min^-1: U_min x10 (both are grid nodes of both shipped grids) -> -1 dex.
    m1 = _build(synthetic_ssp_wide, model_name, _UMIN_NODES[0], 0.0, 2.5)
    m2 = _build(synthetic_ssp_wide, model_name, _UMIN_NODES[1], 0.0, 2.5)
    mass1 = float(m1.predict_properties({}, properties=("log_dust_mass",))["log_dust_mass"])
    mass2 = float(m2.predict_properties({}, properties=("log_dust_mass",))["log_dust_mass"])
    assert mass2 - mass1 == pytest.approx(-1.0, abs=1e-6)


@pytest.mark.parametrize(
    ("model_name", "header_power", "stored_first_node"),
    [
        pytest.param(
            "draine_li2007",
            4.469e-24,
            DL07_LOG10_P0[0],
            id="dl07 MW3.1_00: '4.469E-24 = power/H (erg s-1)'",
        ),
        pytest.param(
            "draine_li2014",
            4.830e-24,
            DL14_LOG10_P0[0],
            id="dl14 MW3.1_000: '4.830E-24 ... = P(tot)' (erg/s/H)",
        ),
    ],
)
def test_stored_p0_at_first_node_matches_the_source_header(
    synthetic_ssp_wide, model_name, header_power, stored_first_node
):
    # P0 [erg/s per Msun] = P(tot) [erg/s/H] / (m_H [g] * M_dust/M_H) * M_SUN [g/Msun].
    # gamma = 0 and U_min = 1 -> <U> = 1, so log_dust_mass = log_L_IR - log10(P0).
    model = _build(synthetic_ssp_wide, model_name, 1.0, 0.0, DL07_QPAH[0])
    state = model.predict_state({})
    log_l_ir = float(state.derived["log_L_ir"])
    log_dust_mass = float(
        model.predict_properties({}, properties=("log_dust_mass",))["log_dust_mass"]
    )
    log_p0_code = log_l_ir - log_dust_mass
    log_p0_header = np.log10(header_power) - np.log10(M_PROTON * 0.0100) + np.log10(M_SUN)
    assert abs(log_p0_code - log_p0_header) < 1e-3
    assert abs(log_p0_code - float(stored_first_node)) < 1e-3


@pytest.mark.parametrize("model_name", _MODELS)
def test_interpolated_p0_between_qpah_nodes(synthetic_ssp_wide, model_name):
    # gamma = 0, U_min = 1 -> <U> = 1: log_dust_mass = log_L_IR - log10(P0(q_PAH)),
    # so the code's P0(q_PAH) is read straight off the mass.
    if model_name == "draine_li2007":
        qpah_grid = jnp.asarray(DL07_QPAH)
        log_p0_nodes = jnp.asarray(DL07_LOG10_P0)
    else:
        qpah_grid = jnp.asarray(DL14_QPAH)
        log_p0_nodes = jnp.asarray(DL14_LOG10_P0)

    model = _build(synthetic_ssp_wide, model_name, 1.0, 0.0, _QPAH_BETWEEN_NODES)
    state = model.predict_state({})
    log_l_ir = float(state.derived["log_L_ir"])
    log_dust_mass = float(
        model.predict_properties({}, properties=("log_dust_mass",))["log_dust_mass"]
    )
    log_p0_code = log_l_ir - log_dust_mass

    # Hand interpolation with the spectrum's scheme: clip, searchsorted bracket,
    # linear between the bracketing nodes.
    qpah_c = float(jnp.clip(_QPAH_BETWEEN_NODES, qpah_grid[0], qpah_grid[-1]))
    i_q = int(jnp.clip(jnp.searchsorted(qpah_grid, qpah_c) - 1, 0, len(qpah_grid) - 2))
    fq = (qpah_c - float(qpah_grid[i_q])) / (float(qpah_grid[i_q + 1]) - float(qpah_grid[i_q]))
    log_p0_hand = float((1.0 - fq) * log_p0_nodes[i_q] + fq * log_p0_nodes[i_q + 1])
    assert abs(log_p0_code - log_p0_hand) < 1e-10


@pytest.mark.parametrize("model_name", _EMISSION_NAMES)
def test_registry_sweep_publishes_or_raises(synthetic_ssp_wide, model_name):
    # Every dust-emission model either publishes a finite log_dust_mass
    # (its component is in DUST_MODELS_WITH_MASS) or raises ConfigError
    # naming the models that carry one. A newly registered model is covered
    # automatically because the menu is read at collect time.
    model = _flat_model(synthetic_ssp_wide, model_name)
    comp = _dust_emission_component(model)
    if type(comp) in _MASS_CLASSES:
        mass = float(model.predict_properties({}, properties=("log_dust_mass",))["log_dust_mass"])
        assert jnp.isfinite(mass)
    else:
        with pytest.raises(ConfigError) as error:
            model.predict_properties({}, properties=("log_dust_mass",))
        for name in ("astrodust", "draine_li2007", "draine_li2014"):
            assert name in str(error.value)


def test_log_dust_mass_float32_value_and_gradient(synthetic_ssp_wide):
    # eta_balance free: log_dust_mass = log10(eta) + const, so both value and
    # gradient w.r.t. it must be finite and non-zero in float32. The real MIST
    # SSP keeps the absorbed-budget integral in float32 range (the linear
    # L_ir overflows there at 1e6 Msun -- #1206 -- but log_L_ir does not, and
    # the mass uses the log form).
    model = SEDModel.build(
        ssp_data=tengri.load_ssp(),
        met={"logzsol": Fixed(0.0), "all_params": Fixed(DEFAULT)},
        sfh={
            "type": "delayed",
            "tau_gyr": Fixed(1.0),
            "age_gyr": Fixed(5.0),
            "log_total_mass": Fixed(6.0),
            "all_params": Fixed(DEFAULT),
        },
        dust_attenuation=_ATTENUATION,
        dust_emission={
            "type": "draine_li2007",
            "eta_balance": Uniform(0.5, 2.0),
            "all_params": Fixed(DEFAULT),
        },
        neb={"type": "none"},
        redshift=Fixed(0.0),
    )

    def mass_at(eta):
        return model.predict_properties({"dust_eta_balance": eta}, properties=("log_dust_mass",))[
            "log_dust_mass"
        ]

    with jax.enable_x64(False):
        val = mass_at(jnp.array(1.0))
        grad = jax.grad(mass_at)(jnp.array(1.0))
    assert jnp.isfinite(val) and float(val) != 0.0
    assert jnp.isfinite(grad) and float(grad) != 0.0

# SPDX-License-Identifier: BSD-3-Clause
"""The unread runtime caches stay deleted (Refs #3547).

``SEDModel._state`` (a 45-field ``SEDModelState`` bundle) was built at every construction and
read by nothing; it carried ``_csp_matrix`` and ``_csp_age_dt``, two arrays built only to be stored
there. ``Prediction._ensure_sed`` cached four SED keys no reader used, and ``_t_universe_gyr`` and
``bolometric_lyc_log10`` had no caller. The prediction itself must not change.
"""

from __future__ import annotations

import importlib

import jax
import jax.numpy as jnp
import pytest

from tengri.forward.sed_model import SEDModel
from tengri.parameters.parameters import Parameters
from tengri.parameters.priors import Fixed, Uniform

pytestmark = pytest.mark.contract


@pytest.fixture(scope="module")
def model():
    from tengri.components.stellar.sps.dsps_wrapper import SSPData

    spec = Parameters(
        mean_sfh_type="dpl",
        sfh_dpl_alpha=Uniform(0.5, 4.0),
        sfh_dpl_beta=Uniform(0.5, 4.0),
        met_logzsol=Fixed(0.0),
        dust_tau_bc=Fixed(0.0),
        dust_tau_diff=Uniform(0.0, 2.0),
        redshift=Fixed(0.1),
    )
    n_met, n_age, n_wave = 3, 20, 100
    flux = (
        jnp.abs(jax.random.normal(jax.random.PRNGKey(456), (n_met, n_age, n_wave))) * 1e-3 + 1e-5
    )
    ssp = SSPData(
        ssp_wave=jnp.linspace(3000.0, 10000.0, n_wave),
        ssp_flux=flux,
        ssp_lg_age_gyr=jnp.linspace(-1.0, 1.14, n_age),
        ssp_lgmet=jnp.array([-1.5, -0.5, 0.0]),
    )
    return SEDModel(spec, ssp, filters=None)


@pytest.mark.parametrize("name", ["_state", "_csp_matrix", "_csp_age_dt", "_t_universe_gyr"])
def test_model_does_not_carry_the_dead_attribute(model, name):
    assert not hasattr(model, name)


def test_the_state_bundle_class_is_gone():
    module = importlib.import_module("tengri.forward.sed_model_types")
    assert not hasattr(module, "SEDModelState")
    assert "SEDModelState" not in importlib.import_module("tengri.forward.sed_model").__all__


def test_the_unused_lyc_wrapper_is_gone():
    module = importlib.import_module("tengri.forward.energy_balance")
    assert not hasattr(module, "bolometric_lyc_log10")
    assert hasattr(importlib.import_module("tengri.components.lyc"), "log10_lyc_luminosity")


def test_ensure_sed_publishes_only_the_total(model):
    pred = model.predict(model.spec.sample(jax.random.PRNGKey(0)))
    pred._ensure_sed()
    published = {
        k
        for k in pred._cache
        if k in {"sed_total", "sed_intrinsic", "ssp_flux_at_z", "sed_attenuated", "agn_bol_erg"}
    }
    assert published == {"sed_total"}

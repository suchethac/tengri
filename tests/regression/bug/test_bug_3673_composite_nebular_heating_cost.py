# SPDX-License-Identifier: BSD-3-Clause
"""Composite Cue heating must not render a dense line profile per draw (#3673)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri import (
    DEFAULT,
    FeaturePrecomp,
    Fixed,
    Observation,
    Photometry,
    SEDModel,
    Uniform,
    WavePrecomp,
)
from tengri.components.nebular._shared import render_nebular_lines
from tengri.components.stellar.reference_history import reference_history_params
from tengri.profiling.cost import compiled_flops
from tests.regression.bug.test_bug_3673_composite_nebular_energy_balance import (
    LINES,
    Z,
    age_dependent_ssp as age_dependent_ssp,
)

pytestmark = pytest.mark.regression_bug


@pytest.fixture(scope="module")
def model(age_dependent_ssp):
    return SEDModel.build(
        ssp_data=age_dependent_ssp,
        observation=Observation(photometry=Photometry.from_names(["sdss_g", "wise_w3"])),
        approx=(WavePrecomp(), FeaturePrecomp(lines=list(LINES), n_grid=4)),
        sfh={"type": "table"},
        dust_attenuation={
            "type": "two_component",
            "law": "calzetti",
            "all_params": Fixed(DEFAULT),
            "tau_bc": 8 / 23,
            "tau_diff": Uniform(0.0, 3.0),
        },
        dust_emission={"type": "dale2014", "all_params": Fixed(DEFAULT)},
        redshift=Fixed(Z),
        met={"logzsol": -0.2, "all_params": Fixed(DEFAULT)},
        neb={"type": "cue", "ionizing_combine": "composite", "all_params": Fixed(DEFAULT)},
    )


def test_heating_line_cells_reproduce_the_renderer(model):
    """The build-time cells give the renderer's profile of every line, bit for bit."""
    table = model._nebular_grid_table
    waves, wave = table.sed_line_waves, jnp.asarray(model._rest_wavelength)
    cells = table._heating_line_cells
    assert cells is not None
    assert np.all(np.asarray(table.line_sigma_kms) > 0)

    def kinematics(_):
        return table.line_sigma_kms, table.line_delta_v_kms

    basis = jnp.eye(waves.size)
    rendered = jax.vmap(lambda e: render_nebular_lines(waves, e, wave, kinematics))(basis)
    fixed = jax.vmap(lambda e: render_nebular_lines(waves, e, wave, _fixed_cells=cells))(basis)
    assert np.all(np.asarray(rendered).sum(axis=1) > 0)
    # #3694: the two-node deposit weights cancel by nu/dnu ~ 1e3, so the eager sparse geometry and
    # the jitted renderer differ in the last bits (9.4e-11 relative worst, only in tails below
    # 1e-14 of the line): equal to rtol 1e-9, not bit for bit.
    np.testing.assert_allclose(fixed, rendered, rtol=1e-9, atol=1e-30)


def test_composite_heating_value_and_gradient_cost(model):
    """Fit the diffuse optical depth without rendering the line grid on every draw."""
    history = reference_history_params(model, redshift=Z)
    end = history["sfh_t_gyr"][-1]
    time = jnp.concatenate((history["sfh_t_gyr"][:-3], end - jnp.array([0.031, 0.030, 0.0])))
    history = {"sfh_t_gyr": time, "sfh_sfr": (time < end - 0.03).astype(time.dtype)}

    def log_ir(tau):
        return jnp.log(model.predict_photometry({**history, "dust_tau_diff": tau})[-1])

    value_and_gradient = jax.value_and_grad(log_ir)
    tau = 45 / 23
    value, gradient = jax.jit(value_and_gradient)(tau)
    assert np.isfinite(value)
    assert np.isfinite(gradient) and gradient > 0
    flops = compiled_flops(value_and_gradient, tau)
    assert flops is not None and flops < 10_000_000, f"{flops} value+gradient FLOPs"

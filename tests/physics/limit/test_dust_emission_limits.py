# SPDX-License-Identifier: BSD-3-Clause
"""Dust IR emission is zero without absorbed light, and its total scales with it.

With no dust optical depth nothing is absorbed, so the re-emitted IR SED is
identically zero. Doubling the absorbed luminosity (by doubling the stellar mass
at fixed attenuation) doubles L_ir for every emission type. The per-wavelength
IR SED doubles too, except for types whose template shape depends on L_ir.
"""

from __future__ import annotations

import jax
import numpy as np
import pytest

import tengri
from tengri import Fixed, Parameters, SEDModel, Uniform
from tests._data_skip import PAHSPEC_EMISSION_TYPES, has_pahspec

# dl07, dl14 and mbb are aliases of draine_li2007, draine_li2014 and
# modified_blackbody (same component, same output), so they are left out.
_ALIASES = ("dl07", "dl14", "mbb")

_DUST_TYPES = [
    m["name"]
    for m in tengri.list_dust_emission_models()
    if m["status"] in ("production", "experimental") and m["name"] not in _ALIASES
]

# Template shape is selected by L_IR (see the docstrings of these two models).
_SHAPE_DEPENDS_ON_L_IR = frozenset({"bosa", "dh02_ce01"})

# Deviation of the per-wavelength ratio from 2 that proves the shape changes.
# Observed: about 0.09 for bosa and about 44 for dh02_ce01.
_MIN_SHAPE_DEVIATION = 1e-3

_BASE_FREE = dict(
    mean_sfh_type="dpl",
    sfh_dpl_alpha=Fixed(1.5),
    sfh_dpl_beta=Fixed(1.0),
    sfh_dpl_tau_gyr=Fixed(5.0),
    sfh_dpl_age_gyr=Fixed(13.0),
    sfh_dpl_log_total_mass=Uniform(9.0, 11.0),
    met_logzsol=Fixed(-0.5),
    dust_tau_bc=Uniform(0.0, 2.0),
    dust_tau_diff=Uniform(0.0, 2.0),
    dust_slope=Fixed(-0.7),
    redshift=Fixed(0.1),
)


@pytest.fixture(scope="module", params=_DUST_TYPES)
def dust_model(request, synthetic_ssp_wide_physical):
    """One build per emission type; tau and mass stay free so tests re-evaluate it."""
    if request.param in PAHSPEC_EMISSION_TYPES and not has_pahspec():
        pytest.skip(f"{request.param}: PAHspec grid absent on this machine")
    spec = Parameters(**_BASE_FREE, dust_emission=request.param)
    return SEDModel(spec, synthetic_ssp_wide_physical), spec


@pytest.mark.limit
def test_zero_absorbed_luminosity_gives_zero_ir_sed(dust_model):
    """With tau_BC = tau_diff = 0 nothing is absorbed, so L_ir = 0 and sed_dust_ir = 0."""
    model, spec = dust_model
    params = {**spec.sample(jax.random.PRNGKey(0)), "dust_tau_bc": 0.0, "dust_tau_diff": 0.0}
    state = model.predict_state(params)
    assert float(np.asarray(state.derived["L_ir"])) == 0.0
    np.testing.assert_array_equal(np.asarray(state.derived["sed_dust_ir"]), 0.0)


@pytest.mark.conservation
def test_ir_luminosity_doubles_with_absorbed_luminosity(dust_model):
    """Doubling the stellar mass at fixed attenuation doubles L_ir for every type."""
    model, spec = dust_model
    base = {**spec.sample(jax.random.PRNGKey(0)), "dust_tau_bc": 0.5, "dust_tau_diff": 0.3}
    single = model.predict_state({**base, "sfh_dpl_log_total_mass": 10.0})
    double = model.predict_state({**base, "sfh_dpl_log_total_mass": 10.0 + np.log10(2.0)})
    np.testing.assert_allclose(
        float(np.asarray(double.derived["L_ir"])),
        2.0 * float(np.asarray(single.derived["L_ir"])),
        rtol=1e-6,
    )


@pytest.mark.conservation
def test_ir_sed_doubles_with_absorbed_luminosity(dust_model, request):
    """The per-wavelength IR SED doubles, except for types whose shape depends on L_ir."""
    model, spec = dust_model
    dust_type = request.node.callspec.params["dust_model"]
    base = {**spec.sample(jax.random.PRNGKey(0)), "dust_tau_bc": 0.5, "dust_tau_diff": 0.3}
    single = model.predict_state({**base, "sfh_dpl_log_total_mass": 10.0})
    double = model.predict_state({**base, "sfh_dpl_log_total_mass": 10.0 + np.log10(2.0)})
    sed_single = np.asarray(single.derived["sed_dust_ir"])
    sed_double = np.asarray(double.derived["sed_dust_ir"])
    if dust_type in _SHAPE_DEPENDS_ON_L_IR:
        ratio = sed_double[sed_single > 0] / sed_single[sed_single > 0]
        assert np.max(np.abs(ratio / 2.0 - 1.0)) > _MIN_SHAPE_DEVIATION, (
            f"{dust_type} is listed as shape-dependent but doubles uniformly; "
            "remove it from _SHAPE_DEPENDS_ON_L_IR"
        )
    else:
        np.testing.assert_allclose(sed_double, 2.0 * sed_single, rtol=1e-6)

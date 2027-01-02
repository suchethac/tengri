# SPDX-License-Identifier: BSD-3-Clause
"""Tables built with the model treat a tied parameter as its source (#4392).

A tie is stored as ``Fixed(0.0)`` plus an entry in ``spec.mirrors``. A table that bakes the
Fixed values, or grids only the free names, then holds the tied parameter at 0 while the
exact path uses the source's value. Each table model is compared with the exact model at a
point where the parameter pinned at 0 gives a different answer.
"""

import warnings
from pathlib import Path

import jax
import numpy as np
import pytest

from tengri import (
    FeaturePrecomp,
    Fitter,
    Fixed,
    Observation,
    Parameters,
    Photometry,
    SEDModel,
    Uniform,
    WavePrecomp,
    load_ssp_data,
)
from tengri.components.nebular.nebular_grid_precompute import grid_baked_free_params
from tengri.config.exceptions import ParameterError
from tengri.inference._precomp_steep_attenuation import steepest_attenuation_corner
from tengri.observation.noise import has_noise_model, uses_student_t
from tengri.parameters._population_view import PopulationSpecView

pytestmark = pytest.mark.contract

_SSP = "data/fsps_prsc_miles_chabrier.h5"
_BANDS = ["galex_nuv", "sdss_g", "sdss_r", "sdss_z", "wise_w1", "wise_w3"]
_DUST = dict(dust_tau_bc=Uniform(0.0, 2.0), dust_tau_diff="dust_tau_bc", dust_emission="dale2014")


@pytest.fixture(scope="module")
def ssp():
    if not Path(_SSP).is_file():
        pytest.skip(f"missing {_SSP}")
    return load_ssp_data(_SSP)


def _model(ssp, approx=None, **params):
    spec = Parameters(mean_sfh_type="const", redshift=Fixed(0.1), **params)
    obs = Observation(photometry=Photometry.from_names(_BANDS))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return SEDModel(spec, ssp, observation=obs, approx=approx)


def _fit_model(model, flux):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return Fitter(model, data=flux, noise=0.05 * flux, data_type="photometry")


def _point(model, **values):
    """Prior medians of the free parameters, with ``values`` on top."""
    spec = model.spec
    point = {n: float(spec.get_distribution(n).unstandardize(0.0)) for n in spec.free_params}
    return {**point, **values}


def _worst(got, want):
    got, want = np.asarray(got), np.asarray(want)
    assert np.all(np.isfinite(want)) and np.all(want > 0)
    return float(np.max(np.abs(got / want - 1.0)))


@pytest.mark.parametrize("tau", [0.4, 1.5])
def test_the_dust_table_grids_a_tied_depth(ssp, tau):
    tied = _model(ssp, **_DUST)
    point = _point(tied, dust_tau_bc=tau)
    exact = tied.predict_photometry(point)
    zero = _model(ssp, **{**_DUST, "dust_tau_diff": Fixed(0.0)}).predict_photometry(point)
    assert _worst(zero, exact) > 0.05
    lut = _model(ssp, WavePrecomp(), **_DUST)
    assert _worst(lut.predict_photometry(point), exact) < 5e-3
    fitted = _fit_model(tied, exact).model
    assert fitted.approx is not None
    assert _worst(fitted.predict_photometry(point), exact) < 5e-3


def test_a_map_fit_recovers_a_tied_depth(ssp):
    pinned = dict(
        met_logzsol=Fixed(0.0),
        sfh_const_log_total_mass=Uniform(9.0, 11.0),
        sfh_const_start_frac=Fixed(0.5),
    )
    tied = _model(ssp, **_DUST, **pinned)
    flux = tied.predict_photometry(_point(tied, dust_tau_bc=1.0))
    posterior = _fit_model(tied, flux).run("map", key=jax.random.PRNGKey(0))
    assert float(posterior.params["dust_tau_bc"]) == pytest.approx(1.0, abs=0.02)


def test_the_nebular_grid_follows_gas_metallicity_tied_to_stellar(ssp):
    params = dict(
        nebular="cue",
        cue_ionizing_combine="per_age",
        met_logzsol=Uniform(-1.0, 0.2),
        dust_tau_bc=Fixed(0.0),
        dust_tau_diff=Fixed(0.0),
    )
    tied = _model(ssp, neb_logZ_gas="met_logzsol", **params)
    pair = _model(ssp, (WavePrecomp(), FeaturePrecomp()), neb_logZ_gas="met_logzsol", **params)
    for logz in (-0.77, 0.13):
        point = _point(tied, met_logzsol=logz)
        exact = tied.predict_photometry(point)
        assert _worst(pair.predict_photometry(point), exact) < 5e-3
    zero = _model(ssp, neb_logZ_gas=Fixed(0.0), **params)
    point = _point(tied, met_logzsol=-0.77)
    assert _worst(zero.predict_photometry(point), tied.predict_photometry(point)) > 0.01


_ALPHA = dict(
    dust_tau_bc=Uniform(0.1, 3.0), dust_alpha_dale="dust_tau_bc", dust_emission="dale2014"
)
_TORUS = dict(
    sfh_const_log_total_mass=Uniform(9.0, 10.8),
    agn_model="composable",
    agn_torus_block="skirtor",
    agn_norm="independent",
    agn_tau_skirtor="sfh_const_log_total_mass",
)


@pytest.mark.parametrize(
    ("params", "source", "value", "target", "other"),
    [
        (_ALPHA, "dust_tau_bc", 2.5, "dust_alpha_dale", 0.0625),
        (_TORUS, "sfh_const_log_total_mass", 10.0, "agn_tau_skirtor", 3.0),
    ],
    ids=["dale_alpha", "skirtor_tau"],
)
def test_emission_templates_follow_a_tied_shape(ssp, params, source, value, target, other):
    """``other`` is the template edge that a value of 0 would clip to."""
    tied = _model(ssp, **params)
    point = _point(tied, **{source: value})
    exact = tied.predict_photometry(point)
    same = _model(ssp, **{**params, target: Fixed(value)}).predict_photometry(point)
    assert _worst(exact, same) < 1e-10
    edge = _model(ssp, **{**params, target: Fixed(other)}).predict_photometry(point)
    assert _worst(edge, exact) > 0.05
    lut = _model(ssp, WavePrecomp(), **params)
    assert _worst(lut.predict_photometry(point), exact) < 5e-3


def test_the_constructor_checks_read_the_source():
    """0 is outside the support of ``xray_gamma_agn``; its source is inside."""
    spec = Parameters(
        mean_sfh_type="const",
        redshift=Fixed(0.1),
        xray=True,
        xray_model="yang20",
        xray_gamma_agn="dust_tau_bc",
        dust_tau_bc=Uniform(1.5, 2.2),
    )
    assert spec.get_distribution("xray_gamma_agn").bounds == (1.5, 2.2)
    with pytest.raises(ValueError, match="xray_gamma_agn"):
        Parameters(
            mean_sfh_type="const",
            redshift=Fixed(0.1),
            xray=True,
            xray_model="yang20",
            xray_gamma_agn="met_logzsol",
            met_logzsol=Uniform(-1.0, 0.2),
        )


def test_the_accessors_never_return_the_placeholder():
    spec = Parameters(
        mean_sfh_type="const",
        redshift=Fixed(0.1),
        dust_tau_bc=Uniform(0.5, 2.0),
        dust_tau_diff="dust_tau_bc",
        dust_slope="met_logzsol",
        met_logzsol=Fixed(-0.4),
    )
    assert spec.get_distribution("dust_tau_diff").bounds == (0.5, 2.0)
    assert not spec.is_fixed("dust_tau_diff")
    with pytest.raises(ValueError, match="not fixed"):
        spec.fixed_value("dust_tau_diff")
    fixed = spec.get_fixed_values()
    assert "dust_tau_diff" not in fixed
    assert fixed["dust_slope"] == spec.fixed_value("dust_slope") == -0.4
    assert "dust_tau_diff" not in spec.free_params
    sample = spec.sample(jax.random.PRNGKey(0))
    assert sample["dust_tau_diff"] == sample["dust_tau_bc"]
    assert "dust_slope" not in sample
    untied = spec.untied()
    assert set(untied.free_params) == {*spec.free_params, "dust_tau_diff"}
    assert spec.mirrors and not untied.mirrors
    assert untied.untied() is untied


def test_a_parameter_the_grid_holds_is_counted_through_its_tie():
    spec = Parameters(
        mean_sfh_type="const",
        redshift=Fixed(0.1),
        nebular="cue",
        cue_ionizing_combine="per_age",
        gas_logn="dust_tau_bc",
        dust_tau_bc=Uniform(1.0, 3.0),
    )
    assert "gas_logn" in grid_baked_free_params(spec)


def test_the_noise_gates_read_a_tied_noise_parameter():
    spec = Parameters(
        mean_sfh_type="const",
        redshift=Fixed(0.1),
        dust_tau_bc=Uniform(0.01, 0.2),
        noise_frac_cal="dust_tau_bc",
        noise_dof="dust_tau_bc",
    )
    assert has_noise_model(spec) and uses_student_t(spec)


def test_the_steepest_corner_moves_the_source_of_a_tied_depth():
    """The table-error probe reaches the largest depth when only its source is free."""
    spec = Parameters(
        mean_sfh_type="const",
        redshift=Uniform(0.1, 2.0),
        dust_tau_bc=Fixed(0.0),
        dust_tau_diff="redshift",
    )
    assert steepest_attenuation_corner(spec, {"redshift": 1.0}) == {"redshift": 2.0}


@pytest.mark.parametrize("approx", [None, (WavePrecomp(), FeaturePrecomp())], ids=["exact", "lut"])
def test_the_diffuse_gas_fraction_follows_its_source(ssp, approx):
    """A tied fraction read as 0 turns the diffuse-gas evaluation off for the whole model."""
    params = dict(
        nebular="cue",
        cue_ionizing_combine="per_age",
        neb_fesc=Uniform(0.0, 0.5),
        dust_tau_bc=Fixed(0.0),
        dust_tau_diff=Fixed(0.0),
    )
    lines = []
    for frac in ("neb_fesc", Fixed(0.4), Fixed(0.0)):
        model = _model(ssp, approx, neb_dig_frac=frac, **params)
        fluxes = model.predict_line_fluxes(_point(model, neb_fesc=0.4))
        lines.append(np.concatenate([np.ravel(x) for x in jax.tree.leaves(fluxes)]))
    tied, pinned, zero = lines
    bright = pinned > 1e-3 * pinned.max()
    assert np.max(np.abs(zero[bright] / pinned[bright] - 1.0)) > 0.05
    np.testing.assert_allclose(tied, pinned, rtol=1e-10, atol=0.0)


def test_a_tie_to_a_parameter_the_model_dropped_names_both():
    spec = Parameters(
        mean_sfh_type="const",
        redshift=Fixed(0.1),
        dust_tau_bc=Uniform(0.5, 2.0),
        dust_tau_diff="dust_tau_bc",
    )
    del spec._distributions["dust_tau_bc"]
    with pytest.raises(ParameterError, match=r"dust_tau_diff.*dust_tau_bc"):
        spec._effective_distributions()


def test_a_population_sample_follows_an_overridden_source():
    """The population prior replaces the source's draw; a tie to a Fixed value is omitted."""
    template = Parameters(
        mean_sfh_type="const",
        redshift=Fixed(0.1),
        dust_tau_bc=Uniform(0.0, 0.5),
        dust_tau_diff="dust_tau_bc",
        dust_slope="met_logzsol",
        met_logzsol=Fixed(-0.4),
    )
    view = PopulationSpecView(template, 3, ("dust_tau_bc",), priors={"dust_tau_bc": (1.0, 2.0)})
    sample = view.sample(jax.random.PRNGKey(0))
    assert 1.0 <= float(sample["dust_tau_bc"]) <= 2.0
    np.testing.assert_array_equal(sample["dust_tau_diff"], sample["dust_tau_bc"])
    assert "dust_slope" not in sample

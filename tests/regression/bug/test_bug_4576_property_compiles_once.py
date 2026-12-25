# SPDX-License-Identifier: BSD-3-Clause
"""Derived properties are compiled once per model, not once per galaxy of a catalog.

``Posterior.properties`` built a new function for every property of every galaxy, so JAX
compiled all of them again for each one, and a summary of a large catalog spent its time
compiling. The compiled function is now shared through the model. Because it is shared, a
galaxy's own redshift has to reach it as an argument. ``posterior_predictive`` and
``sed_components`` instead kept the first galaxy's, and ``equivalent_widths`` used the one
the model was built at. So did ``derived`` and the SFH, SED and corner plots.
"""

import dataclasses

import jax
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from tengri import DEFAULT, Fixed, SEDModel, Uniform, WavePrecomp
from tengri.analysis.diagnostics.spectral import equivalent_width
from tengri.analysis.plotting import plot_sfh, posterior_plot_sed, posterior_plot_sfh
from tengri.components.stellar.sps.dsps_wrapper import with_flux
from tengri.inference.posterior import Posterior, _map_over_draws
from tests._compile_count import count_fitter_compiles

pytestmark = pytest.mark.regression_bug

#: The two galaxies' redshifts, both away from the one the model was built at.
REDSHIFTS = (0.1, 1.5)
PROPERTIES = ("stellar_mass", "mass_weighted_age_gyr")
N_DRAWS = 6
N_BANDS = 5
#: Center of a spectral feature whose strength depends on stellar age [Angstrom].
FEATURE_AA = 6500.0
EW_BANDS = {"window_aa": 300.0, "continuum_width_aa": 300.0}


@pytest.fixture(scope="module")
def build(synthetic_ssp_wide, synthetic_tophat_obs):
    # Without the feature every age has the same spectral shape, and no equivalent width
    # could tell one redshift from another.
    ssp = synthetic_ssp_wide
    line = np.exp(-0.5 * ((np.asarray(ssp.ssp_wave) - FEATURE_AA) / 100.0) ** 2)
    strength = 1.0 + np.asarray(ssp.ssp_lg_age_gyr)[:, None] / 5.0
    ssp = with_flux(ssp, ssp.ssp_flux * (1.0 + strength * line))

    def _build(redshift, approx=None):
        return SEDModel.build(
            ssp_data=ssp,
            observation=synthetic_tophat_obs,
            sfh={
                "type": "dpl",
                "log_total_mass": Uniform(8.0, 12.0),
                "age_frac": Uniform(0.1, 0.8),
                "all_params": Fixed(DEFAULT),
            },
            dust_attenuation={
                "type": "two_component",
                "law": "calzetti",
                "all_params": Fixed(DEFAULT),
            },
            neb={"type": "none"},
            redshift=Fixed(redshift),
            approx=approx,
        )

    return _build


@pytest.fixture(scope="module")
def model(build):
    return build(0.5, approx=WavePrecomp(catalog_z_range=(0.01, 2.0)))


@pytest.fixture(scope="module")
def own_models(build):
    """A model built at each galaxy's redshift, which no other galaxy shares."""
    return {z: build(z) for z in REDSHIFTS}


def _galaxy(model, seed, redshift, n_draws=N_DRAWS):
    draws = jax.vmap(model.spec.sample)(jax.random.split(jax.random.PRNGKey(seed), n_draws))
    return Posterior(
        samples={name: draws[name] for name in model.spec.free_params},
        params=None,
        method="mcmc_nuts",
        wall_time_s=0.0,
        diagnostics={},
        _model=model,
        _runtime_values={"redshift": redshift},
    )


def _read(posterior):
    return {name: np.asarray(posterior.properties[name]) for name in PROPERTIES}


def test_a_second_galaxy_compiles_nothing(model):
    first, second = (_galaxy(model, seed, z) for seed, z in enumerate(REDSHIFTS))
    n_first, _ = count_fitter_compiles(lambda: _read(first))
    n_second, names = count_fitter_compiles(lambda: _read(second), cold=False)
    assert n_first > 0
    assert n_second == 0, names


def _properties(posterior):
    return np.stack([posterior.properties[name] for name in PROPERTIES], axis=1)


def _direct_properties(model, own_model, draw, z):
    values = model.predict_properties({**draw, "redshift": z}, properties=PROPERTIES)
    return [values[name] for name in PROPERTIES]


def _photometry(posterior):
    # Zero data and unit noise make chi2 the sum of the squared predictions.
    out = posterior.posterior_predictive(np.zeros(N_BANDS), np.ones(N_BANDS))
    predictions = np.asarray(out["predictions"])
    np.testing.assert_allclose(out["chi2"], np.sum(predictions**2, axis=1), rtol=1e-10)
    return predictions


def _direct_photometry(model, own_model, draw, z):
    return model.predict_photometry({**draw, "redshift": z})


def _sed_total(posterior):
    return np.asarray(posterior.sed_components()["sed_total"])


def _direct_sed_total(model, own_model, draw, z):
    return own_model.predict(draw).rest_sed()


def _equivalent_width(posterior):
    posterior = dataclasses.replace(
        posterior,
        eline_fluxes=np.ones(1),
        eline_wavelengths=np.array([FEATURE_AA]),
        eline_names=("feature",),
    )
    # One draw, so the three percentiles are that draw's width.
    widths = []
    for i in range(N_DRAWS):
        one = {name: values[i : i + 1] for name, values in posterior.samples.items()}
        posterior_i = dataclasses.replace(posterior, samples=one)
        median, _, _ = posterior_i.equivalent_widths(**EW_BANDS)["feature"]
        widths.append([median])
    return np.array(widths)


def _direct_equivalent_width(model, own_model, draw, z):
    pred = own_model.predict(draw)
    return [equivalent_width(pred.wave_rest, pred.rest_sed(), FEATURE_AA, **EW_BANDS)]


@pytest.mark.filterwarnings("error:vmap_chunked")
@pytest.mark.parametrize(
    ("read", "direct"),
    [
        pytest.param(_properties, _direct_properties, id="properties"),
        pytest.param(_photometry, _direct_photometry, id="posterior_predictive"),
        pytest.param(_sed_total, _direct_sed_total, id="sed_components"),
        pytest.param(_equivalent_width, _direct_equivalent_width, id="equivalent_widths"),
    ],
)
def test_each_galaxy_keeps_its_own_redshift(model, own_models, read, direct):
    results = []
    for z in REDSHIFTS:
        posterior = _galaxy(model, seed=0, redshift=z)
        got = read(posterior)
        for i in range(N_DRAWS):
            draw = {name: values[i] for name, values in posterior.samples.items()}
            want = np.asarray(direct(model, own_models[z], draw, z))
            np.testing.assert_allclose(got[i], want, rtol=1e-8, atol=1e-10 * np.max(np.abs(want)))
        results.append(got)
    # The same draws differ between the two redshifts, so a shared one would show.
    first, second = results
    change = np.max(np.abs(second - first), axis=0)
    assert np.any(change > 0.02 * np.max(np.abs(first), axis=0))


def test_a_point_estimate_measures_line_widths_at_its_own_redshift(model, own_models):
    for z in REDSHIFTS:
        posterior = _galaxy(model, seed=0, redshift=z)
        draw = {name: values[0] for name, values in posterior.samples.items()}
        posterior = dataclasses.replace(
            posterior,
            samples=None,
            params=draw,
            eline_fluxes=np.ones(1),
            eline_wavelengths=np.array([FEATURE_AA]),
            eline_names=("feature",),
        )
        median, _, _ = posterior.equivalent_widths(**EW_BANDS)["feature"]
        want = _direct_equivalent_width(model, own_models[z], draw, z)
        np.testing.assert_allclose(median, want[0], rtol=1e-8)


def test_a_cached_function_may_not_hold_a_posterior(model):
    posterior = _galaxy(model, seed=0, redshift=REDSHIFTS[0])
    with pytest.raises(TypeError, match="closes over a Posterior"):
        _map_over_draws(
            lambda p: posterior.runtime_values["redshift"],
            posterior.samples,
            owner=model,
            name="holds_a_posterior",
            runtime={},
        )


def _derived(posterior, truth):
    with pytest.warns(DeprecationWarning, match=r"Posterior\.derived"):
        derived = posterior.derived
    # This grid has no surviving-mass table: a point estimate reports None there.
    return {name: np.asarray(value) for name, value in derived.items() if value is not None}


def _curves(figure):
    """Every line and shaded band drawn in ``figure``, then close it."""
    axes = figure.axes
    curves = [np.asarray(line.get_xydata(), float) for ax in axes for line in ax.lines]
    curves += [
        path.vertices for ax in axes for band in ax.collections for path in band.get_paths()
    ]
    plt.close(figure)
    return dict(enumerate(curves))


def _corner(posterior, truth):
    names = [*posterior.samples, "sfr_100myr"]
    return _curves(posterior.plot_corner(params=names, truths=truth))


@pytest.mark.filterwarnings("error:vmap_chunked")
@pytest.mark.filterwarnings("error:Could not compute truth")
@pytest.mark.parametrize("sampled", [True, False], ids=["draws", "point_estimate"])
@pytest.mark.parametrize(
    "read",
    [
        pytest.param(_derived, id="derived"),
        pytest.param(lambda post, truth: _curves(post.plot_sed()), id="Posterior.plot_sed"),
        pytest.param(lambda post, truth: _curves(post.plot_sfh()), id="Posterior.plot_sfh"),
        pytest.param(_corner, id="Posterior.plot_corner"),
        pytest.param(
            lambda post, truth: _curves(plot_sfh(post._model, post, true_params=truth).figure),
            id="plot_sfh",
        ),
        pytest.param(
            lambda post, truth: _curves(posterior_plot_sfh(post, truth_sfh=truth)[0]),
            id="posterior_plot_sfh",
        ),
        pytest.param(
            lambda post, truth: _curves(posterior_plot_sed(post)[0]), id="posterior_plot_sed"
        ),
        pytest.param(
            lambda post, truth: _curves(
                post._model.plot_sfh_posterior(post, true_params=truth).figure
            ),
            id="plot_sfh_posterior",
        ),
    ],
)
def test_derived_and_plots_match_a_model_built_at_the_redshift(model, own_models, read, sampled):
    if read is _corner and not sampled:
        pytest.skip("a corner plot needs draws")
    results = []
    for z in REDSHIFTS:
        catalog = _galaxy(model, seed=0, redshift=z)
        truth, params = (
            {name: values[i] for name, values in catalog.samples.items()} for i in (0, 1)
        )
        catalog = dataclasses.replace(
            catalog, params=params, samples=catalog.samples if sampled else None
        )
        single = dataclasses.replace(catalog, _model=own_models[z], _runtime_values=None)
        got, want = read(catalog, truth), read(single, truth)
        assert got.keys() == want.keys()
        assert got
        for name in want:
            np.testing.assert_allclose(got[name], want[name], rtol=1e-7, err_msg=str(name))
        results.append(got)
    first, second = results
    assert any(
        first[k].shape != second[k].shape or not np.allclose(first[k], second[k], rtol=1e-3)
        for k in first
    )

# SPDX-License-Identifier: BSD-3-Clause
"""Each galaxy of a batched joint catalog is fitted with its own band and pixel mask.

The batched sampler compiles one log-density from a shared fitter and substitutes each
galaxy's data into it. These tests give the galaxies different masks, in both accepted
lengths (one entry per band, or one per datum), and compare with one fitter per galaxy.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri import Fitter, Fixed, SEDModel
from tengri.inference.backends.mcmc._shared import _get_flat_logdensity
from tengri.inference.backends.mcmc.catalog import _make_substitute
from tengri.inference.catalog_fitter import _CatalogFitterOriginal as CatalogFitter
from tests.contract.test_inference_cache_keys import _small_ssp
from tests.contract.test_joint_presence import BANDS, N_PIX, _model
from tests.contract.test_spectrum_pixel_presence_fitter import _model as _model_of

pytestmark = pytest.mark.contract

N_BANDS = len(BANDS)
N_DATA = N_BANDS + N_PIX
BAND, PIXEL, OTHER_PIXEL = 2, N_BANDS + 7, N_BANDS + 20


def _mask(*absent, n=N_DATA):
    mask = np.ones(n)
    mask[list(absent)] = 0.0
    return mask


#: The two galaxies' masks.
CASES = {
    "second galaxy only": (None, _mask(PIXEL)),
    "first galaxy only": (_mask(PIXEL), None),
    "both, different pixels": (_mask(PIXEL), _mask(BAND, OTHER_PIXEL)),
    "one entry per band": (_mask(BAND, n=N_BANDS), _mask(BAND, n=N_BANDS)),
    "both lengths": (_mask(BAND, n=N_BANDS), _mask(PIXEL)),
}


@pytest.fixture(scope="module")
def cell():
    model = _model(BANDS)
    point = dict(model.spec.sample(jax.random.PRNGKey(0)))
    truth = np.r_[model.predict_photometry(point), model.predict_spectrum(point)]
    rows = [truth * (1.0 + 0.05 * np.sin(np.arange(N_DATA) + shift)) for shift in (0.0, 1.0)]
    return model, rows, 0.1 * np.abs(truth)


def _galaxies(cell, masks):
    """Galaxies that hold NaN, with zero error, wherever their mask marks a datum absent."""
    _, rows, noise = cell
    galaxies = []
    for flux, mask in zip(rows, masks, strict=True):
        absent = np.zeros(N_DATA, bool) if mask is None else np.r_[mask, np.ones(N_DATA)] == 0
        absent = absent[:N_DATA]
        galaxy = {"flux_obs": np.where(absent, np.nan, flux), "noise": np.where(absent, 0, noise)}
        galaxies.append(galaxy if mask is None else {**galaxy, "presence": mask})
    return galaxies


def _assert_batched_density_is_the_single_fits(model, galaxies, data_type):
    catalog = CatalogFitter(model, galaxies, data_type=data_type, approx=None)
    shared = catalog._get_dummy_fitter()
    init = shared._initialize_unbounded(jax.random.PRNGKey(1))
    log_density, _, flat, shared_args = _get_flat_logdensity(shared, init)
    substitute = _make_substitute(shared, False, False)
    for galaxy in galaxies:
        own = Fitter(
            model,
            galaxy["flux_obs"],
            galaxy["noise"],
            data_type=data_type,
            presence=galaxy.get("presence"),
            approx=None,
            profile_mass=False,
        )
        own_density, _, _, own_args = _get_flat_logdensity(own, init)
        mask = catalog._split_presence(galaxy)[2]
        mask = jnp.ones(own.data.shape[0]) if mask is None else jnp.asarray(mask)
        batched = substitute(own.data, own.noise, mask, None, None, None, shared_args)
        np.testing.assert_allclose(
            log_density(flat, batched), own_density(flat, own_args), rtol=1e-12
        )


@pytest.mark.parametrize("masks", CASES.values(), ids=CASES)
def test_the_batched_log_density_of_a_galaxy_is_its_own_fitters(cell, masks):
    _assert_batched_density_is_the_single_fits(cell[0], _galaxies(cell, masks), "joint")


@pytest.mark.parametrize("noise", [{}, {"noise_dof": Fixed(4.0)}], ids=["gaussian", "student_t"])
@pytest.mark.parametrize("masked", [0, 1], ids=["first galaxy", "second galaxy"])
def test_a_catalog_of_spectra_reads_each_pixel_mask(masked, noise):
    base = _model_of("spectroscopy")
    model = SEDModel(base.spec.with_params(**noise), _small_ssp(), observation=base.observation)
    point = dict(model.spec.sample(jax.random.PRNGKey(0)))
    flux = np.asarray(model.predict_spectrum(point))
    row = {"flux_obs": 1.1 * flux, "noise": 0.1 * np.abs(flux)}
    galaxies = [row, row]
    galaxies[masked] = {**row, "presence": _mask(3, n=flux.size)}
    _assert_batched_density_is_the_single_fits(model, galaxies, "spectroscopy")


def _draws(cell, galaxies):
    result = CatalogFitter(cell[0], galaxies, data_type="joint", approx=None).run(
        "mcmc_nuts", key=jax.random.PRNGKey(2), n_warmup=5, n_burnin=0, n_samples=5, verbose=False
    )
    return [np.asarray(p.samples["sfh_dpl_alpha"]) for p in result.posteriors]


@pytest.mark.parametrize("masks", CASES.values(), ids=CASES)
def test_a_catalog_fit_ignores_absent_data_and_only_those(cell, masks):
    with_nan = _galaxies(cell, masks)

    def filled(factor):
        """The catalog with ``factor`` times the measured flux at the absent entries."""
        return [
            {
                **g,
                "flux_obs": np.where(np.isnan(g["flux_obs"]), factor * flux, g["flux_obs"]),
                "noise": np.where(np.isnan(g["flux_obs"]), cell[2], g["noise"]),
            }
            for g, flux in zip(with_nan, cell[1], strict=True)
        ]

    galaxies = filled(1.0)
    draws = _draws(cell, galaxies)
    assert all(np.isfinite(d).all() for d in draws)

    # Different numbers, or none, at each galaxy's own absent entries change nothing.
    for changed in (filled(100.0), with_nan):
        for one, other in zip(draws, _draws(cell, changed), strict=True):
            np.testing.assert_array_equal(one, other)

    # A changed pixel that only the other galaxy marks absent does change the fit.
    for i in (i for i, m in enumerate(masks) if m is None):
        flux = np.array(galaxies[i]["flux_obs"])
        flux[PIXEL] *= 3.0
        changed = [{**g, "flux_obs": flux} if j == i else g for j, g in enumerate(galaxies)]
        assert not np.array_equal(draws[i], _draws(cell, changed)[i])

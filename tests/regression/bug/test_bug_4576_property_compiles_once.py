# SPDX-License-Identifier: BSD-3-Clause
"""Derived properties are compiled once per model, not once per galaxy of a catalog.

``Posterior.properties`` built a new function for every property of every galaxy, so JAX
compiled all of them again for each one, and a summary of a large catalog spent its time
compiling. The compiled function is now shared through the model. Because it is shared, a
galaxy's own redshift has to reach it as an argument; the second test guards that.
"""

import jax
import numpy as np
import pytest

from tengri import DEFAULT, Fixed, SEDModel, Uniform, WavePrecomp
from tengri.inference.posterior import Posterior
from tests._compile_count import count_fitter_compiles

pytestmark = pytest.mark.regression_bug

#: The two galaxies' redshifts, both away from the one the model was built at.
REDSHIFTS = (0.1, 1.5)
PROPERTIES = ("stellar_mass", "mass_weighted_age_gyr")


@pytest.fixture(scope="module")
def model(synthetic_ssp_wide, synthetic_tophat_obs):
    return SEDModel.build(
        ssp_data=synthetic_ssp_wide,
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
        redshift=Fixed(0.5),
        approx=WavePrecomp(catalog_z_range=(0.01, 2.0)),
    )


def _galaxy(model, seed, redshift, n_draws=6):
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


def test_each_galaxy_keeps_its_own_redshift(model):
    ages = []
    for z in REDSHIFTS:
        posterior = _galaxy(model, seed=0, redshift=z)
        got = _read(posterior)
        for i in range(6):
            draw = {name: values[i] for name, values in posterior.samples.items()}
            want = model.predict_properties({**draw, "redshift": z}, names=PROPERTIES)
            for name in PROPERTIES:
                np.testing.assert_allclose(got[name][i], want[name], rtol=1e-10, err_msg=name)
        ages.append(got["mass_weighted_age_gyr"])
    # The same draws are much younger at the higher redshift, so a shared one would show.
    assert np.all(ages[1] < 0.8 * ages[0])

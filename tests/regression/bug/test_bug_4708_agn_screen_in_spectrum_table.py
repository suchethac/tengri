# SPDX-License-Identifier: BSD-3-Clause
"""The precomputed spectrum reddens a screened AGN as the exact path does (#4708).

``SpectrumPrecomp`` added the AGN light unreddened whatever ``agn_screen`` asked for. A
default fit takes that table for every dust law without a step in the spectrum's range, so
the likelihood was wrong too.
"""

from __future__ import annotations

import functools

import jax
import numpy as np
import pytest

import tengri
from tengri import (
    DEFAULT,
    Fixed,
    ForwardModel,
    Observation,
    Photometry,
    SEDModel,
    Spectroscopy,
    SpectrumPrecomp,
    Uniform,
)
from tengri.inference.context import InferenceContext
from tengri.inference.fitter import Fitter

pytestmark = pytest.mark.regression_bug

SCREENS = ("none", "diffuse", "birth_cloud")


@functools.cache
def _ssp():
    return tengri.load_ssp("fsps_prsc_miles_chabrier")


def _build(screen, *, approx=None, tau_diff=1.0):
    return SEDModel.build(
        ssp_data=_ssp(),
        observation=Observation(
            photometry=Photometry.from_names(["sdss_g", "sdss_r", "sdss_i"]),
            spectroscopy=Spectroscopy(wave_obs=np.linspace(4000.0, 9000.0, 300)),
        ),
        sfh={"type": "delayed", "all_params": Fixed(DEFAULT)},
        neb={"type": "none"},
        dust_attenuation={
            "type": "two_component",
            "law": "power_law",
            "tau_bc": 0.5,
            "tau_diff": tau_diff,
            "agn_screen": screen,
            "other_params": Fixed(DEFAULT),
        },
        agn={
            "type": "composable",
            "norm": "independent",
            "disc": {"type": "multicolor", "all_params": Fixed(DEFAULT)},
            "log_lbol": Fixed(12.5),
            "other_params": Fixed(DEFAULT),
        },
        redshift=Fixed(0.1),
        approx=approx,
    )


@pytest.mark.parametrize("screen", SCREENS)
def test_table_spectrum_matches_the_exact_path(screen):
    exact = np.asarray(_build(screen).predict_spectrum({}))
    table = np.asarray(_build(screen, approx=SpectrumPrecomp()).predict_spectrum({}))
    np.testing.assert_allclose(table, exact, rtol=1e-3)


@pytest.mark.parametrize("data_type", ["spectroscopy", "joint"])
@pytest.mark.parametrize("screen", SCREENS)
def test_default_fit_has_the_exact_likelihood(screen, data_type):
    """Posterior and its slope in the dust depth, away from the truth, at S/N 20."""
    model = _build(screen, tau_diff=Uniform(0.0, 3.0))
    truth = {"dust_tau_diff": 1.0}
    data = np.asarray(model.predict_spectrum(truth))
    if data_type == "joint":
        data = np.concatenate([np.asarray(model.predict_photometry(truth)), data])

    def objective(approx):
        fitter = Fitter(
            ForwardModel.build(sed=model, observation=model.observation),
            data,
            0.05 * data,
            data_type=data_type,
            **approx,
        )
        context = InferenceContext.from_target(fitter)

        (name,) = context.free_names
        start = context.initial_params(jax.random.PRNGKey(0), init_from={name: 0.6})
        value, slope = jax.value_and_grad(context.neg_log_posterior_fn)(start, context.data_args)
        return bool(fitter.model.approx.spectrum_precomp), value, *jax.tree.leaves(slope)

    on_table, *table = objective({})
    off_table, *exact = objective({"approx": None})
    assert on_table and not off_table
    np.testing.assert_allclose(table, exact, rtol=5e-3)

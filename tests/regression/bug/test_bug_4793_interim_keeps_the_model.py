# SPDX-License-Identifier: BSD-3-Clause
"""Regression: ``fit_interim`` fits the given model with two priors replaced (#4793)."""

from __future__ import annotations

from types import SimpleNamespace

import jax
import numpy as np
import pytest

from tengri import DEFAULT, FREE, Fixed, Observation, Photometry, SEDModel, Uniform, WavePrecomp
from tengri.inference.population.interim import fit_interim

pytestmark = pytest.mark.regression_bug


class _ModelSeen(Exception):
    """Stops ``fit_interim`` once it hands a model to the fitter."""


def test_interim_model_keeps_fixed_values_choices_and_build_settings(
    monkeypatch, synthetic_ssp_wide
):
    """Before the fix this model was fitted at z = 0.1 with power-law dust and no IGM."""
    model = SEDModel.build(
        ssp_data=synthetic_ssp_wide,
        observation=Observation(photometry=Photometry.from_names(["des_g", "des_r"])),
        sfh={
            "type": ["dpl", "field"],
            "all_params": FREE,
            "psd_sigma": Uniform(0.1, 1.0),
            "psd_tau_myr": Uniform(10.0, 500.0),
        },
        met={"type": "delta", "logzsol": Fixed(-0.5)},
        dust_attenuation={
            "type": "two_component",
            "law": "calzetti",
            "tau_bc": 0.5,
            "tau_diff": 0.3,
            "other_params": Fixed(DEFAULT),
        },
        igm={"type": "inoue14"},
        neb={"type": "none"},
        redshift=Fixed(0.2),
        approx=WavePrecomp(),
    )
    seen = []

    def spy(interim_model, *args):
        seen.append(interim_model)
        raise _ModelSeen

    monkeypatch.setattr("tengri.Fitter", spy)
    mock = SimpleNamespace(
        table={"phot_flux_obs": np.ones((1, 2)), "phot_flux_err": np.ones((1, 2))},
        truth_params=[],
    )
    with pytest.raises(_ModelSeen):
        fit_interim(
            model,
            mock,
            key=jax.random.PRNGKey(0),
            interim_bounds={"sigma_bounds": (0.2, 0.5), "tau_bounds_myr": (20.0, 300.0)},
        )

    (interim,) = seen
    replaced = {
        "sfh_field_psd_sigma": Uniform(0.2, 0.5),
        "sfh_field_psd_tau_myr": Uniform(20.0, 300.0),
    }
    assert interim.spec.all_params == model.spec.all_params
    for name in model.spec.all_params:
        expected = replaced.get(name, model.spec.get_distribution(name))
        assert repr(interim.spec.get_distribution(name)) == repr(expected), name
    for setting in ("dust_law_bc", "dust_law_diff", "igm_model", "met_mode", "n_grid"):
        assert getattr(interim.spec, setting) == getattr(model.spec, setting), setting
    assert interim.approx_configs == model.approx_configs

    params = {
        name: float(np.mean(replaced.get(name, model.spec.get_distribution(name)).bounds))
        for name in model.spec.free_params
        if name != "psd_xi"
    }
    params["psd_xi"] = np.zeros(model.spec.n_grid)
    np.testing.assert_array_equal(
        interim.predict_photometry(params), model.predict_photometry(params)
    )

# SPDX-License-Identifier: BSD-3-Clause
"""``model.predict(params)`` runs exactly one forward pass across groups.

The Prediction wrapper's documented contract is one cached ForwardState
shared by the ``sfh`` / ``sed`` / ``lines`` property groups. Before this
fix, ``pred.lines`` re-ran ``predict_state`` after ``_ensure_sfh`` had
already cached the state, doubling the forward-model cost (and its
transient memory peak) of the *recommended* interactive path — while the
deprecated ``predict_emission_lines()`` ran it once, so memory-constrained
users saw the recommended API die where the deprecated one survived.
"""

import os
import warnings

import jax
import numpy as np
import pytest

from tengri import DEFAULT, Fixed, Observation, SEDModel, Uniform, WavePrecomp
from tengri.inference._model_cache import _default_owner
from tengri.inference._prediction import _build_prediction
from tengri.observation.spectral_indices import STANDARD_INDICES

_WEIGHTS = os.path.join("data", "cue_weights.npz")
pytestmark = [
    pytest.mark.contract,
    pytest.mark.skipif(
        not os.path.exists(_WEIGHTS), reason="data/cue_weights.npz absent (data-gated)"
    ),
]


@pytest.fixture(scope="module")
def cue_model(synthetic_ssp_wide):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return SEDModel.build(
            synthetic_ssp_wide,
            sfh={
                "type": "delayed",
                "tau_gyr": Fixed(1.0),
                "age_gyr": Fixed(5.0),
                "log_total_mass": Fixed(0.0),
                "all_params": Fixed(DEFAULT),
            },
            dust_attenuation={
                "law": "power_law",
                "type": "two_component",
                "all_params": Fixed(DEFAULT),
            },
            neb={"type": "cue", "all_params": Fixed(DEFAULT)},
            redshift=Fixed(0.0),
        )


def test_sed_quantities_use_state_wave_grid(cue_model):
    """Integrated SED quantities must use the pipeline's own wave grid.

    The ForwardState evaluates on its own grid (auto-extended for dust
    emission, trimmed to the modeling range) — before this fix,
    ``pred.sed.l_bol`` and the luminosity-weighted age/metallicity
    integrated state-grid SED arrays against the raw ``ssp_wave`` axis
    and crashed with a broadcasting TypeError whenever the two differed
    (the README-quickstart recipe model among them).
    """
    pred = cue_model.predict({})
    assert np.isfinite(float(pred.sed.l_bol))
    assert np.isfinite(float(pred.sed.luminosity_weighted_age_gyr))


def test_lines_access_is_single_forward_pass(cue_model, monkeypatch):
    calls = []
    orig_predict_state = type(cue_model)._predict_state_scaled

    def counting_predict_state(self, *args, **kwargs):
        calls.append(1)
        return orig_predict_state(self, *args, **kwargs)

    monkeypatch.setattr(type(cue_model), "_predict_state_scaled", counting_predict_state)

    pred = cue_model.predict({})
    halpha = pred.lines.halpha
    _ = pred.sfh.stellar_mass

    assert np.isfinite(float(halpha)), "Cue line catalog was not exercised"
    assert len(calls) == 1, (
        f"predict(params) ran the forward model {len(calls)} times across "
        "lines/sfh/sed accesses — the Prediction wrapper must reuse the "
        "one ForwardState cached by _ensure_sfh (see prediction.py:_ensure_lines)."
    )


@pytest.mark.parametrize("grid", [False, True], ids=["full_chain", "grid_nebular"])
def test_indices_prediction_traces_the_chain_once(
    synthetic_ssp_wide, synthetic_tophat_obs, monkeypatch, grid
):
    """A spectral-index prediction reads the state the observables kernel returns.

    The old route traced the chain twice per prediction (the kernel, then a separate
    ``predict_state`` for the indices). Where the observables chain is the full-state chain
    the kernel returns the state with the observables, so one trace serves both. A per-Q_H
    nebular grid serves photometry only on the observables chain, so it keeps two traces and
    the photometry is the kernel's own, bit for bit.
    """
    # The grid serves the photometry bands only on the WavePrecomp LUT, and only where no dust
    # component materializes the continuum. Without a grid the model has no nebular grid.
    approx = {"approx": WavePrecomp()} if grid else {}
    neb = {"type": "cue", "all_params": Fixed(DEFAULT)} if grid else {"type": "none"}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = SEDModel.build(
            synthetic_ssp_wide,
            observation=Observation(photometry=synthetic_tophat_obs.photometry),
            sfh={
                "type": "dpl",
                "all_params": Fixed(DEFAULT),
                "log_total_mass": Uniform(9.0, 11.0),
            },
            neb=neb,
            redshift=Fixed(DEFAULT),
            **approx,
        )
        if grid:
            model.enable_fast_nebular(np.asarray([6564.61, 4862.68]), n_grid=8)
    params = model.spec.sample(jax.random.PRNGKey(0))
    jit_inputs = {
        "fixed_values": dict(model.spec.get_fixed_values()),
        "ssp_data": model.ssp_data,
        "template_data": model._template_data_for_jit(),
        "ztable_data": model._ztable_data_for_jit(),
    }
    _default_owner.clear()
    kernel = model._get_or_build_predict_observables_jit()
    calls = []
    orig_predict_state = type(model)._predict_state_scaled

    def counting_predict_state(self, *args, **kwargs):
        calls.append(1)
        return orig_predict_state(self, *args, **kwargs)

    monkeypatch.setattr(type(model), "_predict_state_scaled", counting_predict_state)

    def predict(p):
        return _build_prediction(
            model,
            p,
            "photometry",
            has_line_fluxes=False,
            has_indices=True,
            index_defs=[STANDARD_INDICES["D4000"]],
            data_args={},
            jit_inputs=jit_inputs,
            threaded_impl=kernel,
        )[0]

    prediction = jax.jit(predict)(params)

    expected = 2 if grid else 1
    assert len(calls) == expected, f"the chain was traced {len(calls)} times, expected {expected}"
    assert np.isfinite(np.asarray(prediction["indices"])).all()
    kernel_phot = jax.jit(
        lambda p: (
            kernel(
                p,
                jit_inputs["fixed_values"],
                jit_inputs["ssp_data"],
                jit_inputs["template_data"],
                jit_inputs["ztable_data"],
            ).phot_fnu
        )
    )(params)
    assert np.array_equal(np.asarray(prediction["phot_fnu"]), np.asarray(kernel_phot))

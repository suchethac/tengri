# SPDX-License-Identifier: BSD-3-Clause
"""The auto per-age table is built only when a fit makes enough likelihood evaluations (#3573).

The table costs 374.8 s to build and saves 8.5 ms per evaluation, so it repays itself after
about 44,100 evaluations. Under ``approx='auto'`` the fitter defers the table from construction
to ``run``, which counts the sampler's evaluations: below the break-even the exact path serves
the fit and the decline is recorded with its count. The count itself is pinned on both sides of
the break-even, and one run on a per-age model checks the decline end to end.

Data-gated on the bare FSPS SSP (skips where absent).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tengri import (
    DEFAULT,
    Fitter,
    Fixed,
    Observation,
    Photometry,
    SEDModel,
    Uniform,
    WavePrecomp,
    load_ssp_data,
)
from tengri.inference import fitter as fitter_module

pytestmark = pytest.mark.regression_bug

_BARE = "data/fsps_prsc_miles_chabrier.h5"
_BANDS = ["galex_nuv", "des_g", "des_r", "des_i", "des_z", "wise_w1"]
_BE = fitter_module._PER_AGE_BREAK_EVEN_EVALS
_PER_DRAW = fitter_module._NUTS_EVALS_PER_DRAW


def _evals(draws: int, chains: int = 1) -> int:
    return fitter_module._per_age_evaluations(
        "mcmc_nuts", {"n_chains": chains, "n_warmup": draws, "n_samples": 0}
    )


def test_only_mcmc_counts_and_optimizers_fall_below():
    kwargs = {"n_chains": 4, "n_warmup": 1000, "n_samples": 1000}
    assert _evals(1000, chains=4) == 4 * 1000 * _PER_DRAW
    for method in ("map", "laplace", "vi", "nested"):
        assert fitter_module._per_age_evaluations(method, kwargs) == 0


def test_gate_pays_at_the_break_even_and_declines_one_draw_below():
    pays = -(-_BE // _PER_DRAW)  # the fewest draws whose count reaches the break-even
    assert _evals(pays) >= _BE
    assert _evals(pays - 1) < _BE


@pytest.fixture(scope="module")
def ssp():
    if not Path(_BARE).is_file():
        pytest.skip(f"missing {_BARE}")
    return load_ssp_data(_BARE)


def _per_age_model(ssp):
    return SEDModel.build(
        ssp_data=ssp,
        observation=Observation(photometry=Photometry.from_names(_BANDS)),
        approx=WavePrecomp(n_subbands=5),
        redshift=Fixed(0.15),
        sfh={"type": "delayed_bq", "all_params": Fixed(DEFAULT), "log_total_mass": Uniform(8, 12)},
        met={"logzsol": Uniform(-1.0, 0.2)},
        dust_attenuation={
            "type": "two_component",
            "law": "calzetti",
            "all_params": Fixed(DEFAULT),
            "tau_bc": Uniform(0.0, 2.0),
            "tau_diff": Uniform(0.0, 2.0),
        },
        dust_emission={"type": "dale2014", "all_params": Fixed(DEFAULT)},
        neb={
            "type": "cue",
            "ionizing_combine": "per_age",
            "all_params": Fixed(DEFAULT),
            "neb_logU": Uniform(-3.5, -2.0),
            "neb_logZ_gas": Uniform(-1.0, 0.2),
        },
    )


def test_auto_table_is_deferred_at_construction_and_declined_below_break_even(ssp):
    import jax

    model = _per_age_model(ssp)
    ref = dict(model.spec.sample(jax.random.PRNGKey(0)))
    pred = np.asarray(model.predict_photometry(ref))
    data = pred * 1.1
    err = np.abs(pred) * 0.1
    fitter = Fitter(model, data, err, data_type="photometry")
    assert fitter._per_age_deferred
    assert getattr(fitter.model, "_nebular_grid_table", None) is None
    fitter.run("mcmc_nuts", n_warmup=2, n_samples=2)
    assert fitter._per_age_deferred  # still open: a later run with more draws may build it
    assert getattr(fitter.model, "_nebular_grid_table", None) is None
    reasons = [str(getattr(d, "reason", "")) for d in fitter.model._band_tables["approx"].values()]
    assert any(f"below the {_BE} break-even" in r for r in reasons), reasons

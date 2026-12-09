# SPDX-License-Identifier: BSD-3-Clause
"""Per-age Cue grid read at the model level (#3573): the history dependence is carried.

A model with the per-age grid attached must answer, at a grid node, what its exact per-age
path answers for the same gas parameters, for each star formation history: the nebular
band photometry and the emission-line fluxes agree to the factorization bound. And the
three histories must read differently from one another, so the read is not history-blind.

Data-gated on the bare FSPS SSP (skips where absent).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tengri import (
    DEFAULT,
    Fixed,
    Observation,
    Photometry,
    SEDModel,
    Uniform,
    WavePrecomp,
    load_ssp_data,
)

pytestmark = pytest.mark.conservation

_BARE = "data/fsps_prsc_miles_chabrier.h5"
_CUE = "data/cue_weights.npz"
_BANDS = ["galex_nuv", "des_g", "des_r", "des_i", "des_z", "wise_w1"]
_K = 5
_WL = np.asarray([4862.68, 5008.24, 6564.61])
_NODES = 3
#: The three histories of the claim, as (tau_main_gyr, age_main_frac, age_bq_gyr, r_sfr).
_HISTORIES = {
    "constant": (10.0, 0.9, 0.1, 1.0),
    "burst3_on_old": (1.0, 0.9, 0.003, 10.0),
    "quenched30": (3.0, 0.9, 0.03, 0.0),
}
_TOL = 1e-3


def _require():
    for f in (_BARE, _CUE):
        if not Path(f).is_file():
            pytest.skip(f"missing {f}")


def _model(ssp, history):
    tau, age_frac, age_bq, r_sfr = history
    return SEDModel.build(
        ssp_data=ssp,
        observation=Observation(photometry=Photometry.from_names(_BANDS)),
        approx=WavePrecomp(n_subbands=_K),
        redshift=Fixed(0.15),
        sfh={
            "type": "delayed_bq",
            "all_params": Fixed(DEFAULT),
            "log_total_mass": 10.0,
            "tau_main_gyr": tau,
            "age_main_frac": age_frac,
            "age_bq_gyr": age_bq,
            "r_sfr": r_sfr,
        },
        met={"logzsol": Uniform(-1.0, 0.2)},
        dust_attenuation={
            "type": "two_component",
            "law": "calzetti",
            "all_params": Fixed(DEFAULT),
            "tau_bc": 0.5,
            "tau_diff": 0.3,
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


@pytest.fixture(scope="module")
def pairs():
    """Per history: the exact per-age model and the same model with the grid attached."""
    _require()
    ssp = load_ssp_data(_BARE)
    out = {}
    for name, history in _HISTORIES.items():
        grid = _model(ssp, history)
        grid.enable_fast_nebular(_WL, n_grid=_NODES)
        out[name] = (_model(ssp, history), grid)
    return out


@pytest.fixture(scope="module")
def node(pairs):
    """The grid node the reads are compared at: the middle node on every gas axis."""
    table = pairs["constant"][1]._nebular_grid_table
    return {name: float(ax[1]) for name, ax in zip(table.axis_names, table.axes, strict=True)}


def _observables_state(model, params):
    """The state the photometry kernel reads: the grid branch is taken only here."""
    return model.predict_state(params, observables_only=True)


def _nebular_bands(model, params):
    return np.asarray(_observables_state(model, params).derived["nebular_phot_lnu_precomp"])


def test_grid_branch_is_the_one_read(pairs, node):
    """The comparison is not the exact path twice: the grid zeroes the continuum it replaces."""
    exact, grid = pairs["constant"]
    assert not np.any(np.asarray(_observables_state(grid, node).derived["sed_nebular"]))
    assert np.any(np.asarray(_observables_state(exact, node).derived["sed_nebular"]))


def _lines(model, params):
    return np.asarray(model.predict_line_fluxes(params, target_wavelengths=_WL))


@pytest.mark.parametrize("history", list(_HISTORIES))
def test_grid_read_matches_the_exact_per_age_path_at_a_node(pairs, node, history):
    exact, grid = pairs[history]
    assert grid._nebular_grid_table.per_age_u is not None
    bands_grid = _nebular_bands(grid, node)
    bands_exact = _nebular_bands(exact, node)
    np.testing.assert_allclose(bands_grid, bands_exact, rtol=_TOL, atol=0, err_msg="bands")
    lines_exact = _lines(exact, node)
    judged = lines_exact > 0.03 * np.max(lines_exact)
    lines_grid = _lines(grid, node)
    np.testing.assert_allclose(
        lines_grid[judged], lines_exact[judged], rtol=_TOL, atol=0, err_msg="lines"
    )


def test_the_three_histories_read_differently(pairs, node):
    """The grid read follows the history: the bands move by far more than the bound."""
    bands = {h: _nebular_bands(pairs[h][1], node) for h in _HISTORIES}
    ref = bands["constant"]
    for other in ("burst3_on_old", "quenched30"):
        moved = np.max(np.abs(bands[other] - ref) / np.abs(ref))
        assert moved > 10.0 * _TOL, (other, moved)


def _cue_model(ssp, *, combine="per_age", redshift=Fixed(0.15)):
    return SEDModel.build(
        ssp_data=ssp,
        observation=Observation(photometry=Photometry.from_names(_BANDS)),
        approx=WavePrecomp(n_subbands=_K),
        redshift=redshift,
        sfh={
            "type": "delayed_bq",
            "all_params": Fixed(DEFAULT),
            "log_total_mass": 10.0,
        },
        dust_attenuation={
            "type": "two_component",
            "law": "calzetti",
            "all_params": Fixed(DEFAULT),
            "tau_bc": 0.5,
            "tau_diff": 0.3,
        },
        neb={
            "type": "cue",
            "ionizing_combine": combine,
            "all_params": Fixed(DEFAULT),
            "neb_logU": Uniform(-3.5, -2.0),
        },
    )


def _recorded_top_up(model):
    """Run the fitter's FeaturePrecomp top-up on ``model`` and return its recorded reason."""
    from tengri.forward.sed_model import FeaturePrecomp
    from tengri.inference.fitter import _try_feature_top_up

    _try_feature_top_up(model, (*model.approx_configs, FeaturePrecomp()))
    decline = model.band_table_decline("approx", "feature_precomp")
    return None if decline is None else decline.reason


def test_young_old_declines_with_a_recorded_reason():
    _require()
    model = _cue_model(load_ssp_data(_BARE), combine="young_old")
    reason = _recorded_top_up(model)
    assert reason is not None and "young_old" in reason


def test_free_redshift_declines_with_the_bytes_in_the_reason():
    _require()
    model = _cue_model(load_ssp_data(_BARE), redshift=Uniform(0.05, 0.3))
    reason = _recorded_top_up(model)
    assert reason is not None and "free redshift" in reason and "bytes" in reason


def test_engaged_per_age_grid_records_its_bytes(pairs):
    from tengri.forward.precompute_report import precompute_engagement_report

    _, grid = pairs["constant"]
    facts = precompute_engagement_report(grid).observed_facts
    assert facts["per_age_grid_bytes"] == grid._nebular_grid_table.per_age_bytes
    assert facts["per_age_grid_bytes"] > 0

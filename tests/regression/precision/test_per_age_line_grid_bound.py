# SPDX-License-Identifier: BSD-3-Clause
"""Grid-served Cue line fluxes stay within 7.7e-3 of the exact path (#3573).

A dusty Cue model whose observation carries line fluxes gets a FeaturePrecomp nebular
grid, and ``predict_line_fluxes`` (``state=None``) reads its line fluxes from that grid.
The reference is the exact path: the same model built with ``approx=WavePrecomp`` alone,
no grid attached. Both arms run for ``ionizing_combine`` in ``per_age`` and ``composite``,
over three star formation histories (constant, a 1 Myr burst on an old population, a
30 Myr quenched history) and four ``neb_logU`` values spanning [-3.5, -1.2]. Only lines
above 1e-3 of the peak are judged: below it the table's additive floor dominates the
factorization.

The test refuses to pass vacuously: each grid model must report that it serves its lines
(``_lines_served_state_free``), and at every point whose ``neb_logU`` is off a grid node the
grid line fluxes must differ from the exact ones by more than roundoff (max difference over
max exact flux above 1e-10). A point on a node is exempt: interpolation at a node returns
the stored exact value, so the two arms agree bit for bit or to roundoff there. The node
values are read from the built table, and each model must check at least one off-node point.

Measured maximum relative error over the sweep, judged lines only (bound 7.7e-3, not
loosened): ``per_age`` 1.97e-4 and ``composite`` 2.46e-4, both at the constant history
with ``neb_logU`` = -2.7. Metallicity and ``neb_logZ_gas`` are Fixed, so ``neb_logU`` is the
only grid axis (16 nodes), which keeps the build inside the test budget.

Data-gated on the bare FSPS SSP and the Cue weights (skips where absent).
"""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pytest

from tengri import (
    DEFAULT,
    FeaturePrecomp,
    Fixed,
    Observation,
    Photometry,
    SEDModel,
    Uniform,
    WavePrecomp,
    load_ssp_data,
)
from tengri.observation.line_flux_data import LineFluxData

pytestmark = pytest.mark.regression_bug

_BARE = "data/fsps_prsc_miles_chabrier.h5"
_CUE = "data/cue_weights.npz"
_BANDS = ["galex_nuv", "des_g", "des_r", "des_i", "des_z", "wise_w1"]
_LINE_NAMES = ("Hbeta", "OIII_5007", "Halpha")
_WL = np.asarray([4862.68, 5008.24, 6564.61])
_K = 5
_LOGU = (-3.5, -2.7, -2.0, -1.2)
#: Grid nodes (0) and the midpoint of the cell beside them (0.5) on the metallicity and gas axes.
_FRACS = (0.0, 0.5)
_COMBINES = ("per_age", "composite")
#: The three histories as (tau_main_gyr, age_main_frac, age_bq_gyr, r_sfr).
_HISTORIES = {
    "constant": (10.0, 0.9, 0.1, 1.0),
    "burst3_on_old": (1.0, 0.9, 0.003, 10.0),
    "quenched30": (3.0, 0.9, 0.03, 0.0),
}
#: Largest relative error the grid line read may show against the exact path.
_LINE_BOUND = 7.7e-3
#: Lines below this fraction of the peak are not judged (the table's additive floor).
_PEAK_FRACTION = 1e-3
#: Smallest max|grid - exact| / max(exact) that counts as more than roundoff off a node.
_VACUITY_FLOOR = 1e-10


def _require():
    for f in (_BARE, _CUE):
        if not Path(f).is_file():
            pytest.skip(f"missing {f}")


@pytest.fixture(scope="module")
def ssp():
    _require()
    return load_ssp_data(_BARE)


def _observation():
    return Observation(
        photometry=Photometry.from_names(_BANDS),
        line_fluxes=LineFluxData(
            names=_LINE_NAMES,
            wavelengths=_WL,
            fluxes=np.full(len(_WL), 1e-16),
            errors=np.full(len(_WL), 1e-17),
        ),
    )


def _model(ssp, history, combine, approx):
    tau, age_frac, age_bq, r_sfr = history
    return SEDModel.build(
        ssp_data=ssp,
        observation=_observation(),
        approx=approx,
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
        met={"type": "delta", "logzsol": Fixed(0.0)},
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
            "ionizing_combine": combine,
            "all_params": Fixed(DEFAULT),
            "neb_logU": Uniform(-3.5, -1.2),
            "neb_logZ_gas": Fixed(0.0),
        },
    )


def _node_params(grid, logu: float, frac: float = 0.0) -> dict:
    """Metallicity and gas axes from the grid at ``frac`` of the way to the next node.

    ``frac=0`` is a mid-grid node; ``frac=0.5`` is the midpoint of its cell, where the
    factorization is read between nodes. ``neb_logU`` is set to ``logu``.
    """
    table = grid._nebular_grid_table
    axes = zip(table.axis_names, table.axes, strict=True)
    params = {}
    for n, ax in axes:
        k = len(ax) // 2
        params[n] = float(ax[k] + frac * (ax[k + 1] - ax[k]))
    params["neb_logU"] = logu
    return params


def _logu_nodes(grid) -> np.ndarray:
    """The ``neb_logU`` node values of the built nebular grid table."""
    table = grid._nebular_grid_table
    return np.asarray(table.axes[table.axis_names.index("neb_logU")], dtype=float)


def _lines(model, params):
    return np.asarray(model.predict_line_fluxes(params, target_wavelengths=_WL))


@pytest.mark.parametrize("combine", _COMBINES)
def test_grid_line_fluxes_within_bound_of_exact(ssp, combine):
    worst = (0.0, None)
    for name, history in _HISTORIES.items():
        grid = _model(ssp, history, combine, (WavePrecomp(n_subbands=_K), FeaturePrecomp()))
        exact = _model(ssp, history, combine, WavePrecomp(n_subbands=_K))
        assert grid._nebular_grid_table is not None, "no grid attached: the bound tests nothing"
        assert grid._lines_served_state_free(), "grid does not serve lines: vacuous comparison"
        nodes = _logu_nodes(grid)
        n_off_node = 0
        for frac, logu in itertools.product(_FRACS, _LOGU):
            params = _node_params(grid, logu, frac)
            lines_exact = _lines(exact, params)
            lines_grid = _lines(grid, params)
            if not np.any(np.isclose(logu, nodes)):
                n_off_node += 1
                diff = np.max(np.abs(lines_grid - lines_exact)) / np.max(lines_exact)
                assert diff > _VACUITY_FLOOR, (
                    f"grid arm equals exact to roundoff at off-node {name}, logU={logu}, "
                    f"frac={frac} (relative difference {diff:.3e}): vacuous"
                )
            judged = lines_exact > _PEAK_FRACTION * np.max(lines_exact)
            rel = np.abs(lines_grid[judged] - lines_exact[judged]) / np.abs(lines_exact[judged])
            point_max = float(np.max(rel))
            if point_max > worst[0]:
                worst = (point_max, (name, logu, frac))
        assert n_off_node > 0, f"no off-node point: the guard checks nothing for {name}"
    assert worst[0] < _LINE_BOUND, (combine, worst)

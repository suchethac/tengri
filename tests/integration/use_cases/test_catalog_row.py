# SPDX-License-Identifier: BSD-3-Clause
"""Catalog row: N galaxies from the uv_to_mir prior, fitted with ``Catalog.fit`` (MAP).

Bars: (i) each single-galaxy fit converged; (ii-a) at identical parameters the catalog path and
the single path predict the same fluxes (the "same model" test); (ii-b) the two MAP points agree
within ``SIGMA_BAR`` of the single fit's Laplace sigma per parameter; (ii-c) the single fit's loss
at the two optima differs by less than ``LOSS_BAR``; (iii) no NaN and no refused galaxy.
"""

from __future__ import annotations

import dataclasses

import jax
import numpy as np
import pytest

from tengri import Catalog, Fitter
from tengri.inference.fitter import catalog_redshift_span
from tests.integration.use_cases.run import (
    _load_ssp,
    _mock,
    _model,
    _standardized,
    _truth,
    case_named,
)

N_GAL = 8
EXACT_RTOL = 1e-12
LUT_RTOL = 2e-5
SIGMA_BAR = 0.05
LOSS_BAR = 1e-3


@pytest.fixture(scope="module")
def fits():
    case = case_named("uv_to_mir")
    sed, forward, _ = _model(case, _load_ssp(case))
    mocks, fitters, singles, sigmas = [], [], [], []
    for seed in range(N_GAL):
        key = jax.random.PRNGKey(seed)
        mock = _mock(case, sed, _truth(case, sed, key), key)
        fitter = Fitter(forward, mock.flux_obs, mock.noise)
        single = fitter.run("map")
        laplace = fitter.run("laplace", key=key, init_from=single, importance_draws=0)
        mocks.append(mock)
        fitters.append(fitter)
        singles.append(single)
        sigmas.append({n: float(np.std(np.asarray(laplace.samples[n]))) for n in single.params})
    flux = np.stack([np.asarray(m.flux_obs) for m in mocks])
    noise = np.stack([np.asarray(m.noise) for m in mocks])
    table = {"z": np.full(N_GAL, float(case.redshift))}
    for i, band in enumerate(case.bands):
        table[band] = flux[:, i]
        table[f"{band}_err"] = noise[:, i]
    catalog = Catalog(forward, table, flux_unit="cgs_fnu", redshift_col="z")
    batch = catalog.fit(key=jax.random.PRNGKey(0))
    return {
        "catalog": catalog,
        "batch": batch,
        "fitters": fitters,
        "singles": singles,
        "sigmas": sigmas,
        "mocks": mocks,
        "case": case,
        "sed": sed,
        "forward": forward,
    }


def _params(post) -> dict[str, float]:
    return {n: float(np.asarray(v)) for n, v in post.params.items()}


def _sigma_offsets(cat_params, single_params, sigma) -> dict[str, float]:
    return {n: abs(cat_params[n] - single_params[n]) / sigma[n] for n in single_params}


def test_catalog_row_no_failed_entries(fits):
    batch = fits["batch"]
    assert not batch.refusals, f"catalog refused galaxies: {batch.refusals}"
    assert len(batch.posteriors) == N_GAL
    for i, post in enumerate(batch.posteriors):
        bad = [n for n, v in _params(post).items() if not np.isfinite(v)]
        assert not bad, f"galaxy {i}: non-finite parameters {bad}"
    assert all(s.diagnostics["map_converged"] for s in fits["singles"])


def _promotion_gap(approx_case) -> float:
    """Max relative flux gap, promoted runtime-z model against the fixed-z model, same approx."""
    sed, _, _ = _model(approx_case, _load_ssp(approx_case))
    z = float(approx_case.redshift)
    z_range = None if approx_case.approx is None else catalog_redshift_span(np.full(N_GAL, z))
    promoted = sed.with_runtime_redshift(z_range)
    worst = 0.0
    for seed in range(N_GAL):
        truth = _truth(approx_case, sed, jax.random.PRNGKey(seed))
        params = {k: float(v) for k, v in truth.items() if k != "redshift"}
        fixed = np.asarray(sed.predict_photometry(params))
        runtime = np.asarray(promoted.predict_photometry({**params, "redshift": z}))
        worst = max(worst, float(np.max(np.abs(runtime - fixed) / np.abs(fixed))))
    return worst


def test_forward_equivalence_exact():
    """(ii-a-exact) Without approximations the promoted model is the fixed-z model."""
    gap = _promotion_gap(dataclasses.replace(case_named("uv_to_mir"), approx=None))
    print(f"promoted vs fixed-z model, approx=None: {gap:.3e}")
    assert gap <= EXACT_RTOL, (
        f"promoted and fixed-z forward differ by {gap:.3e} (bar {EXACT_RTOL})"
    )


def test_forward_equivalence_lut():
    """(ii-a-LUT) With the default approximation the two models differ by the LUT build only.

    The fixed-z and the runtime-z WavePrecomp tables are built differently, so they differ at
    identical z, also at a runtime-table node. Measured: 6.4e-6 (seed 0) and 1.44e-5 (largest
    over the 8 parameter sets) at z = 0.05, 5.96e-6 at a node (z = 0.04985925, seed 0), against
    5.7e-4 for the LUT against the exact model; the bar below rounds the largest up.
    """
    gap = _promotion_gap(case_named("uv_to_mir"))
    print(f"promoted vs fixed-z model, approx='auto': {gap:.3e}")
    assert gap <= LUT_RTOL, (
        f"promoted and fixed-z LUT forward differ by {gap:.3e} (bar {LUT_RTOL})"
    )


def test_map_points_agree_within_a_fraction_of_sigma(fits):
    """(ii-b) MAP points within SIGMA_BAR of the single fit's Laplace sigma, per parameter."""
    worst = {}
    for i, (single, post) in enumerate(zip(fits["singles"], fits["batch"].posteriors)):
        offs = _sigma_offsets(_params(post), _params(single), fits["sigmas"][i])
        worst[i] = max(offs.items(), key=lambda kv: kv[1])
    print("largest offset in sigma per galaxy (parameter, sigma):", worst)
    failing = {i: w for i, w in worst.items() if w[1] > SIGMA_BAR}
    assert not failing, f"MAP points differ by more than {SIGMA_BAR} sigma: {failing}"


def test_losses_at_the_two_optima_agree(fits):
    """(ii-c) The single fit's loss at the catalog optimum and at its own optimum."""
    gaps = []
    for fitter, single, post in zip(fits["fitters"], fits["singles"], fits["batch"].posteriors):
        loss_fn = fitter._get_or_build_loss_fn()
        at_single = float(loss_fn(_standardized(fitter, _params(single)), fitter._data_args))
        at_catalog = float(loss_fn(_standardized(fitter, _params(post)), fitter._data_args))
        gaps.append(at_catalog - at_single)
    print(
        "loss(catalog optimum) - loss(single optimum):",
        np.array2string(np.array(gaps), precision=2),
    )
    assert max(abs(g) for g in gaps) < LOSS_BAR, f"loss gaps {gaps}"


@pytest.fixture(scope="module")
def first_galaxy():
    """One galaxy's single-fit MAP and Laplace sigma, without the catalog fit."""
    case = case_named("uv_to_mir")
    sed, forward, _ = _model(case, _load_ssp(case))
    key = jax.random.PRNGKey(0)
    mock = _mock(case, sed, _truth(case, sed, key), key)
    fitter = Fitter(forward, mock.flux_obs, mock.noise)
    single = fitter.run("map")
    laplace = fitter.run("laplace", key=key, init_from=single, importance_draws=0)
    sigma = {n: float(np.std(np.asarray(laplace.samples[n]))) for n in single.params}
    return _params(single), sigma


def test_sigma_bar_detects_a_shifted_optimum(first_galaxy):
    """Mutation check: a point moved by 0.1 sigma must fail the (ii-b) comparison."""
    single, sigma = first_galaxy
    moved = {n: v + 0.1 * sigma[n] for n, v in single.items()}
    assert max(_sigma_offsets(moved, single, sigma).values()) > SIGMA_BAR
    assert max(_sigma_offsets(single, single, sigma).values()) == 0.0

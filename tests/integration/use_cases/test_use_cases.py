# SPDX-License-Identifier: BSD-3-Clause
"""Use-case verification: each row's fit and posterior are judged, and the checkers must fail."""

from __future__ import annotations

import dataclasses
import functools

import pytest

from tests.integration.use_cases.cases import CASES
from tests.integration.use_cases.run import case_named, check_fit, check_posterior, run_case

QUICKSTART = case_named("quickstart_sdss")
HIGH_Z = case_named("high_z_nircam")


@functools.cache
def _record(name: str) -> dict:
    return run_case(case_named(name))


def _param(case, kind: str):
    issue = getattr(case, f"{kind}_xfail_issue")
    if issue is None:
        return pytest.param(case, id=f"{case.name}-{kind}")
    marks = pytest.mark.xfail(strict=True, raises=AssertionError, reason=f"#{issue}")
    return pytest.param(case, id=f"{case.name}-{kind}", marks=marks)


def _judged(record: dict, case, check) -> list[str]:
    if record["error"] is not None:
        raise RuntimeError(record["error"])
    return check(record, case)


@pytest.mark.parametrize("case", [_param(case, "fit") for case in CASES])
def test_fit(case):
    assert _judged(_record(case.name), case, check_fit) == []


@pytest.mark.parametrize("case", [_param(case, "posterior") for case in CASES])
def test_posterior(case):
    assert _judged(_record(case.name), case, check_posterior) == []


def test_error_record_is_not_an_assertion_failure():
    killed = {"name": QUICKSTART.name, "error": "killed twice by signal 9", "seeds": []}
    with pytest.raises(RuntimeError, match="killed twice by signal 9"):
        _judged(killed, QUICKSTART, check_fit)


def test_xfail_issues_are_ints():
    issues = [c.fit_xfail_issue for c in CASES] + [c.posterior_xfail_issue for c in CASES]
    assert all(isinstance(i, int) for i in issues if i is not None)


def test_forced_pull_is_reported():
    record = _record(QUICKSTART.name)
    first, *rest = record["seeds"]
    param = next(iter(first["pulls"]))
    forced = {**record, "seeds": [{**first, "pulls": {**first["pulls"], param: 6.0}}, *rest]}
    assert any(f"|pull| of {param}" in p for p in check_posterior(forced, QUICKSTART))


def test_budget_ceiling_floor_and_rss_are_reported():
    record = _record(QUICKSTART.name)
    base = QUICKSTART.baseline
    assert any(
        "ceiling" in p
        for p in check_fit({**record, "cpu_seconds": 10 * base.cpu_seconds}, QUICKSTART)
    )
    assert any(
        "stale budget" in p
        for p in check_fit({**record, "cpu_seconds": base.cpu_seconds / 10}, QUICKSTART)
    )
    assert any(
        "peak RSS" in p
        for p in check_fit({**record, "peak_rss_gb": 10 * base.peak_rss_gb}, QUICKSTART)
    )


def test_pareto_above_threshold_is_reported_and_pulls_not_judged():
    laplace = dataclasses.replace(QUICKSTART, posterior="laplace")
    seed = {
        "seed": 0,
        "map_converged": True,
        "map_iters": 1,
        "pulls": {"sfh_dpl_alpha": 50.0},
        "pareto_k": 0.9,
        "pareto_k_threshold": 0.6,
        "importance_ess": 15.0,
    }
    record = {
        "name": QUICKSTART.name,
        "error": None,
        "exit_code": 0,
        "seeds": [seed],
        "mean_pull": {},
    }
    problems = check_posterior(record, laplace)
    assert any("Laplace inadequate: k-hat 0.9 > 0.6" in p for p in problems)
    assert not any("|pull|" in p for p in problems)


def test_map_loss_above_truth_is_reported():
    record = _record(QUICKSTART.name)
    first, *rest = record["seeds"]
    worse = {**record, "seeds": [{**first, "map_loss": first["loss_at_truth"] + 1.0}, *rest]}
    assert any("above the loss at the truth" in p for p in check_fit(worse, QUICKSTART))


def test_chi_square_above_bar_is_reported():
    record = _record(QUICKSTART.name)
    first, *rest = record["seeds"]
    bad = {**record, "seeds": [{**first, "chi2": 1e9}, *rest]}
    assert any("chi-square" in p for p in check_fit(bad, QUICKSTART))


def test_shifted_truth_is_reported_through_the_same_child():
    shifted = run_case(HIGH_Z, truth_shift=1.0, seeds=(0,))
    assert shifted["error"] is None
    assert any("|pull|" in p for p in check_posterior(shifted, HIGH_Z))

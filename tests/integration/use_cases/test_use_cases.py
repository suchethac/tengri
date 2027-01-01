# SPDX-License-Identifier: BSD-3-Clause
"""Use-case verification: each row's fit and posterior are judged, and the checkers must fail."""

from __future__ import annotations

import dataclasses
import functools
import subprocess
import sys
from pathlib import Path

import pytest

from tests.integration.use_cases.cases import CASES
from tests.integration.use_cases.run import (
    PULL_BAR,
    case_named,
    check_fit,
    check_posterior,
    run_case,
)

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
def test_fit(case, capsys):
    record = _record(case.name)
    # The budgets in cases.py are re-baselined from this line of the CI log.
    with capsys.disabled():
        print(f"\n{case.name}: CPU {record['cpu_seconds']:.1f} s (child process)")
    assert _judged(record, case, check_fit) == []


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


def test_child_self_peak_rss_ignores_parent_highwater():
    # On Linux wait4 ru_maxrss inherits the parent's high-water RSS, so the child must
    # report its own peak; a ~1 GB parent must not leak into the child's figure.
    buf = bytearray(1 << 30)
    for i in range(0, len(buf), 4096):
        buf[i] = 1
    repo = Path(__file__).resolve().parents[3]
    code = (
        "from tests.integration.use_cases.run import _self_peak_rss_gb; print(_self_peak_rss_gb())"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], cwd=repo, capture_output=True, text=True, check=True
    )
    assert buf[0] == 1
    assert float(done.stdout.strip().splitlines()[-1]) < 0.5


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


def test_laplace_with_passing_k_hat_and_low_importance_ess_is_reported():
    laplace = dataclasses.replace(QUICKSTART, posterior="laplace")
    seed = {
        "seed": 0,
        "map_converged": True,
        "map_iters": 1,
        "pulls": {},
        "pareto_k": 0.59,
        "pareto_k_threshold": 0.7,
        "importance_ess": 2.0,
    }
    record = {"name": QUICKSTART.name, "error": None, "seeds": [seed], "mean_pull": {}}
    assert any("importance ESS 2" in p for p in check_posterior(record, laplace))


def test_laplace_with_a_failing_third_key_is_reported():
    laplace = dataclasses.replace(QUICKSTART, posterior="laplace")
    keys = [
        {"key": i, "pareto_k": 0.5, "pareto_k_threshold": 0.7, "importance_ess": ess}
        for i, ess in enumerate((900.0, 900.0, 181.0))
    ]
    seed = {
        "seed": 0,
        "map_converged": True,
        "map_iters": 1,
        "pulls": {},
        "pareto_k": 0.5,
        "pareto_k_threshold": 0.7,
        "importance_ess": 900.0,
        "importance_keys": keys,
    }
    record = {"name": QUICKSTART.name, "error": None, "seeds": [seed], "mean_pull": {}}
    assert any("importance ESS 181" in p for p in check_posterior(record, laplace))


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
    unshifted = run_case(HIGH_Z, truth_shift=0.0, seeds=(0,))
    shifted = run_case(HIGH_Z, truth_shift=1.0, seeds=(0,))
    assert unshifted["error"] is None
    assert shifted["error"] is None
    assert unshifted["max_abs_pull"]["value"] < PULL_BAR
    assert shifted["max_abs_pull"]["value"] > PULL_BAR


def _sampler_record(**seed_changes) -> dict:
    seed = {
        "seed": 0,
        "rhat_max": 1.0,
        "ess_min": 1000.0,
        "divergences": 0,
        "n_draws": 2000,
        "pulls": {},
        "edge_fraction": {},
        "edge_unbounded": [],
        **seed_changes,
    }
    return {"name": QUICKSTART.name, "error": None, "seeds": [seed], "mean_pull": {}}


def test_divergence_bar_reports_only_above_one_percent():
    assert any(
        "30 divergences in 2000 draws" in p
        for p in check_posterior(_sampler_record(divergences=30), QUICKSTART)
    )
    assert not check_posterior(_sampler_record(divergences=2), QUICKSTART)
    assert any(
        "not reported by the sampler" in p
        for p in check_posterior(_sampler_record(divergences=None), QUICKSTART)
    )


def test_edge_fraction_bar_is_reported_only_when_set():
    edged = dataclasses.replace(QUICKSTART, max_edge_fraction=0.2)
    high = _sampler_record(edge_fraction={"sfh_dpl_log_total_mass": 0.52})
    assert any(
        "52% of sfh_dpl_log_total_mass draws within 5% of a prior bound on seed 0, bar 20%" in p
        for p in check_posterior(high, edged)
    )
    low = _sampler_record(edge_fraction={"sfh_dpl_log_total_mass": 0.05})
    assert not any("prior bound" in p for p in check_posterior(low, edged))
    assert not any("prior bound" in p for p in check_posterior(high, QUICKSTART))

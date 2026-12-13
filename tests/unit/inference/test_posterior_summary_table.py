# SPDX-License-Identifier: BSD-3-Clause
"""Sampling summary table prints the ESS and R-hat the Posterior computes."""

import jax
import jax.numpy as jnp
import numpy as np

from tengri.inference.posterior import Posterior


def _row(table: str, name: str) -> list[str]:
    for line in table.splitlines():
        tokens = line.split()
        if tokens and tokens[0] == name:
            return tokens
    raise AssertionError(f"no row for {name!r} in:\n{table}")


def _multi_chain(means: tuple[float, ...], n_draw: int = 500, seed: int = 0) -> Posterior:
    key = jax.random.PRNGKey(seed)
    n_chains = len(means)
    draws = jax.random.normal(key, (n_chains, n_draw))
    offsets = jnp.asarray(means)[:, None]
    flat = np.asarray(draws + offsets).reshape(-1)
    return Posterior(
        samples={"alpha": jnp.asarray(flat), "beta": jnp.asarray(flat[::-1])},
        params={"alpha": jnp.array(0.0), "beta": jnp.array(0.0)},
        method="mcmc_nuts",
        wall_time_s=1.0,
        diagnostics={"n_chains": n_chains},
    )


class TestSamplingTableEssRhat:
    def test_independent_chains_print_matching_ess_and_rhat(self):
        p = _multi_chain((0.0, 0.0, 0.0, 0.0))
        table = p.summary_table()
        ess = p.effective_sample_size()
        rh = p.rhat()
        for name in ("alpha", "beta"):
            tokens = _row(table, name)
            assert float(tokens[-2]) == float(f"{ess[name]:.0f}")
            assert float(tokens[-1]) == float(f"{rh[name]:.3f}")
            assert abs(float(tokens[-1]) - 1.0) < 0.05

    def test_unconverged_chains_show_high_rhat(self):
        p = _multi_chain((0.0, 2.0, 4.0, 6.0))
        table = p.summary_table()
        assert float(_row(table, "alpha")[-1]) > 1.1

    def test_no_placeholder_comma_in_rows(self):
        table = _multi_chain((0.0, 0.0, 0.0, 0.0)).summary_table()
        for name in ("alpha", "beta"):
            assert "," not in _row(table, name)[1:]

    def test_frozen_parameter_shows_dash_and_table_does_not_raise(self):
        p = _multi_chain((0.0, 0.0, 0.0, 0.0))
        frozen = Posterior(
            samples={
                "alpha": p.samples["alpha"],
                "pinned": jnp.full(p.samples["alpha"].shape, 3.0),
            },
            params=p.params,
            method="mcmc_nuts",
            wall_time_s=1.0,
            diagnostics={"n_chains": 4},
        )
        tokens = _row(frozen.summary_table(), "pinned")
        assert tokens[-2:] == ["-", "-"]
        assert float(_row(frozen.summary_table(), "alpha")[-1]) > 0.0

    def test_all_frozen_chain_shows_dashes(self):
        dead = Posterior(
            samples={"alpha": jnp.full((200,), 1.5)},
            params={"alpha": jnp.array(1.5)},
            method="mcmc_nuts",
            wall_time_s=1.0,
            diagnostics={},
        )
        tokens = _row(dead.summary_table(), "alpha")
        assert tokens[-2:] == ["-", "-"]


def _with_diagnostics(diagnostics: dict) -> Posterior:
    return Posterior(
        samples={"alpha": jnp.zeros((200,))},
        params={"alpha": jnp.array(0.0)},
        method="laplace",
        wall_time_s=1.0,
        diagnostics=diagnostics,
    )


def _diagnostics_line(table: str) -> str:
    return next(line for line in table.splitlines() if "Diagnostics:" in line)


class TestParetoKInSummary:
    def test_shows_pareto_k_below_threshold_without_flag(self):
        table = _with_diagnostics({"pareto_k": 0.5, "pareto_k_threshold": 0.7}).summary_table()
        line = _diagnostics_line(table)
        assert "pareto_k=0.50" in line
        assert "unreliable" not in line

    def test_flags_pareto_k_above_threshold(self):
        table = _with_diagnostics({"pareto_k": 0.9, "pareto_k_threshold": 0.7}).summary_table()
        assert "pareto_k=0.90 (> 0.70, importance weights unreliable)" in _diagnostics_line(table)

    def test_no_pareto_k_entry_without_the_key(self):
        table = _with_diagnostics({"n_chains": 4}).summary_table()
        assert "pareto_k" not in table

    def test_nan_pareto_k_shows_nothing(self):
        post = _with_diagnostics({"pareto_k": float("nan"), "pareto_k_threshold": 0.7})
        assert "pareto_k" not in post.summary_table()


class TestImportanceEssInSummary:
    def test_high_importance_ess_shown_without_low_flag(self):
        table = _with_diagnostics(
            {"pareto_k": 0.5, "pareto_k_threshold": 0.7, "importance_ess": 7000.0}
        ).summary_table()
        line = _diagnostics_line(table)
        assert "importance_ess=7000" in line
        assert "low" not in line

    def test_low_importance_ess_shown_with_flag(self):
        table = _with_diagnostics(
            {"pareto_k": 0.59, "pareto_k_threshold": 0.7, "importance_ess": 2.0}
        ).summary_table()
        assert "importance_ess=2 (< 400, low)" in _diagnostics_line(table)

    def test_absent_importance_ess_leaves_line_unchanged(self):
        table = _with_diagnostics({"pareto_k": 0.5, "pareto_k_threshold": 0.7}).summary_table()
        assert _diagnostics_line(table) == "  Diagnostics: pareto_k=0.50"


class TestMapTableUnchanged:
    def test_map_header(self):
        p = Posterior(
            samples=None,
            params={"alpha": jnp.array(1.0)},
            method="MAP (Adam)",
            wall_time_s=1.0,
            diagnostics={},
        )
        assert f"  {'Parameter':<32s} {'Value':>12s}" in p.summary_table()

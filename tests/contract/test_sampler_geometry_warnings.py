# SPDX-License-Identifier: BSD-3-Clause
"""Contract tests for sampler geometry warnings (divergences and E-BFMI).

These tests verify the logic for emitting UserWarnings (notes) and RuntimeWarnings (problems)
based on the divergent fraction and E-BFMI, both in the post-run check and the shared driver.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from tengri.inference.posterior import Posterior
from tengri.inference.sampler_health import (
    check_sampler_convergence,
    divergence_note,
    divergence_problem,
    ebfmi_problem,
)
from tengri.inference.sampling.driver import Sampler, SamplerResult, _judged, resolve_cfg

pytestmark = pytest.mark.contract

_RNG = np.random.default_rng(42)


def _posterior(samples, diagnostics, method="test"):
    """Build a model-free posterior from draws."""
    import jax.numpy as jnp

    return Posterior(
        samples={k: jnp.asarray(v) for k, v in samples.items()},
        params={k: jnp.asarray(float(np.mean(v))) for k, v in samples.items()},
        method=method,
        wall_time_s=0.0,
        diagnostics=diagnostics,
    )


class TestPureFunctions:
    """Tests for the pure phrase-generating functions in sampler_health."""

    def test_divergence_note(self):
        """divergence_note: None at 0.01, 0.0505, NaN; string at 0.0105, 0.05."""
        assert divergence_note(0.01) is None
        assert isinstance(divergence_note(0.0105), str)
        assert isinstance(divergence_note(0.05), str)
        assert divergence_note(0.0505) is None
        assert divergence_note(float("nan")) is None

    def test_divergence_problem(self):
        """divergence_problem: None at 0.05, string at 0.0505, string at NaN."""
        assert divergence_problem(0.05) is None
        # 0.0505 formatted to .1% is "5.1%"
        res = divergence_problem(0.0505)
        assert isinstance(res, str)
        assert "5.1%" in res
        assert isinstance(divergence_problem(float("nan")), str)

    def test_ebfmi_problem(self):
        """ebfmi_problem: None for [0.3, 0.9]; string for [0.29, 0.9], NaN; None for []."""
        assert ebfmi_problem([0.3, 0.9]) is None
        res = ebfmi_problem([0.29, 0.9])
        assert isinstance(res, str)
        assert "E-BFMI 0.29" in res
        assert isinstance(ebfmi_problem([0.9, float("nan")]), str)
        assert ebfmi_problem([]) is None


class TestFitPath:
    """Tests for check_sampler_convergence using synthetic posteriors."""

    def test_silent_at_1pct(self):
        """mask 20/2000 (1 %): silent; convergence_warning/note are None."""
        mask = np.zeros(2000, dtype=bool)
        mask[:20] = True
        post = _posterior(
            {"x": _RNG.standard_normal(2000)}, {"n_chains": 1, "divergent_mask": mask}
        )

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("error")
            check_sampler_convergence(post, backend="mcmc_nuts")
            assert len(caught) == 0

        assert post.diagnostics["convergence_warning"] is None
        assert post.diagnostics["convergence_note"] is None

    def test_note_at_21_2000(self):
        """mask 21/2000: one UserWarning, text contains 'above 1%'; convergence_note recorded."""
        mask = np.zeros(2000, dtype=bool)
        mask[:21] = True
        post = _posterior(
            {"x": _RNG.standard_normal(2000)}, {"n_chains": 1, "divergent_mask": mask}
        )

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            check_sampler_convergence(post, backend="mcmc_nuts")
            assert len(caught) == 1
            assert issubclass(caught[0].category, UserWarning)
            assert "above 1%" in str(caught[0].message)

        assert "divergence" in post.diagnostics["convergence_note"]
        assert post.diagnostics["convergence_warning"] is None

    def test_note_at_100_2000(self):
        """mask 100/2000 (exactly 5 %): one UserWarning."""
        mask = np.zeros(2000, dtype=bool)
        mask[:100] = True
        post = _posterior(
            {"x": _RNG.standard_normal(2000)}, {"n_chains": 1, "divergent_mask": mask}
        )

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            check_sampler_convergence(post, backend="mcmc_nuts")
            assert len(caught) == 1
            assert issubclass(caught[0].category, UserWarning)

    def test_warning_at_101_2000(self):
        """mask 101/2000: one RuntimeWarning, text contains 'above 5%'; convergence_note is None;
        no 'Run longer'."""
        mask = np.zeros(2000, dtype=bool)
        mask[:101] = True
        post = _posterior(
            {"x": _RNG.standard_normal(2000)}, {"n_chains": 1, "divergent_mask": mask}
        )

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            check_sampler_convergence(post, backend="mcmc_nuts")
            assert len(caught) == 1
            assert issubclass(caught[0].category, RuntimeWarning)
            assert "above 5%" in str(caught[0].message)

        assert post.diagnostics["convergence_note"] is None
        assert "Run longer" not in post.diagnostics["convergence_warning"]

    def test_ebfmi_fail(self):
        """ebfmi [0.9, 0.8, 0.07, 0.9], clean mask: one RuntimeWarning 'E-BFMI 0.07'."""
        draws = _RNG.standard_normal((4, 500))
        samples = {"x": draws.flatten()}
        diag = {
            "n_chains": 4,
            "ebfmi_per_chain": [0.9, 0.8, 0.07, 0.9],
            "divergent_mask": np.zeros(2000, dtype=bool),
        }
        post = _posterior(samples, diag)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            check_sampler_convergence(post, backend="mcmc_nuts")
            assert len(caught) == 1
            assert issubclass(caught[0].category, RuntimeWarning)
            assert "E-BFMI 0.07" in str(caught[0].message)

    def test_ebfmi_silent(self):
        """ebfmi_per_chain [0.9, 0.8, 0.3, 0.9]: silent."""
        draws = _RNG.standard_normal((4, 500))
        samples = {"x": draws.flatten()}
        diag = {
            "n_chains": 4,
            "ebfmi_per_chain": [0.9, 0.8, 0.3, 0.9],
            "divergent_mask": np.zeros(2000, dtype=bool),
        }
        post = _posterior(samples, diag)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("error")
            check_sampler_convergence(post, backend="mcmc_nuts")
            assert len(caught) == 0

    def test_both_fail(self):
        """mask 21/2000 AND ebfmi_per_chain with 0.07: one RuntimeWarning containing both."""
        mask = np.zeros(2000, dtype=bool)
        mask[:21] = True
        draws = _RNG.standard_normal((4, 500))
        samples = {"x": draws.flatten()}
        diag = {"n_chains": 4, "ebfmi_per_chain": [0.9, 0.8, 0.07, 0.9], "divergent_mask": mask}
        post = _posterior(samples, diag)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            check_sampler_convergence(post, backend="mcmc_nuts")
            assert len(caught) == 1
            assert issubclass(caught[0].category, RuntimeWarning)
            msg = str(caught[0].message)
            assert "E-BFMI 0.07" in msg
            assert "above 1%" in msg

        assert post.diagnostics["convergence_note"] is None

    def test_missing_keys(self):
        """diagnostics with neither key: silent, both recorded keys None."""
        post = _posterior({"x": _RNG.standard_normal(2000)}, {"n_chains": 1})

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("error")
            check_sampler_convergence(post, backend="mcmc_nuts")
            assert len(caught) == 0

        assert post.diagnostics["convergence_warning"] is None
        assert post.diagnostics["convergence_note"] is None


class TestDriverPath:
    """Tests for _judged using synthetic SamplerResult."""

    @pytest.fixture
    def setup_judged(self):
        sampler = Sampler(name="nuts", kind="chain", run=lambda *args, **kwargs: None)
        target = type("Target", (), {"layout": [0.0, 0.0], "n_dim": 2})()
        cfg = resolve_cfg({"health_warnings": True})
        draws = _RNG.standard_normal((4, 500, 2))
        return sampler, target, draws, cfg

    def test_silent_at_1pct(self, setup_judged):
        """share 1 %: silent, convergence_problems == [], convergence_note is None."""
        sampler, target, draws, cfg = setup_judged
        divergent = np.zeros((4, 500), dtype=bool)
        divergent[0, :20] = True
        res = SamplerResult(draws=draws, divergent=divergent, diagnostics={})

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("error")
            res = _judged(sampler, target, res, cfg)
            assert len(caught) == 0

        assert res.diagnostics["convergence_problems"] == []
        assert res.diagnostics["convergence_note"] is None

    def test_note_at_21_2000(self, setup_judged):
        """share 21/2000: one UserWarning; convergence_problems == []; convergence_note contains
        'above 1%'."""
        sampler, target, draws, cfg = setup_judged
        divergent = np.zeros((4, 500), dtype=bool)
        divergent[0, :21] = True
        res = SamplerResult(draws=draws, divergent=divergent, diagnostics={})

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = _judged(sampler, target, res, cfg)
            assert len(caught) == 1
            assert issubclass(caught[0].category, UserWarning)

        assert res.diagnostics["convergence_problems"] == []
        assert "above 1%" in res.diagnostics["convergence_note"]

    def test_warning_at_101_2000(self, setup_judged):
        """share 101/2000: one RuntimeWarning, convergence_problems has entry 'above 5%',
        convergence_note is None."""
        sampler, target, draws, cfg = setup_judged
        divergent = np.zeros((4, 500), dtype=bool)
        divergent[0, :101] = True
        res = SamplerResult(draws=draws, divergent=divergent, diagnostics={})

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = _judged(sampler, target, res, cfg)
            assert len(caught) == 1
            assert issubclass(caught[0].category, RuntimeWarning)

        assert len(res.diagnostics["convergence_problems"]) == 1
        assert "above 5%" in res.diagnostics["convergence_problems"][0]
        assert res.diagnostics["convergence_note"] is None

    def test_note_at_100_2000(self, setup_judged):
        """share 100/2000: one UserWarning."""
        sampler, target, draws, cfg = setup_judged
        divergent = np.zeros((4, 500), dtype=bool)
        divergent[0, :100] = True
        res = SamplerResult(draws=draws, divergent=divergent, diagnostics={})

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = _judged(sampler, target, res, cfg)
            assert len(caught) == 1
            assert issubclass(caught[0].category, UserWarning)

    def test_ebfmi_fail(self, setup_judged):
        """diagnostics ebfmi_per_chain [0.9, 0.07, 0.9, 0.9]: one RuntimeWarning containing
        'E-BFMI 0.07'."""
        sampler, target, draws, cfg = setup_judged
        res = SamplerResult(
            draws=draws, divergent=None, diagnostics={"ebfmi_per_chain": [0.9, 0.07, 0.9, 0.9]}
        )

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = _judged(sampler, target, res, cfg)
            assert len(caught) == 1
            assert issubclass(caught[0].category, RuntimeWarning)
            assert "E-BFMI 0.07" in str(caught[0].message)

    def test_ebfmi_silent(self, setup_judged):
        """ebfmi_per_chain [0.9, 0.3, 0.9, 0.9]: silent."""
        sampler, target, draws, cfg = setup_judged
        res = SamplerResult(
            draws=draws, divergent=None, diagnostics={"ebfmi_per_chain": [0.9, 0.3, 0.9, 0.9]}
        )

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("error")
            res = _judged(sampler, target, res, cfg)
            assert len(caught) == 0

    @pytest.mark.parametrize("n_divergent", [0, 3])
    def test_short_run_gives_one_note_for_everything_it_misses(self, setup_judged, n_divergent):
        """240 draws cannot reach an ESS of 400; a divergent share joins the same message."""
        sampler, target, _draws, cfg = setup_judged
        draws = np.random.default_rng(3).standard_normal((2, 120, 2))
        divergent = np.zeros((2, 120), dtype=bool)
        divergent[0, :n_divergent] = True
        res = SamplerResult(draws=draws, divergent=divergent, diagnostics={})

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = _judged(sampler, target, res, cfg)

        (warning,) = caught
        assert warning.category is UserWarning
        note = res.diagnostics["convergence_note"]
        assert note in str(warning.message)
        assert "ESS" in note
        assert ("divergence" in note) is (n_divergent > 0)
        assert res.diagnostics["convergence_problems"] == []

    def test_smc_gets_no_chain_quality_note(self, setup_judged):
        """The R-hat and ESS bars are for chains, not for a resampled population."""
        _sampler, target, _draws, cfg = setup_judged
        smc = Sampler(name="smc", kind="ensemble", run=lambda *args, **kwargs: None)
        rng = np.random.default_rng(11)
        draws = np.stack([rng.normal(0.0, 1.0, (500, 2)), rng.normal(0.4, 1.0, (500, 2))])
        res = _judged(smc, target, SamplerResult(draws=draws, diagnostics={}), cfg)
        assert 1.01 < res.diagnostics["rhat_max"] < 1.1
        assert res.diagnostics["convergence_note"] is None

    def test_dead_chain(self, setup_judged):
        """share 60 %: convergence_problems has ONE entry about divergences and it contains 'dead';
        convergence_note is None."""
        sampler, target, draws, cfg = setup_judged
        divergent = np.zeros((4, 500), dtype=bool)
        divergent[0, :] = True
        divergent[1, :] = True
        divergent[2, :200] = True
        res = SamplerResult(draws=draws, divergent=divergent, diagnostics={})

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = _judged(sampler, target, res, cfg)
            assert len(caught) == 1
            assert issubclass(caught[0].category, RuntimeWarning)

        assert len(res.diagnostics["convergence_problems"]) == 1
        assert "dead" in res.diagnostics["convergence_problems"][0]
        assert res.diagnostics["convergence_note"] is None

    def test_health_warnings_false(self, setup_judged):
        """cfg health_warnings False with share 101/2000: no warning at all, but
        convergence_problems still has the entry."""
        sampler, target, draws, cfg = setup_judged
        cfg = resolve_cfg({"health_warnings": False})
        divergent = np.zeros((4, 500), dtype=bool)
        divergent[0, :101] = True
        res = SamplerResult(draws=draws, divergent=divergent, diagnostics={})

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = _judged(sampler, target, res, cfg)
            assert len(caught) == 0

        assert len(res.diagnostics["convergence_problems"]) == 1
        assert "above 5%" in res.diagnostics["convergence_problems"][0]

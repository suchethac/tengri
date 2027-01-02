# SPDX-License-Identifier: BSD-3-Clause
"""Regression test for #3456: degenerate MCMC and SMC runs must not pass silently.

Bug: on a one-parameter toy with an analytic posterior, ``mcmc_ghmc`` returned a
mean 210 grid-sd off with R-hat 1.70 and ESS 0.52 and printed nothing;
``mcmc_mclmc`` failed with an opaque dependency error on a 1-D model; and
``mcmc_smc`` reported 10.4 effective particles of 512 with no warning.

Fix under test: one shared post-run check (``check_sampler_convergence``) warns
once and records ``diagnostics["convergence_warning"]``; MCLMC refuses a
one-dimensional target before any compile; SMC documents ``n_divergent``.

The unit tests build synthetic posteriors and run in milliseconds. The
end-to-end toy tests need the bare-stellar fsps SSP file and are skipped without it.
"""

from __future__ import annotations

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri.analysis.diagnostics.autocorrelation import RHAT_MAX
from tengri.inference.posterior import Posterior
from tengri.inference.sampler_health import (
    _worst_ess,
    _worst_rhat,
    check_sampler_convergence,
    warn_catalog_quality,
)

pytestmark = pytest.mark.regression_bug

_RNG = np.random.default_rng(3456)


def _posterior(samples, diagnostics, method="test"):
    """Build a model-free posterior from draws, the way a backend does."""
    return Posterior(
        samples={k: jnp.asarray(v) for k, v in samples.items()},
        params={k: jnp.asarray(float(np.mean(v))) for k, v in samples.items()},
        method=method,
        wall_time_s=0.0,
        diagnostics=diagnostics,
    )


def _ar1(n, rho, rng):
    """A stationary AR(1) chain: strongly autocorrelated for rho near one."""
    x = np.empty(n)
    x[0] = rng.standard_normal()
    noise = rng.standard_normal(n) * np.sqrt(1.0 - rho**2)
    for i in range(1, n):
        x[i] = rho * x[i - 1] + noise[i]
    return x


class TestSharedConvergenceCheck:
    """The post-run check, on synthetic draws."""

    def test_split_chains_that_disagree_warn_once_and_name_the_parameter(self):
        """Two chains centered far apart: R-hat far above 1.1, one RuntimeWarning."""
        n = 400
        chains = np.concatenate([_RNG.normal(0.0, 1.0, n), _RNG.normal(8.0, 1.0, n)])
        post = _posterior(
            {"sfh_dpl_log_total_mass": chains},
            {"n_chains": 2, "n_samples": n},
        )

        with pytest.warns(RuntimeWarning, match="mcmc_ghmc") as record:
            check_sampler_convergence(post, backend="mcmc_ghmc")

        assert len([w for w in record if issubclass(w.category, RuntimeWarning)]) == 1
        assert "sfh_dpl_log_total_mass" in str(record[0].message)
        assert "R-hat" in str(record[0].message)
        assert post.diagnostics["convergence_warning"] is not None
        assert "R-hat" in post.diagnostics["convergence_warning"]

    def test_the_post_run_ess_is_the_sum_of_the_per_chain_ess(self):
        """Chains centered apart are not one slow series: same estimator as the driver's."""
        from tengri.inference.sampler_health import _worst_ess
        from tengri.inference.sampling.health import chain_diagnostics

        draws = _RNG.normal(size=(2, 400)) + np.array([[0.0], [8.0]])
        record, _ = chain_diagnostics(draws[..., None], ["x"])
        value, name, count = _worst_ess({"x": draws.reshape(-1)}, 2)
        assert (name, count) == ("x", 800)
        np.testing.assert_allclose(value, record["ess_bulk_min"], rtol=1e-9)

    def test_a_column_with_a_nan_draw_gets_a_verdict_naming_it(self):
        """A NaN column is a named problem from the shared check, not a skipped column."""
        draws = _RNG.normal(size=400)
        draws[17] = np.nan
        post = _posterior({"x": draws}, {"n_chains": 1, "n_samples": draws.size})

        with pytest.warns(RuntimeWarning, match="non-finite draws in 'x'"):
            check_sampler_convergence(post, backend="mcmc_nuts")

        assert "non-finite draws in 'x' (1 of 400)" in post.diagnostics["convergence_warning"]

    def test_strongly_autocorrelated_chain_warns_on_low_ess(self):
        """A single chain with ESS far below 10 % of its draws warns."""
        draws = _ar1(2000, 0.999, _RNG)
        post = _posterior({"x": draws}, {"n_chains": 1, "n_samples": draws.size})

        with pytest.warns(RuntimeWarning, match="ESS"):
            check_sampler_convergence(post, backend="mcmc_ghmc")
        assert "ESS" in post.diagnostics["convergence_warning"]

    def test_healthy_chains_are_silent_and_record_none(self, recwarn):
        """Two well-mixed chains: no warning, and the verdict is recorded as None."""
        n = 500
        draws = _RNG.normal(0.0, 1.0, 2 * n)
        post = _posterior({"x": draws}, {"n_chains": 2, "n_samples": n})

        check_sampler_convergence(post, backend="mcmc_nuts")

        assert not [w for w in recwarn if issubclass(w.category, RuntimeWarning)]
        assert post.diagnostics["convergence_warning"] is None

    def test_rhat_just_above_the_quality_bar_warns_user_once(self, recwarn):
        """Two chains shifted slightly: split R-hat between 1.03 and 1.09, ESS above 400."""
        rng = np.random.default_rng(11)
        n = 500
        chains = np.concatenate([rng.normal(0.0, 1.0, n), rng.normal(0.5, 1.0, n)])
        post = _posterior(
            {"sfh_dpl_log_total_mass": chains},
            {"n_chains": 2, "n_samples": n},
        )

        value, name = _worst_rhat({"sfh_dpl_log_total_mass": chains}, 2)
        assert 1.03 <= value <= 1.09
        assert name == "sfh_dpl_log_total_mass"
        worst = _worst_ess({"sfh_dpl_log_total_mass": chains}, 2)
        assert worst is not None and worst[0] > 400

        check_sampler_convergence(post, backend="mcmc_ghmc")

        user = [w for w in recwarn if issubclass(w.category, UserWarning)]
        assert len(user) == 1
        assert "sfh_dpl_log_total_mass" in str(user[0].message)
        assert "R-hat" in str(user[0].message)
        assert not [w for w in recwarn if issubclass(w.category, RuntimeWarning)]
        assert post.diagnostics["convergence_warning"] is None
        assert post.diagnostics["convergence_note"] is not None
        assert "R-hat" in post.diagnostics["convergence_note"]

    @pytest.mark.parametrize(
        "drift, category, key",
        [(3.5, RuntimeWarning, "convergence_warning"), (0.7, UserWarning, "convergence_note")],
    )
    def test_chains_that_drift_together_miss_the_bar(self, recwarn, drift, category, key):
        """Four chains with one shared drift agree with each other, not with their own halves."""
        from tengri.inference.sampling.health import chain_diagnostics

        n = 1000
        draws = np.random.default_rng(3).normal(size=(4, n)) + np.linspace(0.0, drift, n)
        post = _posterior({"x": draws.reshape(-1)}, {"n_chains": 4, "n_samples": n})

        check_sampler_convergence(post, backend="mcmc_nuts")

        found = [w for w in recwarn if issubclass(w.category, (RuntimeWarning, UserWarning))]
        assert [w.category for w in found] == [category]
        assert "R-hat" in post.diagnostics[key]
        # A catalog fit judges the same draws by the same number.
        record, _ = chain_diagnostics(draws[..., None], ["x"])
        assert post.diagnostics["rhat_max"] == record["rhat_max"]

    def test_smc_populations_are_compared_whole(self):
        """Resampled particles have no time order, so their halves are not compared."""
        populations = np.random.default_rng(3).normal(size=(4, 500)) + np.linspace(0.0, 3.5, 500)
        post = _posterior(
            {"x": populations.reshape(-1)},
            {"n_chains": 4, "n_samples": 500, "n_particles": 500, "min_ancestor_ess": 400.0},
        )

        check_sampler_convergence(post, backend="mcmc_smc")

        assert post.diagnostics["convergence_warning"] is None
        assert post.diagnostics["rhat_max"] < RHAT_MAX

    def test_well_mixed_long_chains_are_silent(self, recwarn):
        """Well mixed chains with R-hat below 1.01 and no divergences: no warning at all."""
        rng = np.random.default_rng(11)
        n = 800
        draws = rng.normal(0.0, 1.0, 2 * n)
        post = _posterior(
            {"x": draws},
            {"n_chains": 2, "n_samples": n, "n_divergent": 0},
        )

        value, _name = _worst_rhat({"x": draws}, 2)
        assert value < RHAT_MAX

        check_sampler_convergence(post, backend="mcmc_nuts")

        assert not [w for w in recwarn if issubclass(w.category, (RuntimeWarning, UserWarning))]
        assert post.diagnostics["convergence_warning"] is None
        assert "convergence_note" not in post.diagnostics

    def test_saving_a_clean_run_does_not_report_a_lost_note(self, tmp_path):
        """A clean run has no note, so saving it must not name one as not written."""
        draws = np.random.default_rng(11).normal(0.0, 1.0, 1600)
        post = _posterior({"x": draws}, {"n_chains": 2, "n_samples": 800, "n_divergent": 0})
        check_sampler_convergence(post, backend="mcmc_nuts")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            post.save(str(tmp_path / "clean.h5"))
        assert not [w for w in caught if "convergence_note" in str(w.message)]

    @pytest.mark.parametrize("n_divergent, expect_warning", [(20, True), (10, False)])
    def test_divergent_share_above_one_percent_warns(
        self, recwarn, n_divergent: int, expect_warning: bool
    ):
        """2 % divergent draws miss the quality bar; exactly 1 % does not."""
        rng = np.random.default_rng(5)
        n = 500
        draws = rng.normal(0.0, 1.0, 2 * n)
        post = _posterior(
            {"x": draws},
            {"n_chains": 2, "n_samples": n, "n_divergent": n_divergent},
        )

        check_sampler_convergence(post, backend="mcmc_nuts")

        user = [w for w in recwarn if issubclass(w.category, UserWarning)]
        if expect_warning:
            assert len(user) == 1
            assert "divergent" in str(user[0].message)
        else:
            assert not user
        assert post.diagnostics["convergence_warning"] is None
        assert ("convergence_note" in post.diagnostics) is expect_warning

    def test_only_three_hundred_draws_warns_on_ess(self, recwarn):
        """Well mixed chains with 300 draws in total: ESS below 400 misses the bar."""
        rng = np.random.default_rng(13)
        n = 150
        draws = rng.normal(0.0, 1.0, 2 * n)
        post = _posterior({"x": draws}, {"n_chains": 2, "n_samples": n})

        value, _name = _worst_rhat({"x": draws}, 2)
        assert value < RHAT_MAX

        check_sampler_convergence(post, backend="mcmc_ghmc")

        user = [w for w in recwarn if issubclass(w.category, UserWarning)]
        assert len(user) == 1
        assert "ESS" in str(user[0].message)
        assert not [w for w in recwarn if issubclass(w.category, RuntimeWarning)]
        assert post.diagnostics["convergence_warning"] is None
        assert "ESS" in post.diagnostics["convergence_note"]

    def test_bad_rhat_keeps_the_runtime_warning_and_no_note(self, recwarn):
        """R-hat far above 1.1: only the strong warning fires, and the note is None."""
        rng = np.random.default_rng(17)
        n = 400
        chains = np.concatenate([rng.normal(0.0, 1.0, n), rng.normal(8.0, 1.0, n)])
        post = _posterior({"x": chains}, {"n_chains": 2, "n_samples": n})

        with pytest.warns(RuntimeWarning, match="mcmc_ghmc"):
            check_sampler_convergence(post, backend="mcmc_ghmc")

        assert not [w for w in recwarn if issubclass(w.category, UserWarning)]
        assert post.diagnostics["convergence_warning"] is not None
        assert "convergence_note" not in post.diagnostics

    def test_recorded_only_note_does_not_warn(self, recwarn):
        """``warn_quality=False`` keeps the text and leaves the message to the catalog."""
        post = _posterior(
            {"x": np.random.default_rng(13).normal(size=300)}, {"n_chains": 2, "n_samples": 150}
        )
        check_sampler_convergence(post, backend="mcmc_nuts", warn_quality=False)
        assert not [w for w in recwarn if issubclass(w.category, (RuntimeWarning, UserWarning))]
        assert "ESS" in post.diagnostics["convergence_note"]

    def test_catalog_summary_counts_the_misses_and_names_the_worst_galaxy(self, recwarn):
        """One message; the index is the catalog row, also after a refused galaxy."""
        records = [
            {"rhat_max": 1.02, "convergence_note": "R-hat 1.020 for 'x'"},
            {"rhat_max": 1.001, "convergence_note": None},
            {"rhat_max": 1.05, "convergence_note": "R-hat 1.050 for 'y'"},
        ]
        posts = [_posterior({"x": np.zeros(4)}, r) for r in records]

        warn_catalog_quality(posts, backend="mcmc_nuts", refusals={1: "no data"})

        user = [str(w.message) for w in recwarn if issubclass(w.category, UserWarning)]
        assert len(user) == 1
        assert "2 of 4 galaxies" in user[0]
        assert "galaxy 3, R-hat 1.050 for 'y'" in user[0]

    def test_catalog_summary_counts_a_clear_failure_beside_a_mild_miss(self, recwarn):
        """The failed galaxy is the worst one, whichever engine recorded it."""
        mild = {"rhat_max": 1.02, "convergence_note": "R-hat 1.020 for 'x'"}
        failed = {"rhat_max": 1.7, "convergence_problems": ["R-hat 1.700 for 'x'"]}
        posts = [_posterior({"x": np.zeros(4)}, r) for r in (mild, failed)]

        warn_catalog_quality(posts, backend="mcmc_nuts")

        (user,) = [str(w.message) for w in recwarn if issubclass(w.category, UserWarning)]
        assert "2 of 2 galaxies" in user
        assert "galaxy 1, R-hat 1.700" in user

    def test_catalog_summary_reads_records_saved_to_disk(self, recwarn, tmp_path):
        """A resumed galaxy's lists come back as text, or as an array when empty."""
        records = [
            {"rhat_max": 1.02, "convergence_note": "R-hat 1.020 for 'x'"},
            {"rhat_max": 1.0, "convergence_problems": []},
            {"rhat_max": 1.7, "convergence_problems": ["R-hat 1.700 for 'x'", "ESS 9"]},
        ]
        loaded = []
        for i, record in enumerate(records):
            path = str(tmp_path / f"{i}.h5")
            _posterior({"x": np.arange(4.0)}, record, method="mcmc_nuts").save(path)
            loaded.append(Posterior.load(path))
        recwarn.clear()

        warn_catalog_quality(loaded, backend="mcmc_nuts")

        (user,) = [str(w.message) for w in recwarn if issubclass(w.category, UserWarning)]
        assert "2 of 3 galaxies" in user
        assert "galaxy 2, " in user and "R-hat 1.700 for 'x'" in user and "ESS 9" in user

    @pytest.mark.parametrize(
        "record",
        [{"rhat_max": 1.0, "convergence_note": None}, {"convergence_problems": ["bad"]}, {}],
    )
    def test_catalog_summary_is_silent_without_a_mild_miss(self, recwarn, record):
        """Healthy galaxies, clear failures (their own warning) and MAP records add nothing."""
        warn_catalog_quality([_posterior({"x": np.zeros(4)}, record)], backend="mcmc_nuts")
        assert not [w for w in recwarn if issubclass(w.category, UserWarning)]

    def test_smc_degenerate_population_warns_on_particle_ess(self):
        """SMC with 10.4 effective particles of 512 is flagged, as in #3456."""
        draws = _RNG.normal(0.0, 1.0, 512)
        post = _posterior(
            {"x": draws},
            {"n_chains": 1, "n_samples": 512, "n_particles": 512, "min_ancestor_ess": 10.4},
        )

        with pytest.warns(RuntimeWarning, match="mcmc_smc"):
            check_sampler_convergence(post, backend="mcmc_smc")
        assert "particle ESS" in post.diagnostics["convergence_warning"]

    def test_healthy_smc_population_gets_no_chain_quality_note(self, recwarn):
        """R-hat of 1.03 to 1.09 from the particle order: the bar is for chains, not for SMC."""
        rng = np.random.default_rng(11)
        draws = np.concatenate([rng.normal(0.0, 1.0, 500), rng.normal(0.5, 1.0, 500)])
        post = _posterior(
            {"x": draws},
            {"n_chains": 1, "n_samples": 1000, "n_particles": 1000, "min_ancestor_ess": 800.0},
        )
        assert 1.03 <= _worst_rhat({"x": draws}, 1)[0] <= 1.09

        check_sampler_convergence(post, backend="mcmc_smc")

        assert not [w for w in recwarn if issubclass(w.category, (RuntimeWarning, UserWarning))]
        assert "convergence_note" not in post.diagnostics

    def test_smc_healthy_population_is_silent(self, recwarn):
        """A population with ancestor ESS near the particle count does not warn."""
        draws = _RNG.normal(0.0, 1.0, 512)
        post = _posterior(
            {"x": draws},
            {"n_chains": 1, "n_samples": 512, "n_particles": 512, "min_ancestor_ess": 400.0},
        )

        check_sampler_convergence(post, backend="mcmc_smc")

        assert not [w for w in recwarn if issubclass(w.category, RuntimeWarning)]
        assert post.diagnostics["convergence_warning"] is None

    def test_result_without_samples_is_returned_untouched(self):
        """MAP-style results carry no draws; the check leaves them alone."""
        post = Posterior(
            samples=None,
            params={"x": jnp.asarray(1.0)},
            method="map",
            wall_time_s=0.0,
            diagnostics={},
        )
        assert check_sampler_convergence(post, backend="map") is post
        assert "convergence_warning" not in post.diagnostics


def _wne_toy(ssp_data):
    """A one-parameter SED fit: log total mass free, every other input fixed."""
    from tengri import (
        DEFAULT,
        Fixed,
        ForwardModel,
        Observation,
        Photometry,
        SEDModel,
        Uniform,
        recipes,
    )
    from tengri.inference.fitter import Fitter

    bands = ["sdss_u", "sdss_g", "sdss_r", "sdss_i", "sdss_z"]
    obs = Observation(photometry=Photometry.from_names(bands))
    config = recipes.star_forming_photometry()
    config["redshift"] = Fixed(0.05)
    config["sfh"] = {
        "type": "dpl",
        "all_params": Fixed(DEFAULT),
        "log_total_mass": Uniform(7.0, 12.5),
    }
    config["dust_attenuation"] = {
        "type": "two_component",
        "law": "calzetti",
        "all_params": Fixed(DEFAULT),
        "tau_diff": Fixed(1.0),
    }
    config["met"] = {"type": "delta", "all_params": Fixed(DEFAULT), "logzsol": Fixed(-0.5)}
    sed = SEDModel.build(ssp_data=ssp_data, observation=obs, **config)
    forward = ForwardModel.build(sed=sed, observation=obs)
    mock = sed.mock({"sfh_dpl_log_total_mass": 10.0}, key=jax.random.PRNGKey(1))
    return Fitter(forward, mock.flux_obs, mock.noise, profile_mass=False)


@pytest.fixture(scope="module")
def toy_fitter(ssp_data_fsps):
    # Bare-stellar SSP: the wNE grids are refused by the Cue nebular backend.
    return _wne_toy(ssp_data_fsps)


class TestEndToEndToy:
    """The shared check and the MCLMC guard, through ``Fitter.run``."""

    @pytest.mark.slow
    def test_ghmc_on_one_parameter_toy_warns(self, toy_fitter):
        """The #3456 repro: a degenerate GHMC run is flagged, not returned silently."""
        with pytest.warns(RuntimeWarning, match="mcmc_ghmc"):
            post = toy_fitter.run(
                "mcmc_ghmc",
                key=jax.random.PRNGKey(2),
                allow_unvalidated=True,
                n_warmup=200,
                n_burnin=50,
                n_samples=300,
            )
        assert post.diagnostics["convergence_warning"] is not None

    def test_nuts_on_same_toy_is_silent(self, toy_fitter, recwarn):
        """NUTS on the same target mixes, so the shared check stays quiet."""
        post = toy_fitter.run(
            "mcmc_nuts",
            key=jax.random.PRNGKey(2),
            n_warmup=300,
            n_burnin=100,
            n_samples=500,
        )
        assert not [
            w
            for w in recwarn
            if issubclass(w.category, RuntimeWarning) and "convergence" in str(w.message)
        ]
        assert post.diagnostics["convergence_warning"] is None

    @pytest.mark.parametrize("method", ["mcmc_mclmc", "mcmc_adjusted_mclmc"])
    def test_mclmc_refuses_one_dimensional_target_before_sampling(self, toy_fitter, method):
        """A 1-D MCLMC request gets the named ValueError, not the BlackJAX error."""
        with pytest.raises(ValueError, match="MCLMC needs ≥ 2 free parameters"):
            toy_fitter.run(method, key=jax.random.PRNGKey(2), allow_unvalidated=True)

# SPDX-License-Identifier: BSD-3-Clause
"""Regression test for #4749: the quality bar reaches every fit surface, once per call.

Bug: a vector parameter was left out of the quality check, ``CatalogFitter.run`` said nothing
when its galaxies missed the bar, and ``fit_interim`` warned once per galaxy.

The sampler is replaced by scripted posteriors: under test is who reports, and how often.
"""

from __future__ import annotations

import warnings
from types import SimpleNamespace

import jax
import numpy as np
import pytest

from tengri import DEFAULT, Fixed, Uniform
from tengri.inference.catalog_fitter import (
    CatalogFitter,
    CatalogPosterior,
    _CatalogFitterOriginal,
)
from tengri.inference.posterior import Posterior
from tengri.inference.sampler_health import check_sampler_convergence

pytestmark = pytest.mark.regression_bug

#: In the message of a single fit and in that of a catalog.
_BAR = "usual quality bar"


def _posterior(samples, **diagnostics):
    """A model-free posterior, two chains."""
    n_draws = len(next(iter(samples.values())))
    return Posterior(
        samples=samples,
        params={name: np.mean(draws, axis=0) for name, draws in samples.items()},
        method="mcmc_nuts",
        wall_time_s=0.0,
        diagnostics={"n_chains": 2, "n_samples": n_draws // 2, "n_divergent": 0, **diagnostics},
    )


def _two_chains(rng, shift, n=2000):
    """Two chains whose centers are ``shift`` apart, one after the other."""
    return np.concatenate([rng.normal(0.0, 1.0, n), rng.normal(shift, 1.0, n)])


def _quality_warnings(caught):
    return [w for w in caught if _BAR in str(w.message)]


@pytest.mark.parametrize("shift, element", [(0.5, "v[1]"), (0.0, None)])
def test_one_bad_element_of_a_vector_parameter_is_named(recwarn, shift, element):
    """Only the second element's chains disagree; with no shift nothing is reported."""
    rng = np.random.default_rng(4749)
    draws = np.stack([_two_chains(rng, s) for s in (0.0, shift, 0.0)], axis=1)
    post = _posterior({"v": draws})

    check_sampler_convergence(post, backend="mcmc_nuts")

    notes = [w for w in recwarn if issubclass(w.category, UserWarning)]
    if element is None:
        assert not notes
        assert post.diagnostics["rhat_max"] < 1.01
    else:
        assert len(notes) == 1
        assert element in str(notes[0].message)
        assert element in post.diagnostics["convergence_note"]


def test_the_latent_field_is_not_judged(recwarn):
    """``psd_xi`` has no R-hat in ``Posterior.rhat()`` and none here; the scalar beside it has."""
    rng = np.random.default_rng(4749)
    field = np.stack([_two_chains(rng, 3.0), _two_chains(rng, 3.0)], axis=1)
    post = _posterior({"psd_xi": field, "x": _two_chains(rng, 0.0)})

    check_sampler_convergence(post, backend="mcmc_nuts")

    assert not [w for w in recwarn if issubclass(w.category, UserWarning | RuntimeWarning)]
    assert post.diagnostics["rhat_max"] < 1.01


def _catalog_result(frozen=()):
    """Three galaxies, the first two below the bar; those in ``frozen`` hold two positions."""
    rng = np.random.default_rng(4749)
    notes = ("R-hat 1.02 for 'x'", "R-hat 1.05 for 'x'", None)
    posteriors = []
    for i, (note, rhat) in enumerate(zip(notes, (1.02, 1.05, 1.001), strict=True)):
        draws = np.repeat([0.0, 1.0], 200) if i in frozen else rng.normal(size=400)
        posteriors.append(_posterior({"x": draws}, convergence_note=note, rhat_max=rhat))
    return CatalogPosterior(posteriors=posteriors, method="mcmc_nuts", n_galaxies=3)


@pytest.fixture
def catalog(tiny_model, monkeypatch):
    """Build a three-galaxy fitter of ``cls`` whose batched sampler returns ``result``."""
    n_bands = len(tiny_model.observation.photometry.filters)
    galaxies = [{"flux_obs": np.ones(n_bands), "noise": np.ones(n_bands)} for _ in range(3)]

    def make(cls, *results):
        script = iter(results)
        monkeypatch.setattr(
            _CatalogFitterOriginal, "_run_native_mcmc", lambda self, *a, **k: next(script)
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            return cls(tiny_model, galaxies)

    return make


@pytest.fixture(scope="module")
def tiny_model(synthetic_ssp):
    """A one-parameter photometry model on the synthetic grid."""
    import tengri as tg

    return tg.SEDModel.build(
        ssp_data=synthetic_ssp,
        observation=tg.Observation(photometry=tg.Photometry.from_names(["sdss_g", "sdss_r"])),
        sfh={
            "type": "delayed",
            "log_total_mass": Uniform(8.0, 12.0),
            "all_params": Fixed(DEFAULT),
        },
        met={"type": "delta", "all_params": Fixed(DEFAULT)},
        redshift=Fixed(0.1),
    )


def test_catalog_fitter_reports_the_catalog_once_at_the_callers_line(catalog, recwarn):
    fitter = catalog(CatalogFitter, _catalog_result())
    recwarn.clear()

    fitter.run("mcmc_nuts", key=jax.random.PRNGKey(0))

    (warning,) = _quality_warnings(recwarn)
    assert "2 of 3 galaxies" in str(warning.message)
    assert "galaxy 1" in str(warning.message)
    assert warning.filename == __file__


def test_the_engine_behind_catalog_fit_leaves_the_report_to_its_caller(catalog, recwarn):
    """``Catalog.fit`` reports for itself, so its engine must not."""
    fitter = catalog(_CatalogFitterOriginal, _catalog_result())
    recwarn.clear()

    fitter.run("mcmc_nuts", key=jax.random.PRNGKey(0))

    assert not _quality_warnings(recwarn)


def test_a_fallback_fit_reports_the_merged_catalog_once(catalog, recwarn):
    """The fallback runs the sampler again inside the same call."""
    rescued = CatalogPosterior(
        posteriors=_catalog_result().posteriors[2:], method="mcmc_hmc", n_galaxies=1
    )
    fitter = catalog(CatalogFitter, _catalog_result(frozen=(0,)), rescued)
    recwarn.clear()

    result = fitter.run("mcmc_nuts", key=jax.random.PRNGKey(0), fallback="mcmc_hmc")

    assert result.diagnostics["fallback"]["n_retried"] == 1
    (warning,) = _quality_warnings(recwarn)
    assert "1 of 3 galaxies" in str(warning.message)
    assert warning.filename == __file__


def test_fit_interim_reports_all_its_galaxies_once(monkeypatch, recwarn):
    """Three galaxies, two below the bar: one message, at the caller's line."""
    from tengri import Parameters
    from tengri.inference.population.interim import fit_interim

    rng = np.random.default_rng(4749)
    shifts = iter((0.5, 0.5, 0.0))

    class ScriptedFitter:
        def __init__(self, *args):
            pass

        def run(self, method, **kwargs):
            post = _posterior(
                {
                    "psd_xi": rng.normal(size=(4000, 4)),
                    "sfh_field_psd_sigma": _two_chains(rng, next(shifts)),
                    "sfh_field_psd_tau_myr": _two_chains(rng, 0.0),
                }
            )
            # As ``Fitter.run`` does for a loop that reports for itself.
            check_sampler_convergence(
                post, backend=method, warn_quality=not getattr(self, "_in_catalog_fit", False)
            )
            return post

    class Model:
        ssp_data = None
        observation = None
        _gp_kernel = "drw"
        log_age_grid = np.linspace(6.0, 10.0, 4)

        def __init__(self, spec, ssp_data=None, observation=None):
            self.spec = spec

    monkeypatch.setattr("tengri.Fitter", ScriptedFitter)
    spec = Parameters(
        sfh_field_psd_sigma=Uniform(0.1, 1.0),
        sfh_field_psd_tau_myr=Uniform(10.0, 500.0),
        mean_sfh_type=["dpl", "field"],
        n_grid=4,
    )
    mock = SimpleNamespace(
        table=_Table(phot_flux_obs=np.ones((3, 2)), phot_flux_err=np.ones((3, 2))),
        truth_params=[],
    )

    fit_interim(
        Model(spec),
        mock,
        key=jax.random.PRNGKey(0),
        interim_bounds={"sigma_bounds": (0.1, 1.0), "tau_bounds_myr": (10.0, 500.0)},
    )

    (warning,) = _quality_warnings(recwarn)
    assert "2 of 3 galaxies" in str(warning.message)
    assert "rhat_frac_above_1p01" in str(warning.message)
    assert warning.filename == __file__


class _Table(dict):
    """Columns by name; its length is the number of rows, as for an astropy table."""

    def __len__(self):
        return len(self["phot_flux_obs"])

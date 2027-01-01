# SPDX-License-Identifier: BSD-3-Clause
"""Regression: Laplace reports whether the importance check ran (#4133).

The default ``importance_draws=0`` stays (owner decision). A default run must
record ``diagnostics["importance_check"] == "off"`` and must not fabricate a
``pareto_k`` value (which would be NaN or meaningless without the check). A run
with ``importance_draws=200`` records ``"on"``.

The expansion point (the polished MAP, center of the Gaussian) is reported as
``diagnostics["expansion_point"]``, a dict of physical values under the same
names as ``Posterior.params``. When Laplace is started from a MAP result via
``init_from=``, the expansion point equals that MAP's params within the Newton
polish tolerance: the polish stops at grad norm < 1e-10, so the polished point
is the MAP point up to polish convergence. Measured move on this fixture:
3.3e-10; 1e-6 bounds the residual move.

Saving and loading a Posterior round-trips the nested ``expansion_point`` dict
together with ``importance_check``.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

import tengri
from tengri import (
    DEFAULT,
    Fitter,
    Fixed,
    ForwardModel,
    Observation,
    Photometry,
    SEDModel,
    Uniform,
    load_ssp_data,
)
from tengri.inference.posterior import Posterior

pytestmark = pytest.mark.regression_bug

_BANDS = ["sdss_u", "sdss_g", "sdss_r", "sdss_i", "sdss_z"]


def _build_toy():
    """Five-band SDSS photometry toy with one free mass parameter."""
    ssp = load_ssp_data(tengri.download_ssp("mist_c3k_hr_chabrier_wNE"))
    obs = Observation(photometry=Photometry.from_names(_BANDS))
    groups = dict(
        sfh={
            "type": "dpl",
            "all_params": Fixed(DEFAULT),
            "log_total_mass": Uniform(9.0, 11.0),
        },
        dust_attenuation={"type": "none"},
        neb={"type": "none"},
        igm={"type": "none"},
        redshift=Fixed(0.05),
    )
    sed = SEDModel.build(ssp_data=ssp, observation=obs, **groups)
    fwd = ForwardModel.build(sed=sed, observation=obs)
    truth = {"sfh_dpl_log_total_mass": 10.0}
    mock = sed.mock(truth, snr=20.0, key=jax.random.PRNGKey(7))
    return fwd, jnp.asarray(mock.flux_obs), jnp.asarray(mock.noise)


@pytest.fixture(scope="module")
def toy():
    fwd, fobs, sig = _build_toy()
    return {"fwd": fwd, "fobs": fobs, "sig": sig}


class TestImportanceCheckState:
    def test_default_run_records_importance_check_off(self, toy):
        """The default importance_draws=0 stays off and says so."""
        post = Fitter(toy["fwd"], toy["fobs"], toy["sig"]).run("laplace", verbose=False)
        assert post.diagnostics["importance_check"] == "off"

    def test_default_run_has_no_pareto_k(self, toy):
        """Without the check there is no pareto_k to be NaN."""
        post = Fitter(toy["fwd"], toy["fobs"], toy["sig"]).run("laplace", verbose=False)
        assert "pareto_k" not in post.diagnostics

    def test_importance_draws_records_on(self, toy):
        post = Fitter(toy["fwd"], toy["fobs"], toy["sig"]).run(
            "laplace", importance_draws=200, verbose=False
        )
        assert post.diagnostics["importance_check"] == "on"
        assert "pareto_k" in post.diagnostics
        assert post.diagnostics["pareto_k"] == post.diagnostics["pareto_k"]  # not NaN


class TestExpansionPoint:
    def test_expansion_point_is_reported(self, toy):
        post = Fitter(toy["fwd"], toy["fobs"], toy["sig"]).run("laplace", verbose=False)
        assert "expansion_point" in post.diagnostics
        assert set(post.diagnostics["expansion_point"]) == set(post.params)

    def test_equals_map_params_used_as_init_from(self, toy):
        """The expansion point is the polished MAP: starting from a MAP result,
        it equals that MAP's params within the Newton polish tolerance."""
        map_res = Fitter(toy["fwd"], toy["fobs"], toy["sig"]).run("map", verbose=False)
        post = Fitter(toy["fwd"], toy["fobs"], toy["sig"]).run(
            "laplace", init_from=map_res, verbose=False
        )
        ep = post.diagnostics["expansion_point"]
        for name, val in ep.items():
            assert float(val) == pytest.approx(float(map_res.params[name]), abs=1e-6), (
                f"{name}: expansion point {val} != MAP params {map_res.params[name]}"
            )


class TestSaveLoadRoundTrip:
    def test_nested_diagnostics_round_trip(self, toy, tmp_path):
        post = Fitter(toy["fwd"], toy["fobs"], toy["sig"]).run("laplace", verbose=False)
        path = tmp_path / "post.h5"
        post.save(str(path))
        loaded = Posterior.load(str(path))
        assert loaded.diagnostics["importance_check"] == "off"
        for name, val in post.diagnostics["expansion_point"].items():
            assert float(loaded.diagnostics["expansion_point"][name]) == pytest.approx(float(val))
        for name in post.params:
            assert float(loaded.params[name]) == pytest.approx(float(post.params[name]))

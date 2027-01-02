# SPDX-License-Identifier: BSD-3-Clause
"""``init_from`` is checked the same way by every fit method (issue #4085).

``map``, ``laplace``, ``pathfinder`` and the variational methods used to accept a
misspelled name, a NaN or a value outside the prior and fit from a start the caller
never chose; only the MCMC methods checked, and only the names in a dict.
"""

from __future__ import annotations

import warnings
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest

jax = pytest.importorskip("jax")

from tengri import (
    DEFAULT,
    FREE,
    Fixed,
    ForwardModel,
    LogNormal,
    LogUniform,
    Observation,
    Photometry,
    SEDModel,
    Uniform,
    generate_mock,
)
from tengri.config.exceptions import ParameterError
from tengri.inference import Fitter
from tengri.inference._backend_registry import all_backends
from tengri.inference._sample_utils import _check_start_values
from tengri.inference.context import InferenceContext

pytestmark = pytest.mark.regression_bug

BOGUS = "zzz_not_a_parameter_of_this_model"
GOOD = {"met_logzsol": -0.5, "dust_tau_v": 0.5}
KEY = jax.random.PRNGKey(3)

#: start -> text the error must contain
BAD_STARTS = {
    "misspelled": ({**GOOD, BOGUS: 0.3}, BOGUS),
    "no_free_name": ({"redshift": 0.05}, "no free parameter"),
    "nan": ({**GOOD, "dust_tau_v": np.nan}, "dust_tau_v"),
    "above_prior": ({**GOOD, "dust_tau_v": 5.0}, "dust_tau_v"),
    "below_prior": ({**GOOD, "dust_tau_v": -0.1}, "dust_tau_v"),
}


@pytest.fixture(scope="module")
def fitter(ssp_data_fsps):
    sed = SEDModel.build(
        ssp_data=ssp_data_fsps,
        observation=Observation(
            photometry=Photometry.from_names(["sdss_g", "sdss_r", "sdss_i", "sdss_z"])
        ),
        approx=None,
        sfh={
            "type": "delayed",
            "all_params": Fixed(DEFAULT),
            "log_total_mass": Uniform(8, 12),
        },
        dust_attenuation={
            "type": "single_component",
            "law": "calzetti",
            "all_params": Fixed(DEFAULT),
            "tau_v": Uniform(0, 2),
        },
        met={"type": "delta", "logzsol": Uniform(-1, 0.2), "all_params": Fixed(DEFAULT)},
        neb={"type": "none"},
        redshift=Fixed(0.05),
    )
    mock = generate_mock(sed, sed.spec.sample(KEY), key=KEY, snr=30.0)
    return Fitter(
        ForwardModel.build(sed=sed),
        np.asarray(mock["flux_obs"]),
        np.asarray(mock["noise"]),
        approx=None,
    )


@pytest.mark.parametrize("as_object", [False, True], ids=["dict", "object"])
@pytest.mark.parametrize("bad", BAD_STARTS)
@pytest.mark.parametrize("method", [entry.name for entry in all_backends()])
def test_every_method_refuses_a_bad_start(fitter, method, bad, as_object):
    """A bad start raises and names the problem, as a dict and as a result object."""
    start, message = BAD_STARTS[bad]
    init_from = SimpleNamespace(params=start) if as_object else start
    with pytest.raises(ParameterError, match=message):
        fitter.run(method, key=KEY, init_from=init_from, allow_unvalidated=True)


@pytest.mark.parametrize("method", ["map", "laplace"])
def test_partial_start_warns(fitter, method):
    """Leaving a free parameter out is allowed, with a warning."""
    with pytest.warns(UserWarning, match="dust_tau_v.*prior center"):
        fitter.run(
            method,
            key=KEY,
            init_from={"met_logzsol": -0.5},
            verbose=False,
        )


def test_result_and_prior_edges_are_accepted(fitter):
    """A result's own params, and prior edges rounded to float32, start without complaint."""
    result = fitter.run("map", key=KEY, n_steps=5, verbose=False)
    edges = {**result.params, "met_logzsol": -1 - 1e-7, "dust_tau_v": 2 + 1e-7}
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*init_from.*")
        for start in (result, dict(result.params), edges):
            fitter.run("map", key=KEY, init_from=start, n_steps=5, verbose=False)


@pytest.mark.parametrize(
    ("prior", "start", "accepted"),
    [
        # What Uniform(0, 2) itself returns at its lower edge in float32.
        (Uniform(0.0, 2.0), -1.1920929e-07, True),
        (Uniform(0.0, 2.0), 2.0 + 2e-7, True),
        (Uniform(0.0, 2.0), -1e-3, False),
        (Uniform(0.0, 2.0), 2.001, False),
        (LogUniform(1e-6, 10.0), 1e-6 - 1e-12, True),
        (LogUniform(1e-6, 10.0), 0.0, False),
        (LogUniform(1e-6, 10.0), -1e-5, False),
        # A logarithmic prior's slack is a fraction of the edge, not of the range.
        (LogUniform(1e-6, 10.0), 1e-30, False),
        (LogUniform(1e-6, 10.0), 5e-7, False),
        (LogUniform(1e-3, 1e3), 1e-5, False),
        (LogNormal(0.0, 1.0, lo=1e-6, hi=10.0), 5e-7, False),
    ],
)
def test_edge_slack_covers_float32_rounding_only(prior, start, accepted):
    spec = SimpleNamespace(get_distribution=lambda name: prior)
    with nullcontext() if accepted else pytest.raises(ParameterError, match="prior allows"):
        _check_start_values(spec, {"x": start}, ["x"])


def test_stochastic_result_is_accepted(ssp_data_fsps):
    """A stochastic result carries its field under two names; both are known."""
    sed = SEDModel.build(
        ssp_data=ssp_data_fsps,
        observation=Observation(photometry=Photometry.from_names(["sdss_g", "sdss_r"])),
        sfh={"type": ["dpl", "field"], "all_params": FREE},
        neb={"type": "none"},
        redshift=Fixed(0.1),
        n_grid=16,
        approx=None,
    )
    stochastic = Fitter(ForwardModel.build(sed=sed), np.ones(2), np.ones(2), approx=None)
    unbounded = stochastic._initialize_unbounded(KEY)
    params = stochastic._to_physical(unbounded)
    assert {"psd_xi", "sfh_field_xi"} <= set(params)
    start = InferenceContext(stochastic).initial_params(KEY, init_from=params)
    np.testing.assert_array_equal(start["psd_xi"], unbounded["psd_xi"])


def test_native_vi_starts_from_a_dict(fitter, monkeypatch):
    """A dict start reaches native VI; it used to be dropped for a random one."""

    class Reached(Exception):
        pass

    def convert(posterior):
        assert posterior.params == GOOD
        raise Reached

    monkeypatch.setattr(fitter, "_unbounded_from_posterior", convert)
    with pytest.raises(Reached):
        fitter.run("native_vi_linear", key=KEY, init_from=GOOD, allow_unvalidated=True)


def test_native_vi_refuses_an_unknown_start_name(fitter):
    """A misspelled start keyword raises instead of meaning 'random'."""
    with pytest.raises(ParameterError, match="'mapp'"):
        fitter.run("native_vi_linear", key=KEY, init_from="mapp", allow_unvalidated=True)


def test_nested_sampling_says_the_start_is_unused(fitter):
    """nss draws its live points from the prior, so a start warns."""
    with (
        pytest.warns(UserWarning, match="init_from has no effect"),
        pytest.raises(ValueError, match="n_live"),
    ):
        fitter.run("nss", key=KEY, init_from=GOOD, n_live=1, verbose=False)

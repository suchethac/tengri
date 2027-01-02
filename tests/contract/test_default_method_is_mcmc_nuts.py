# SPDX-License-Identifier: BSD-3-Clause
"""Assert the default inference method is ``mcmc_nuts`` and that deprecated
names raise ``ParameterError``.

Guards the 2026-11-01 default change: ``DEFAULT_METHOD`` must be
``"mcmc_nuts"``, and ``"mcmc_nuts_fast"`` / ``"nuts_fast"`` must raise
with a message containing ``"mcmc_nuts"``.
"""

import inspect

import jax
import numpy as np
import pytest

from tengri import DEFAULT, FREE, Fixed, ForwardModel
from tengri.inference._backend_registry import DEFAULT_METHOD, get_backend
from tengri.inference.fitter import Fitter, ParameterError, _many_eval_samplers, resolve_method
from tengri.inference.posterior import Posterior
from tengri.parameters.defaults import get_inference_defaults

pytestmark = pytest.mark.contract


def test_default_method_is_mcmc_nuts():
    """DEFAULT_METHOD must be the canonical mcmc_nuts name."""
    assert DEFAULT_METHOD == "mcmc_nuts"


def test_resolve_method_rejects_mcmc_nuts_fast():
    """resolve_method('mcmc_nuts_fast') raises ParameterError containing 'mcmc_nuts'."""
    with pytest.raises(ParameterError, match="mcmc_nuts"):
        resolve_method("mcmc_nuts_fast")


def test_fitter_run_rejects_mcmc_nuts_fast(ssp_data_wne, simple_observation):
    """Fitter.run('mcmc_nuts_fast') raises ParameterError containing 'mcmc_nuts'.

    Uses the lightest photometry setup (wNE SSP + 3-band observation).
    """
    from tengri import SEDModel

    # Build the lightest model: wNE SSP + simple 3-band observation + no nebular
    sed = SEDModel.build(
        ssp_data=ssp_data_wne,
        observation=simple_observation,
        sfh={"type": "dpl", "all_params": FREE},
        dust_attenuation={
            "type": "two_component",
            "law": "calzetti",
            "all_params": Fixed(DEFAULT),
        },
        neb={"type": "none"},
        redshift=Fixed(0.1),
    )

    # Generate mock data with a fixed RNG key
    key = jax.random.PRNGKey(0)
    params = dict(sed.spec.sample(jax.random.PRNGKey(1)))
    mock = sed.mock(params, snr=5.0, key=key)

    # Create Fitter and run with mcmc_nuts_fast
    fitter = Fitter(sed, mock.flux_obs, mock.noise)

    with pytest.raises(ParameterError, match="mcmc_nuts"):
        fitter.run("mcmc_nuts_fast")


def test_bit_identity_lightest_photometry_fixture(ssp_data_wne, simple_observation):
    """Default fit and explicit method='mcmc_nuts' give identical draws.

    Uses the lightest photometry setup (wNE SSP + 3-band observation).
    The fit has no stochastic variation beyond the RNG key, so draws are compared
    with assert_array_equal.
    """
    from tengri import SEDModel

    # Build the lightest model: wNE SSP + simple 3-band observation + no nebular
    sed = SEDModel.build(
        ssp_data=ssp_data_wne,
        observation=simple_observation,
        sfh={"type": "dpl", "all_params": FREE},
        dust_attenuation={
            "type": "two_component",
            "law": "calzetti",
            "all_params": Fixed(DEFAULT),
        },
        neb={"type": "none"},
        redshift=Fixed(0.1),
    )

    # Generate mock data with a fixed RNG key
    key = jax.random.PRNGKey(0)
    params = dict(sed.spec.sample(jax.random.PRNGKey(1)))
    mock = sed.mock(params, snr=5.0, key=key)

    # --- Default fit (no method=) ---
    result_default = ForwardModel.build(sed=sed).fit(mock.flux_obs, mock.noise, key=key)

    # --- Explicit fit with method="mcmc_nuts" ---
    result_explicit = ForwardModel.build(sed=sed).fit(
        mock.flux_obs,
        mock.noise,
        method="mcmc_nuts",
        n_chains=4,
        n_warmup=1000,
        n_burnin=100,
        n_samples=2000,
        target_accept_rate=0.9,
        key=key,
    )

    # Verify both returns Posterior objects
    assert isinstance(result_default, Posterior)
    assert isinstance(result_explicit, Posterior)

    # Compare every sampled parameter; a model with nothing sampled would compare nothing.
    assert len(sed.spec.free_params) >= 2, sed.spec.free_params
    assert set(result_default.samples) >= set(sed.spec.free_params) - {"sfh_dpl_log_total_mass"}
    for name in result_default.samples:
        np.testing.assert_array_equal(
            np.asarray(result_default.samples[name]),
            np.asarray(result_explicit.samples[name]),
            err_msg=f"Parameter '{name}' differs between default and explicit mcmc_nuts fit",
        )


def test_mcmc_nuts_is_canonical_primary_and_many_evaluation():
    from tengri.inference.fitter import _CANONICAL_METHODS, _many_eval_samplers

    assert "mcmc_nuts" in _CANONICAL_METHODS
    assert "mcmc_nuts" in _many_eval_samplers()
    entry = get_backend("mcmc_nuts")
    assert entry.tier == "primary"
    assert entry.accepts_precondition


def test_mcmc_nuts_defaults_are_the_measured_recipe():
    """Pins the shipped budget (#3871). It is a default, not a convergence guarantee."""
    defaults = get_inference_defaults("mcmc_nuts")
    assert {
        k: defaults[k]
        for k in ("n_chains", "n_warmup", "n_burnin", "n_samples", "target_accept_rate")
    } == {
        "n_chains": 4,
        "n_warmup": 1000,
        "n_burnin": 100,
        "n_samples": 2000,
        "target_accept_rate": 0.9,
    }


@pytest.mark.parametrize("surface", ["forward_model", "fitter"])
def test_fit_surfaces_default_to_default_method(surface):
    if surface == "forward_model":
        from tengri.forward.forward_model import ForwardModel

        param = inspect.signature(ForwardModel.fit).parameters["method"]
    else:
        from tengri.inference.fitter import Fitter

        param = inspect.signature(Fitter.run).parameters["method"]
    assert param.default == DEFAULT_METHOD


def test_many_evaluation_set_is_what_the_registry_entries_declare():
    """A method is many-evaluation iff its entry carries a chain, ensemble or nested sampler."""
    from tengri.inference._backend_registry import all_backends

    sampled = {
        e.name
        for e in all_backends()
        if e.sampler is not None and e.sampler.kind in ("chain", "ensemble", "nested")
    }
    derived = _many_eval_samplers()
    assert sampled <= derived
    assert derived - sampled == {"native_vi_linear", "native_vi_nonlinear"}
    assert {
        "mcmc_barker",
        "mcmc_mala",
        "mcmc_hmc_lowrank",
        "hmc_is",
        "pathfinder",
    } <= derived


@pytest.mark.parametrize(
    "method", ["mcmc_barker", "mcmc_mala", "mcmc_hmc_lowrank", "hmc_is", "pathfinder"]
)
def test_the_exact_path_advisory_reaches_the_newly_listed_samplers(method):
    import types
    import warnings

    from tengri.inference.fitter import _warn_if_exact_forward_path

    model = types.SimpleNamespace(
        observation=types.SimpleNamespace(photometry=object(), spectroscopy=None),
        approx=types.SimpleNamespace(wave_precomp=None),
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _warn_if_exact_forward_path(model, method)
    assert any(
        f"Fitting with '{method}' on the exact forward path" in str(w.message) for w in caught
    )

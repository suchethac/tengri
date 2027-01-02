# SPDX-License-Identifier: BSD-3-Clause
"""``Fitter.run("auto")`` and ``run("mcmc")`` use the settings of the sampler they pick."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from tengri import DEFAULT, Fitter, Fixed, Observation, Photometry, SEDModel, Uniform
from tengri.inference import _backend_registry
from tengri.inference.evaluation_count import likelihood_evaluations
from tengri.parameters import defaults
from tengri.parameters.defaults import get_inference_defaults

pytestmark = pytest.mark.contract

NUTS_SETTINGS = {"n_chains", "n_warmup", "n_burnin", "n_samples", "target_accept_rate"}


class _ReachedSampler(Exception):
    """Carries the sampler name and the settings it was called with."""


@pytest.fixture
def fitter(synthetic_ssp_physical, monkeypatch):
    """A one-parameter fit whose samplers raise instead of running."""
    rest = Fixed(DEFAULT)
    model = SEDModel.build(
        ssp_data=synthetic_ssp_physical,
        observation=Observation(photometry=Photometry.from_names(["sdss_g", "sdss_r", "sdss_i"])),
        sfh={"type": "delayed", "all_params": rest},
        met={"type": "delta", "logzsol": Uniform(-1.0, 0.2), "all_params": rest},
        redshift=Fixed(0.1),
    )
    real = _backend_registry.get_backend

    def stubbed(name):
        def runner(*args, **kwargs):
            raise _ReachedSampler(name, kwargs)

        return dataclasses.replace(real(name), runner=runner)

    monkeypatch.setattr(_backend_registry, "get_backend", stubbed)
    flux = np.full(3, 1e-28)
    return Fitter(model, data=flux, noise=0.1 * flux)


def _reached(fitter, method, **options):
    with pytest.raises(_ReachedSampler) as caught:
        fitter.run(method, prewarm=False, **options)
    return caught.value.args


@pytest.mark.parametrize("method", ["auto", "mcmc", "mcmc_nuts"])
def test_nuts_gets_its_packaged_settings(fitter, method):
    packaged = get_inference_defaults("mcmc_nuts")
    assert set(packaged) >= NUTS_SETTINGS
    sampler, settings = _reached(fitter, method)
    assert sampler == "mcmc_nuts"
    assert {name: settings.get(name) for name in packaged} == packaged


@pytest.mark.parametrize("method", ["auto", "mcmc"])
def test_a_setting_passed_by_the_caller_wins(fitter, method):
    _, settings = _reached(fitter, method, n_chains=2)
    assert settings["n_chains"] == 2
    assert settings["n_warmup"] == get_inference_defaults("mcmc_nuts")["n_warmup"]


def test_mcmc_gives_ray_tracing_its_packaged_settings(fitter, monkeypatch):
    """Above the dimension threshold ``"mcmc"`` picks ray tracing."""
    monkeypatch.setattr("tengri.inference.fitter.get_mcmc_auto_d", lambda: 0)
    packaged = get_inference_defaults("mcmc_raytrace")
    assert packaged
    sampler, settings = _reached(fitter, "mcmc")
    assert sampler == "mcmc_raytrace"
    assert {name: settings.get(name) for name in packaged} == packaged


@pytest.mark.parametrize("method", ["auto", "mcmc"])
def test_a_user_section_named_after_the_dispatcher_wins(fitter, method, tmp_path, monkeypatch):
    """A user's ``[inference.auto]`` or ``[inference.mcmc]`` beats the sampler's own section."""
    before = likelihood_evaluations(method, {}, n_dim=1)
    path = tmp_path / "defaults.toml"
    path.write_text(
        "[inference.mcmc_nuts]\nn_samples = 60\nn_warmup = 70\n"
        f"[inference.{method}]\nn_samples = 50\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(defaults, "_USER_DEFAULTS", path)
    _, settings = _reached(fitter, method)
    assert settings["n_samples"] == 50
    assert settings["n_warmup"] == 70
    assert settings["n_chains"] == 4
    # The evaluation count reads the same settings: kept draws, warmup and the
    # packaged burn-in, per chain.
    assert likelihood_evaluations(method, {}, n_dim=1) == before * (50 + 70 + 100) // (
        2000 + 1000 + 100
    )

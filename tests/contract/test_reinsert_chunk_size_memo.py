# SPDX-License-Identifier: BSD-3-Clause
"""The reinsertion chunk width is derived once per model structure in a process.

Deriving the width compiles a reference program (about 7 to 13 s). A second Fitter on
an identical model must reuse the width without compiling again. A structurally
different model derives its own. The fallback width is not memoized, so a later call
tries the analysis again.

Compiles are counted by wrapping ``jax.stages.Lowered.compile``, the call the derivation
makes to compile its reference program.

Runs on the synthetic FSPS SSP (``ssp_data_fsps``) like its neighbors.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from tengri import Fixed, ForwardModel, SEDModel, generate_mock, recipes
from tengri.inference import mass_profile
from tengri.inference.fitter import Fitter
from tengri.observation import Observation, Photometry

pytestmark = pytest.mark.contract

_FILTERS = ["sdss_u", "sdss_g", "sdss_r", "sdss_i", "sdss_z", "des_g", "des_r", "des_i"]


@pytest.fixture(autouse=True)
def _empty_chunk_memo(monkeypatch):
    """Each test starts with an empty memo, so no test sees another's derived width."""
    monkeypatch.setattr(mass_profile, "_CHUNK_SIZE_MEMO", {}, raising=False)


@pytest.fixture
def compiles(monkeypatch):
    """Records one entry per call to ``Lowered.compile`` while the test runs."""
    calls: list[int] = []
    original = jax.stages.Lowered.compile

    def counting_compile(self, *args, **kwargs):
        calls.append(1)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(jax.stages.Lowered, "compile", counting_compile)
    return calls


def _fitter(ssp_data, filters=_FILTERS, **build_overrides):
    """A profiled photometry Fitter on a freshly built model (not shared across calls)."""
    obs = Observation(photometry=Photometry.from_names(filters))
    recipe = {**recipes.mock_recovery_minimal(), **build_overrides}
    model = SEDModel.build(ssp_data=ssp_data, observation=obs, **recipe)
    truth = model.spec.sample(jax.random.PRNGKey(1))
    mock = generate_mock(model, truth, key=jax.random.PRNGKey(2), snr=30.0)
    fitter = Fitter(
        ForwardModel.build(sed=model, observation=obs),
        jnp.asarray(mock["flux_obs"]),
        jnp.asarray(mock["noise"]),
        profile_mass="auto",
    )
    assert fitter._profile_mass is True
    return fitter


def _derive(fitter, compiles):
    """The chunk width for ``fitter`` and the number of compiles it triggered."""
    before = len(compiles)
    width = mass_profile._compute_reinsertion_chunk_size(fitter)
    return width, len(compiles) - before


def test_second_fitter_on_identical_model_compiles_no_reference(ssp_data_fsps, compiles):
    """Identical models share one derived width; the second Fitter compiles nothing."""
    first, first_compiles = _derive(_fitter(ssp_data_fsps), compiles)
    assert first_compiles == 1, "the first Fitter should compile its reference program once"
    assert isinstance(first, int)

    second, second_compiles = _derive(_fitter(ssp_data_fsps), compiles)
    assert second_compiles == 0, (
        f"a second Fitter on an identical model compiled the reference program "
        f"{second_compiles} more time(s)"
    )
    assert second == first


def test_structurally_different_model_derives_its_own_width(ssp_data_fsps, compiles):
    """A model with a different free/fixed split derives its own width."""
    _, base_compiles = _derive(_fitter(ssp_data_fsps), compiles)
    assert base_compiles == 1

    base = _fitter(ssp_data_fsps)
    assert "met_logzsol" in base._free_names, "the base fixture must have met_logzsol free"
    dist = base.model.spec.get_distribution("met_logzsol")
    value = float(dist.unstandardize(jnp.asarray(0.0)))
    met = {**recipes.mock_recovery_minimal()["met"], "logzsol": Fixed(value)}
    pinned = _fitter(ssp_data_fsps, met=met)
    assert set(base._free_names) != set(pinned._free_names), (
        "the pinned model must differ in its free parameters or this case tests nothing"
    )

    _, pinned_compiles = _derive(pinned, compiles)
    assert pinned_compiles == 1, (
        "a different free/fixed split must derive its own width, not reuse the base one"
    )


def test_fallback_width_is_not_memoized(ssp_data_fsps, monkeypatch):
    """A failed analysis returns the capped fallback, stores nothing, and is retried."""
    attempts: list[int] = []

    def failing_compile(self, *args, **kwargs):
        attempts.append(1)
        raise RuntimeError("memory analysis unavailable")

    monkeypatch.setattr(jax.stages.Lowered, "compile", failing_compile)
    fitter = _fitter(ssp_data_fsps)

    first = mass_profile._compute_reinsertion_chunk_size(fitter)
    assert first == min(100, mass_profile._REINSERT_CHUNK_MAX)
    assert mass_profile._CHUNK_SIZE_MEMO == {}, "the fallback width must not be memoized"

    mass_profile._compute_reinsertion_chunk_size(fitter)
    assert len(attempts) == 2, "a call after a fallback must run the analysis again"

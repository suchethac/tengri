# SPDX-License-Identifier: BSD-3-Clause
"""Fit programs must not keep otherwise dead models alive (#3959)."""

import copy
import gc
import pickle
import weakref

import jax
import jax.numpy as jnp
import pytest

from tengri import DEFAULT, Fixed, ForwardModel, SEDModel, Uniform
from tengri.forward._model_runtime import _ModelRuntime
from tengri.inference import jit_engine
from tengri.inference._model_cache import _default_owner
from tengri.inference.fitter import Fitter

pytestmark = pytest.mark.regression_bug
_FNU = 1e-30  # erg/s/cm^2/Hz, the scale of the model


@pytest.fixture
def make_fitter(synthetic_ssp_wide, synthetic_tophat_obs):
    obs = synthetic_tophat_obs
    data = jnp.ones(len(obs.photometry.filters)) * _FNU
    noise = 0.1 * data

    def build():
        sed = SEDModel.build(
            ssp_data=synthetic_ssp_wide,
            observation=obs,
            sfh={"type": "dpl", "all_params": Fixed(DEFAULT), "log_total_mass": Uniform(8, 12)},
            neb={"type": "none"},
            redshift=Fixed(0.5),
        )
        model = ForwardModel.build(sed=sed, observation=obs)
        return model, Fitter(model, data, noise, approx=None, profile_mass=False)

    return build


def _fit_and_release(make_fitter, *, refused):
    model, fitter = make_fitter()
    if refused:
        with pytest.raises(ValueError, match="Unknown optimizer"):
            fitter.run("map", optimizer="invalid", n_steps=2, verbose=False)
    else:
        posterior = fitter.run("map", optimizer="adam", n_steps=2, verbose=False)
        assert jnp.isfinite(posterior.params["sfh_dpl_log_total_mass"])
    assert _default_owner.get_or_compile_model(fitter.model)["grad_fn"]
    return tuple(weakref.ref(obj) for obj in (model, fitter.model, fitter))


def _live_bytes():
    gc.collect()
    return sum(arr.nbytes for arr in jax.live_arrays())


@pytest.mark.parametrize("refused", [False, True], ids=["completed", "refused"])
def test_distinct_fit_models_are_collected(make_fitter, monkeypatch, refused):
    """Three independent MAP runs release all per-model programs and arrays (#3959)."""
    # Isolate the per-model programs from the separate, bounded shared LRUs.
    monkeypatch.setattr(jit_engine, "_SHARED_CACHES_DISABLED", True)
    _fit_and_release(make_fitter, refused=False)  # Warm process-level constants.
    baseline = _live_bytes()
    byte_counts = []
    live_refs = []
    for _ in range(3):
        refs = _fit_and_release(make_fitter, refused=refused)
        byte_counts.append(_live_bytes())
        live_refs.append(tuple(ref() is not None for ref in refs))
    assert (live_refs, byte_counts) == ([(False, False, False)] * 3, [baseline] * 3)


def test_equal_models_do_not_share_per_model_programs():
    """A frozen model's namespace is keyed by identity, not equality (#3959)."""
    first = ForwardModel((), None)
    second = ForwardModel((), None)
    assert first == second
    entry = _default_owner.get_or_compile_model(first).setdefault("probe_program", object())
    assert hash(first) == hash(second)
    second_entry = _default_owner.get_or_compile_model(second).setdefault(
        "probe_program", object()
    )
    assert second_entry is not entry


def test_runtime_state_is_not_copied_or_serialized():
    """Copy and persistence do not carry over an unpicklable runtime program (#3959)."""
    model = ForwardModel((), None)
    leaves, tree = jax.tree.flatten(model)
    entry = _default_owner.get_or_compile_model(model).setdefault("probe_program", object())
    _default_owner.get_or_compile_model(model)["unpicklable"] = lambda: model
    assert jax.tree.flatten(model) == (leaves, tree)
    for clone in (copy.copy(model), copy.deepcopy(model), pickle.loads(pickle.dumps(model))):
        assert clone is not model
        assert clone == model
        assert _default_owner.get_or_compile_model(clone) == {}
        clone_entry = _default_owner.get_or_compile_model(clone).setdefault(
            "probe_program", object()
        )
        assert clone_entry is not entry


class _SlottedModel(_ModelRuntime):
    __slots__ = ("value",)

    def __init__(self, value):
        self.value = value


def test_slot_only_model_can_cache_and_serialize():
    """Caching does not require a model dict or weak-reference support (#3959)."""
    model = _SlottedModel(7)
    namespace = _default_owner.get_or_compile_model(model)
    namespace["bound"] = lambda: model.value
    assert _default_owner.get_or_compile_model(model)["bound"]() == 7
    for clone in (copy.copy(model), copy.deepcopy(model), pickle.loads(pickle.dumps(model))):
        assert clone.value == 7
        assert _default_owner.get_or_compile_model(clone) == {}

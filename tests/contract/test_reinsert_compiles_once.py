# SPDX-License-Identifier: BSD-3-Clause
"""Mass reinsertion compiles once per model, not once per draw count or per Fitter.

Two costs sat in front of the first reinsertion of every process. The compiled
per-chunk program was specialized to the draw count, so each new count recompiled
it. And the chunk width was measured by compiling a reference program on every
cache miss, so a second Fitter built on an identical model paid for it again.

Four claims, each measured by counting XLA compiles from ``jax.log_compiles``:

1. Chunked values equal the unchunked reference for ragged and exact chunk splits,
   and a padded final chunk does not leak draws into the result.
2. A second draw count, chunked at the same width, triggers no new chunk compile.
3. Two Fitters on identical models share one derived chunk width; a structurally
   different model derives its own.
4. With the width at or above ``n_draws`` the result is bit-identical to one vmap
   of the same per-draw function.

Runs on the synthetic FSPS SSP (``ssp_data_fsps``) like its neighbors.
"""

from __future__ import annotations

import logging
import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri import ForwardModel, SEDModel, generate_mock, recipes
from tengri.inference._model_cache import _default_owner
from tengri.inference._prediction import assemble_eval_params
from tengri.inference.fitter import Fitter
from tengri.observation import Observation, Photometry

pytestmark = pytest.mark.contract

_FILTERS = ["sdss_u", "sdss_g", "sdss_r", "sdss_i", "sdss_z", "des_g", "des_r", "des_i"]
_CACHE_SLOT = "profile_mass_reinsert"
_WIDTH = 7


class _CompileNames(logging.Handler):
    """Collects the names of every function XLA compiles while it is attached."""

    def __init__(self):
        super().__init__(level=logging.DEBUG)
        self.names: list[str] = []

    def emit(self, record):
        match = re.match(r"Compiling (\S+)", record.getMessage())
        if match:
            self.names.append(match.group(1))


def _compiled_during(fn):
    """Run ``fn()`` and return ``(result, names of functions compiled during it)``."""
    capture = _CompileNames()
    loggers = [
        logging.getLogger(n)
        for n in ("jax._src.dispatch", "jax._src.interpreters.pxla", "jax._src.compiler")
    ]
    saved = [lg.level for lg in loggers]
    for lg in loggers:
        lg.addHandler(capture)
        lg.setLevel(logging.DEBUG)
    try:
        with jax.log_compiles(True):
            result = fn()
    finally:
        for lg, level in zip(loggers, saved, strict=True):
            lg.removeHandler(capture)
            lg.setLevel(level)
    return result, capture.names


def _named(names, fragment):
    """The compiled names containing ``fragment`` (XLA reports them as ``jit(name)``)."""
    return [n for n in names if fragment in n]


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


def _draws(fitter, n_draws, seed=0):
    names = [n for n in fitter._free_names if n != fitter._profile_mass_name]
    rng = np.random.default_rng(seed)
    samples = {
        name: fitter.model.spec.get_distribution(name).unstandardize(
            jnp.asarray(rng.normal(size=n_draws))
        )
        for name in names
    }
    keys = jax.random.split(jax.random.PRNGKey(11), n_draws)
    return samples, keys


def _call(fitter, samples, keys):
    """Call the cached program with no line channel and the runtime values the fit passes.

    ``reinsert_profiled_mass`` always passes a runtime-values dict; the analyzed executable
    is specialized to that structure, so passing ``None`` here would not reuse it.
    """
    from tengri.inference.mass_profile import _reinsert_mass_fn

    return _reinsert_mass_fn(fitter)(
        samples,
        keys,
        jnp.asarray(fitter.data),
        jnp.asarray(fitter.noise),
        None,
        None,
        None,
        assemble_eval_params(fitter.model, {}, fitter._fixed_values),
    )


def _set_width(monkeypatch, width):
    """Pin the derived chunk width (no analyzed executable) and drop the cached program."""
    from tengri.inference import mass_profile

    monkeypatch.setattr(
        mass_profile, "_compute_reinsertion_chunk_size", lambda _fitter, _block: (width, None)
    )


def _drop_program(fitter):
    _default_owner.get_or_compile_model(fitter.model).pop(_CACHE_SLOT, None)


def test_chunked_values_match_unchunked_reference(ssp_data_fsps, monkeypatch):
    """Ragged and exact chunk splits agree with the single-vmap reference to 8 eps.

    The reference is the same program at a width above ``n_draws``, which is the
    unchunked path. The tolerance is the one the neighboring chunking test uses.
    The result must have exactly ``n_draws`` entries: padded draws do not leak.
    """
    fitter = _fitter(ssp_data_fsps)
    for n_draws in (21, 23, 28):
        samples, keys = _draws(fitter, n_draws)

        _set_width(monkeypatch, n_draws + 1)
        _drop_program(fitter)
        reference = np.asarray(_call(fitter, samples, keys))

        _set_width(monkeypatch, _WIDTH)
        _drop_program(fitter)
        chunked = np.asarray(_call(fitter, samples, keys))

        assert chunked.shape == (n_draws,)
        assert np.all(np.isfinite(reference))
        rel = np.max(np.abs((chunked - reference) / reference))
        assert rel < 8 * np.finfo(float).eps, (
            f"{n_draws} draws at width {_WIDTH}: relative difference {rel:.3e}"
        )


def test_second_draw_count_triggers_no_chunk_compile(ssp_data_fsps, monkeypatch):
    """After one chunked call, a different draw count at the same width compiles nothing."""
    fitter = _fitter(ssp_data_fsps)
    _set_width(monkeypatch, _WIDTH)
    _drop_program(fitter)

    samples_a, keys_a = _draws(fitter, 21)
    _, first = _compiled_during(lambda: _call(fitter, samples_a, keys_a))
    assert any("_reinsert" in name for name in first), (
        f"the first call should compile the reinsertion program; compiled: {first}"
    )

    samples_b, keys_b = _draws(fitter, 23)
    _, second = _compiled_during(lambda: _call(fitter, samples_b, keys_b))
    recompiled = [name for name in second if "_reinsert" in name]
    assert recompiled == [], (
        f"a new draw count at the same chunk width recompiled the chunk program: {recompiled}"
    )


def test_chunk_width_is_derived_once_per_identical_model(ssp_data_fsps, monkeypatch):
    """Identical models share one derived width; a structurally different one derives its own.

    The derivation analyses the real block and records its width in ``_CHUNK_SIZE_MEMO``.
    A second Fitter on an identical model must not grow the memo and must compile no
    reinsertion block, which shows that it reused the width.
    """
    from tengri.inference import mass_profile

    memo: dict = {}
    monkeypatch.setattr(mass_profile, "_CHUNK_SIZE_MEMO", memo)

    def derive(fitter):
        _default_owner.get_or_compile_model(fitter.model).pop(_CACHE_SLOT, None)
        return _compiled_during(lambda: mass_profile._reinsert_mass_fn(fitter))[1]

    first = derive(_fitter(ssp_data_fsps))
    assert len(_named(first, "_reinsert")) == 1, first
    assert len(memo) == 1, "the first Fitter should record its derived width"

    second = derive(_fitter(ssp_data_fsps))
    assert len(memo) == 1, "a second Fitter on an identical model derived its width again"
    assert _named(second, "_reinsert") == [], (
        f"a second Fitter on an identical model recompiled the block: {second}"
    )

    derive(_fitter(ssp_data_fsps, filters=_FILTERS[:5]))
    assert len(memo) == 2, "a model with a different band count must derive its own width"

    # Same bands, different free/fixed split: the block's samples are built from the free
    # names, so this is a different program and must derive its own width.
    from tengri import Fixed

    base = _fitter(ssp_data_fsps)
    assert "met_logzsol" in base._free_names, "the base fixture must have met_logzsol free"
    dist = base.model.spec.get_distribution("met_logzsol")
    value = float(dist.unstandardize(jnp.asarray(0.0)))
    met = {**recipes.mock_recovery_minimal()["met"], "logzsol": Fixed(value)}
    pinned = _fitter(ssp_data_fsps, met=met)
    assert set(base._free_names) != set(pinned._free_names), (
        "the pinned model must differ in its free parameters or this case tests nothing"
    )
    derive(pinned)
    assert len(memo) == 3, "a different free/fixed split must derive its own chunk width"


def test_single_vmap_branch_is_bit_identical_to_one_vmap(ssp_data_fsps, monkeypatch):
    """Width at or above ``n_draws`` is one vmap of the per-draw function, bit for bit.

    The reference rebuilds the per-draw conditional-mass draw from the same
    primitives ``reinsert`` uses, and vmaps it once over the same keys.
    """
    from tengri.inference.mass_profile import (
        _block_for,
        _line_flux_schema,
        _profile_stats,
        _sample_log_mass,
    )

    fitter = _fitter(ssp_data_fsps)
    n_draws = 23
    samples, keys = _draws(fitter, n_draws)

    model = fitter.model
    mass_name = fitter._profile_mass_name
    ell_lo, ell_hi = fitter._profile_mass_bounds
    fixed = fitter._fixed_values
    schema = _line_flux_schema(fitter)
    use_components = bool(getattr(fitter, "use_components", False))

    def one_draw(draw):
        sample_dict, key = draw
        phys = assemble_eval_params(model, {**fixed, **sample_dict}, None)
        a_ref, a_star, _, ell_ref = _profile_stats(
            model,
            mass_name,
            phys,
            jnp.asarray(fitter.data),
            jnp.asarray(fitter.noise),
            presence=None,
            data_type=fitter.data_type,
            use_components=use_components,
            line_flux_block=_block_for(schema, None, None),
        )
        return _sample_log_mass(
            key, a_ref, a_star, ell_lo, ell_hi, fitter._profile_mass_prior, ell_ref
        )

    reference = np.asarray(jax.jit(lambda s, k: jax.vmap(one_draw)((s, k)))(samples, keys))

    _set_width(monkeypatch, n_draws + 5)
    _drop_program(fitter)
    got = np.asarray(_call(fitter, samples, keys))

    assert got.shape == (n_draws,)
    assert np.array_equal(got, reference), "single-vmap branch differs from one vmap"


def test_light_model_compiles_block_once_and_runs_every_draw_count(ssp_data_fsps, monkeypatch):
    """A light model's first call compiles the block once; a new draw count compiles nothing."""
    from tengri.inference import mass_profile

    monkeypatch.setattr(mass_profile, "_CHUNK_SIZE_MEMO", {})
    fitter = _fitter(ssp_data_fsps)
    _drop_program(fitter)

    samples_a, keys_a = _draws(fitter, 21)
    _, first = _compiled_during(lambda: _call(fitter, samples_a, keys_a))
    program = mass_profile._reinsert_mass_fn(fitter)
    assert program.chunk_size == mass_profile._REINSERT_CHUNK_MAX, (
        "this model is expected to derive a width at the cap; the test needs a light model"
    )
    assert len(_named(first, "_reinsert")) == 1, (
        f"the first call should compile the block exactly once; compiled: {first}"
    )

    samples_b, keys_b = _draws(fitter, 23)
    _, second = _compiled_during(lambda: _call(fitter, samples_b, keys_b))
    assert _named(second, "_reinsert") == [], f"a new draw count recompiled the block: {second}"


def test_width_in_use_never_exceeds_derived_width_or_cap(ssp_data_fsps, monkeypatch):
    """The memoized width is the width in use, and it is within 1..``_REINSERT_CHUNK_MAX``."""
    from tengri.inference import mass_profile

    monkeypatch.setattr(mass_profile, "_CHUNK_SIZE_MEMO", {})
    fitter = _fitter(ssp_data_fsps)
    _drop_program(fitter)
    program = mass_profile._reinsert_mass_fn(fitter)

    memoized = mass_profile._CHUNK_SIZE_MEMO[mass_profile._chunk_memo_key(fitter)]
    assert program.chunk_size == memoized
    assert 1 <= program.chunk_size <= mass_profile._REINSERT_CHUNK_MAX
    assert mass_profile._REINSERT_REFERENCE_WIDTH <= mass_profile._REINSERT_CHUNK_MAX


def test_reference_width_executable_matches_jitted_block_and_narrow_chunks(
    ssp_data_fsps, monkeypatch
):
    """At the reference width the analyzed executable equals the jitted block bit for bit.

    Narrower chunks of the same draws agree to 8 eps, the tolerance the width-change test
    above uses. The draws span two chunks, the second padded.
    """
    from tengri.inference import mass_profile

    width = mass_profile._REINSERT_CHUNK_MAX
    n_draws = width + 6
    fitter = _fitter(ssp_data_fsps)
    samples, keys = _draws(fitter, n_draws)

    monkeypatch.setattr(mass_profile, "_CHUNK_SIZE_MEMO", {})
    _drop_program(fitter)
    via_executable = np.asarray(_call(fitter, samples, keys))

    _set_width(monkeypatch, width)
    _drop_program(fitter)
    via_jit = np.asarray(_call(fitter, samples, keys))
    assert np.array_equal(via_executable, via_jit)

    _set_width(monkeypatch, _WIDTH)
    _drop_program(fitter)
    narrow = np.asarray(_call(fitter, samples, keys))
    rel = np.max(np.abs((via_executable - narrow) / narrow))
    assert rel < 8 * np.finfo(float).eps, f"width {width} vs {_WIDTH}: relative {rel:.3e}"


def test_unavailable_analysis_falls_back_and_is_not_memoized(ssp_data_fsps, monkeypatch):
    """With no memory analysis the width is the capped fallback, and nothing is memoized.

    The fallback is min(100, cap), which is 64 at the current cap, not 100.
    """
    from tengri.inference import mass_profile

    memo: dict = {}
    monkeypatch.setattr(mass_profile, "_CHUNK_SIZE_MEMO", memo)
    monkeypatch.setattr(jax.stages.Compiled, "memory_analysis", lambda self: None)
    fitter = _fitter(ssp_data_fsps)
    _drop_program(fitter)

    program = mass_profile._reinsert_mass_fn(fitter)
    assert program.chunk_size == min(100, mass_profile._REINSERT_CHUNK_MAX)
    assert memo == {}, "a fallback width must not be memoized"

    monkeypatch.undo()
    monkeypatch.setattr(mass_profile, "_CHUNK_SIZE_MEMO", memo)
    _drop_program(fitter)
    mass_profile._reinsert_mass_fn(fitter)
    assert len(memo) == 1, "once analysis works again the derived width is memoized"

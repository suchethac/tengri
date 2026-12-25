# SPDX-License-Identifier: BSD-3-Clause
"""Runtime shape checks for `marginalize_linear_nuisance` via jaxtyping.

The module carries jaxtyping shape annotations that are never evaluated at
import or call time (the annotations live under ``from __future__ import
annotations`` and the jaxtyping names exist only under ``TYPE_CHECKING``).
These tests build a runtime-checked wrapper with
``jaxtyping.jaxtyped(typechecker=beartype.beartype)`` and inject the
TYPE_CHECKING names into the module globals for the duration of each test, so
the annotations are exercised exactly as written without leaking into any
other test.
"""

import subprocess
import sys

import beartype
import chex
import jax
import jax.numpy as jnp
import jaxtyping
import numpy as np
import pytest

import tengri.observation.linear_marginal as linear_marginal
from tengri.observation.linear_marginal import marginalize_linear_nuisance

pytestmark = pytest.mark.contract

#: The annotations say ``Array``; callers also pass NumPy arrays, so the check accepts both.
_ANNOTATION_NAMES = {
    "Array": jax.Array | np.ndarray,
    "Float": jaxtyping.Float,
    "Shaped": jaxtyping.Shaped,
}


@pytest.fixture
def checked(monkeypatch):
    for name, value in _ANNOTATION_NAMES.items():
        monkeypatch.setitem(linear_marginal.__dict__, name, value)
    return jaxtyping.jaxtyped(typechecker=beartype.beartype)(
        linear_marginal.marginalize_linear_nuisance
    )


def _inputs(seed=0, n=40, k=3):
    rng = np.random.default_rng(seed)
    design = rng.normal(size=(n, k))
    data = design @ np.full(k, 0.3) + rng.normal(scale=0.5, size=n)
    model0 = np.full(n, 0.1)
    sigma = 0.5 + rng.uniform(size=n)
    prior_mean = rng.normal(size=k)
    prior_precision = np.eye(k) * 2.0
    pix_mask = np.ones(n)
    pix_mask[::11] = 0.0
    col_mask = np.ones(k)
    col_mask[-1] = 0.0
    return {
        "data": jnp.asarray(data),
        "model0": jnp.asarray(model0),
        "design": jnp.asarray(design),
        "sigma": jnp.asarray(sigma),
        "pix_mask": jnp.asarray(pix_mask),
        "prior_mean": jnp.asarray(prior_mean),
        "prior_precision": jnp.asarray(prior_precision),
        "col_mask": jnp.asarray(col_mask),
    }


def test_checked_call_matches_unchecked(checked):
    inputs = _inputs()
    got = checked(**inputs)
    want = marginalize_linear_nuisance(**inputs)
    chex.assert_trees_all_close(got, want, rtol=0)


def test_checked_call_works_under_jit(checked):
    inputs = _inputs()
    got = jax.jit(checked)(**inputs)
    want = marginalize_linear_nuisance(**inputs)
    chex.assert_trees_all_close(got, want, rtol=1e-10)


def test_checked_call_works_under_vmap(checked):
    inputs = _inputs()
    batch = 3

    def stack(x):
        return jnp.broadcast_to(x, (batch, *x.shape))

    batched_args = (stack(inputs[k]) for k in ("data", "model0", "design", "sigma"))

    def single(data, model0, design, sigma):
        return checked(
            data,
            model0,
            design,
            sigma=sigma,
            pix_mask=inputs["pix_mask"],
            prior_mean=inputs["prior_mean"],
            prior_precision=inputs["prior_precision"],
            col_mask=inputs["col_mask"],
        )

    def slice_batch(tree, index):
        return jax.tree.map(lambda leaf: leaf[index], tree)

    batched = jax.vmap(single)(*batched_args)
    single_result = checked(**inputs)
    for i in range(batch):
        chex.assert_trees_all_close(slice_batch(batched, i), single_result, rtol=1e-10)


def test_model0_of_shape_one_silently_broadcasts_without_the_check():
    inputs = _inputs()
    broadcast = marginalize_linear_nuisance(
        inputs["data"],
        jnp.full((1,), 0.1),
        inputs["design"],
        sigma=inputs["sigma"],
        pix_mask=inputs["pix_mask"],
        prior_mean=inputs["prior_mean"],
        prior_precision=inputs["prior_precision"],
        col_mask=inputs["col_mask"],
    )
    chex.assert_trees_all_close(broadcast, marginalize_linear_nuisance(**inputs), rtol=0)


@pytest.mark.parametrize(
    "override",
    [
        {"model0": jnp.zeros(1)},
        {"sigma": jnp.ones(41)},
        {"prior_mean": jnp.zeros(4)},
        {"prior_precision": jnp.eye(3, 4)},
        {"design": jnp.zeros((3, 40))},
    ],
    ids=[
        "model0-shape-1",
        "sigma-length",
        "prior_mean-length",
        "prior_precision-shape",
        "design-transposed",
    ],
)
def test_wrong_shapes_raise_typecheck_error(checked, override):
    inputs = _inputs() | override
    with pytest.raises(jaxtyping.TypeCheckError):
        checked(**inputs)


def test_module_imports_with_jaxtyping_blocked():
    code = "import sys; sys.modules['jaxtyping'] = None; import tengri.observation.linear_marginal"
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr

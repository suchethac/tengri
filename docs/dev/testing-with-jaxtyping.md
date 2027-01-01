# Testing with jaxtyping

[jaxtyping](https://github.com/patrick-kidger/jaxtyping) lets an annotation carry
the *shape* of an array, not only its dtype. We use it on array APIs where a
wrong shape fails late and confusingly — a broadcast that succeeds silently, a
transposed design matrix that lines up anyway.

It is a **test-only** dependency. It lives in the `dev` extra together with
`beartype`, never in the runtime dependencies, and `src/tengri/` never imports
it at run time: the annotations sit under `if TYPE_CHECKING:` and the module
starts with `from __future__ import annotations`, so nothing is evaluated at import.

## Annotating a module

```python
from __future__ import annotations
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from jaxtyping import Array, Float, Shaped

def marginalize_linear_nuisance(
    data: Float[Array, " n"],
    model0: Float[Array, " n"],
    design: Float[Array, " n k"],
) -> MarginalResult:
```

Rules of thumb:

- Reuse one axis name per axis (`n`, `k`) so equal sizes are enforced across arguments.
- A leading space (`" n"`) keeps ruff from reading the axis as an undefined name; it does not change the annotation.
- Annotate with `Array`, not `ArrayLike`: `ArrayLike` includes Python scalars, so pyright rejects the arithmetic in the body. Where callers also pass NumPy arrays, the test binds `Array` to `jax.Array | np.ndarray`.
- Use `Shaped[...]` (any dtype) for masks, which callers pass as float, int or bool. Use `Float[...]` elsewhere. Write `""` for a scalar.

## Checking the annotations in a test

The module never enforces its own annotations. A test builds a checked wrapper
and injects the `TYPE_CHECKING` names into the module globals for the duration
of the test, so nothing leaks into other tests:

```python
@pytest.fixture
def checked(monkeypatch):
    import tengri.observation.linear_marginal as lm

    names = {"Array": jax.Array | np.ndarray, "Float": jaxtyping.Float, "Shaped": jaxtyping.Shaped}
    for name, value in names.items():
        monkeypatch.setitem(lm.__dict__, name, value)
    return jaxtyping.jaxtyped(typechecker=beartype.beartype)(lm.marginalize_linear_nuisance)
```

Then assert both directions: the checked wrapper agrees with the unchecked
function on valid inputs (including under `jax.jit` and `jax.vmap`), and each
wrong shape raises `jaxtyping.TypeCheckError`. See
`tests/contract/test_linear_marginal_shapes.py` for the working example. One
test blocks `jaxtyping` in a subprocess (`sys.modules["jaxtyping"] = None`) and
confirms the module still imports.

This is not a runtime guard — production calls never pay for the checks — and not
a replacement for the physics contract tests, which check values, not shapes.

# SPDX-License-Identifier: BSD-3-Clause
"""Unit tests for the host-table use guard (tools/check_host_tables.py).

Guards the detector's two failure modes:

1. False negatives: a module-scope table used bare inside a function (operand,
   subscript, argument to a jnp function, a derived table, a table bound by a
   tuple-unpacking loader) must be flagged.
2. False positives: ``device_table(T)``, ``np.asarray(T)``, ``len(T)``,
   ``T.shape``, a default-argument value, and module-scope arithmetic must not.

And the live tree: zero violations, with a census large enough to mean it.
"""

import importlib.util
from pathlib import Path

import pytest

_TOOL = Path(__file__).resolve().parents[2] / "tools" / "check_host_tables.py"
_spec = importlib.util.spec_from_file_location("check_host_tables", _TOOL)
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)

pytestmark = pytest.mark.unit

_MODULE = """
import numpy as np
import jax.numpy as jnp
from tengri.utils.host_array import device_table, host_array

_LAM = host_array([0.1, 0.2, 0.3])
_A = host_array([[1.0, 2.0], [3.0, 4.0]])
_COL = _A[:, 0]                      # derived at module scope: fine
_RATIO = _LAM * 2.0                  # module-scope arithmetic: fine
_W, _F = (host_array(x) for x in (np.ones(3), np.ones(3)))

def bad_operand(x):
    return x[..., None] / _LAM

def bad_subscript(x):
    return _A[:, 0:1] * x

def bad_jnp_arg(x):
    return jnp.interp(x, _LAM, _RATIO)

def bad_derived(x):
    return _COL + x

def bad_loader_bound(x):
    return jnp.sum(_W) + x

def good_device(x):
    return x[..., None] / device_table(_LAM)

def good_host(x):
    n = len(_LAM)
    edges = np.asarray(_A[:, 0])
    return n, edges, _LAM.shape

def good_default(edges=_LAM):
    return np.asarray(edges)
"""


def _verdicts(tmp_path):
    p = tmp_path / "mod.py"
    p.write_text(_MODULE)
    return {(line, name): verdict for _, line, name, verdict in mod.scan([p])}


def test_bare_uses_are_violations(tmp_path):
    v = _verdicts(tmp_path)
    bad = {name: verdict for (_, name), verdict in v.items() if verdict.startswith("VIOLATION")}
    assert set(bad) == {"_LAM", "_A", "_RATIO", "_COL", "_W"}, bad


def test_stated_uses_are_not_violations(tmp_path):
    v = _verdicts(tmp_path)
    stated = {verdict for (_, name), verdict in v.items() if not verdict.startswith("VIOLATION")}
    assert "device: device_table" in stated
    assert "host: np.*" in stated
    assert "host: len()" in stated
    assert "host: .shape" in stated
    assert "host: default value" in stated


def test_violation_count_matches_the_bad_functions(tmp_path):
    v = _verdicts(tmp_path)
    n_bad = sum(1 for verdict in v.values() if verdict.startswith("VIOLATION"))
    # bad_operand(1) + bad_subscript(1) + bad_jnp_arg(2) + bad_derived(1) + bad_loader_bound(1)
    assert n_bad == 6, v


_IMPORTING_MODULE = """
import jax.numpy as jnp
from tables import _LAM as _WAVE, SCALAR
from tengri.utils.host_array import device_table

_TWICE = _WAVE * 2.0

def bad_imported(x):
    return x * _WAVE

def bad_derived_from_import(x):
    return x * _TWICE

def good_imported(x):
    return x * device_table(_WAVE) * SCALAR
"""


def test_a_table_is_followed_through_imports(tmp_path):
    """The second module gets the table from a re-export, under another name."""
    sources = {
        "origin": "from tengri.utils.host_array import host_array\n_LAM = host_array([1.0])\n",
        "tables": "from origin import _LAM\nSCALAR = 2.0\n",
        "user": _IMPORTING_MODULE,
    }
    paths = [tmp_path / f"{name}.py" for name in sources]
    for path, text in zip(paths, sources.values(), strict=True):
        path.write_text(text)
    rows = mod.scan(paths)
    bad = sorted(name for _, _, name, verdict in rows if verdict.startswith("VIOLATION"))
    assert bad == ["_TWICE", "_WAVE"], rows
    assert not any(name == "SCALAR" for _, _, name, _ in rows)


def test_the_live_tree_has_no_violations_and_a_real_census():
    rows = mod.scan(sorted(mod.SRC.rglob("*.py")))
    bad = [r for r in rows if r[3].startswith("VIOLATION")]
    assert not bad, "\n".join(f"{p}:{ln}: {n} {v}" for p, ln, n, v in bad)
    # Non-vacuity: the guard measured something. 122 uses at the time of writing.
    assert len(rows) > 80, f"census found only {len(rows)} table uses; it has gone blind"
    library = mod.scan_library_conversions(sorted(mod.LIBRARY_DIR.rglob("*.py")))
    assert not library, "\n".join(f"{p}:{ln}: {n}" for p, ln, n, _ in library)


_LIBRARY_MODULE = """
import jax.numpy as jnp
from tengri.utils.host_array import device_table

def bad_field(grid):
    return jnp.asarray(grid.template)

def bad_scaled(grid, dtype):
    return jnp.asarray(float32_safe_template(grid.template, dtype))

def bad_axes(grid):
    return tuple(jnp.asarray(axis) for axis in grid.axes)

def bad_indexed(grid):
    return jnp.asarray(grid.axes[0])

def fine_expression(x, norm):
    return jnp.asarray(x / norm)

def fine_call(f, axis):
    return jnp.asarray(f(axis=axis))

def fine_int(axis):
    return jnp.asarray(axis)

def fine_other_loop(axes):
    return tuple(jnp.asarray(axis) for axis in axes)

def good_device(grid):
    return device_table(grid.template)

def good_stated_dtype(grid):
    return jnp.asarray(grid.template, dtype=jnp.float32)
"""


def test_cached_loader_bare_conversion_is_flagged(tmp_path):
    path = tmp_path / "mod.py"
    path.write_text(
        """import jax.numpy as jnp
from functools import lru_cache
@lru_cache
def load(): return object()
def f():
    t = load()
    return jnp.asarray(t.wave)
"""
    )
    rows = mod.scan_cached_loader_uses([path])
    assert len(rows) == 1
    assert rows[0][3] == "VIOLATION: bare cached-loader read"


def test_cached_loader_dtype_and_device_table_are_accepted(tmp_path):
    path = tmp_path / "mod.py"
    path.write_text(
        """import jax.numpy as jnp
from functools import lru_cache
@lru_cache
def load(): return object()
def f():
    t = load()
    a = jnp.asarray(t.wave, dtype=jnp.float32)
    return device_table(t.wave)
"""
    )
    assert mod.scan_cached_loader_uses([path]) == []


def test_cached_loader_name_crosses_modules(tmp_path):
    a, b = tmp_path / "a.py", tmp_path / "b.py"
    a.write_text(
        """import functools\n@functools.lru_cache(maxsize=None)\ndef load(): return object()\n"""
    )
    b.write_text(
        """import jax.numpy as jnp\ndef f():\n    t = load()\n    return jnp.asarray(t.wave)\n"""
    )
    assert len(mod.scan_cached_loader_uses([a, b])) == 1


def test_direct_cached_loader_conversion_is_flagged(tmp_path):
    path = tmp_path / "mod.py"
    path.write_text(
        """import jax.numpy as jnp
from functools import lru_cache
@lru_cache
def load(): return object()
def f(): return jnp.asarray(load().wave)
"""
    )
    assert len(mod.scan_cached_loader_uses([path])) == 1


_LOADER_MODULE = """
import numpy as np
import jax.numpy as jnp
from functools import lru_cache
from tengri.utils.host_array import host_array, device_table

_LAM = host_array([0.1, 0.2, 0.3])


@lru_cache
def load_spectrum():
    return object()


def stated_use(x):
    return len(_LAM) + device_table(_LAM).shape[0] * x


def bare_cached_read(x):
    spec = load_spectrum()
    return jnp.asarray(spec.wave) + x
"""


_ARITH_HEADER = """import jax.numpy as jnp
from functools import lru_cache
@lru_cache
def load(): return object()
def f():
%s
"""


@pytest.mark.parametrize(
    "body",
    [
        "    _ = jnp.zeros(1)\n    return scale * load().field",
        "    _ = jnp.zeros(1)\n    t = load()\n    return t.field * scale",
        '    _ = jnp.zeros(1)\n    t = load()\n    return t["k"] + scale',
        "    _ = jnp.zeros(1)\n    t = load()\n    return scale / t.field",
        "    x = np.ones(3)\n    x = jnp.ones(3)\n    t = load()\n    return t.field * x",
    ],
)
def test_cached_loader_arithmetic_is_flagged(tmp_path, body):
    path = tmp_path / "mod.py"
    path.write_text(_ARITH_HEADER % body)
    rows = mod.scan_cached_loader_uses([path])
    assert len(rows) == 1, rows
    assert "bare cached-loader arithmetic" in rows[0][3]


@pytest.mark.parametrize(
    "body",
    [
        "    _ = jnp.zeros(1)\n    t = load()\n    return scale * device_table(t.field)",
        "    _ = jnp.zeros(1)\n    t = load()\n    return t.field * 2.0",
        "    _ = jnp.zeros(1)\n    t = load()\n    return np.log10(t.field) - t.other",
        "    _ = jnp.zeros(1)\n    y = np.ones(3) + 1.0\n    t = load()\n    return t.field * y",
    ],
)
def test_cached_loader_host_arithmetic_is_accepted(tmp_path, body):
    path = tmp_path / "mod.py"
    head = "import numpy as np\nimport jax.numpy as jnp\nfrom functools import lru_cache\n"
    head += "from tengri.utils.host_array import device_table\n"
    head += "@lru_cache\ndef load(): return object()\n"
    path.write_text(head + "def f():\n" + body + "\n")
    assert mod.scan_cached_loader_uses([path]) == []


def test_cached_loader_arithmetic_outside_jax_function_is_accepted(tmp_path):
    path = tmp_path / "mod.py"
    path.write_text(
        "from functools import lru_cache\n"
        "@lru_cache\ndef load(): return object()\n"
        "def f(scale):\n    t = load()\n    return t.field * scale\n"
    )
    assert mod.scan_cached_loader_uses([path]) == []


def test_main_rejects_bare_cached_loader_arithmetic(tmp_path):
    tree = tmp_path / "pkg"
    tree.mkdir()
    (tree / "mod.py").write_text(
        """import numpy as np
import jax.numpy as jnp
from functools import lru_cache
from tengri.utils.host_array import host_array

_LAM = host_array([0.1, 0.2, 0.3])

@lru_cache
def load_spectrum():
    return object()

def stated_use(x):
    return len(_LAM) + x

def bare_cached_arithmetic(x):
    spec = load_spectrum()
    return spec.wave * jnp.asarray(x)
"""
    )
    rc = mod.main(["--root", str(tree)])
    assert rc != 0


def test_main_rejects_bare_cached_loader_read(tmp_path):
    tree = tmp_path / "pkg"
    tree.mkdir()
    (tree / "mod.py").write_text(_LOADER_MODULE)
    rc = mod.main(["--root", str(tree)])
    assert rc != 0


def test_library_conversions_without_a_stated_dtype_are_flagged(tmp_path):
    path = tmp_path / "agn_module.py"
    path.write_text(_LIBRARY_MODULE)
    rows = mod.scan_library_conversions([path])
    flagged = sorted(line for _, line, _, _ in rows)
    source_lines = _LIBRARY_MODULE.splitlines()
    for line in flagged:
        assert "bad_" in "\n".join(source_lines[max(0, line - 3) : line])
    assert len(flagged) == 4  # bad_field, bad_scaled, bad_axes, bad_indexed

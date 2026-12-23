# SPDX-License-Identifier: BSD-3-Clause
"""Contract tests for ``tools/check_dtype_branches.py``.

The ratchet keeps precision branches in ``src/tengri`` -- code that takes a different
path in float32 than in float64 -- from growing silently. A checker that passes on
everything reads exactly like a clean tree, so these tests feed the guard planted
sources on a ``tmp_path`` tree, never the real ``src``, and check that each hazard
it must see is a site and each hazard it must not see is not.
"""

import importlib.util
import pathlib

import pytest

pytestmark = pytest.mark.contract

_REPO = pathlib.Path(__file__).resolve().parents[2]
_TOOL = _REPO / "tools" / "check_dtype_branches.py"


def _load():
    spec = importlib.util.spec_from_file_location("_check_dtype_branches", _TOOL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


GUARD = _load()


def _tree(root: pathlib.Path, source: str, name: str = "mod.py") -> pathlib.Path:
    """Write *source* as ``src/tengri/<name>`` under *root* and return *root*."""
    pkg = root / "src" / "tengri"
    pkg.mkdir(parents=True, exist_ok=True)
    (pkg / name).write_text(source, encoding="utf-8")
    return root


def _sites(root: pathlib.Path) -> list[tuple[str, str, int]]:
    """The guard's view of *root*: ``(path, qualname, lineno)`` for each site."""
    return [
        (rel, qualname, lineno)
        for (rel, qualname), lines in GUARD._measure(root).items()
        for lineno in lines
    ]


# --------------------------------------------------------------------------
# (a) What counts as a site.
# --------------------------------------------------------------------------

_IF32_SITES = {
    "direct_call": ("def f(wave):\n    return is_float32_arithmetic(wave)\n"),
    "import_alias": (
        "from tengri.utils.scale import is_float32_arithmetic as f32\n"
        "\n"
        "\n"
        "def f(wave):\n"
        "    return f32(wave)\n"
    ),
    "assignment_alias": (
        "from tengri.utils.scale import is_float32_arithmetic\n"
        "f32 = is_float32_arithmetic\n"
        "\n"
        "\n"
        "def f(wave):\n"
        "    return f32(wave)\n"
    ),
    "module_attribute_call": (
        "import tengri.utils.scale\n"
        "\n"
        "\n"
        "def f(wave):\n"
        "    return tengri.utils.scale.is_float32_arithmetic(wave)\n"
    ),
    "bare_reference_bound": (
        "from tengri.utils.scale import is_float32_arithmetic\n"
        "\n"
        "\n"
        "def f():\n"
        "    return is_float32_arithmetic\n"
    ),
}

_CMP_SITES = {
    "dtype_eq_jnp_float32": "def f(x):\n    return x.dtype == jnp.float32\n",
    "dtype_ne_np_float64": "def f(x):\n    return x.dtype != np.float64\n",
    "itemsize": "def f(dt):\n    return 1.0 if np.dtype(dt).itemsize >= 8 else 2.0\n",
    "string_precision": "def f(dt):\n    return dt == 'float32'\n",
    "dtype_call_precision": (
        "import numpy as np\n"
        "\n"
        "\n"
        "def f(dt):\n"
        "    return dt not in (np.dtype('float32'), np.dtype('float64'))\n"
    ),
    "result_type_call": (
        "import jax.numpy as jnp\n"
        "\n"
        "\n"
        "def f(grid):\n"
        "    return jnp.result_type(grid) == jnp.float32\n"
    ),
}

_X64_SITES = {
    "attribute_read": "import jax\ndef f():\n    return jax.config.jax_enable_x64\n",
    "read_call": "import jax\ndef f():\n    return jax.config.read('jax_enable_x64')\n",
    "aliased_read": "import jax as _jax\ndef f():\n    return _jax.config.jax_enable_x64\n",
}

_NOT_SITES = {
    "docstring_mention": (
        "def f():\n"
        "    '''Return x.dtype == jnp.float32, or is_float32_arithmetic(wave),\n"
        "    when jax.config.jax_enable_x64 is False.'''\n"
        "    return 1\n"
    ),
    "comment_mention": (
        "def f():\n    # x.dtype == jnp.float32 takes the short path;\n"
        "    # is_float32_arithmetic reads jax.config.jax_enable_x64\n    return 1\n"
    ),
    "config_update": (
        "import jax\ndef f():\n    jax.config.update('jax_enable_x64', True)\n    return 1\n"
    ),
    "astype": "def f(x):\n    return x.astype(jnp.float32)\n",
    "plain_import_only": (
        "from tengri.utils.scale import is_float32_arithmetic\ndef f(wave):\n    return wave\n"
    ),
}


@pytest.mark.parametrize("name", sorted(_IF32_SITES))
def test_is_float32_arithmetic_use_is_a_site(tmp_path, name):
    root = _tree(tmp_path, _IF32_SITES[name])
    sites = _sites(root)
    assert len(sites) == 1, f"{name}: expected one site, got {sites}"
    assert sites[0][1] == "f"


@pytest.mark.parametrize("name", sorted(_CMP_SITES))
def test_dtype_precision_comparison_is_a_site(tmp_path, name):
    root = _tree(tmp_path, _CMP_SITES[name])
    sites = _sites(root)
    assert len(sites) == 1, f"{name}: expected one site, got {sites}"
    assert sites[0][1] == "f"


@pytest.mark.parametrize("name", sorted(_X64_SITES))
def test_x64_flag_read_is_a_site(tmp_path, name):
    root = _tree(tmp_path, _X64_SITES[name])
    sites = _sites(root)
    assert len(sites) == 1, f"{name}: expected one site, got {sites}"
    assert sites[0][1] == "f"


@pytest.mark.parametrize("name", sorted(_NOT_SITES))
def test_docstring_update_or_cast_is_not_a_site(tmp_path, name):
    root = _tree(tmp_path, _NOT_SITES[name])
    assert _sites(root) == [], f"{name}: should not be a site"


def test_bound_name_then_used_still_counts_where_used(tmp_path):
    source = "def f(x):\n    flag = x.dtype == jnp.float32\n    return flag\n"
    root = _tree(tmp_path, source)
    assert [(qual, line) for _, qual, line in _sites(root)] == [("f", 2)]


def test_qualname_names_the_enclosing_class_and_function(tmp_path):
    source = (
        "class C:\n"
        "    def m(self):\n"
        "        def inner(x):\n"
        "            return x.dtype == jnp.float32\n"
    )
    root = _tree(tmp_path, source)
    assert [(rel, qual) for rel, qual, _ in _sites(root)] == [("src/tengri/mod.py", "C.m.inner")]


def test_module_level_site_is_keyed_as_module(tmp_path):
    root = _tree(tmp_path, "FLAG = jnp.result_type(float) == jnp.float32\n")
    assert [qual for _, qual, _ in _sites(root)] == ["<module>"]


# --------------------------------------------------------------------------
# (b)-(d) The ratchet: unlisted fails, stale fails, a shrink passes only after a rewrite.
# --------------------------------------------------------------------------

_ONE_SITE = "def f(x):\n    return x.dtype == jnp.float32\n"
_TWO_SITES = _ONE_SITE + "\ndef h(x):\n    return x.dtype != np.float64\n"


def test_unlisted_site_fails_with_location_and_hint(tmp_path, capsys):
    root = _tree(tmp_path, "def f():\n    return 1\n")
    assert GUARD.main(["--write-baseline"], repo=root) == 0
    _tree(root, _ONE_SITE)
    assert GUARD.main([], repo=root) == 1
    err = capsys.readouterr().err
    assert "src/tengri/mod.py:2" in err, err
    assert "write one path that works in both precisions" in err


def test_stale_entry_fails_and_names_the_rewrite(tmp_path, capsys):
    root = _tree(tmp_path, _ONE_SITE)
    assert GUARD.main(["--write-baseline"], repo=root) == 0
    _tree(root, "def f():\n    return 1\n")
    assert GUARD.main([], repo=root) == 1
    err = capsys.readouterr().err
    assert "stale: src/tengri/mod.py f" in err
    assert "--write-baseline" in err


def test_lowered_count_is_stale(tmp_path, capsys):
    two = "def f(x):\n    return x.dtype == jnp.float32 or x.dtype != np.float64\n"
    root = _tree(tmp_path, two)
    assert GUARD.main(["--write-baseline"], repo=root) == 0
    _tree(root, "def f(x):\n    return x.dtype == jnp.float32\n")
    assert GUARD.main([], repo=root) == 1
    assert "stale: src/tengri/mod.py f has 1 site(s), baseline says 2" in capsys.readouterr().err


def test_shrink_passes_only_after_write_baseline(tmp_path):
    root = _tree(tmp_path, _TWO_SITES)
    assert GUARD.main(["--write-baseline"], repo=root) == 0
    _tree(root, _ONE_SITE)
    assert GUARD.main([], repo=root) == 1, "a shrink must fail as stale until recorded"
    assert GUARD.main(["--write-baseline"], repo=root) == 0
    assert GUARD.main([], repo=root) == 0


def test_write_baseline_refuses_to_grow(tmp_path):
    root = _tree(tmp_path, _ONE_SITE)
    assert GUARD.main(["--write-baseline"], repo=root) == 0
    baseline = root / "tools" / "dtype_branches_baseline.txt"
    before = baseline.read_text(encoding="utf-8")
    _tree(root, _TWO_SITES)
    assert GUARD.main(["--write-baseline"], repo=root) == 1
    assert baseline.read_text(encoding="utf-8") == before


def test_write_baseline_is_deterministic_and_keeps_ledger(tmp_path):
    root = _tree(tmp_path, _TWO_SITES)
    assert GUARD.main(["--write-baseline"], repo=root) == 0
    baseline = root / "tools" / "dtype_branches_baseline.txt"
    text = baseline.read_text(encoding="utf-8")
    baseline.write_text(text + "# 2 -> 1: unified the h() path\n", encoding="utf-8")
    _tree(root, _ONE_SITE)
    assert GUARD.main(["--write-baseline"], repo=root) == 0
    rewritten = baseline.read_text(encoding="utf-8")
    assert "# 2 -> 1: unified the h() path" in rewritten
    assert GUARD.main(["--write-baseline"], repo=root) == 0
    assert baseline.read_text(encoding="utf-8") == rewritten


def test_excluded_site_is_left_out_of_the_counts(tmp_path, monkeypatch, capsys):
    root = _tree(tmp_path, _TWO_SITES)
    monkeypatch.setattr(GUARD, "EXCLUDED", {("src/tengri/mod.py", "f"): "cache key"})
    assert GUARD.main(["--write-baseline"], repo=root) == 0
    body = (root / "tools" / "dtype_branches_baseline.txt").read_text(encoding="utf-8")
    assert "mod.py\th\t1" in body
    assert "mod.py\tf\t" not in body


def test_exclusion_without_a_site_is_stale(tmp_path, monkeypatch):
    root = _tree(tmp_path, _ONE_SITE)
    monkeypatch.setattr(
        GUARD,
        "EXCLUDED",
        {("src/tengri/mod.py", "f"): "used", ("src/tengri/mod.py", "gone"): "unused"},
    )
    stale = GUARD._stale_exclusions(GUARD._measure(root))
    assert len(stale) == 1
    assert "gone" in stale[0]


# --------------------------------------------------------------------------
# The live tree is clean against its committed baseline.
# --------------------------------------------------------------------------


def test_live_tree_matches_committed_baseline():
    assert GUARD.main([], repo=_REPO) == 0

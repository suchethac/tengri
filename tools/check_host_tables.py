#!/usr/bin/env python
# SPDX-License-Identifier: BSD-3-Clause
"""CI guard: a module-scope host table reaches JAX only through ``device_table``.

``src/tengri`` keeps its numeric tables (attenuation-law coefficients, IGM
absorber tables, line wavelength lists, ...) as plain numpy arrays at module
scope, built with ``tengri.utils.host_array.host_array``. That is the fix for
#2271: a ``jnp`` array at module scope is a device buffer allocated at import,
so its dtype is fixed by the x64 state at import time, and a backend with no
float64 (jax-mps) cannot even import the package.

A plain numpy table is only half of the fix. JAX (0.11 and 0.12.1) memoizes a numpy object's
device conversion **by object identity, with the dtype of its first
conversion**: the same module-level array reused across traces under a
different x64 state comes back with the old dtype. Loudly when it meets a
tracer in an operator (``MLIRError: Verification failed`` at
``broadcast_in_dim``, measured on the AGN seam of the precision tree), and
**silently** from ``jnp.take`` / indexing (float64 returned under
``jax.enable_x64(False)``). An explicit dtype at the conversion breaks the
memo, and no array-like wrapper can supply it implicitly: JAX refuses
``__jax_array__`` for jit arguments.

So every use of a table inside a function body must state its intent::

    device_table(_SMC_LAM)  # device copy in this trace's dtype
    np.asarray(_WAVE_REST)  # host-side numpy, stated
    len(_LINE_WAVES), _TABLE.shape  # host metadata

and a bare ``_SMC_LAM`` in an expression, a subscript ``_A_LAF[:, 0:1]``, or
an argument ``jnp.interp(z, _NODES, _VALUES)`` is a violation. A table
imported from another module is the same object, so the rule follows it there. Module scope
itself is unconstrained (deriving one table from another there is host
arithmetic). Static, because the hazard depends on the *history of the
process*, which no single test observes: the runtime half lives in
``tests/regression/precision/test_no_float64_constants_under_f32.py``.

Usage::

    python tools/check_host_tables.py            # exit 1 on any violation
    python tools/check_host_tables.py --list     # every table use with its verdict
"""

from __future__ import annotations

import argparse
import ast
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src" / "tengri"
HOST_CALLS = {"len", "float", "int", "tuple", "list", "device_table", "host_array"}
HOST_ATTRS = {"shape", "size", "dtype", "ndim"}
#: Names that hold a cached template library (a numpy-backed bundle) in the AGN modules.
LIBRARY_NAMES = {"grid", "aniso", "templates", "template", "library", "bundle", "table"}
LIBRARY_DIR = SRC / "components" / "agn"


def _table_names(tree: ast.Module, imported: Iterable[str] = ()) -> set[str]:
    """Module-scope names bound to host_array(...) or derived from one at module scope.

    ``imported`` are the names the module imports from another module's tables.
    """
    names: set[str] = set(imported)

    def bound_by_host_array(value: ast.AST) -> bool:
        return "host_array" in ast.dump(value)

    for node in tree.body:
        stmts = [node] + (node.body if isinstance(node, ast.Try) else [])
        for stmt in stmts:
            if not isinstance(stmt, ast.Assign):
                continue
            targets: list[ast.AST] = []
            for t in stmt.targets:
                targets.extend(t.elts if isinstance(t, ast.Tuple) else [t])
            derived = isinstance(stmt.value, (ast.Subscript, ast.BinOp)) and any(
                isinstance(n, ast.Name) and n.id in names for n in ast.walk(stmt.value)
            )
            if bound_by_host_array(stmt.value) or derived:
                names.update(t.id for t in targets if isinstance(t, ast.Name))
    return names


def _module_name(path: Path) -> str:
    """Dotted import name of a file under ``src`` (the bare stem for a file elsewhere)."""
    try:
        parts = path.relative_to(SRC.parent).with_suffix("").parts
    except ValueError:
        parts = (path.stem,)
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def _tables_by_module(trees: dict[Path, ast.Module]) -> dict[Path, set[str]]:
    """Table names visible in each file: its own and those it imports, re-exports included."""
    modules = {_module_name(path): path for path in trees}
    imports = {
        path: [
            (modules[node.module], alias.name, alias.asname or alias.name)
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module in modules
            for alias in node.names
        ]
        for path, tree in trees.items()
    }
    tables = {path: _table_names(tree) for path, tree in trees.items()}
    while True:
        found = {
            path: _table_names(
                tree, {local for source, name, local in imports[path] if name in tables[source]}
            )
            for path, tree in trees.items()
        }
        if found == tables:
            return tables
        tables = found


def _verdict(parents: dict[ast.AST, ast.AST], node: ast.Name) -> str:
    child: ast.AST = node
    p = parents.get(node)
    while isinstance(p, ast.Subscript) and p.value is child:
        child, p = p, parents.get(p)
    if isinstance(p, ast.Call) and child in p.args:
        f = p.func
        if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id == "np":
            return "host: np.*"
        if isinstance(f, ast.Name) and f.id == "device_table":
            return "device: device_table"
        if isinstance(f, ast.Name) and f.id in HOST_CALLS:
            return f"host: {f.id}()"
        callee = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "?")
        return f"VIOLATION: bare argument to {callee}()"
    if isinstance(p, ast.Attribute) and p.attr in HOST_ATTRS:
        return f"host: .{p.attr}"
    if isinstance(p, ast.arguments):
        return "host: default value"
    if isinstance(p, ast.Subscript):
        return "VIOLATION: bare subscript"
    return f"VIOLATION: bare in {type(p).__name__}"


def _display_path(path: Path) -> Path:
    """Path relative to the repo when printable, else the path itself (e.g. a tmp tree)."""
    try:
        return path.relative_to(REPO)
    except ValueError:
        return path


def scan(paths: Iterable[Path]) -> list[tuple[Path, int, str, str]]:
    """Every use of a table inside a function body, with its verdict."""
    rows: list[tuple[Path, int, str, str]] = []
    trees = {path: ast.parse(path.read_text(), filename=str(path)) for path in paths}
    tables = _tables_by_module(trees)
    for path, tree in trees.items():
        names = tables[path]
        if not names:
            continue
        parents: dict[ast.AST, ast.AST] = {}
        for node in ast.walk(tree):
            for child in ast.iter_child_nodes(node):
                parents[child] = node
        in_func: set[ast.AST] = set()
        for fn in ast.walk(tree):
            if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                in_func.update(ast.walk(fn))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Name)
                and node.id in names
                and isinstance(node.ctx, ast.Load)
                and node in in_func
            ):
                rows.append((path, node.lineno, node.id, _verdict(parents, node)))
    return rows


def _is_library_read(arg: ast.AST, loop_names: frozenset[str] = frozenset()) -> bool:
    """True when ``arg`` is a field of a template library, a subscript of one, or its
    scale-safe copy; ``loop_names`` are comprehension variables iterating over such fields."""
    if isinstance(arg, ast.Subscript):
        return _is_library_read(arg.value, loop_names)
    if isinstance(arg, ast.Attribute):
        return isinstance(arg.value, ast.Name) and arg.value.id in LIBRARY_NAMES
    if isinstance(arg, ast.Name):
        return arg.id in loop_names
    return isinstance(arg, ast.Call) and getattr(arg.func, "id", "") == "float32_safe_template"


def _loop_names(tree: ast.AST) -> dict[ast.AST, frozenset[str]]:
    """For each comprehension, the variables it binds from a library field."""
    out: dict[ast.AST, frozenset[str]] = {}
    for comp in ast.walk(tree):
        if isinstance(comp, (ast.ListComp, ast.SetComp, ast.GeneratorExp)):
            out[comp] = frozenset(
                g.target.id
                for g in comp.generators
                if isinstance(g.target, ast.Name) and _is_library_read(g.iter)
            )
    return out


def scan_library_conversions(paths: Iterable[Path]) -> list[tuple[Path, int, str, str]]:
    """Bare ``jnp.asarray(library.field)`` conversions in the AGN modules.

    A cached library holds numpy arrays, so a conversion without a stated dtype takes the
    dtype of the first conversion anywhere in the process (see the module docstring). The
    dtype must be stated: ``device_table(library.field)`` or ``jnp.asarray(x, dtype=...)``.
    """
    rows: list[tuple[Path, int, str, str]] = []
    for path in paths:
        tree = ast.parse(path.read_text(), filename=str(path))
        loops = _loop_names(tree)
        inside: dict[ast.AST, frozenset[str]] = {}
        for comp, names in loops.items():
            for child in ast.walk(comp):
                inside[child] = names
        for node in ast.walk(tree):
            if not (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in {"asarray", "array"}
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "jnp"
                and len(node.args) == 1
                and not node.keywords
            ):
                continue
            if _is_library_read(node.args[0], inside.get(node, frozenset())):
                rows.append(
                    (path, node.lineno, ast.unparse(node)[:60], "VIOLATION: bare library read")
                )
    return rows


def scan_cached_loader_uses(paths: Iterable[Path]) -> list[tuple[Path, int, str, str]]:
    """Find dtype-unspecified JAX conversions of values from cached loaders."""
    files = [(path, ast.parse(path.read_text(), filename=str(path))) for path in paths]
    cached: set[str] = set()
    for _, tree in files:
        for fn in ast.walk(tree):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for dec in fn.decorator_list:
                target = dec.func if isinstance(dec, ast.Call) else dec
                name = (
                    target.attr if isinstance(target, ast.Attribute) else getattr(target, "id", "")
                )
                if name in {"lru_cache", "cache"}:
                    cached.add(fn.name)

    def loader_call(node: ast.AST) -> bool:
        if not isinstance(node, ast.Call):
            return False
        name = (
            node.func.attr
            if isinstance(node.func, ast.Attribute)
            else getattr(node.func, "id", "")
        )
        return name in cached

    def cached_read(node: ast.AST, names: set[str]) -> bool:
        if isinstance(node, ast.Name):
            return node.id in names
        if isinstance(node, ast.Attribute):
            return cached_read(node.value, names) or loader_call(node.value)
        if isinstance(node, ast.Subscript):
            return cached_read(node.value, names)
        return loader_call(node)

    host_calls = {"len", "float", "int", "tuple", "list", "abs", "host_array"}
    arithmetic = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.MatMult)

    def touches_jax(fn: ast.AST) -> bool:
        """True when the function body names jax, jnp or device_table."""
        return any(
            isinstance(node, ast.Name) and node.id in {"jax", "jnp", "device_table"}
            for node in ast.walk(fn)
        )

    def host_only(node: ast.AST, names: set[str], host_names: set[str] = frozenset()) -> bool:
        """True for a value computed without JAX: loader output, a literal, a numpy or
        host call, a host metadata attribute (``.shape``, ...), or arithmetic on
        those alone."""
        if isinstance(node, ast.Constant):
            return True
        if isinstance(node, ast.Name):
            return node.id in host_names or cached_read(node, names)
        if cached_read(node, names):
            return True
        if isinstance(node, ast.Attribute):
            return node.attr in HOST_ATTRS
        if isinstance(node, ast.Call):
            f = node.func
            if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name):
                return f.value.id == "np"
            return isinstance(f, ast.Name) and f.id in host_calls
        if isinstance(node, ast.UnaryOp):
            return host_only(node.operand, names, host_names)
        if isinstance(node, ast.BinOp):
            return host_only(node.left, names, host_names) and host_only(
                node.right, names, host_names
            )
        if isinstance(node, ast.Subscript):
            return host_only(node.value, names, host_names)
        if isinstance(node, (ast.Tuple, ast.List)):
            return all(host_only(e, names, host_names) for e in node.elts)
        return False

    def host_names_in(body: list[ast.stmt], names: set[str]) -> set[str]:
        """Local names whose every binding in the function is host-only."""
        bindings: dict[str, list[ast.AST]] = {}
        for stmt in body:
            for node in ast.walk(stmt):
                if isinstance(node, ast.Assign):
                    targets = node.targets
                elif isinstance(node, (ast.AnnAssign, ast.AugAssign)) and node.value is not None:
                    targets = [node.target]
                else:
                    continue
                for target in targets:
                    for t in ast.walk(target):
                        if isinstance(t, ast.Name) and isinstance(t.ctx, ast.Store):
                            bindings.setdefault(t.id, []).append(node.value)
        host_names: set[str] = set()
        while True:
            found = {
                name
                for name, values in bindings.items()
                if all(host_only(value, names, host_names) for value in values)
            }
            if found <= host_names:
                return host_names
            host_names |= found

    def in_host_call(node: ast.AST, parents: dict[ast.AST, ast.AST]) -> bool:
        """True when an arithmetic expression is enclosed in a host call or device_table."""
        child = node
        p = parents.get(node)
        while isinstance(p, (ast.BinOp, ast.UnaryOp)):
            child, p = p, parents.get(p)
        if not isinstance(p, ast.Call) or child not in p.args:
            return False
        f = p.func
        if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name):
            return f.value.id == "np"
        return isinstance(f, ast.Name) and (f.id in host_calls or f.id == "device_table")

    rows: list[tuple[Path, int, str, str]] = []
    for path, tree in files:
        for fn in ast.walk(tree):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                continue
            if not touches_jax(fn):
                continue
            body = (
                fn.body if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)) else [fn.body]
            )
            names = set()
            for stmt in body:
                for node in ast.walk(stmt):
                    if isinstance(node, ast.Assign) and loader_call(node.value):
                        targets = node.targets
                    elif isinstance(node, ast.AnnAssign) and loader_call(node.value):
                        targets = [node.target]
                    else:
                        continue
                    names.update(
                        t.id
                        for target in targets
                        for t in ast.walk(target)
                        if isinstance(t, ast.Name)
                    )
            host_names = host_names_in(body, names)
            parents: dict[ast.AST, ast.AST] = {}
            for node in ast.walk(fn):
                for child in ast.iter_child_nodes(node):
                    parents[child] = node
            for node in ast.walk(fn):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "jnp"
                    and node.func.attr in {"array", "asarray"}
                    and len(node.args) == 1
                    and not any(k.arg == "dtype" for k in node.keywords)
                    and cached_read(node.args[0], names)
                ):
                    rows.append(
                        (
                            path,
                            node.lineno,
                            ast.unparse(node)[:60],
                            "VIOLATION: bare cached-loader read",
                        )
                    )
                if (
                    isinstance(node, ast.BinOp)
                    and isinstance(node.op, arithmetic)
                    and not in_host_call(node, parents)
                ):
                    left, right = node.left, node.right
                    if (cached_read(left, names) and not host_only(right, names, host_names)) or (
                        cached_read(right, names) and not host_only(left, names, host_names)
                    ):
                        rows.append(
                            (
                                path,
                                node.lineno,
                                ast.unparse(node)[:60],
                                "VIOLATION: bare cached-loader arithmetic",
                            )
                        )
    return rows


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--list", action="store_true", help="print every table use with its verdict"
    )
    parser.add_argument(
        "--root", type=Path, default=SRC, help="package tree to scan (default: src/tengri)"
    )
    args = parser.parse_args(argv)
    root = args.root
    rows = scan(sorted(root.rglob("*.py")))
    library_rows = scan_library_conversions(sorted(LIBRARY_DIR.rglob("*.py")))
    loader_rows = scan_cached_loader_uses(sorted(root.rglob("*.py")))
    if args.list:
        for path, line, name, verdict in rows + library_rows + loader_rows:
            print(f"{_display_path(path)}:{line}: {name:<30} {verdict}")
        print(f"{len(rows)} table uses inside function bodies")
        return 0
    bad = [r for r in rows if r[3].startswith("VIOLATION")] + library_rows + loader_rows
    if not rows:
        print("check_host_tables: no host tables found under src/tengri (the census is empty)")
        return 1
    if not bad:
        print(
            f"check_host_tables: {len(rows)} table uses, all stated (device_table / np.* / host)"
        )
        return 0
    print(f"check_host_tables: {len(bad)} table use(s) reach JAX as a bare module-scope array:")
    for path, line, name, verdict in bad:
        print(f"  {_display_path(path)}:{line}: {name}  {verdict}")
    print(
        "Wrap as device_table(NAME) for the device copy in this trace's dtype, "
        "or np.asarray(NAME) for host use."
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())

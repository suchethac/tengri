#!/usr/bin/env python3
"""CI guard: documentation examples must reference API that exists.

Motivation
----------
The published API reference is Sphinx autodoc, so every docstring in
``src/tengri/`` is user-facing documentation. Nothing executes those
examples — there is no doctest runner — so an example can name a method
that does not exist and no test will ever notice. That is not
hypothetical: ``ForwardModel.predict_properties()`` and
``Observation.predict_photometry()`` were both documented in
``docs/api/predicting-properties.md`` and both raise ``AttributeError``
(#1268).

A full ``--doctest-modules`` gate is not a workable substitute. Of the 347
doctests in ``src/tengri``, 192 fail with ``NameError`` because they are
illustrative fragments assuming a ``model`` / ``ssp`` / ``obs`` that only
exists in the reader's head. Making those run needs a shared fixture and
SSP data, which puts the guard behind a data gate and out of CI.

This checker is the part that can run everywhere: it is static, needs no
fixtures and no SSP grid, and catches the class of bug above.

What it checks
--------------
1. ``from tengri import A, B`` — every imported name must resolve.
2. ``Class.attr`` — where ``Class`` is a name tengri actually exports, the
   attribute must exist on it.
3. ``f(...)`` — every call whose callee resolves must *bind* against the
   real signature.
4. ``:func:`~tengri.a.B``` — every Sphinx cross-reference target beginning
   ``tengri.`` must resolve.

Check 3 exists because a name that resolves still gets the reader a
``TypeError``. ``tengri.tutorial("first_fit")`` — the first thing a new user
copies — opened with ``list_filters(instrument="2MASS")`` when the parameter
is ``survey``, and called ``generate_mock(model, key=..., snr=...)`` when
``params`` is required and positional. Both names exist, so checks 1 and 2
pass and so does the tutorial contract test, which resolves
``receiver.attribute`` and stops there. ``inspect.Signature.bind`` is the one
rule that catches both shapes at once: the unexpected keyword *and* the
missing required argument. Checking keyword names alone finds the first and
misses the second.

The three surfaces that ship copy-pasteable code are all in scope: docstring
examples, published pages, and the ``tengri.tutorial()`` blocks — which are
plain strings inside ``_tutorials.py``, so no docstring-based guard saw them
before.

Check 4 covers a fourth surface: the cross-reference. ``docs/api/*.rst`` are
autodoc stubs, so **the docstrings are the API reference**, and a
``:func:`~tengri.X.Y``` in one becomes a link on the published page.
``nitpicky`` is off, so a target that does not exist renders as a dead link
and produces no build warning — the same hole that motivated this guard, in a
syntax it did not read. 19 targets were dead when the check was added (#1616),
including ``tengri.components.radio.RadioSEDComponent``, whose class had been
renamed ``RadioPowerLawSEDComponent``.

Two subtleties, both of which produced false positives before they were
handled, and both of which any re-implementation must keep:

* **Targets wrap.** A long path breaks across lines inside a docstring;
  Sphinx joins it, so whitespace must be collapsed before resolving.
* **Attributes shadow modules.** ``tengri.components.agn.qsogen`` is both a
  submodule *and* a re-exported function, and the function wins on attribute
  access — so a plain ``getattr`` walk calls the real target
  ``...qsogen.compute_qsogen_sed`` missing. Resolution therefore tries every
  module-prefix / attribute-suffix split, longest module first.

Deliberately narrow. Classes tengri does not export are skipped, so
internal types (``PipelineState.derived``, ``ForwardState.derived``) never
produce noise. Attribute chains on local variables are not resolved —
inferring the type of ``pred`` in ``pred.rest_sed()`` is guesswork, and a
guard that guesses is a guard people learn to ignore. Check 3 keeps that
bargain: a callee is resolved **in its own module's namespace first**, and
only then against ``tengri``. Skipping that step is not hypothetical
pedantry — there are two public ``list_filters``, one taking ``survey`` and
one taking ``instrument``, and resolving the name globally reports the
correct docstring of one as a violation of the other's signature.

Check 5 covers bare role targets (``:func:`name```) and numpydoc See Also
entries in ``src/``. It reports a bare name only when its last segment is
defined nowhere under ``src/tengri``, so a real name attached to the wrong
class passes. Check 6 requires every ``docs/*.md`` or ``.rst`` path named in
``src/`` to exist.

Check 7 verifies that reference wavelengths cited in ``agn_grahsp_*``
parameter descriptions appear as numeric constants in the GRAHSP
implementation module (``src/tengri/components/agn/grahsp/``). A reference
point is ``at <number> <unit>`` or ``reference <number> <unit>`` with a
wavelength unit (``nm``, ``Å``, ``um``, ``micron``). The value is checked
modulo unit conversion: ``5100 Å`` passes if ``510.0`` appears in the module.
Ranges (``10-30 um``) and ``Typical`` values are not extracted. Only the
``agn_grahsp_*`` family is scanned, since its prefix maps cleanly onto the
grahsp module directory; other families are skipped rather than guessed.

Usage
-----
    python tools/check_doc_examples.py            # check
    python tools/check_doc_examples.py --verbose  # list every reference

Exit code 0 if clean, 1 with violations listed otherwise.
"""

from __future__ import annotations

import argparse
import ast
import builtins
import inspect
import re
import sys
import textwrap
from collections.abc import Sequence
from pathlib import Path

from tengri.protocols.component import ParamDeclaration

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

# The guard covers what ships to users: docstrings in ``src/tengri`` (Sphinx
# autodoc renders them straight onto the API reference) and the published
# pages under ``docs/``.
#
# Everything below is deliberately out of scope. Design notes, ADRs, parity
# audits and benchmark reports *must* be able to name API that does not exist
# — either because it was removed and the document records that, or because
# it is planned and the document is the plan. ``docs/dev/agents.md`` says the
# ``Parameters.from_components(...)`` builder "is deferred ... do not
# pre-build it"; ``docs/dev/synthesizer_parity.md`` lists
# ``SFHConfig.sps_backend`` as "NEW — must add". Both are correct as written.
# A guard that fails those is a guard people turn off.
# "superpowers" and "specs" were separate entries here until the plans and specs
# moved under docs/internal/; "internal" now covers both, and leaving them would
# be two parts no path can match.
EXCLUDED_DIR_PARTS = {
    "_build",
    "auto_examples",
    "archive",
    "adr",
    "internal",
    "__pycache__",
    "dev",  # developer design notes, benchmarks, parity audits
    "developer",  # older spelling of the same tree
}

# Files whose subject *is* the deprecated surface.
EXCLUDED_FILES = {
    "NAMING_CONTRACT.md",
    "DEPRECATION_AUDIT.md",
    "api_migration_v0.x.md",
    "known_bugs.md",
    "changelog.md",
}

# ``Name.attr`` — the reference form used in both prose and code. A trailing
# ``*`` means the prose is naming a family (``SEDModel.predict_*``), not a
# specific attribute, so the match is discarded below.
DOTTED = re.compile(r"\b([A-Z][A-Za-z0-9_]*)\.([a-z_][A-Za-z0-9_]*)(\*?)")
FROM_TENGRI = re.compile(r"^\s*from\s+tengri\s+import\s+\(?([^)\n]+)\)?", re.MULTILINE)
PY_FENCE = re.compile(r"```(?:python|py)\n(.*?)```", re.DOTALL)
INLINE_CODE = re.compile(r"`([^`\n]+)`")

# ``.. autofunction:: tengri.foo`` and friends. Sphinx only *warns* when one of
# these fails to import, so three directives naming functions that do not exist
# (``tengri.constant_sfh``, ``tengri.exponential_sfh``,
# ``tengri.delayed_exponential_sfh`` — the real names have no ``_sfh`` suffix)
# sat in models.rst producing silently empty sections.
AUTODOC = re.compile(
    r"^\s*\.\.\s+auto(?:function|class|data|method|attribute|exception|module)::\s+([\w.]+)",
    re.MULTILINE,
)

#: First segments that name packages outside tengri and are therefore never
#: resolved as tengri API targets (jax, numpy, scipy ... plus the standard
#: library). A See Also entry or role naming one of these is prose about an
#: external dependency, not a claim about the tengri API.
_EXTERNAL_HEADS = frozenset(
    {"jax", "numpy", "scipy", "matplotlib", "astropy", "h5py", "dsps", "nifty8", "blackjax"}
)


def _is_external_head(head: str) -> bool:
    return head in _EXTERNAL_HEADS or head in sys.stdlib_module_names


#: A numpydoc "See Also" section, up to the next section header. Entry bodies
#: wrap across lines, so the block is captured lazily and parsed line by line.
_SEE_ALSO_SECTION = re.compile(
    r"^See Also\s*\n^[-]+\s*\n(.*?)(?=\n\S|\Z)", re.MULTILINE | re.DOTALL
)

#: A ``docs/<path>.md`` or ``docs/<path>.rst`` reference anywhere in a src/
#: file — docstring, comment, or plain text.
_DOCS_PATH_REF = re.compile(r"docs/(?:[A-Za-z0-9_./-]+\.(?:md|rst))")


def is_excluded(path: Path) -> bool:
    if path.name in EXCLUDED_FILES:
        return True
    return any(part in EXCLUDED_DIR_PARTS for part in path.parts)


def public_api():
    """Import tengri and return a resolver for public names.

    ``tengri`` exposes a large part of its surface through a lazy module
    ``__getattr__``: ``hasattr(tengri, "VIConfig")`` is True while
    ``"VIConfig" in dir(tengri)`` is False, and ``__all__`` lists only 126
    of them. Any guard built from ``dir()`` or ``__all__`` therefore reports
    dozens of exported symbols as missing. Resolve by attribute access.
    """
    import tengri

    def resolve(name: str):
        """Return the object, or None if tengri does not expose ``name``."""
        try:
            return getattr(tengri, name)
        except AttributeError:
            return None
        except Exception:
            # A deliberate __getattr__ trap (e.g. the removed-KernelStrategy
            # guard in __init__.py) raises something other than AttributeError.
            # The name does exist as a documented removal; not a violation.
            return None

    return resolve


def snippets_from_python(path: Path) -> list[str]:
    """Docstring examples: the ``>>>`` and ``...`` continuation lines."""
    out = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if s.startswith(">>> ") or s.startswith("... "):
            out.append(s[4:])
    return out


def snippets_from_markdown(path: Path) -> list[str]:
    """Fenced python blocks plus inline code spans.

    Inline spans matter: the ``ForwardModel.predict_properties()`` bug lived
    in a prose bullet, not a code block.
    """
    text = path.read_text(encoding="utf-8", errors="replace")
    out = PY_FENCE.findall(text)
    out += INLINE_CODE.findall(text)
    return out


def blocks_from_python(path: Path) -> list[str]:
    """Docstring examples as *blocks*, not lines.

    Check 2 works line-by-line, but a call can wrap across a ``>>>`` and its
    ``...`` continuations, and half a call does not parse. Contiguous doctest
    runs are joined so the whole statement reaches the parser.
    """
    out, buf = [], []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if s.startswith(">>> ") or s.startswith("... "):
            buf.append(s[4:])
        elif buf:
            out.append("\n".join(buf))
            buf = []
    if buf:
        out.append("\n".join(buf))
    return out


def blocks_from_markdown(path: Path) -> list[str]:
    """Fenced python blocks — the only markdown form that holds whole calls."""
    return PY_FENCE.findall(path.read_text(encoding="utf-8", errors="replace"))


def tutorial_blocks() -> list[tuple[str, str]]:
    """``tengri.tutorial()`` code, which lives in string literals.

    These never pass through a docstring, so no doc guard has ever read them.
    """
    try:
        from tengri._tutorials import _TUTORIALS
    except Exception:
        return []
    return [(name, tut.code) for name, tut in _TUTORIALS.items()]


def _module_namespace(path: Path):
    """The defining module's globals, so a local name wins over a tengri one."""
    try:
        rel = path.relative_to(REPO / "src")
    except ValueError:
        return {}
    parts = list(rel.with_suffix("").parts)
    if parts and parts[-1] == "__init__":
        parts.pop()
    try:
        import importlib

        return vars(importlib.import_module(".".join(parts)))
    except Exception:
        return {}


def _parse_chunks(code: str):
    """Yield an AST per blank-line-separated chunk that is valid Python.

    Chunking keeps prose-mixed sources usable: a tutorial that ends in a
    narrative paragraph would otherwise fail to parse as a whole and be
    skipped in silence, which is the failure mode of scanning less than you
    think you are.
    """
    chunks, buf = [], []
    for ln in code.splitlines():
        if not ln.strip():
            if buf:
                chunks.append("\n".join(buf))
                buf = []
        else:
            buf.append(ln)
    if buf:
        chunks.append("\n".join(buf))
    for ch in chunks:
        for candidate in (ch, textwrap.dedent(ch)):
            try:
                yield ast.parse(candidate)
                break
            except SyntaxError:
                continue


_SENTINEL = object()


def _resolve_callee(dotted: str, namespace: dict, resolve):
    """Resolve ``a.b.c`` in the defining module first, then against tengri."""
    parts = dotted.split(".")
    head, rest = parts[0], parts[1:]
    obj = namespace.get(head, _SENTINEL)
    if obj is _SENTINEL:
        if head == "tengri":
            import tengri

            obj = tengri
        else:
            obj = resolve(head)
    if obj is None or obj is _SENTINEL:
        return None
    for p in rest:
        obj = getattr(obj, p, None)
        if obj is None:
            return None
    return obj


def bind_violations(code: str, namespace: dict, resolve) -> list[tuple[str, str]]:
    """Every call in ``code`` that cannot bind against its real signature."""
    found: list[tuple[str, str]] = []
    for tree in _parse_chunks(code):
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            fn = node.func
            if isinstance(fn, ast.Attribute):
                try:
                    dotted = f"{ast.unparse(fn.value)}.{fn.attr}"
                except Exception:
                    continue
            elif isinstance(fn, ast.Name):
                dotted = fn.id
            else:
                continue
            if not all(part.isidentifier() for part in dotted.split(".")):
                continue
            # ``f(*args)`` / ``f(**kw)`` hide the real arity, and ``f(...)`` is
            # the documentation shorthand for "and the rest" — neither is a
            # claim about the signature, so neither is checked.
            if any(isinstance(a, ast.Starred) for a in node.args):
                continue
            if any(k.arg is None for k in node.keywords):
                continue
            if any(isinstance(a, ast.Constant) and a.value is Ellipsis for a in node.args):
                continue
            obj = _resolve_callee(dotted, namespace, resolve)
            if obj is None or not callable(obj):
                continue
            try:
                sig = inspect.signature(obj)
            except (TypeError, ValueError):
                continue  # builtins and C-level callables expose no signature
            try:
                sig.bind(
                    *[_SENTINEL] * len(node.args),
                    **{k.arg: _SENTINEL for k in node.keywords},
                )
            except TypeError as exc:
                found.append((dotted, str(exc)))
    return found


#: ``:func:`~tengri.a.B``` / ``:class:`text <tengri.a.B>``` — Sphinx roles.
XREF = re.compile(r":(func|meth|class|attr|data|exc|obj|mod):`~?([^`<>]*?)(?:\s*<([^`>]+)>)?`")


def _xref_target(m: re.Match) -> str | None:
    """Cleaned target from an ``XREF`` match, or None when it spans prose."""
    raw = m.group(3) if m.group(3) is not None else m.group(2)
    for line in raw.splitlines():
        if any(ch.isspace() for ch in line.strip()):
            return None
    return _clean_target(raw) or None


def xref_targets(text: str) -> list[str]:
    """Every ``tengri.*`` cross-reference target in *text*, whitespace-joined.

    A long target wraps across lines inside a docstring and Sphinx joins it,
    so collapsing whitespace here is required — not cosmetic. Without it every
    wrapped role reads as dead.
    """
    out = []
    for m in XREF.finditer(text):
        target = _xref_target(m)
        if target is not None and target.startswith("tengri"):
            out.append(target)
    return out


def _has_private_segment(dotted: str) -> bool:
    """Check if a dotted path contains a private (underscore-prefixed) segment.

    Private internals (e.g., ``tengri.parameters._param_defs``,
    ``tengri.parameters.groups._VALID_NEBULAR_TYPES``) should not be
    cross-referenced from published docstrings.
    """
    parts = dotted.split(".")
    return any(part.startswith("_") for part in parts)


def xref_resolves(dotted: str) -> bool:
    """Resolve a dotted path by module-prefix split, longest module first.

    A plain ``getattr`` walk is wrong: ``tengri.components.agn.qsogen`` is both
    a submodule and a re-exported function, and the function shadows the module
    on attribute access, so the walk calls a live target dead.
    """
    import importlib

    parts = dotted.split(".")
    for cut in range(len(parts), 0, -1):
        try:
            obj = importlib.import_module(".".join(parts[:cut]))
        except Exception:
            continue
        for attr in parts[cut:]:
            obj = getattr(obj, attr, None)
            if obj is None:
                break
        else:
            return True
    return False


def _clean_target(target: str) -> str:
    """Collapse whitespace, strip a leading ``~`` and a trailing ``()``."""
    target = re.sub(r"\s+", "", target)
    if target.startswith("~"):
        target = target[1:]
    if target.endswith("()"):
        target = target[:-2]
    return target


def _class_attr_names(node: ast.ClassDef) -> set[str]:
    """Names defined directly in a class body: methods, nested classes, assignments."""
    names: set[str] = set()
    for stmt in node.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(stmt.name)
        elif isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                if isinstance(target, ast.Name):
                    names.add(target.id)
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            names.add(stmt.target.id)
    return names


def _docstring_contexts(path: Path):
    """Yield ``(docstring, enclosing class attribute names)`` for each docstring.

    A class's own docstring resolves bare names against the class itself; a
    method's docstring against the class that contains it; a module-level
    docstring against the module and the tengri package only.
    """
    try:
        tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
    except SyntaxError:
        return

    def walk(node, enclosing_attrs):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            doc = ast.get_docstring(node)
            if doc is not None:
                if isinstance(node, ast.ClassDef):
                    yield doc, _class_attr_names(node)
                else:
                    yield doc, enclosing_attrs
            if isinstance(node, ast.ClassDef):
                enclosing_attrs = _class_attr_names(node)
        for child in ast.iter_child_nodes(node):
            yield from walk(child, enclosing_attrs)

    yield from walk(tree, None)


_BUILTIN_NAMES = frozenset(dir(builtins))


def _defined_names() -> set[str]:
    """Every name defined anywhere under ``src/tengri``.

    Collected from the syntax trees: function, class and argument names,
    storage targets (including ``self.x``), import aliases, module and package
    names, dictionary keys and identifier string constants.
    """
    names: set[str] = {"tengri"}
    src = REPO / "src" / "tengri"
    for path in sorted(src.rglob("*.py")):
        names.add(path.stem)
        if path.name == "__init__.py":
            names.add(path.parent.name)
        try:
            tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names.add(node.name)
            elif isinstance(node, ast.arg):
                names.add(node.arg)
            elif isinstance(node, ast.Name):
                if isinstance(node.ctx, ast.Store):
                    names.add(node.id)
            elif isinstance(node, ast.Attribute):
                if isinstance(node.ctx, ast.Store):
                    names.add(node.attr)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.asname:
                        names.add(alias.asname)
                    else:
                        names.update(alias.name.split("."))
            elif isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    names.add(alias.name)
                    if alias.asname:
                        names.add(alias.asname)
            elif isinstance(node, ast.ExceptHandler):
                if node.name:
                    names.add(node.name)
            elif (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and node.value.isidentifier()
            ):
                names.add(node.value)
    for directory in src.rglob("*"):
        if directory.is_dir():
            names.add(directory.name)
    return names


def _undefined_bare_target(
    target: str, enclosing_attrs, mod_ns: dict, defined_names: set[str]
) -> bool:
    """Whether *target* is an unresolved bare name that names no defined symbol."""
    if _resolve_bare_target(target, enclosing_attrs, mod_ns):
        return False
    last = target.rsplit(".", 1)[-1]
    if not last.isidentifier():
        return False
    return last not in defined_names and last not in _BUILTIN_NAMES


def _resolve_bare_target(target: str, enclosing_attrs, mod_ns: dict) -> bool:
    """Resolve a bare (non-``tengri.``-qualified) target.

    Resolution order: the enclosing class's attributes, the defining module's
    globals, then the tengri package's own attributes; a dotted target walks
    from a head found in the module or tengri. A miss means the target cannot
    be decided statically — it is not treated as wrong.
    """
    import tengri

    segs = target.split(".")
    head = segs[0]
    if len(segs) == 1:
        if enclosing_attrs is not None and head in enclosing_attrs:
            return True
        if head in mod_ns:
            return True
        return getattr(tengri, head, None) is not None
    if head == "tengri":
        obj = tengri
    else:
        obj = mod_ns.get(head)
        if obj is None:
            obj = getattr(tengri, head, None)
    if obj is None:
        return False
    for attr in segs[1:]:
        obj = getattr(obj, attr, None)
        if obj is None:
            return False
    return True


def _see_also_names(body: str) -> list[str]:
    """Entry names from a numpydoc "See Also" block body.

    Entries read ``name : description`` (or ``name1, name2 : description``),
    possibly role-wrapped (``:meth:`Galaxy.predict``). A line without a `` :
    `` separator that is not a single bare name is prose (an issue number, a
    citation) and contributes no names.
    """
    names: list[str] = []
    for line in body.splitlines():
        if not line.strip() or line[0] in " \t":
            continue
        m = XREF.search(line)
        target = _xref_target(m) if m else None
        if target:
            raws = [target]
        elif " : " in line:
            raws = line.split(" : ", 1)[0].split(",")
        else:
            raws = line.split()[:1]
        for raw in raws:
            if not raw.strip() or any(ch.isspace() for ch in raw.strip()):
                continue
            name = _clean_target(raw)
            if not name or "&" in name or name.startswith("#"):
                continue
            names.append(name)
    return names


def _reference_violations(
    text: str, enclosing_attrs, mod_ns: dict, defined_names: set[str] | None = None
) -> list[str]:
    """Role and See Also targets in a docstring that are certainly wrong.

    An explicit ``tengri.*`` target that does not resolve is a violation.
    A bare target resolves against the enclosing class, then the module, then
    tengri. An unresolved bare target is reported only when its last segment
    is a plain identifier that is not a Python builtin and does not appear
    anywhere under ``src/tengri``; external packages (jax, numpy, scipy,
    stdlib ...) are never reported.
    """
    if defined_names is None:
        defined_names = _defined_names()
    violations: list[str] = []
    for m in XREF.finditer(text):
        target = _xref_target(m)
        if not target:
            continue
        if target.startswith("tengri."):
            if not xref_resolves(target):
                violations.append(f"cross-reference `{target}` does not resolve")
        elif not _is_external_head(target.split(".", 1)[0]) and _undefined_bare_target(
            target, enclosing_attrs, mod_ns, defined_names
        ):
            violations.append(f"cross-reference `{target}` does not resolve")
    for block in _SEE_ALSO_SECTION.finditer(text):
        for name in _see_also_names(block.group(1)):
            if name.startswith("tengri."):
                if not xref_resolves(name):
                    violations.append(f"See Also entry `{name}` does not resolve")
            elif not _is_external_head(name.split(".", 1)[0]) and _undefined_bare_target(
                name, enclosing_attrs, mod_ns, defined_names
            ):
                violations.append(f"See Also entry `{name}` does not resolve")
    return violations


def _docs_path_violations(text: str) -> list[str]:
    """Every ``docs/<path>.md|rst`` named in *text* that does not exist on disk."""
    violations: list[str] = []
    for m in _DOCS_PATH_REF.finditer(text):
        path = m.group(0)
        if not (REPO / path).exists():
            violations.append(f"docs path `{path}` named in src does not exist on disk")
    return violations


# Reference wavelength checking.

#: Wavelength units and their conversion factor to nanometres.
_WAVELENGTH_TO_NM: dict[str, float] = {
    "nm": 1.0,
    "Å": 0.1,
    "a": 0.1,
    "um": 1000.0,
    "micron": 1000.0,
}

#: A reference point in a parameter description: ``at <number> <unit>`` or
#: ``reference <number> <unit>``. Ranges (``10-30 um``) are not matched
#: because the number pattern requires a single value, and ``Typical``
#: values are not matched because the keyword must be ``at`` or
#: ``reference``.
_REFERENCE_POINT_RE = re.compile(
    r"\b(?:at|reference)\s+(\d+(?:\.\d+)?)\s*(nm|Å|A|um|micron)\b", re.IGNORECASE
)

#: A float literal anywhere in source text, including scientific notation.
#: Kept for potential future use; the check itself walks the AST so that
#: numbers in comments, docstrings, and citation titles are not matched.
_FLOAT_LITERAL_RE = re.compile(r"\d+(?:\.\d+)?(?:[eE][+-]?\d+)?")

#: Directory holding the GRAHSP implementation. The ``agn_grahsp_*``
#: parameter prefix maps cleanly onto this directory, so every
#: parameter's implementation lives in one of these files.
_GRAHSP_MODULE_DIR = REPO / "src" / "tengri" / "components" / "agn" / "grahsp"

#: Parameter declarations whose reference wavelength genuinely lives outside
#: the implementing module directory. Skipped by the check. Add entries here
#: with a tracking note, the same pattern as
#: ``tools/check_reimplementation_language.py``'s ``EXCLUDE_FILES``.
_GRAHSP_REFERENCE_ALLOWLIST: frozenset[str] = frozenset()


def _extract_reference_points(
    description: str,
) -> list[tuple[float, float, str]]:
    """Extract reference wavelengths from a parameter description.

    Returns a list of ``(value_in_nm, value_in_original_unit,
    original_text)`` for each reference point found. Only
    ``at <number> <unit>`` and ``reference <number> <unit>`` phrases are
    extracted; ranges (``X-Y um``) and ``Typical`` values are not.
    """
    points: list[tuple[float, float, str]] = []
    for m in _REFERENCE_POINT_RE.finditer(description):
        value = float(m.group(1))
        unit = m.group(2).lower()
        # ``Å`` lowercases to ``å``; normalize to ``a`` for lookup.
        if unit == "å":
            unit = "a"
        value_nm = value * _WAVELENGTH_TO_NM[unit]
        points.append((value_nm, value, m.group(0)))
    return points


def _value_in_sources(target_nm: float, target_original: float, files: Sequence[Path]) -> bool:
    """Return True if *target_nm* or *target_original* appears as a numeric constant.

    A reference wavelength is considered present in the implementing module
    if the value (in nm) or the value (in its original unit) appears as a
    numeric constant in any source file's AST. This covers both bare
    literals (``510.0``) and named constants
    (``LAMBDA_5100_NM = 510.0``). Numbers in comments, docstrings, and
    citation titles are not matched, since they are not implementation
    constants.
    """
    import ast as _ast

    for path in files:
        try:
            tree = _ast.parse(path.read_text(encoding="utf-8", errors="replace"))
        except (OSError, SyntaxError):
            continue
        for node in _ast.walk(tree):
            if (
                isinstance(node, _ast.Constant)
                and isinstance(node.value, (int, float))
                and (node.value == target_nm or node.value == target_original)
            ):
                return True
    return False


def _check_grahsp_reference_wavelengths(
    params: Sequence[ParamDeclaration] | None = None,
) -> list[str]:
    """Check that reference wavelengths in agn_grahsp_* descriptions appear in the GRAHSP module.

    The scanned population is derived from the declaration registry
    (``tengri.components.agn._params.PARAMS``), filtered to the
    ``agn_grahsp_*`` prefix, not from a hand-maintained list.
    """
    if params is None:
        from tengri.components.agn._params import PARAMS as params

    grahsp_files = sorted(_GRAHSP_MODULE_DIR.glob("*.py"))
    if not grahsp_files:
        return [f"no GRAHSP module files found in {_GRAHSP_MODULE_DIR}"]

    violations: list[str] = []
    for decl in params:
        if not decl.name.startswith("agn_grahsp_"):
            continue
        if decl.name in _GRAHSP_REFERENCE_ALLOWLIST:
            continue
        for value_nm, value_original, original in _extract_reference_points(decl.description):
            if not _value_in_sources(value_nm, value_original, grahsp_files):
                violations.append(
                    f"src/tengri/components/agn/_params.py: `{decl.name}` description cites "
                    f"{original} (= {value_nm:g} nm) but that value does not appear as a literal "
                    f"in {_GRAHSP_MODULE_DIR.name}/"
                )
    return violations


def check(verbose: bool = False) -> list[str]:
    resolve = public_api()
    violations: list[str] = []
    checked = 0

    # Assert the probe's own setup before trusting a single result. If the
    # resolver cannot find a name we know is exported, every "missing symbol"
    # below is this script's bug, not a documentation bug.
    for canary in ("ForwardModel", "SEDModel", "Fitter", "VIConfig", "sample_raytrace"):
        if resolve(canary) is None:
            raise SystemExit(
                f"check_doc_examples is broken: tengri.{canary} did not resolve. "
                "Refusing to report violations from a resolver that cannot see "
                "the public API."
            )

    # Same bargain for check 3: a chunk parser or resolver that silently
    # stopped matching would report a clean run forever. Prove it still
    # rejects before trusting the absence of violations.
    if not bind_violations('tengri.list_filters(instrument="x")', {}, resolve):
        raise SystemExit(
            "check_doc_examples is broken: the signature check no longer rejects a "
            "call with an unexpected keyword. Refusing to report a clean run."
        )

    # And for check 4. Both halves are asserted: that a dead target is rejected,
    # and that a live one — wrapped across lines, and behind the qsogen
    # module/function shadow — is still accepted. A resolver that says "no" to
    # everything would also make the sweep look clean after the fixes land.
    if xref_resolves("tengri.forward.SEDModel.build"):
        raise SystemExit(
            "check_doc_examples is broken: the cross-reference check no longer "
            "rejects a target that does not exist. Refusing to report a clean run."
        )
    for live in ("tengri.SEDModel.build", "tengri.components.agn.qsogen.compute_qsogen_sed"):
        if not xref_resolves(live):
            raise SystemExit(
                f"check_doc_examples is broken: {live} should resolve but did not. "
                "Refusing to report violations from a resolver this strict."
            )
    if xref_targets(":func:`~tengri.a.\n    b`") != ["tengri.a.b"]:
        raise SystemExit(
            "check_doc_examples is broken: a wrapped cross-reference target is no "
            "longer joined, so every wrapped role would read as dead."
        )

    # And for the new reference-wavelength check: prove the extractor still
    # parses a known reference point. A broken extractor would report a clean
    # run forever, so assert against a real example before trusting it.
    probe_points = _extract_reference_points("relative to the powerlaw at 5100 Å")
    if probe_points != [(510.0, 5100.0, "at 5100 Å")]:
        raise SystemExit(
            "check_doc_examples is broken: the reference-point extractor no longer "
            "parses 'at 5100 Å' into 510 nm. Refusing to report a clean run."
        )

    targets: list[tuple[Path, list[str]]] = []
    for p in sorted((REPO / "src" / "tengri").rglob("*.py")):
        if not is_excluded(p):
            targets.append((p, snippets_from_python(p)))
    for p in sorted((REPO / "docs").rglob("*.md")):
        if not is_excluded(p):
            targets.append((p, snippets_from_markdown(p)))
    for p in sorted((REPO / "docs").rglob("*.rst")):
        if not is_excluded(p):
            targets.append((p, snippets_from_markdown(p)))

    # 0. Every autodoc directive must name something importable. Sphinx only
    #    warns on a failed import, so a typo renders an empty section instead
    #    of failing the build.
    import importlib
    import warnings as _warnings

    # Probing a deprecated re-export emits its DeprecationWarning. That is the
    # shim working as designed; existence is what is being checked here.
    _warnings.simplefilter("ignore", DeprecationWarning)

    for p in sorted((REPO / "docs").rglob("*.rst")):
        if is_excluded(p):
            continue
        rel = p.relative_to(REPO)
        for dotted in AUTODOC.findall(p.read_text(encoding="utf-8", errors="replace")):
            checked += 1
            mod, _, attr = dotted.rpartition(".")
            ok = False
            try:
                ok = importlib.import_module(dotted) is not None
            except Exception:
                try:
                    ok = getattr(importlib.import_module(mod), attr, None) is not None
                except Exception:
                    ok = False
            if not ok:
                violations.append(f"{rel}: `.. auto*:: {dotted}` — cannot be imported")

    for path, snips in targets:
        rel = path.relative_to(REPO)
        for snip in snips:
            # 1. imports must resolve
            for group in FROM_TENGRI.findall(snip):
                for raw in group.split(","):
                    name = raw.strip().split(" as ")[0].strip()
                    if not name or not name.isidentifier():
                        continue
                    checked += 1
                    if resolve(name) is None:
                        violations.append(
                            f"{rel}: `from tengri import {name}` — tengri exports no such name"
                        )

            # 2. Class.attr must exist on classes tengri exports
            for cls_name, attr, wildcard in DOTTED.findall(snip):
                if wildcard:
                    continue  # ``SEDModel.predict_*`` names a family, not an attribute
                if attr.startswith("_"):
                    # Private internals churn by design, and design notes and
                    # benchmark reports legitimately name ones since removed.
                    # This guard is about the public API contract.
                    continue
                obj = resolve(cls_name)
                if obj is None or not isinstance(obj, type):
                    continue  # not an exported class — out of scope, by design
                checked += 1
                if verbose:
                    print(f"  {rel}: {cls_name}.{attr}")
                if not hasattr(obj, attr):
                    violations.append(
                        f"{rel}: `{cls_name}.{attr}` does not exist on tengri.{cls_name}"
                    )

    # 3. Every call whose callee resolves must bind against the real signature.
    #    A name that exists is not the same claim as a call that works.
    bind_targets: list[tuple[str, str, dict]] = []
    for p in sorted((REPO / "src" / "tengri").rglob("*.py")):
        if not is_excluded(p):
            ns = _module_namespace(p)
            bind_targets += [(str(p.relative_to(REPO)), b, ns) for b in blocks_from_python(p)]
    for p in sorted((REPO / "docs").rglob("*.md")):
        if not is_excluded(p):
            bind_targets += [(str(p.relative_to(REPO)), b, {}) for b in blocks_from_markdown(p)]
    for tut_name, code in tutorial_blocks():
        bind_targets.append((f"src/tengri/_tutorials.py (tutorial {tut_name!r})", code, {}))

    for origin, block, ns in bind_targets:
        for dotted, err in bind_violations(block, ns, resolve):
            checked += 1
            violations.append(f"{origin}: `{dotted}(...)` does not bind — {err}")
        checked += 1

    # 4. Every Sphinx cross-reference target must resolve. docs/api/*.rst are
    #    autodoc stubs, so the docstrings ARE the reference: a dead target is a
    #    dead link on the published page, and nitpicky is off so -W is silent.
    #    Private targets (those with underscore-prefixed segments) should not be
    #    cross-referenced from published docstrings, even if they resolve as paths.
    for path in sorted((REPO / "src" / "tengri").rglob("*.py")):
        if is_excluded(path):
            continue
        rel = path.relative_to(REPO)
        for target in xref_targets(path.read_text(encoding="utf-8", errors="replace")):
            checked += 1
            if verbose:
                print(f"  {rel}: xref {target}")
            if _has_private_segment(target):
                violations.append(
                    f"{rel}: cross-reference `{target}` targets a private module/attribute; "
                    "use literal backtick text instead"
                )
            elif not xref_resolves(target):
                violations.append(f"{rel}: cross-reference `{target}` does not resolve")
    for pattern in ("*.md", "*.rst"):
        for path in sorted((REPO / "docs").rglob(pattern)):
            if is_excluded(path):
                continue
            rel = path.relative_to(REPO)
            for target in xref_targets(path.read_text(encoding="utf-8", errors="replace")):
                checked += 1
                if _has_private_segment(target):
                    violations.append(
                        f"{rel}: cross-reference `{target}` targets a private module/attribute; "
                        "use literal backtick text instead"
                    )
                elif not xref_resolves(target):
                    violations.append(f"{rel}: cross-reference `{target}` does not resolve")

    # 5. Role targets with bare names and numpydoc "See Also" entries in
    #    src/ docstrings. A bare name resolves against the enclosing class,
    #    then the defining module, then the tengri package. An unresolved
    #    bare target is reported only when its last segment is an identifier
    #    not defined anywhere under src/tengri and not a Python builtin, and
    #    external packages are never reported. Explicit tengri.* roles are
    #    also covered by check 4 above, so identical reports collapse in the
    #    set() below.
    defined_names = _defined_names()
    for p in sorted((REPO / "src" / "tengri").rglob("*.py")):
        if is_excluded(p):
            continue
        rel = p.relative_to(REPO)
        mod_ns = _module_namespace(p)
        for doc, enclosing_attrs in _docstring_contexts(p):
            for violation in _reference_violations(doc, enclosing_attrs, mod_ns, defined_names):
                checked += 1
                violations.append(f"{rel}: {violation}")

    # 6. Every docs/<path>.md or .rst named in src/ must exist on disk.
    for p in sorted((REPO / "src" / "tengri").rglob("*.py")):
        if is_excluded(p):
            continue
        rel = p.relative_to(REPO)
        text = p.read_text(encoding="utf-8", errors="replace")
        for violation in _docs_path_violations(text):
            checked += 1
            violations.append(f"{rel}: {violation}")

    # 7. Reference wavelengths cited in agn_grahsp_* parameter descriptions
    #    must appear as literals in the GRAHSP implementation module.
    for violation in _check_grahsp_reference_wavelengths():
        checked += 1
        violations.append(violation)

    print(f"checked {checked} references across {len(targets)} files")
    return sorted(set(violations))


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--verbose", action="store_true", help="list every reference checked")
    args = ap.parse_args(argv)

    violations = check(verbose=args.verbose)
    if violations:
        print(f"\n{len(violations)} documentation reference(s) name API that does not exist:\n")
        for v in violations:
            print(f"  {v}")
        print("\nFix the reference, or if the symbol moved, point at its new home.")
        return 1
    print("OK: every documented tengri reference resolves.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

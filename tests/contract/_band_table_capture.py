# SPDX-License-Identifier: BSD-3-Clause
"""Capture and load the band-table parity goldens for the six cases in ``_band_table_cases``.

A golden is two files per case under ``tests/fixtures/band_table_parity/``: ``<case>.json``
(the engagement summary, the SHA-256 of ``compile_signature()``, the structure of
``_template_data_for_jit()`` with a SHA-256 of the raw bytes of every array leaf, and the sampled
parameters, and the ``platform`` that captured it) and ``<case>.npz`` (the ``predict_photometry``
output at the sampled point, and every array leaf of ``_template_data_for_jit()`` under
``leaf_NNN``, indexed as the ``tree`` lists them). The record's digests are exact, dtype- and
shape-aware equalities on the capturing platform, CPU model and numerical environment
(``numeric_environment``). Other environments compare the stored values within a tolerance,
because XLA on x86-64 rounds the same program in the last bit, and the leaves move by a few ulp
with numpy's CPU dispatch alone (setting ``NPY_DISABLE_CPU_FEATURES`` moves about twenty of
them), so the exact branch is environment-scoped by design.

A golden is written only from two captures in fresh interpreters that agree bit for bit
(``write_golden``), so a stored digest is one this environment reproduces (#4197: the leaves of
three goldens never reproduced on the CPU they named, even at their own capture commit).
"""

from __future__ import annotations

import hashlib
import json
import platform as _platform
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from tests._cpu import cpu_model

FIXTURE_DIR = Path(__file__).resolve().parents[1] / "fixtures" / "band_table_parity"

#: Repository root, the working directory of the capture subprocesses.
_REPO_ROOT = Path(__file__).resolve().parents[2]


def current_platform() -> str:
    """The platform string a golden records, such as ``darwin-arm64`` or ``linux-x86_64``."""
    return f"{sys.platform}-{_platform.machine()}"


def numeric_environment() -> dict[str, str]:
    """Versions of the libraries that compute the leaves: ``numpy``, ``scipy`` and ``jaxlib``."""
    import jaxlib
    import scipy

    return {"jaxlib": jaxlib.__version__, "numpy": np.__version__, "scipy": scipy.__version__}


def leaf_key(index: int) -> str:
    """The ``.npz`` key of the array leaf at position ``index`` of the ``tree`` list."""
    return f"leaf_{index:03d}"


def signature_sha256(model) -> str:
    """SHA-256 of the repr of ``model.compile_signature()``."""
    return hashlib.sha256(repr(model.compile_signature()).encode()).hexdigest()


def _flatten(tree, prefix: str = ""):
    """Yield ``(path, leaf)`` pairs for every leaf of a nested dict/list/tuple, in key order."""
    if isinstance(tree, dict):
        for key in tree:
            yield from _flatten(tree[key], f"{prefix}/{key}")
    elif isinstance(tree, (list, tuple)):
        for i, item in enumerate(tree):
            yield from _flatten(item, f"{prefix}/{i}")
    else:
        yield prefix, tree


def capture(model) -> tuple[dict, dict]:
    """Return the JSON-able record and the array payload that pin one model's outputs.

    Parameters
    ----------
    model : SEDModel
        A built model from one of the six cases.

    Returns
    -------
    record : dict
        ``platform``, ``summary``, ``signature_sha256``, ``tree`` (path, kind, dtype, shape or
        repr per leaf, with a digest of the bytes of each array leaf) and ``params`` (the
        sampled point).
    arrays : dict of ndarray
        ``photometry``, and each array leaf under ``leaf_NNN`` (its position in ``tree``).
    """
    import jax

    from tengri.forward.precompute_report import precompute_engagement_report

    params = model.spec.sample(jax.random.PRNGKey(1))
    photometry = np.asarray(model.predict_photometry(params))
    template = model._template_data_for_jit() or {}
    tree, arrays = [], {"photometry": photometry}
    for path, leaf in _flatten(template):
        if hasattr(leaf, "shape") and hasattr(leaf, "dtype"):
            value = np.ascontiguousarray(np.asarray(leaf))
            arrays[leaf_key(len(tree))] = value
            tree.append(
                {
                    "path": path,
                    "kind": "array",
                    "dtype": str(value.dtype),
                    "shape": list(value.shape),
                    "sha256": hashlib.sha256(value.tobytes()).hexdigest(),
                }
            )
        else:
            tree.append({"path": path, "kind": "scalar", "repr": repr(leaf)})
    record = {
        "platform": current_platform(),
        "cpu": cpu_model(),
        "environment": numeric_environment(),
        "summary": precompute_engagement_report(model).summary_text(),
        "signature_sha256": signature_sha256(model),
        "tree": tree,
        "params": {k: np.asarray(v).tolist() for k, v in params.items()},
    }
    return record, arrays


def _capture_in_fresh_process(name: str, out_dir: Path) -> tuple[dict, dict]:
    """Capture case ``name`` in a new interpreter and read back its ``(record, arrays)``."""
    subprocess.run(
        [sys.executable, "-m", "tests.contract._band_table_capture", name, str(out_dir)],
        cwd=_REPO_ROOT,
        check=True,
    )
    with open(out_dir / f"{name}.json", encoding="utf-8") as fh:
        record = json.load(fh)
    with np.load(out_dir / f"{name}.npz") as npz:
        arrays = {key: npz[key] for key in npz.files}
    return record, arrays


def _write(directory: Path, name: str, record: dict, arrays: dict) -> None:
    """Write ``record`` and ``arrays`` to ``<name>.json`` and ``<name>.npz`` in ``directory``."""
    directory.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(directory / f"{name}.npz", **arrays)
    with open(directory / f"{name}.json", "w", encoding="utf-8") as fh:
        json.dump(record, fh, indent=1, sort_keys=True)
        fh.write("\n")


def reproducible_capture(name: str, capture_fn=None) -> tuple[dict, dict]:
    """Capture case ``name`` twice in fresh interpreters; return it only if both agree exactly.

    Parameters
    ----------
    name : str
        A key of ``_band_table_cases.CASES``.
    capture_fn : callable, optional
        ``capture_fn(name, out_dir) -> (record, arrays)``; defaults to a fresh-interpreter
        capture. Tests pass a stand-in to exercise the refusal.

    Returns
    -------
    record, arrays
        The first capture.

    Raises
    ------
    RuntimeError
        If the two records differ in any field, or any array differs in a bit.
    """
    capture_fn = capture_fn or _capture_in_fresh_process
    with tempfile.TemporaryDirectory() as tmp:
        first = capture_fn(name, Path(tmp) / "a")
        second = capture_fn(name, Path(tmp) / "b")
    (rec_a, arr_a), (rec_b, arr_b) = first, second
    differing = sorted(
        key
        for key in set(arr_a) | set(arr_b)
        if key not in arr_a or key not in arr_b or arr_a[key].tobytes() != arr_b[key].tobytes()
    )
    if rec_a != rec_b or differing:
        fields = sorted(k for k in set(rec_a) | set(rec_b) if rec_a.get(k) != rec_b.get(k))
        raise RuntimeError(
            f"band-table golden {name!r} is not reproducible in this environment: two fresh "
            f"captures differ in record fields {fields} and arrays {differing}. Find what "
            "varies before writing a golden."
        )
    return first


def write_golden(name: str, note: str, capture_fn=None) -> None:
    """Write the golden for case ``name`` from a reproducible capture, appending ``note``.

    The existing ``repin_note`` is kept and ``note`` (the date and the cause of the re-pin) is
    appended to it. Raises ``RuntimeError`` without writing if two fresh captures disagree
    (``reproducible_capture``).
    """
    record, arrays = reproducible_capture(name, capture_fn)
    path = FIXTURE_DIR / f"{name}.json"
    history = ""
    if path.exists():
        with open(path, encoding="utf-8") as fh:
            history = json.load(fh).get("repin_note", "")
    record = {**record, "repin_note": f"{history} {note}".strip()}
    _write(FIXTURE_DIR, name, record, arrays)


def load_golden(name: str) -> tuple[dict, dict]:
    """Read the ``(record, arrays)`` golden pair written by :func:`write_golden`."""
    with open(FIXTURE_DIR / f"{name}.json", encoding="utf-8") as fh:
        record = json.load(fh)
    with np.load(FIXTURE_DIR / f"{name}.npz") as npz:
        arrays = {key: npz[key] for key in npz.files}
    return record, arrays


if __name__ == "__main__":
    from tests.contract import _band_table_cases as _cases

    _record, _arrays = capture(_cases.CASES[sys.argv[1]]())
    _write(Path(sys.argv[2]), sys.argv[1], _record, _arrays)

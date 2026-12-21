# SPDX-License-Identifier: BSD-3-Clause
"""Packaging contract around the excluded 7DT filter curves (#2140).

The 23 bundled 7DT curves were removed from ``[tool.setuptools.package-data]``
so the PyPI wheel (and the sdist, which the same rule covers) no longer carry
them; the repo copy under ``src/tengri/data/filters_7dt`` is untouched.

Two things follow:

* loading a bundled 7DT curve when its directory is empty -- the installed
  wheel state -- raises :class:`tengri.config.exceptions.TengriIOError` (an
  OSError, i.e. FileNotFoundError-type) whose message says the curves are not
  shipped in the wheel and how to get them: a git checkout of the repository
  or the depositor. It must not fail deep in the loader or fall back to SVO;
* the wheel built from this tree contains no member whose path mentions
  ``filters_7dt``.

The second check builds a wheel, so it is slow and gated with the ``slow``
mark; the default pytest run excludes it.
"""

from __future__ import annotations

import importlib.resources
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

import pytest

from tengri.config.exceptions import TengriIOError
from tengri.observation.filters.bundled import load_bundled_filter

pytestmark = [pytest.mark.contract, pytest.mark.slow]

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def test_missing_7dt_curves_raise(monkeypatch, tmp_path):
    """An empty 7DT directory (the installed wheel) raises loudly and clearly."""
    empty_dir = tmp_path / "filters_7dt"
    empty_dir.mkdir()

    real_files = importlib.resources.files

    def fake_files(package):
        if package == "tengri.data.filters_7dt":
            return empty_dir
        return real_files(package)

    monkeypatch.setattr(importlib.resources, "files", fake_files)

    with pytest.raises(TengriIOError, match="not shipped in the PyPI wheel") as exc:
        load_bundled_filter("7dt_g")

    message = str(exc.value)
    assert "git checkout" in message
    assert "TENGRI_FILTER_DIR" in message or "src/tengri/data/filters_7dt" in message
    # FileNotFoundError-type: callers catching OSError still see it.
    assert isinstance(exc.value, OSError)


def test_wheel_excludes_filters_7dt(tmp_path):
    """The sdist and the wheel built from it have no filters_7dt members (#2140).

    Building the sdist first and the wheel from it, as a release does, keeps a stale
    ``build/`` directory in the source tree out of the result.
    """
    pytest.importorskip("build")

    subprocess.run(
        [sys.executable, "-m", "build", "--outdir", str(tmp_path)],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )

    whl = next(tmp_path.glob("*.whl"))
    with zipfile.ZipFile(whl) as zf:
        members = zf.namelist()

    hits = [member for member in members if "filters_7dt" in member]
    assert not hits, f"wheel still ships filters_7dt: {hits[:5]}"

    sdist = next(tmp_path.glob("*.tar.gz"))
    with tarfile.open(sdist) as tf:
        sdist_hits = [m for m in tf.getnames() if "filters_7dt" in m]
    assert not sdist_hits, f"sdist still ships filters_7dt: {sdist_hits[:5]}"

    # Sanity: the rest of package data still ships.
    assert any("defaults.toml" in member for member in members)

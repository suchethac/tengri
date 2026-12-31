# SPDX-License-Identifier: BSD-3-Clause
"""The docs component page and the roadmap check make no web request.

A request to a server that is down waits for its timeout, which failed the docs
build and pushed the ``smoke`` job past its time limit.
"""

from __future__ import annotations

import sys
import types
import urllib.error
import urllib.request

import pytest
import tools.check_component_page as page
import tools.check_roadmap_honest as roadmap

pytestmark = pytest.mark.contract


@pytest.fixture
def requests(monkeypatch):
    """Record every ``urlopen`` call and answer it as an unreachable server would."""
    calls = []

    def no_network(url, *args, **kwargs):
        calls.append(url)
        raise urllib.error.URLError("server down")

    monkeypatch.setattr(urllib.request, "urlopen", no_network)
    return calls


def test_component_page_makes_no_request(requests, monkeypatch, tmp_path):
    """The page is written from the registries alone."""
    # The test jobs do not install the docs extra; conf.py needs this one name from it.
    sorting = types.SimpleNamespace(ExplicitOrder=list)
    monkeypatch.setitem(sys.modules, "sphinx_gallery", types.SimpleNamespace(sorting=sorting))
    monkeypatch.setitem(sys.modules, "sphinx_gallery.sorting", sorting)
    conf = page._load_conf()
    monkeypatch.setattr(conf, "_GENERATED_DIR", tmp_path)

    conf._write_component_reference()

    text = (tmp_path / "component_tables.rst").read_text(encoding="utf-8")
    assert "tengri.list_known_ssps()" in text
    assert requests == []


def test_roadmap_check_makes_no_request(requests):
    """The names it compares with come from the registries alone."""
    assert roadmap._registered_names()
    assert requests == []

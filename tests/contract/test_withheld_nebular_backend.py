# SPDX-License-Identifier: BSD-3-Clause
"""The MAPPINGS stellar nebular backend is withheld from menus and refused by the grammar."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import h5py
import pytest

from tengri import DEFAULT, Fixed, Parameters, SEDModel
from tengri.components.nebular import NEBULAR_MODELS
from tengri.components.nebular._models import build_nebular_backend, refuse_withheld_nebular
from tengri.components.nebular.component import NebularSEDComponentConfig
from tengri.components.stellar.sps.nebular_pairing import resolve_nebular_grid
from tengri.config.exceptions import ConfigError
from tengri.observation import Observation, Photometry
from tengri.parameters.groups import _translate_neb, _valid_nebular_types
from tengri.registry import list_nebular_backends

pytestmark = pytest.mark.contract


def test_mappings_registered_but_hidden_from_menu():
    names = list_nebular_backends().names()
    assert "mappings" in NEBULAR_MODELS
    assert "mappings" not in names
    assert "mappings_agn" in names


def test_grammar_refuses_withheld_mappings():
    result: dict = {}
    with pytest.raises(ConfigError) as exc_info:
        _translate_neb({"type": "mappings"}, result)
    msg = str(exc_info.value)
    assert "#2082" in msg
    assert "rebuilt" in msg
    assert not result


def test_refusal_precedes_any_grid_access(monkeypatch):
    from tengri.components.nebular.mappings_photo import MappingsPhotoStellarBackend

    def _no_from_spec(*args, **kwargs):
        raise AssertionError("grid touched")

    def _no_h5py_open(*args, **kwargs):
        raise AssertionError("grid touched")

    monkeypatch.setattr(MappingsPhotoStellarBackend, "from_spec", _no_from_spec)
    monkeypatch.setattr(h5py, "File", _no_h5py_open)

    with pytest.raises(ConfigError) as exc_info:
        _translate_neb({"type": "mappings", "densty": "typo"}, {})
    assert "#2082" in str(exc_info.value)


def test_withheld_names_absent_from_menus_and_valid_types():
    names = set(list_nebular_backends().names())
    valid = set(_valid_nebular_types())
    assert names <= valid
    for name, entry in NEBULAR_MODELS.items():
        if entry.withheld:
            assert name not in names
            assert name not in valid


# Every route that resolves a nebular name calls the one shared check,
# refuse_withheld_nebular (src/tengri/components/nebular/_models.py), before
# anything is read: groups._translate_neb (a), Parameters._init_nebular_config
# (b), SEDModel.build -> parse_groups (c), NebularSEDComponentConfig.__post_init__
# (d), build_nebular_backend (f), nebular_pairing.resolve_nebular_grid via
# _neb_type (g), and refuse_withheld_nebular itself (h).
#
# Dropped entry points:
# (e) forward.component_factory.build_components(nebular_backend="mappings"):
#     ssp_data is required and the stellar chain is built before the nebular
#     block, so the refusal is not reachable with few arguments.
_ENTRY_POINTS = ("a", "b", "c", "d", "f", "g", "h", "i")
_MUTATION_ENTRY_POINTS = ("a", "b", "c", "d", "f", "g", "i")


def _entry_fn(entry: str, ssp_data):
    """Return a zero-argument callable that selects the withheld "mappings" backend."""
    if entry == "a":
        return lambda: _translate_neb({"type": "mappings"}, {})
    if entry == "b":
        return lambda: Parameters(nebular="mappings")
    if entry == "c":

        def _build() -> None:
            obs = Observation(photometry=Photometry.from_names(["sdss_g", "sdss_r"]))
            SEDModel.build(
                ssp_data=ssp_data,
                observation=obs,
                sfh={"type": "dpl", "all_params": Fixed(DEFAULT)},
                redshift=Fixed(0.1),
                neb={"type": "mappings"},
            )

        return _build
    if entry == "d":
        return lambda: NebularSEDComponentConfig(backend="mappings")
    if entry == "f":
        return lambda: build_nebular_backend(SimpleNamespace(nebular_mode="mappings"), None)
    if entry == "g":

        class _IncludedSSP:
            """Dummy wNE grid; only ``.nebular`` is read before the refusal."""

            nebular = "included"

        return lambda: resolve_nebular_grid(_IncludedSSP(), {"type": "mappings"})
    if entry == "h":
        return lambda: refuse_withheld_nebular("mappings")
    if entry == "i":
        # The SSP path does not exist: the refusal must come before it is loaded.
        return lambda: SEDModel.from_config("/nonexistent/ssp.h5", nebular="mappings")
    raise ValueError(f"unknown entry point {entry!r}")


@pytest.fixture
def no_grid_access(monkeypatch):
    """Block every route that would read the MAPPINGS grid; a read fails the test."""
    from tengri.components.nebular.mappings_photo import MappingsPhotoStellarBackend

    def _raises(*args, **kwargs):
        raise AssertionError("grid touched")

    monkeypatch.setattr(MappingsPhotoStellarBackend, "from_spec", _raises)
    monkeypatch.setattr(h5py, "File", _raises)


@pytest.mark.parametrize("entry", _ENTRY_POINTS, ids=_ENTRY_POINTS)
def test_every_route_refuses_the_withheld_backend(
    entry, monkeypatch, no_grid_access, ssp_data_fsps
):
    with pytest.raises(ConfigError) as exc_info:
        _entry_fn(entry, ssp_data_fsps)()
    assert "#2082" in str(exc_info.value)


@pytest.mark.parametrize("entry", _MUTATION_ENTRY_POINTS, ids=_MUTATION_ENTRY_POINTS)
def test_the_entry_point_test_cannot_pass_without_the_shared_check(
    entry, monkeypatch, no_grid_access, ssp_data_fsps
):
    """Mutation run: the shared check disabled, so no entry raises ConfigError("#2082").

    Entry (h) is excluded: it is the check itself.
    """
    monkeypatch.setattr(
        "tengri.components.nebular._models.refuse_withheld_nebular", lambda name: None
    )
    try:
        _entry_fn(entry, ssp_data_fsps)()
    except Exception as exc:
        assert not (isinstance(exc, ConfigError) and "#2082" in str(exc))


def test_withheld_message_unique_to_nebular_init():
    """The withheld message appears in no src/ file other than nebular/__init__.py."""
    src_root = Path(__file__).resolve().parents[2] / "src" / "tengri"
    expected = src_root / "components" / "nebular" / "__init__.py"
    hits = []
    for path in src_root.rglob("*"):
        if not path.is_file() or "__pycache__" in path.parts:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        if "withheld in v0.1.0" in text:
            hits.append(str(path))
    assert hits == [str(expected)]

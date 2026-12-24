# SPDX-License-Identifier: BSD-3-Clause
"""The ``SEDModel.predict*`` surface is classified, and the classes hold (#1290).

The naming contract (``docs/dev/NAMING_CONTRACT.md`` §4b) sanctions three methods::

    model.predict(params)  # rich + cached
    model.predict_photometry(params)  # lean, JIT/vmap-safe
    model.predict_properties(params)  # derived quantities

``tests/contract/test_public_api_surface.py`` records these and the live but
unsanctioned rest; this file asserts that the two sets partition the real surface,
that no public ``predict_*`` method is a deprecated shim (v0.x ships none), and that
the API reference hides no live method.
"""

from __future__ import annotations

import pathlib
import re
import warnings

import pytest

from tengri.forward.sed_model import SEDModel

from .test_public_api_surface import (
    ALLOWED_PREDICT_METHODS,
    CONTRACT_PREDICT_METHODS,
    UNSANCTIONED_PREDICT_METHODS,
)

pytestmark = pytest.mark.contract

_CORE_RST = pathlib.Path(__file__).resolve().parents[2] / "docs" / "api" / "core.rst"


def _live_predict_methods() -> set[str]:
    return {n for n in dir(SEDModel) if n.startswith("predict") and callable(getattr(SEDModel, n))}


def _is_deprecated(name: str) -> bool:
    """True when the *method* is deprecated — by its Sphinx directive.

    This asks for ``.. deprecated::``, the marker every deprecated shim in
    this class carries and the one autodoc renders. It used to ask whether
    the substring ``"deprecat"`` appeared anywhere in the docstring, which
    cannot tell a deprecated method from a live method that documents a
    deprecated *parameter*. When ``fast=`` was renamed to ``approx=`` in
    2026-08, the two surfaces that gained a "Deprecated spelling of `approx`"
    parameter note — ``predict_spectral_indices`` and ``measure_line_fluxes``
    — were promptly misfiled as deprecated methods.
    """
    return ".. deprecated::" in (getattr(SEDModel, name).__doc__ or "").lower()


def _autodoc_exclusions() -> set[str]:
    """The ``:exclude-members:`` list on the SEDModel autoclass directive."""
    rst = _CORE_RST.read_text()
    block = rst.split(".. autoclass:: tengri.SEDModel")[1]
    match = re.search(r":exclude-members:(.*?)(?=\n\n)", block, re.S)
    assert match, "no :exclude-members: on the SEDModel autoclass — has core.rst changed?"
    return {x.strip() for x in match.group(1).replace("\n", " ").split(",") if x.strip()}


# ── the classification partitions the real surface ─────────────────────────


def test_the_two_groups_are_disjoint():
    overlap = CONTRACT_PREDICT_METHODS & UNSANCTIONED_PREDICT_METHODS
    assert not overlap, f"sanctioned and unsanctioned overlap: {sorted(overlap)}"


def test_the_classification_covers_the_live_surface():
    live = _live_predict_methods()
    unclassified = sorted(live - ALLOWED_PREDICT_METHODS)
    assert not unclassified, (
        f"public predict_* methods in no group: {unclassified}. Put each in "
        "CONTRACT_ or UNSANCTIONED_PREDICT_METHODS."
    )
    phantom = sorted(ALLOWED_PREDICT_METHODS - live)
    assert not phantom, (
        f"classified but not on SEDModel: {phantom}. If a method was removed, "
        "drop it from the ratchet in the same PR."
    )


def test_no_public_predict_method_is_a_deprecated_shim():
    """v0.x ships no deprecated aliases: a superseded method is deleted."""
    deprecated = sorted(n for n in _live_predict_methods() if _is_deprecated(n))
    assert not deprecated, f"deprecated predict_* methods on SEDModel: {deprecated}. Delete them."


# ── the sanctioned three ───────────────────────────────────────────────────


@pytest.mark.parametrize("name", sorted(CONTRACT_PREDICT_METHODS))
def test_the_sanctioned_methods_exist_and_are_not_deprecated(name):
    assert hasattr(SEDModel, name), f"the contract sanctions {name}, which does not exist"
    assert not _is_deprecated(name), (
        f"{name} is sanctioned by NAMING_CONTRACT §4b but its docstring says "
        "deprecated. One of the two is wrong."
    )


@pytest.mark.parametrize("name", sorted(CONTRACT_PREDICT_METHODS))
def test_the_sanctioned_methods_are_documented(name):
    """These three are what users are told to call; they must render."""
    assert name not in _autodoc_exclusions(), (
        f"{name} is excluded from the API reference but is one of the three "
        "methods the naming contract tells users to call."
    )


# ── the API reference ───────────────────────────────────────────────────────


def test_the_exclusion_list_does_not_hide_live_api():
    """Excluding a working method makes it undiscoverable."""
    excluded_predicts = {n for n in _autodoc_exclusions() if n.startswith("predict")}
    assert not excluded_predicts, (
        f"docs/api/core.rst hides predict_* methods: "
        f"{sorted(excluded_predicts)}. They exist, work, and no page documents them."
    )


# ── the unsanctioned rest ──────────────────────────────────────────────────


@pytest.mark.parametrize("name", sorted(UNSANCTIONED_PREDICT_METHODS))
def test_unsanctioned_methods_are_live_and_silent(name):
    """They are the backlog, not deprecations — they must not warn yet."""
    assert hasattr(SEDModel, name)
    assert not _is_deprecated(name), (
        f"{name} is marked deprecated; v0.x ships no deprecated aliases, so delete it."
    )


def test_the_ratchet_only_shrinks():
    """The headline number, pinned. 13 today; it may fall, never rise."""
    live = _live_predict_methods()
    assert len(live) <= 13, (
        f"SEDModel now has {len(live)} public predict_* methods, up from 13. "
        "New derived quantities belong on the lazy Prediction wrapper "
        "(model.predict(params).<accessor>), not on SEDModel."
    )


def test_predict_observables_is_flagged_as_the_slow_path():
    """It bypasses the WavePrecomp LUT and is ~16.5x slower than the lean path.

    Users reach for it by name; the docstring must say so.
    """
    doc = (SEDModel.predict_observables.__doc__ or "").lower()
    assert "predict_photometry" in doc, (
        "predict_observables should point at predict_photometry, which returns "
        "the same photometry through the LUT at ~16.5x the speed."
    )


def test_no_deprecation_warning_from_merely_importing_the_class():
    """Guard the guard: if touching SEDModel warned, the tests above would be noise."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        _live_predict_methods()

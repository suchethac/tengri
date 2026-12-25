# SPDX-License-Identifier: BSD-3-Clause
"""Every public fit entry point with a ``method`` argument has the one default or is an exception.

The entry points are found by inspection, so a new one is checked without editing this file.
"""

from __future__ import annotations

import inspect

import pytest

import tengri
import tengri.forward.convenience as convenience
from tengri import SEDModel
from tengri.inference._backend_registry import DEFAULT_METHOD
from tengri.inference.catalog import Catalog
from tengri.inference.catalog_fitter import CatalogFitter
from tengri.inference.fitter import Fitter
from tengri.inference.hierarchical import PopulationFitter

pytestmark = pytest.mark.contract

#: Entry points whose default is deliberately not ``DEFAULT_METHOD``.
EXCEPTIONS = {
    # Quick estimates over many galaxies.
    "Catalog.fit": "map",
    # A hierarchical fit's dimension grows with the number of galaxies, and NUTS is the costly
    # method there: peak memory 5.21 GB against 1.47 GB for "map" on two galaxies, D = 18, in
    # tests/regression/bug/test_bug_1394_catalog_default_method.py.
    "PopulationFitter.run": "vi_nonlinear_fast",
    "SEDModel.fit_population": "vi",
}

REQUIRED = {
    "ForwardModel.fit",
    "PopulationFitter.run",
    "SEDModel.fit_batch",
    "SEDModel.fit_population",
    "Fitter.run",
    "Catalog.fit",
}


def _method_defaults() -> dict[str, object]:
    found = {}
    owners = [
        ("SEDModel", SEDModel, lambda name: name.startswith("fit")),
        ("ForwardModel", tengri.ForwardModel, lambda name: name.startswith("fit")),
        ("convenience", convenience, lambda name: name.startswith("fit")),
        ("tengri", tengri, lambda name: name.startswith("fit")),
        ("Fitter", Fitter, lambda name: name in ("fit", "run")),
        ("PopulationFitter", PopulationFitter, lambda name: name in ("fit", "run")),
        ("CatalogFitter", CatalogFitter, lambda name: name in ("fit", "run")),
        ("Catalog", Catalog, lambda name: name == "fit"),
    ]
    for label, owner, wanted in owners:
        for name, member in inspect.getmembers(owner, predicate=inspect.isfunction):
            parameters = inspect.signature(member).parameters
            if wanted(name) and "method" in parameters:
                default = parameters["method"].default
                # fit_model takes no default: it only raises, naming ForwardModel.fit.
                if isinstance(default, str):
                    found[f"{label}.{name}"] = default
    return found


def test_every_fit_entry_point_has_the_one_default_or_is_a_stated_exception():
    defaults = _method_defaults()
    assert set(defaults) >= REQUIRED
    assert set(EXCEPTIONS) <= set(defaults)

    expected = {path: EXCEPTIONS.get(path, DEFAULT_METHOD) for path in defaults}
    assert defaults == expected

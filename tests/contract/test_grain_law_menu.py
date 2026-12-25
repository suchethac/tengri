# SPDX-License-Identifier: BSD-3-Clause
"""Menu guard: every ``dust_extinction.grain_models`` curve is registered or excluded.

``dust_extinction`` ships its grain-model curves in classes with submodels
(``WD01`` with ``SMCBar``, ``MWRV31``, ...). tengri registers each curve as one
attenuation law named ``<class>_<submodel>`` in lower case (``wd01_smcbar``).
A new upstream class or submodel otherwise ships unnoticed: nothing walks the
upstream inventory, so tengri's menu would quietly stay partial while the
package it reads moved on. This test enumerates the upstream inventory and
refuses any curve that is neither registered nor explicitly excluded with a
stated reason.
"""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.contract

#: Upstream grain-model classes tengri deliberately does not register, with the
#: reason. Everything else must be selectable under ``<class>_<submodel>``.
#: A new upstream class lands here only with a stated physical reason.
EXCLUDED_GRAIN_CLASSES: dict[str, str] = {
    "P24": (
        "protostellar-envelope ice curve (Pontoppidan et al. 2024, RNAAS 8, 68); "
        "describes ice-rich envelopes, not galaxy-scale dust"
    ),
}


def _registered_name(cls_name: str, submodel: str) -> str:
    """Registry name tengri gives an upstream class + submodel pair."""
    return f"{cls_name}_{submodel}".lower().replace("-", "_")


def test_every_upstream_grain_curve_is_registered_or_excluded():
    """Every submodel of every non-excluded upstream class must be selectable."""
    pytest.importorskip("dust_extinction")
    import dust_extinction.grain_models as grain_models

    from tengri.components.dust.attenuation import DUST_LAWS

    unregistered = []
    for cls_name in grain_models.__all__:
        if cls_name in EXCLUDED_GRAIN_CLASSES:
            continue
        for submodel in getattr(grain_models, cls_name).possnames:
            name = _registered_name(cls_name, submodel)
            if name not in DUST_LAWS:
                unregistered.append(f"{cls_name}({submodel}) -> {name}")
    assert not unregistered, (
        "dust_extinction.grain_models ships curves tengri does not register: "
        f"{unregistered}. Register them through the grain-curve path in "
        "components/dust/attenuation.py, or list the class in "
        "EXCLUDED_GRAIN_CLASSES with the reason."
    )


def test_exclusions_name_real_upstream_classes():
    """An exclusion naming a class that upstream dropped must not rot in place."""
    pytest.importorskip("dust_extinction")
    import dust_extinction.grain_models as grain_models

    stale = sorted(set(EXCLUDED_GRAIN_CLASSES) - set(grain_models.__all__))
    assert not stale, (
        f"EXCLUDED_GRAIN_CLASSES names classes dust_extinction no longer ships: "
        f"{stale}. Drop the entries."
    )


def test_every_grain_class_is_a_registered_class_or_excluded():
    """Whole classes (not just submodels) must be registered or excluded."""
    pytest.importorskip("dust_extinction")
    import dust_extinction.grain_models as grain_models

    from tengri.components.dust.attenuation import DUST_LAWS

    unclaimed = []
    for cls_name in grain_models.__all__:
        if cls_name in EXCLUDED_GRAIN_CLASSES:
            continue
        prefixes = tuple(f"{cls_name.lower()}_")
        if not any(name.startswith(prefixes) for name in DUST_LAWS):
            unclaimed.append(cls_name)
    assert not unclaimed, (
        f"dust_extinction.grain_models classes with no tengri law at all: {unclaimed}."
    )

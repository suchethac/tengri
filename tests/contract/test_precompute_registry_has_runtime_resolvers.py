# SPDX-License-Identifier: BSD-3-Clause
"""Contract: every registered precompute key is consumed at runtime.

A ``_REGISTRY`` entry with no runtime resolver is a dead adapter: it can rot
silently for years because nothing imports or calls it. This test enumerates
the keys that *are* resolved at runtime and fails on any registry key outside
that set (unless the key is a band-table provider key, which is resolved
through ``resolve_band_table_provider`` instead).

The runtime resolution sites are:

* ``components/_term_response_table.py:372`` — ``registry.resolve(key)`` for
  each key in an emitter's ``term_shape_keys()`` (radio and x-ray terms).
* ``agn/component.py:1461`` and ``agn/blocks/composable_precompute.py:778``
  — ``registry.resolve("composable_agn")``.
* ``components/dust/dust_emission_precompute.py:1636`` and
  ``components/dust/emission/_component_base.py:786`` —
  ``registry.resolve(precompute_key)`` for the dust-emission keys.
* Direct module import in the build/precompute path: the stellar SSP
  precompute (stellar/component.py imports ``stellar.sps.precompute``), and
  the cloudy / mappings-shock modules consumed as band-table providers
  ("nebular" / "shock") through ``forward/sed_model.py:13256``.
"""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.contract

#: Registry keys resolved at runtime, each paired with the call site that
#: resolves it above. Adding a key to ``_REGISTRY`` without wiring one of
#: these sites (or a band-table provider entry) must fail this test.
RESOLVED_AT_RUNTIME: frozenset[str] = frozenset(
    {
        # components/_term_response_table.py:372, via emitter.term_shape_keys():
        "radio_synchrotron",
        "radio_freefree",
        "radio_agn_jet",
        "xray_xrb",
        "xray_corona",
        "xray_corona_lopez24",
        # agn/component.py:1461 and agn/blocks/composable_precompute.py:778:
        "composable_agn",
        # components/dust/dust_emission_precompute.py:1636 and
        # components/dust/emission/_component_base.py:786, via precompute_key:
        "dale2014",
        "modified_blackbody",
        "graybody",
        # Imported directly by module path in the build/precompute path
        # (no registry lookup): stellar/component.py imports
        # tengri.components.stellar.sps.precompute ("ssp"), and the cloudy /
        # mappings-shock band-table provider modules are reached through
        # forward/sed_model.py:13256 ("nebular" / "shock").
        "ssp",
        "cloudy",
        "mappings_shock",
    }
)


def _import_registry_names():
    from tengri.forward.precompute.registry import _REGISTRY, BAND_TABLE_PROVIDERS

    return _REGISTRY, BAND_TABLE_PROVIDERS


def test_every_registry_key_has_a_runtime_consumer():
    _REGISTRY, BAND_TABLE_PROVIDERS = _import_registry_names()
    provider_keys = set(BAND_TABLE_PROVIDERS)
    dead = sorted(
        key for key in _REGISTRY if key not in RESOLVED_AT_RUNTIME and key not in provider_keys
    )
    assert not dead, (
        "precompute registry keys with no runtime consumer: "
        f"{dead}. Wire each one up at a call site listed in this test's "
        "module docstring, or remove it from _REGISTRY in "
        "src/tengri/forward/precompute/registry.py."
    )


def test_resolved_at_runtime_keys_all_exist():
    """The fixed resolver set must not name keys that do not exist."""
    _REGISTRY, _BAND_TABLE_PROVIDERS = _import_registry_names()
    phantom = RESOLVED_AT_RUNTIME - set(_REGISTRY)
    assert not phantom, (
        "RESOLVED_AT_RUNTIME names keys absent from _REGISTRY: "
        f"{sorted(phantom)}. Keep the fixed set in sync with the registry."
    )

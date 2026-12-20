# SPDX-License-Identifier: BSD-3-Clause
"""Contract: the spectrum table build logs its size above 400 MB, not 300.

Owner R32 (2026-12-19): the accepted MILES case builds a 334 MB table and
must not warn, so `_SPECTRUM_TABLE_LOG_MB` is 400 MB. The sizes are mocked
since a 400 MB table is too large to build in a test.
"""

from types import SimpleNamespace

import pytest

from tengri.components.stellar.component import _SPECTRUM_TABLE_LOG_MB, StellarSEDComponent

pytestmark = pytest.mark.contract

_BYTES_PER_MB = 1_000_000


def _component(monkeypatch, table_mb: float) -> StellarSEDComponent:
    """StellarSEDComponent whose table size is mocked to ``table_mb`` MB."""

    component = StellarSEDComponent()
    object.__setattr__(
        component,
        "ssp_data",
        SimpleNamespace(ssp_flux=SimpleNamespace(shape=(2, 3), dtype=SimpleNamespace(itemsize=8))),
    )

    def fake_nbytes(ssp_flux_shape, n_cells, itemsize=8):
        return int(table_mb * _BYTES_PER_MB)

    monkeypatch.setattr(
        "tengri.components.stellar.sps.precompute.spectrum_lattice_table_nbytes", fake_nbytes
    )
    monkeypatch.setattr(
        "tengri.components.stellar.sps.precompute.precompute_spectrum_lattice",
        lambda *a, **k: SimpleNamespace(),
    )
    monkeypatch.setattr(
        "tengri.components.stellar.component._native_met_slopes", lambda ssp_data: None
    )
    return component


def test_spectrum_table_log_mb_constant():
    assert _SPECTRUM_TABLE_LOG_MB == 400.0


def test_spectrum_table_just_under_400_mb_does_not_warn(monkeypatch, caplog):
    component = _component(monkeypatch, 399.0)
    with caplog.at_level("INFO"):
        component._precompute_spectrum((0.0, 10), None, False)
    messages = [r.getMessage() for r in caplog.records if "spectrum table:" in r.getMessage()]
    assert not messages, f"unexpected table-size log: {messages}"


def test_spectrum_table_just_over_400_mb_warns(monkeypatch, caplog):
    component = _component(monkeypatch, 401.0)
    with caplog.at_level("INFO"):
        component._precompute_spectrum((0.0, 10), None, False)
    messages = [r.getMessage() for r in caplog.records if "spectrum table:" in r.getMessage()]
    assert len(messages) == 1, messages
    assert "401 MB" in messages[0]

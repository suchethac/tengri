# SPDX-License-Identifier: BSD-3-Clause
"""Regression for #4262: linear erg/s line luminosities must not silently overflow float32.

``EmissionLines`` (deprecated) and ``state_to_emission_lines`` publish linear
luminosities in erg/s, which overflow float32 (+inf above ~3.4e38). The
overflow must raise on concrete values instead of silently returning inf;
the log-domain catalog and ``get_log`` stay finite.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from tengri.forward import prediction as prediction_module
from tengri.forward.component_factory import state_to_emission_lines

pytestmark = pytest.mark.regression_bug

_WAVES = [4862.7, 6564.61]
_LUMS = [1e30, float("inf")]  # H-alpha overflows float32 in erg/s; float32 under x64=False


def _make_lines(*, all_waves=_WAVES, all_lums=_LUMS, all_log_lums=None):
    """Build an ``EmissionLines`` with NaN headline fields (arrays are float32 under x64=False)."""
    if all_log_lums is None:
        all_log_lums = []
    headline = {
        k: jnp.nan
        for k in prediction_module.EmissionLines._fields
        if k not in ("all_waves", "all_lums", "all_log_lums")
    }
    return prediction_module.EmissionLines(
        all_waves=jnp.array(all_waves),
        all_lums=jnp.array(all_lums),
        all_log_lums=jnp.array(all_log_lums),
        **headline,
    )


class _FakeState:
    """Tiny stand-in for a ForwardState carrying only a ``.derived`` dict."""

    def __init__(self, derived):
        self.derived = dict(derived)


def _fake_state(*, with_log_line_lums):
    derived = {"line_waves": _WAVES, "line_lums": _LUMS}
    if with_log_line_lums:
        derived["log_line_lums"] = [30.0, 41.0]
    return _FakeState(derived)


def test_get_raises_only_on_the_matched_overflow_line():
    """get raises on the inf line, returns the finite one, and nan when unmatched."""
    with jax.enable_x64(False):
        lines = _make_lines()
        with pytest.raises(ValueError, match="erg/s"):
            lines.get(6564.61)
        assert float(lines.get(4862.7)) == pytest.approx(1e30, rel=1e-6)
        assert jnp.isnan(lines.get(9000.0))


def test_get_mentions_get_log_when_log_catalog_exists():
    """get raises and names get_log when all_log_lums is published."""
    with jax.enable_x64(False):
        lines = _make_lines(all_log_lums=[30.0, 41.0])
        with pytest.raises(ValueError, match="get_log"):
            lines.get(6564.61)
        assert float(lines.get_log(6564.61)) == pytest.approx(41.0, abs=1e-6)


def test_get_log_fallback_raises_without_log_catalog():
    """get_log falls back to get and therefore raises on the overflow line."""
    with jax.enable_x64(False):
        lines = _make_lines(all_log_lums=[])
        with pytest.raises(ValueError):
            lines.get_log(6564.61)


def test_state_to_emission_lines_raises_without_log_line_lums():
    """Without a published log catalog the bridge refuses log10 of inf."""
    with jax.enable_x64(False):
        state = _fake_state(with_log_line_lums=False)
        with pytest.raises(ValueError, match="float64"):
            state_to_emission_lines(state)


def test_state_to_emission_lines_keeps_a_published_log_catalog():
    """With log_line_lums published the bridge returns and get_log is finite."""
    with jax.enable_x64(False):
        state = _fake_state(with_log_line_lums=True)
        lines = state_to_emission_lines(state)
        assert jnp.isfinite(float(lines.get_log(6564.61)))


def test_jit_over_get_returns_inf_instead_of_raising():
    """Under jax.jit tracing nothing is raised and the overflow comes back as inf."""
    with jax.enable_x64(False):
        lines = _make_lines()
        out = jax.jit(lambda l, w: l.get(w))(lines, 6564.61)
        assert jnp.isposinf(out)


def test_zero_luminosity_does_not_raise():
    """A zero line luminosity is finite and never trips the overflow check."""
    with jax.enable_x64(False):
        lines = _make_lines(all_lums=[0.0, 1e30])
        assert float(lines.get(4862.7)) == pytest.approx(0.0, abs=1e-5)

# SPDX-License-Identifier: BSD-3-Clause
"""Regression tests for issue #2361: the NUTS short_doc and the platform-aware pmap hint.

The short_doc must not claim pmapped chains by default, the TENGRI_HOST_DEVICES hint is
gated on a non-CPU platform, and a pmap request with too few devices names the fix that
applies on that platform (``"sequential"`` on CPU, TENGRI_HOST_DEVICES elsewhere).
"""

import jax
import pytest

pytestmark = pytest.mark.regression_bug


def test_nuts_short_doc_no_pmapped_claims():
    """Assert mcmc_nuts's short_doc does not falsely claim pmapped chains."""
    from tengri.inference._backend_registry import get_backend

    short_doc = get_backend("mcmc_nuts").short_doc
    assert "pmapped chains by default" not in short_doc


def test_cpu_hint_not_emitted():
    """Assert TENGRI_HOST_DEVICES hint predicate returns False on CPU platform."""
    # Ensure we're on CPU
    if jax.devices()[0].platform != "cpu":
        pytest.skip(f"Test requires CPU platform, got {jax.devices()[0].platform}")

    # Test the logic directly: _pmap_hint_applies() should return False on CPU.
    from tengri.inference.backends.mcmc import _shared

    assert not _shared._pmap_hint_applies(), (
        "On CPU platform, _pmap_hint_applies() should return False"
    )


def test_non_cpu_hint_applies_with_predicate(monkeypatch):
    """Assert _pmap_hint_applies() logic gates the hint on platform."""
    # Monkeypatch jax.devices() to return a non-CPU platform
    from tengri.inference.backends.mcmc import _shared

    class FakeDevice:
        def __init__(self, platform_name):
            self.platform = platform_name

    def mock_devices():
        return [FakeDevice("gpu")]

    monkeypatch.setattr(jax, "devices", mock_devices)

    # With fake GPU platform, _pmap_hint_applies() should return True
    assert _shared._pmap_hint_applies(), (
        "On non-CPU platform, _pmap_hint_applies() should return True"
    )


def test_pmap_error_message_cpu_platform():
    """Assert pmap error message does not mention TENGRI_HOST_DEVICES on CPU."""
    if jax.devices()[0].platform != "cpu":
        pytest.skip(f"Test requires CPU platform, got {jax.devices()[0].platform}")

    from tengri.inference.backends.mcmc._shared import _resolve_chain_parallel

    try:
        _resolve_chain_parallel(
            "pmap", n_chains=jax.device_count() + 1
        )  # more chains than devices
        pytest.fail("Should raise ValueError for pmap with insufficient devices")
    except ValueError as e:
        error_msg = str(e)
        assert "TENGRI_HOST_DEVICES" not in error_msg, (
            f"Error message should not mention TENGRI_HOST_DEVICES on CPU; got: {error_msg}"
        )
        assert "sequential" in error_msg, (
            f"Error message should point CPU users at sequential; got: {error_msg}"
        )


def test_pmap_error_message_gpu_platform(monkeypatch):
    """Assert pmap error message mentions TENGRI_HOST_DEVICES on non-CPU."""

    class FakeDevice:
        platform = "gpu"

    # Monkeypatch to simulate GPU platform
    monkeypatch.setattr(jax, "devices", lambda: [FakeDevice()])
    monkeypatch.setattr(jax, "device_count", lambda: 1)

    from tengri.inference.backends.mcmc._shared import _resolve_chain_parallel

    try:
        _resolve_chain_parallel("pmap", n_chains=4)
        pytest.fail("Should raise ValueError for pmap with insufficient devices")
    except ValueError as e:
        error_msg = str(e)
        assert "TENGRI_HOST_DEVICES" in error_msg, (
            f"Error message should mention TENGRI_HOST_DEVICES on GPU; got: {error_msg}"
        )
        assert "vmap is faster than pmap" not in error_msg, (
            f"Error message should not mention vmap speed comparison on GPU; got: {error_msg}"
        )

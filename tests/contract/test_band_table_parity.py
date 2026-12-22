# SPDX-License-Identifier: BSD-3-Clause
"""Band-table refactors leave every JIT input and every output of six builds unchanged.

For each of six builds (``tests/contract/_band_table_cases.py``) the golden records the
structure of ``_template_data_for_jit()`` (every leaf's path, dtype, shape and the SHA-256 of
its raw bytes), the ``compile_signature()`` digest, and the ``predict_photometry`` output at a
sampled point. The structure is exact everywhere. On the platform, CPU model and numerical
environment that captured the golden (recorded as ``platform``, ``cpu`` and ``environment``: the
numpy, scipy and jaxlib versions) the leaf digests, the signature digest and the photometry are
exact. The leaves are ulp-sensitive to numpy's CPU dispatch, so this branch is
environment-scoped by design (#4197). On any other platform, CPU (#3632) or environment the
stored leaf arrays and the photometry are compared at a tolerance derived from their own
magnitude, because XLA compiles one program with last-bit differences across platforms; a leaf
in dex (a ``log_*`` path, NAMING_CONTRACT §4c) is compared at the absolute tolerance in dex that
is the same relative tolerance on the linear quantity it encodes, because the rounding of a log
is absolute. The signature is checked for self-consistency: two independent builds on this
platform give the same digest.

The goldens were captured before the seam existed. To recapture, run
``tests/contract/_band_table_capture.py:write_golden(case, note)`` for each case on a tree known to
be correct; it writes only when two captures in fresh interpreters agree bit for bit.
"""

from __future__ import annotations

import chex
import numpy as np
import pytest

from tests._jit_parity import _noise_floor
from tests.contract import _band_table_capture as capture_module, _band_table_cases as cases
from tests.contract._band_table_capture import capture, leaf_key, load_golden

pytestmark = pytest.mark.contract

#: Relative tolerance of the foreign-platform branch on a linear leaf; the floor is derived
#: from the leaf's own magnitude.
_RTOL = 1e-12

#: Absolute tolerance of a leaf in dex: ``_RTOL`` relative on the linear quantity it encodes,
#: since ``d(log10 x) = dx / (x ln 10)``. A band integral within 3e-5 of unity rounds at the
#: last bit of 1, an absolute error of order machine epsilon that its log10 inherits, so a
#: tolerance relative to the log's own magnitude (1e-5) would sit below the rounding.
_DEX_ATOL = _RTOL / np.log(10.0)


def _structure(entry: dict) -> dict:
    """A tree entry without its digest, so the structure is compared on its own."""
    return {key: value for key, value in entry.items() if key != "sha256"}


def _on_golden_platform(golden: dict) -> bool:
    """True on the platform, CPU model and numerical environment that captured ``golden``."""
    return (
        golden["platform"] == capture_module.current_platform()
        and golden["cpu"] == capture_module.cpu_model()
        and golden["environment"] == capture_module.numeric_environment()
    )


def _in_dex(path: str) -> bool:
    """True for a leaf the naming contract publishes in dex: a ``log_*`` path component."""
    return any(segment.startswith("log_") for segment in path.split("/"))


def _assert_within_drift(fresh, stored, path: str) -> None:
    """Relative on a linear leaf, absolute in dex on a log leaf (see ``_DEX_ATOL``)."""
    if _in_dex(path):
        chex.assert_trees_all_close(fresh, stored, rtol=0.0, atol=_DEX_ATOL)
    else:
        chex.assert_trees_all_close(fresh, stored, rtol=_RTOL, atol=_noise_floor(stored))


def _check_leaves(golden, golden_arrays, record, arrays) -> None:
    """Exact digests on the capturing platform; stored values within tolerance elsewhere."""
    if _on_golden_platform(golden):
        for got, want in zip(record["tree"], golden["tree"], strict=True):
            if want["kind"] == "array":
                assert got["sha256"] == want["sha256"], want["path"]
        return
    for index, want in enumerate(golden["tree"]):
        if want["kind"] != "array":
            continue
        stored = golden_arrays[leaf_key(index)]
        fresh = arrays[leaf_key(index)]
        if np.issubdtype(stored.dtype, np.floating):
            _assert_within_drift(fresh, stored, want["path"])
        else:
            assert np.array_equal(fresh, stored), want["path"]


def _check_photometry(golden, golden_arrays, arrays) -> None:
    """Exact on the capturing platform; within the derived tolerance elsewhere."""
    stored = golden_arrays["photometry"]
    if _on_golden_platform(golden):
        assert np.array_equal(arrays["photometry"], stored)
        return
    chex.assert_trees_all_close(
        arrays["photometry"], stored, rtol=_RTOL, atol=_noise_floor(stored)
    )


@pytest.fixture(scope="module", params=list(cases.CASES))
def parity(request):
    """The golden pair and the freshly captured pair for one case, with the case name."""
    name = request.param
    golden, golden_arrays = load_golden(name)
    assert "platform" in golden, "re-capture with the platform recorded"
    record, arrays = capture(cases.CASES[name]())
    return golden, golden_arrays, record, arrays, name


def test_template_tree_structure_is_unchanged(parity):
    """Every leaf of ``_template_data_for_jit()`` keeps its path, kind, dtype and shape."""
    golden, _, record, _, _ = parity
    assert [_structure(x) for x in record["tree"]] == [_structure(x) for x in golden["tree"]]


def test_template_leaves_are_bit_identical(parity):
    """Array leaves match the golden: digests on its platform, stored values within tolerance."""
    golden, golden_arrays, record, arrays, _ = parity
    _check_leaves(golden, golden_arrays, record, arrays)


def test_compile_signature_is_unchanged(parity):
    """``compile_signature()`` hashes to the golden digest, or is self-consistent off-platform."""
    golden, _, record, _, name = parity
    if _on_golden_platform(golden):
        assert record["signature_sha256"] == golden["signature_sha256"]
        return
    rebuilt = capture_module.signature_sha256(cases.CASES[name]())
    assert record["signature_sha256"] == rebuilt


def test_photometry_is_unchanged(parity):
    """``predict_photometry`` at the sampled point equals the golden array."""
    golden, golden_arrays, _, arrays, _ = parity
    _check_photometry(golden, golden_arrays, arrays)


def test_sampled_point_is_unchanged(parity):
    """The sampled parameters that feed the photometry match the golden."""
    golden, _, record, _, _ = parity
    if _on_golden_platform(golden):
        assert record["params"] == golden["params"]
    else:
        chex.assert_trees_all_close(record["params"], golden["params"], rtol=_RTOL, atol=0.0)


def test_engagement_summary_is_unchanged(parity):
    """The engagement summary captured with the golden is reproduced."""
    golden, _, record, _, _ = parity
    assert record["summary"] == golden["summary"]


def test_foreign_platform_branch_accepts_last_bit_drift_and_rejects_a_perturbed_leaf(
    monkeypatch,
):
    """Forces the foreign-platform branch on this machine and checks both directions.

    The stored golden values must pass the tolerance check when the platform is taken to differ
    from the capturing one, and a leaf perturbed by one part in 1e6 in a copy must fail it. The
    platform is overridden through ``monkeypatch`` on the capture module, and restored afterwards.
    """
    name = "dust_fixed_z"
    golden, golden_arrays = load_golden(name)
    monkeypatch.setattr(
        capture_module, "current_platform", lambda: "foreign-" + golden["platform"]
    )
    record, arrays = capture(cases.CASES[name]())
    assert not _on_golden_platform(golden)
    _check_photometry(golden, golden_arrays, arrays)
    _check_leaves(golden, golden_arrays, record, arrays)

    index = next(
        i for i, x in enumerate(golden["tree"]) if x["kind"] == "array" and "float" in x["dtype"]
    )
    perturbed = dict(arrays)
    leaf = np.array(perturbed[leaf_key(index)], dtype=float)
    peak = np.argmax(np.abs(leaf))
    leaf.flat[peak] *= 1.0 + 1e-6
    perturbed[leaf_key(index)] = leaf
    with pytest.raises(AssertionError):
        _check_leaves(golden, golden_arrays, record, perturbed)


def test_golden_stores_every_array_leaf():
    """Each golden carries its platform and every array leaf for off-platform checks."""
    for name in cases.CASES:
        golden, golden_arrays = load_golden(name)
        assert isinstance(golden["platform"], str), name
        assert isinstance(golden["cpu"], str), name
        assert set(golden["environment"]) == {"jaxlib", "numpy", "scipy"}, name
        for index, entry in enumerate(golden["tree"]):
            if entry["kind"] == "array":
                assert leaf_key(index) in golden_arrays, (name, entry["path"])


def test_foreign_platform_branch_takes_a_dex_leaf_at_its_absolute_precision(monkeypatch):
    """A ``log_*`` leaf drifting by a few epsilon in dex passes; one perturbed by 1e-6 fails.

    ``log_window_fraction/tir`` of ``free_z_radio_xray`` is the log10 of a band integral within
    3e-5 of unity, so its last-bit rounding is absolute, of order machine epsilon, while a
    tolerance relative to the leaf's own magnitude (1e-5) sits far below that. The first Linux
    run of these goldens (#3329) failed 13 of the 250 nodes by 1.8e-15, which is eight epsilon;
    that drift is injected here on a quarter of the nodes. The record is read only on the
    capturing platform, so the golden stands in for it.
    """
    golden, golden_arrays = load_golden("free_z_radio_xray")
    monkeypatch.setattr(
        capture_module, "current_platform", lambda: "foreign-" + golden["platform"]
    )
    assert not _on_golden_platform(golden)
    index = next(
        i for i, x in enumerate(golden["tree"]) if x["path"].endswith("log_window_fraction/tir")
    )
    drifted = dict(golden_arrays)
    leaf = np.array(golden_arrays[leaf_key(index)], dtype=float)
    leaf[::4] += 8 * np.finfo(np.float64).eps
    drifted[leaf_key(index)] = leaf
    _check_leaves(golden, golden_arrays, golden, drifted)

    perturbed = dict(golden_arrays)
    leaf = np.array(golden_arrays[leaf_key(index)], dtype=float)
    leaf[0] *= 1.0 + 1e-6
    perturbed[leaf_key(index)] = leaf
    with pytest.raises(AssertionError):
        _check_leaves(golden, golden_arrays, golden, perturbed)


def _stand_in_capture(records):
    """A ``capture_fn`` that returns the queued ``(record, arrays)`` pairs in order."""
    queue = list(records)

    def capture_fn(name, out_dir):
        return queue.pop(0)

    return capture_fn


def test_write_golden_refuses_a_capture_that_does_not_reproduce(tmp_path, monkeypatch):
    """Two captures one ulp apart in a leaf are refused and nothing is written; equal ones pass.

    #4197: three goldens stored leaves that no capture on their CPU reproduced, even at their own
    capture commit, which left the exact branch red with no change to find.
    """
    record = {"signature_sha256": "s", "tree": [{"path": "/a", "sha256": "x"}]}
    leaf = np.linspace(1.0, 2.0, 5)
    bumped = leaf.copy()
    bumped[2] = np.nextafter(bumped[2], np.inf)
    monkeypatch.setattr(capture_module, "FIXTURE_DIR", tmp_path)

    with pytest.raises(RuntimeError, match="not reproducible"):
        capture_module.write_golden(
            "case",
            "note",
            capture_fn=_stand_in_capture(
                [(record, {"leaf_000": leaf}), (record, {"leaf_000": bumped})]
            ),
        )
    assert not list(tmp_path.iterdir())

    with pytest.raises(RuntimeError, match=r"record fields \['signature_sha256'\]"):
        capture_module.reproducible_capture(
            "case",
            _stand_in_capture(
                [
                    (record, {"leaf_000": leaf}),
                    ({**record, "signature_sha256": "t"}, {"leaf_000": leaf}),
                ]
            ),
        )

    capture_module.write_golden(
        "case", "second", capture_fn=_stand_in_capture([(record, {"leaf_000": leaf})] * 2)
    )
    written, arrays = capture_module.load_golden("case")
    assert written["repin_note"] == "second"
    np.testing.assert_array_equal(arrays["leaf_000"], leaf)


def test_a_different_numerical_environment_takes_the_tolerance_branch(monkeypatch):
    """Another numpy version reads as a foreign environment, not as drift on the capture machine.

    The leaves move by a few ulp with numpy's CPU dispatch alone (#4197), so a digest is only
    meaningful in the environment that wrote it.
    """
    golden, _ = load_golden("dust_fixed_z")
    monkeypatch.setattr(capture_module, "current_platform", lambda: golden["platform"])
    monkeypatch.setattr(capture_module, "cpu_model", lambda: golden["cpu"])
    monkeypatch.setattr(capture_module, "numeric_environment", lambda: dict(golden["environment"]))
    assert _on_golden_platform(golden)
    other = {**golden["environment"], "numpy": golden["environment"]["numpy"] + ".other"}
    monkeypatch.setattr(capture_module, "numeric_environment", lambda: other)
    assert not _on_golden_platform(golden)

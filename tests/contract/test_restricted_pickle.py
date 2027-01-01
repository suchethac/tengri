# SPDX-License-Identifier: BSD-3-Clause
"""The grid build scripts unpickle downloaded files through an allow-list.

A pickle can name any importable function and have it called on load. The loader must refuse
every name a script did not list, for every pickle protocol, and still return listed data.
"""

from __future__ import annotations

import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from _restricted_pickle import safe_load

pytestmark = pytest.mark.contract

NUMPY = frozenset(
    {
        ("numpy.core.multiarray", "_reconstruct"),
        ("numpy._core.multiarray", "_reconstruct"),
        ("numpy", "ndarray"),
        ("numpy", "dtype"),
        ("_codecs", "encode"),
    }
)


class _MakesDirectory:
    def __init__(self, target):
        self.target = str(target)

    def __reduce__(self):
        return os.mkdir, (self.target,)


@pytest.mark.parametrize("protocol", [2, 4])
def test_an_unlisted_function_is_refused_and_never_called(tmp_path, protocol):
    target = tmp_path / "created"
    path = tmp_path / "bad.pickle"
    path.write_bytes(pickle.dumps({"x": _MakesDirectory(target)}, protocol=protocol))
    with pytest.raises((RuntimeError, pickle.UnpicklingError), match="mkdir"):
        safe_load(path, NUMPY)
    assert not target.exists()
    pickle.loads(path.read_bytes())
    assert target.exists(), "the control pickle does not call the function"


def test_a_listed_array_loads_unchanged(tmp_path):
    want = {"SED": np.linspace(0.0, 1.0, 7)}
    path = tmp_path / "good.pickle"
    path.write_bytes(pickle.dumps(want, protocol=2))
    got = safe_load(path, NUMPY)
    np.testing.assert_array_equal(got["SED"], want["SED"])

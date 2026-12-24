# SPDX-License-Identifier: BSD-3-Clause
"""Contract: reproduction drivers refuse a randomized Python hash seed."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.contract

_REPO_ROOT = Path(__file__).resolve().parents[2]
_GUARD = (
    "from reproduction.synthesizer._drivers.hash_seed import require_fixed_hash_seed\n"
    "require_fixed_hash_seed()\n"
)
# The guard runs before Synthesizer is imported, so its absence does not matter here.
_DRIVER = (
    "from reproduction.synthesizer._drivers import synthesizer_driver\n"
    "synthesizer_driver.agn_unified()\n"
)


def _run_with_seed(seed: str | None, code: str = _GUARD) -> subprocess.CompletedProcess[str]:
    env = {k: v for k, v in os.environ.items() if k != "PYTHONHASHSEED"}
    if seed is not None:
        env["PYTHONHASHSEED"] = seed
    env["PYTHONPATH"] = os.pathsep.join(
        p for p in (str(_REPO_ROOT), str(_REPO_ROOT / "src"), env.get("PYTHONPATH", "")) if p
    )
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=_REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_fixed_hash_seed_passes():
    """PYTHONHASHSEED=0 turns off randomization, so the guard returns."""
    result = _run_with_seed("0")
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("code", [_GUARD, _DRIVER], ids=["guard", "driver"])
@pytest.mark.parametrize("seed", [None, "random"])
def test_unfixed_hash_seed_raises(seed, code):
    """An unset or randomized seed is refused with the fix in the message."""
    result = _run_with_seed(seed, code)
    assert result.returncode != 0
    assert "RuntimeError" in result.stderr
    assert "PYTHONHASHSEED" in result.stderr

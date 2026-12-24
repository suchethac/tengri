# SPDX-License-Identifier: BSD-3-Clause
"""``DataTerm`` values are pinned at the prior's reference draw.

``data/data_term_golden.npy`` holds ``(log_prob, log_normalization)`` of every Fitter structure
in :data:`tests.contract._channel_fixtures.KINDS`. ``log_prob + log_normalization`` is the
normalized log-density of the data: the diagonal, censored and correlated terms drop their
Gaussian constant from ``log_prob`` and return it in ``log_normalization``, and the
marginalized terms (``spec_cal``, ``spec_lines``, ``spec_cal_lines``) return it inside
``log_prob`` with ``log_normalization`` zero. ``spec_lines_fitted`` returns the diagonal
constant of its spectrum, 971.9605872145892 on these data. The independent dense-Gaussian
references of ``test_channel_engine_sweep.py`` check the same structures against scipy.
``data/data_term_golden.json`` records the platform, the CPU and the jax version that captured
the array (the same convention as ``test_band_table_parity.py``). On that CPU and jax version
the values are compared exactly; another CPU of the same platform can differ in the last bits
(``tests/_cpu.py``). Elsewhere they are compared at rtol 1e-11: the largest gap measured between
Linux and macOS on jax 0.12.1 is 7.9e-13 (``spec_lines``, log probability), and the largest gap
between jax 0.11.1 and 0.12.1 on macOS is 1.4e-12 (``spec_cal_lines``), so 1e-11 leaves a margin
of about 7 to 13.
Regenerate with ``python -m tests.contract.test_data_term_golden OUT.npy`` only from a build
that is known to be right; the script writes ``OUT.json`` beside it.
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import jax
import jaxlib
import numpy as np
import pytest

from tests._cpu import cpu_model
from tests.contract import _channel_fixtures as fixtures
from tests.contract._band_table_capture import current_platform

pytestmark = pytest.mark.contract

GOLDEN = Path(__file__).parent / "data" / "data_term_golden.npy"
GOLDEN_RECORD = Path(__file__).parent / "data" / "data_term_golden.json"

#: Relative tolerance off the capturing CPU or jax version (see the module docstring).
_RTOL_FOREIGN = 1e-11


def term_values(kind: str) -> tuple:
    """``(log_prob, log_normalization)`` of one fixture structure."""
    fitter = fixtures.fitter_of(kind)
    term, physical = fixtures.build_term(fitter)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return (
            float(term.log_prob(physical, fitter._data_args)),
            float(term.log_normalization(fitter._data_args)),
        )


def captured_on_this_build() -> bool:
    """True when this process has the platform, CPU and jax version that captured the golden."""
    record = json.loads(GOLDEN_RECORD.read_text(encoding="utf-8"))
    return (
        record["platform"] == current_platform()
        and record["cpu"] == cpu_model()
        and record["jax"] == jax.__version__
    )


@pytest.mark.parametrize("kind", fixtures.KINDS)
def test_data_term_matches_the_golden_values(kind):
    """Exact on the capturing CPU and jax version; within 1e-11 relative elsewhere."""
    golden = np.load(GOLDEN)[fixtures.KINDS.index(kind)]
    actual = np.asarray(term_values(kind))
    if captured_on_this_build():
        np.testing.assert_array_equal(actual, golden)
    else:
        np.testing.assert_allclose(actual, golden, rtol=_RTOL_FOREIGN, atol=0.0)


def _write_record(out: Path) -> None:
    """Write the ``OUT.json`` sidecar naming the platform, CPU and jax version of this capture."""
    record = {
        "cpu": cpu_model(),
        "jax": jax.__version__,
        "jaxlib": jaxlib.__version__,
        "numpy": np.__version__,
        "platform": current_platform(),
    }
    out.with_suffix(".json").write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":
    out = Path(sys.argv[1])
    np.save(out, np.asarray([term_values(kind) for kind in fixtures.KINDS]))
    _write_record(out)

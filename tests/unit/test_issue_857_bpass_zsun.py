# SPDX-License-Identifier: BSD-3-Clause
"""Unit test: LOG10_ZSUN_BY_LIBRARY["bpass"] matches cloudy_grid "bpss" solar Z.

This test pins the BPASS LOG10_ZSUN_BY_LIBRARY entry to the "bpss" solar
metallicity stored in cloudy_grid.py's CLOUDY_ZSUN_BY_ISOC dict, so the two
BPASS conventions cannot drift apart.
"""

from __future__ import annotations

import math

import pytest

from tengri.components.nebular.cloudy_grid import CLOUDY_ZSUN_BY_ISOC
from tengri.parameters.translate import LOG10_ZSUN_BY_LIBRARY

pytestmark = pytest.mark.unit


def test_bpass_zsun_matches_cloudy_grid_bpss():
    """LOG10_ZSUN_BY_LIBRARY["bpass"] must equal log10 of cloudy_grid "bpss" solar Z.

    Values in LOG10_ZSUN_BY_LIBRARY are stored to 4 decimal places; use a
    tolerant comparison so the rounded -1.6990 still matches log10(0.02) = -1.69897...
    """
    expected = math.log10(CLOUDY_ZSUN_BY_ISOC["bpss"])
    actual = LOG10_ZSUN_BY_LIBRARY["bpass"]
    assert actual == pytest.approx(expected, abs=1e-4), (
        f"LOG10_ZSUN_BY_LIBRARY['bpass'] = {actual!r}, "
        f"but expected log10(Zsun=0.02) = {expected!r}"
    )


def test_library_zsun_table_is_labels_only():
    """No source module reads ``LOG10_ZSUN_BY_LIBRARY``: it labels library nodes.

    A fitted ``met_logzsol`` is always converted with the single ``Z_SUN``
    (physics_constants.py), so a reader of this table elsewhere in ``src/`` would
    be a second solar scale entering the model.
    """
    import pathlib

    import tengri

    src = pathlib.Path(tengri.__file__).parent
    readers = [
        str(p.relative_to(src))
        for p in src.rglob("*.py")
        if p.name != "translate.py"
        and any(
            "LOG10_ZSUN_BY_LIBRARY" in line and "``LOG10_ZSUN_BY_LIBRARY``" not in line
            for line in p.read_text(encoding="utf-8").splitlines()
        )
    ]
    assert readers == [], f"LOG10_ZSUN_BY_LIBRARY is read outside translate.py: {readers}"

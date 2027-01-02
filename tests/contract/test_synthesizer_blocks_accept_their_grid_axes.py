# SPDX-License-Identifier: BSD-3-Clause
"""The four Synthesizer AGN line blocks accept the grid axes they read, and only those.

``parse_groups`` consults the declared rows without opening a grid, so these run
without the Synthesizer files.
"""

from __future__ import annotations

import pytest

from tengri import FREE, Fixed
from tengri.config.exceptions import ParameterError
from tengri.parameters.groups import parse_groups

pytestmark = pytest.mark.contract

#: (category, block type, short key, full name, a value inside the test grids).
_AXIS_KEYS = [
    ("nlr", "synthesizer", "nlr_logU", "agn_nlr_logU", -1.5),
    ("nlr", "synthesizer", "nlr_logZ", "agn_nlr_logZ", -2.5),
    ("nlr", "synthesizer_spectra", "nlr_logU", "agn_nlr_logU", -1.5),
    ("nlr", "synthesizer_spectra", "nlr_logn", "agn_nlr_logn", 4.0),
    ("nlr", "synthesizer_spectra", "nlr_logZ", "agn_nlr_logZ", -2.5),
    ("blr", "synthesizer", "blr_logU", "agn_blr_logU", -1.5),
    ("blr", "synthesizer", "blr_logZ", "agn_blr_logZ", -2.5),
    ("blr", "synthesizer_spectra", "blr_logU", "agn_blr_logU", -1.5),
    ("blr", "synthesizer_spectra", "blr_logn", "agn_blr_logn", 4.0),
    ("blr", "synthesizer_spectra", "blr_logn", "agn_blr_logn", 9.0),
    ("blr", "synthesizer_spectra", "blr_logZ", "agn_blr_logZ", -2.5),
]


def _agn(category: str, block_type: str, key: str, value: float, *, spelling: str) -> dict:
    """A minimal composable AGN group with ``key`` written in its sub-block."""
    nlr: dict = {"type": "analytic"}
    blr: dict = {"type": "analytic"}
    sub = {spelling: Fixed(value)}
    if category == "nlr":
        nlr = {"type": block_type, **sub}
    else:
        blr = {"type": block_type, **sub}
    return {
        "type": "composable",
        "disc": {"type": "multicolor"},
        "nlr": nlr,
        "blr": blr,
    }


@pytest.mark.parametrize(("category", "block_type", "short_key", "full_name", "value"), _AXIS_KEYS)
def test_synthesizer_block_accepts_added_grid_axis_short_spelling(
    category, block_type, short_key, full_name, value
):
    """The axis key written inside its own sub-block is accepted and lands on
    the declared full name at the written value."""
    p = parse_groups(
        agn=_agn(category, block_type, short_key, value, spelling=short_key),
        redshift=Fixed(0.5),
        sfh={"type": ["dpl", "field"], "all_params": FREE},
    )
    assert p.is_fixed(full_name), f"{full_name} should be fixed when written"
    fixed = p.get_fixed_values()
    assert full_name in fixed
    assert float(fixed[full_name]) == value


@pytest.mark.parametrize(
    ("category", "block_type", "short_key", "full_name", "value"),
    _AXIS_KEYS,
)
def test_synthesizer_block_accepts_added_grid_axis_full_spelling(
    category, block_type, short_key, full_name, value
):
    """The full ``agn_*`` spelling is accepted inside the sub-block too."""
    p = parse_groups(
        agn=_agn(category, block_type, short_key, value, spelling=full_name),
        redshift=Fixed(0.5),
        sfh={"type": ["dpl", "field"], "all_params": FREE},
    )
    fixed = p.get_fixed_values()
    assert full_name in fixed
    assert float(fixed[full_name]) == value


def test_axis_of_the_spectra_sibling_is_still_refused_for_the_lines_variant():
    """An unread key is still refused: the ``/lines`` variant does not read the
    density axis its ``_spectra`` sibling does, so writing ``nlr_logn`` there
    must stay a loud ParameterError."""
    with pytest.raises(ParameterError, match="does not read the key 'nlr_logn'"):
        parse_groups(
            agn=_agn("nlr", "synthesizer", "nlr_logn", 4.0, spelling="nlr_logn"),
            redshift=Fixed(0.5),
            sfh={"type": ["dpl", "field"], "all_params": FREE},
        )


def test_grid_axis_refused_for_the_analytic_block():
    """An unread key is still refused: the analytic NLR/BLR blocks read none of
    the Synthesizer grid axes, so ``blr_logZ`` on ``blr='analytic'`` must stay
    a loud ParameterError."""
    with pytest.raises(ParameterError, match="does not read the key 'blr_logZ'"):
        parse_groups(
            agn=_agn("blr", "analytic", "blr_logZ", -2.5, spelling="blr_logZ"),
            redshift=Fixed(0.5),
            sfh={"type": ["dpl", "field"], "all_params": FREE},
        )

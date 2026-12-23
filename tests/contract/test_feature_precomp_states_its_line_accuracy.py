# SPDX-License-Identifier: BSD-3-Clause
"""Contract: FeaturePrecomp docstring states the line-flux accuracy it was measured to.

On a baked-in grid the line LUT agrees with the exact line fluxes to better than
1e-9 relative (five thetas, wNE grid, #2376). This accuracy is not obvious from the
implementation, so it must be stated in the class docstring where a user
chooses the approximation.
"""

import inspect
import re

import pytest

from tengri.forward.sed_model import FeaturePrecomp

pytestmark = pytest.mark.contract


def test_feature_precomp_docstring_contains_stated_line_accuracy() -> None:
    """The docstring's Accuracy paragraph gives the measured line-flux error and its source."""
    doc = inspect.getdoc(FeaturePrecomp)
    # Only this paragraph: others quote accuracies of their own (DIG mixing).
    paragraph = re.search(r"\*\*Accuracy\.\*\*.*?(?=\n\s*\n|\Z)", doc, re.DOTALL)
    assert paragraph is not None, "FeaturePrecomp docstring has no Accuracy paragraph"
    text = paragraph.group()
    assert re.search(r"line\s+fluxes", text)
    assert re.search(r"\b1e-9\b", text), f"the measured bound (1e-9) is not stated:\n{text}"
    assert "#2376" in text, f"the measurement source (#2376) is not cited:\n{text}"

# SPDX-License-Identifier: BSD-3-Clause
"""#4355: the dead ``fast_dust_emission`` option is gone from ``WavePrecomp``.

It never had any effect: ``SEDModel`` sets ``fast_emission=True`` on
``DustSEDComponent`` and nothing reads it there, so removing it cannot change a
result. Constructing ``WavePrecomp(fast_dust_emission=True)`` must raise
``TypeError`` so a caller can no longer pass a knob that does nothing.
"""

import pytest

from tengri import WavePrecomp

pytestmark = pytest.mark.regression_bug


def test_fast_dust_emission_raises_type_error():
    """The removed option must not be silently accepted or ignored."""
    with pytest.raises(TypeError, match="fast_dust_emission"):
        WavePrecomp(fast_dust_emission=True)

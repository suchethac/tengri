# SPDX-License-Identifier: BSD-3-Clause
"""Tests for IMF normalization and SPS amplitudes."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tengri.components.stellar.sps.dsps_wrapper import load_ssp_data

pytestmark = pytest.mark.bounds


class TestSSPMetallicity:
    """SSP metallicity grid ensures canonical Zsun offset."""

    def test_ssp_log_metallicity_range(self, real_ssp_only):
        """Standard SSP grids cover ~[-2.3, +0.3] in log10(Z/Z_sun).

        Asserts the real MILES grid's absolute lgmet range, so it needs the real
        grid — the synthetic #613 fixture has its own (different) lgmet axis.

        tengri stores ``ssp_lgmet`` in ABSOLUTE log10(Z), with LOG10_ZSUN = -1.848
        (MILES convention). So ssp_lgmet range should be ~[-4.1, -1.55].
        """

        ssp_path = Path("data/ssp_prsc_miles_chabrier_wNE_logGasU-3.0_logGasZ0.0.h5")
        if not ssp_path.exists():
            pytest.skip("SSP file not available")
        ssp = load_ssp_data(str(ssp_path))
        lgmet = np.array(ssp.ssp_lgmet)
        assert -4.5 < lgmet.min() < -3.0
        assert -2.0 < lgmet.max() < -1.0
        # Convert to Z/Zsun (LOG10_ZSUN = -1.848)
        log_zsol = lgmet + 1.848
        assert log_zsol.min() < -1.5 and log_zsol.max() > 0.0

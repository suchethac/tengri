# SPDX-License-Identifier: BSD-3-Clause
"""The Lusso & Risaliti 2016 α_OX relation is derived from the paper's γ-β fit (#3877).

The paper prints ``log10 L_2keV = gamma log10 L_2500 + beta`` with gamma = 0.642 and
beta = 6.965 for the sample with E(B-V) <= 0.1, S/N > 5 and 1.9 <= Gamma_X <= 2.8
(743 quasars), not an α_OX relation. With ``alpha_ox = 0.3838 log10(L_2keV / L_2500)``,
``alpha_ox = 0.3838 ((gamma - 1) log10 L_2500 + beta)``.

References
----------
Lusso, E., & Risaliti, G. 2016, ApJ, 819, 154.
https://doi.org/10.3847/0004-637X/819/2/154
"""

import numpy as np
import pytest

from tengri.components.xray.xray import ALPHA_OX_RELATIONS, alpha_ox_from_l2500

pytestmark = [pytest.mark.regression_paper]


@pytest.mark.parametrize("log_l2500", [29.0, 30.0, 31.0])
def test_lr16_equals_gamma_beta_derivation(log_l2500):
    """alpha_ox(LR16) = 0.3838 ((0.642 - 1) log L_2500 + 6.965) to 1e-12."""
    got = float(alpha_ox_from_l2500(10.0**log_l2500, relation="lusso_risaliti_2016"))
    expected = 0.3838 * ((0.642 - 1.0) * log_l2500 + 6.965)
    np.testing.assert_allclose(got, expected, rtol=0.0, atol=1e-12)


def test_lr16_coefficients_are_not_the_unsourced_pair():
    """The former pair (-0.137, 2.594) is not in the paper and is no longer used."""
    a29 = float(alpha_ox_from_l2500(1e29, relation="lusso_risaliti_2016"))
    a31 = float(alpha_ox_from_l2500(1e31, relation="lusso_risaliti_2016"))
    slope = (a31 - a29) / 2.0
    intercept = a29 - slope * 29.0
    np.testing.assert_allclose(slope, -0.1374, atol=1e-4)
    np.testing.assert_allclose(intercept, 2.6732, atol=1e-4)


def test_lr17_removed_raises_with_issue_and_alternatives():
    """The removed relation raises ValueError naming #3877 and the available relations."""
    with pytest.raises(ValueError, match="#3877") as excinfo:
        alpha_ox_from_l2500(1e30, relation="lusso_risaliti_2017")
    message = str(excinfo.value)
    assert "no published source" in message
    for relation in ALPHA_OX_RELATIONS:
        assert relation in message


def test_lr17_not_registered():
    assert "lusso_risaliti_2017" not in ALPHA_OX_RELATIONS

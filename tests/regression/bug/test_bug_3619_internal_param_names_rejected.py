# SPDX-License-Identifier: BSD-3-Clause
"""Regression for #3619: an internal parameter name in ``params`` must not be ignored.

``model.predict(params={"tau_bc": 3.0})`` on a model whose ``dust_tau_bc`` is
Fixed(0.5) silently ran at 0.5: the translation recognized the internal name
``tau_bc`` but never read it. The unknown-key check must reject it, with the
did-you-mean hint, the same as any other name the model does not translate.
"""

from __future__ import annotations

import warnings

import pytest

import tengri
from tengri.config.exceptions import UnknownParameterError

pytestmark = pytest.mark.regression_bug


@pytest.fixture(scope="module")
def fixed_tau_bc_model():
    ssp = tengri.load_ssp("mist_c3k_hr_chabrier_wNE")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return tengri.SEDModel.build(
            ssp,
            sfh={"type": "tsnorm", "all_params": tengri.Fixed(tengri.DEFAULT)},
            dust_attenuation={
                "law": "power_law",
                "type": "two_component",
                "all_params": tengri.Fixed(tengri.DEFAULT),
                "tau_bc": tengri.Fixed(0.5),
            },
            redshift=tengri.Fixed(0.01),
        )


def test_internal_tau_bc_key_raises_not_ignored(fixed_tau_bc_model):
    """The internal name ``tau_bc`` raises instead of being silently dropped."""
    with pytest.raises(UnknownParameterError, match="tau_bc"):
        fixed_tau_bc_model.predict(params={"tau_bc": 3.0})

# SPDX-License-Identifier: BSD-3-Clause
"""``from_config`` injects the declared ``agn_log_lbol`` prior, not a second range.

With AGN enabled and neither ``agn_log_lbol`` nor ``agn_lum_ratio`` given,
``SEDModel.from_config`` must take the bound from the component declaration
(``Uniform(8.0, 14.0, default=10.0)``) so the two cannot drift apart (#3622).
"""

from __future__ import annotations

import pytest

from tengri.components.agn._params import PARAMS as AGN_PARAMS
from tengri.parameters.priors import Uniform
from tengri.protocols.component import declared_prior

pytestmark = pytest.mark.regression_bug


class _Captured(Exception):
    """Raised by the stub ``Parameters`` to expose its init kwargs."""

    def __init__(self, kwargs):
        self.kwargs = kwargs
        super().__init__("captured Parameters(**kwargs)")


class _StubParameters:
    def __init__(self, **kwargs):
        raise _Captured(kwargs)


@pytest.fixture
def _no_real_construction(monkeypatch):
    monkeypatch.setattr("tengri.parameters.parameters.Parameters", _StubParameters)
    monkeypatch.setattr(
        "tengri.components.stellar.sps.dsps_wrapper.load_ssp_data", lambda path: object()
    )


def test_from_config_injects_declared_agn_log_lbol_prior(_no_real_construction):
    from tengri import SEDModel

    declared = declared_prior(AGN_PARAMS, "agn_log_lbol")
    assert (float(declared.lo), float(declared.hi)) == (8.0, 14.0)

    with pytest.raises(_Captured) as exc_info:
        SEDModel.from_config(ssp="unused.h5", agn="kd18_disc")

    injected = exc_info.value.kwargs["agn_log_lbol"]
    assert isinstance(injected, Uniform)
    assert (float(injected.lo), float(injected.hi)) == (8.0, 14.0)
    assert float(injected.default) == float(declared.default)

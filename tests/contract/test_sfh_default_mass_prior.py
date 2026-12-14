# SPDX-License-Identifier: BSD-3-Clause
"""Every SFH family's default ``log_total_mass`` prior is the one shared range (#3869).

The upper edge was 12.5, written out separately in 21 families; a mock at 12.23 put half
its posterior within 2 % of it, sampled or profiled alike. The owner raised it
("Raise mass prior", 2026-12-14). One constant now sets it for every family, so a family
cannot silently keep an old edge.
"""

import pytest

from tengri.components.stellar.sfh.registry import LOG_TOTAL_MASS_PRIOR_RANGE, SFH_REGISTRY
from tengri.parameters.priors import Uniform

pytestmark = pytest.mark.contract


def _mass_defaults():
    for family, entry in SFH_REGISTRY.items():
        for name, pdef in (getattr(entry.callable, "params", None) or {}).items():
            if name.endswith("_log_total_mass") and isinstance(pdef.default, Uniform):
                yield family, name, pdef.default


#: The parametric families that shared the 7-12.5 default and now read the one range.
#: The nonparametric and PSB families keep their own 8-12 and the Gaussian burst
#: component its 6-11: separate choices, not raised here.
_SHARED = {
    "buat08",
    "const",
    "const_exp",
    "constant_then_exponential",
    "declining_exp",
    "delayed",
    "delayed_bq",
    "dexp",
    "dpl",
    "dpl_lookback",
    "exp",
    "lnorm",
    "norm",
    "periodic",
    "psb",
    "psb_wild2020",
    "sfh2exp",
    "snorm",
    "snorm_burst",
    "top_hat",
    "trunc_exp",
    "tsnorm",
    "tsnorm_burst",
}


def test_parametric_families_use_the_shared_mass_range():
    got = {f: tuple(d.bounds) for f, _, d in _mass_defaults() if f in _SHARED}
    assert set(got) == _SHARED, sorted(_SHARED - set(got))
    wrong = {f: b for f, b in got.items() if b != LOG_TOTAL_MASS_PRIOR_RANGE}
    assert not wrong, wrong


def test_no_family_stops_at_the_old_edge():
    assert not [(f, n) for f, n, d in _mass_defaults() if d.bounds[1] == 12.5]


def test_range_admits_the_most_massive_galaxies():
    lo, hi = LOG_TOTAL_MASS_PRIOR_RANGE
    assert lo <= 7.0
    assert hi >= 13.0

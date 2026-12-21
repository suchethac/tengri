# SPDX-License-Identifier: BSD-3-Clause
"""The line catalog of ``pred.lines`` is readable in float32 (#4228).

A linear line luminosity above 3.4e38 erg/s is inf in float32. The log catalog
must come from the published dex carrier, with and without a dust screen.
"""

import warnings

import jax
import numpy as np
import pytest

import tengri
from tengri import DEFAULT, Fixed

pytestmark = pytest.mark.regression_bug

HALPHA_AA = 6564.61
FLOAT32_MAX = float(np.finfo(np.float32).max)
MESSAGE = "overflows float32"
DUST = {
    "no_dust": {},
    "two_component": {
        "dust_attenuation": {
            "type": "two_component",
            "law": "calzetti",
            "tau_bc": 0.5,
            "tau_diff": 0.3,
            "other_params": Fixed(DEFAULT),
        }
    },
}


@pytest.fixture(scope="module", params=list(DUST))
def model(request):
    try:
        ssp = tengri.load_ssp()
    except FileNotFoundError as exc:
        pytest.skip(f"default bare-stellar SSP not available: {exc}")
    return tengri.SEDModel.build(
        ssp,
        sfh={"type": "const", "all_params": Fixed(DEFAULT), "log_total_mass": 11.0},
        neb={"type": "cue", "all_params": Fixed(DEFAULT)},
        redshift=Fixed(0.05),
        **DUST[request.param],
    )


def test_log_catalog_is_finite_in_float32_and_matches_float64(model):
    with jax.enable_x64(True):
        lines = model.predict({}).lines
        linear64 = np.asarray(lines.all_lums)
        log64 = np.asarray(lines.log_all_lums)
        halpha64 = float(lines.get(HALPHA_AA))
    np.testing.assert_allclose(log64, np.log10(linear64), atol=1e-9)

    with jax.enable_x64(False), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lines = model.predict({}).lines
        linear32 = np.asarray(lines.all_lums)
        log32 = np.asarray(lines.log_all_lums)
        log_halpha32 = float(lines.get_log(HALPHA_AA))
        assert np.isnan(float(lines.get_log(2.0e7, tol_aa=1.0)))

    assert log32.dtype == np.float32
    assert halpha64 > FLOAT32_MAX
    assert np.isinf(linear32[linear64 > FLOAT32_MAX]).all()
    bright = log64 > 30.0
    np.testing.assert_allclose(log32[bright], log64[bright], atol=1e-3)
    assert log_halpha32 == pytest.approx(np.log10(halpha64), abs=1e-3)


@pytest.mark.parametrize("read", [lambda ln: ln.all_lums, lambda ln: ln.get(HALPHA_AA)])
def test_linear_overflow_warns_in_float32_only(model, read):
    def hits(x64):
        with jax.enable_x64(x64), warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            read(model.predict({}).lines)
        return sum(MESSAGE in str(w.message) for w in caught)

    assert hits(x64=False) == 1
    assert hits(x64=True) == 0

# SPDX-License-Identifier: BSD-3-Clause
"""BPT and excitation diagnostics on a prediction with a Cue nebular catalog.

Each ratio is the documented formula evaluated on the same prediction's line
luminosities. The zero-flux guard is checked on the production ratio function
with a dark [SII] line.
"""

from __future__ import annotations

import warnings
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri import DEFAULT, Fixed, SEDModel
from tengri.components.nebular.component import _bpt_sii_fn, _line_ratio_floor
from tengri.utils.sed_quantities import KEY_LINES

pytestmark = pytest.mark.bounds


@pytest.fixture(scope="module")
def lines(synthetic_ssp_wide):
    """Line properties of a dust-free Cue prediction (Case B is the dust-free limit)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = SEDModel.build(
            synthetic_ssp_wide,
            sfh={
                "type": "delayed",
                "tau_gyr": Fixed(1.0),
                "age_gyr": Fixed(5.0),
                "log_total_mass": Fixed(0.0),
                "all_params": Fixed(DEFAULT),
            },
            dust_attenuation={
                "law": "calzetti",
                "type": "two_component",
                "all_params": Fixed(DEFAULT),
                "tau_diff": 0.0,
                "tau_bc": 0.0,
            },
            neb={"type": "cue", "all_params": Fixed(DEFAULT)},
            redshift=Fixed(0.0),
        )
        return model.predict({}).lines


def _f(x) -> float:
    return float(jnp.asarray(x))


def test_bpt_nii_is_log_nii_over_halpha(lines):
    expected = np.log10(_f(lines.nii_6584) / _f(lines.halpha))
    np.testing.assert_allclose(_f(lines.bpt_nii), expected, rtol=1e-6)


def test_bpt_sii_is_log_of_the_sii_doublet_over_halpha(lines):
    expected = np.log10((_f(lines.sii_6717) + _f(lines.sii_6731)) / _f(lines.halpha))
    np.testing.assert_allclose(_f(lines.bpt_sii), expected, rtol=1e-6)


def test_o3hb_is_log_oiii_5007_over_hbeta(lines):
    expected = np.log10(_f(lines.oiii_5007) / _f(lines.hbeta))
    np.testing.assert_allclose(_f(lines.o3hb), expected, rtol=1e-6)


def test_r23_sums_the_three_oxygen_lines_over_hbeta(lines):
    oxygen = _f(lines.oii) + _f(lines.oiii_4959) + _f(lines.oiii_5007)
    np.testing.assert_allclose(_f(lines.r23), np.log10(oxygen / _f(lines.hbeta)), rtol=1e-6)


def test_o32_is_log_oiii_5007_over_oii(lines):
    expected = np.log10(_f(lines.oiii_5007) / _f(lines.oii))
    np.testing.assert_allclose(_f(lines.o32), expected, rtol=1e-6)


def test_balmer_decrement_is_halpha_over_hbeta(lines):
    np.testing.assert_allclose(
        _f(lines.balmer_decrement), _f(lines.halpha) / _f(lines.hbeta), rtol=1e-6
    )


def test_balmer_decrement_at_zero_dust_is_at_least_case_b(lines):
    """Case B recombination gives H-alpha/H-beta = 2.86; dust can only raise it."""
    assert _f(lines.balmer_decrement) >= 2.86


def test_zero_sii_flux_returns_the_float64_ratio_floor():
    """A dark [SII] pair gives log10(1e-300 / H-alpha): the documented floor, not -inf."""
    keys = [k for k, waves in KEY_LINES.items() for _ in waves]
    waves = [w for ws in KEY_LINES.values() for w in ws]
    lums = [0.0 if k in ("sii_6717", "sii_6731") else 1.0 for k in keys]
    with jax.enable_x64(True):
        state = SimpleNamespace(
            derived={"line_waves": jnp.asarray(waves), "line_lums": jnp.asarray(lums)}
        )
        value = float(_bpt_sii_fn(state, None))
        assert value == pytest.approx(float(np.log10(_line_ratio_floor())), abs=1e-9)

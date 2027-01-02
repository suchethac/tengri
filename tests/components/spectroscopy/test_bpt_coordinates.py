# SPDX-License-Identifier: BSD-3-Clause
"""BPT and excitation diagnostics on a prediction with a Cue nebular catalog.

Each ratio is the documented formula evaluated on the same prediction's line
luminosities. The zero-flux behavior is checked on every ratio property the
nebular component registers, through the production ratio functions.
"""

from __future__ import annotations

import warnings
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri import DEFAULT, Fixed, SEDModel
from tengri.forward.properties import PROPERTY_REGISTRY, line_property_names
from tengri.utils.sed_quantities import KEY_LINES

pytestmark = pytest.mark.bounds

# The eleven linear line-luminosity properties. Every other line-group name is a
# ratio or a log10 form, except ``log_no`` (the Cue abundance input).
_LUMINOSITY_LINES = (
    "lya",
    "civ_1549",
    "oii",
    "hbeta",
    "oiii_4959",
    "oiii_5007",
    "nii_6548",
    "halpha",
    "nii_6584",
    "sii_6717",
    "sii_6731",
)

# Each ratio property with the line keys it divides, as (numerator, denominator, log10).
# The Balmer decrement is linear.
_RATIOS = {
    "bpt_nii": (("nii_6584",), ("halpha",), True),
    "bpt_sii": (("sii_6717", "sii_6731"), ("halpha",), True),
    "o3hb": (("oiii_5007",), ("hbeta",), True),
    "r23": (("oii", "oiii_4959", "oiii_5007"), ("hbeta",), True),
    "o32": (("oiii_5007",), ("oii",), True),
    "balmer_decrement": (("halpha",), ("hbeta",), False),
}

# Distinct live values, so a wrong line in a ratio changes the number.
_LIVE = {
    "lya": 2.0,
    "civ_1549": 3.0,
    "oii": 5.0,
    "hbeta": 7.0,
    "oiii_4959": 11.0,
    "oiii_5007": 13.0,
    "nii_6548": 17.0,
    "halpha": 19.0,
    "nii_6584": 23.0,
    "sii_6717": 29.0,
    "sii_6731": 31.0,
}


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
            neb={"type": "cue", "ionizing_combine": "per_age", "all_params": Fixed(DEFAULT)},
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


def test_ratio_table_lists_every_registered_ratio_property():
    """Fails when the nebular component registers a ratio this file does not cover."""
    registered = {
        name
        for name in line_property_names()
        if not name.startswith("log_") and name not in _LUMINOSITY_LINES
    }
    assert registered == set(_RATIOS)


def _derived(lum_by_line: dict) -> dict:
    """The ``line_waves`` and ``line_lums`` a prediction publishes, one luminosity per key.

    A doublet's luminosity is split over its wavelengths, so the key total is the
    given value, matching the sum :func:`extract_line_luminosity` takes.
    """
    waves = [w for ws in KEY_LINES.values() for w in ws]
    lums = [jnp.asarray(lum_by_line[key]) / len(ws) for key, ws in KEY_LINES.items() for _ in ws]
    return {"line_waves": jnp.asarray(waves), "line_lums": jnp.stack(lums)}


def _ratio(name: str, lum_by_line: dict):
    """The registered production ratio function, evaluated on the given line luminosities."""
    fn = PROPERTY_REGISTRY[name][0].fn
    return fn(SimpleNamespace(derived=_derived(lum_by_line)), None)


def _dark(*keys: str) -> dict:
    """Live luminosities, with the named line keys set to zero."""
    return {key: (0.0 if key in keys else _LIVE[key]) for key in _LUMINOSITY_LINES}


@pytest.mark.parametrize("name", sorted(_RATIOS))
def test_dark_numerator_is_nan(name):
    """A ratio whose numerator is not emitted is undefined, not the floor (#1404)."""
    num, _, _ = _RATIOS[name]
    assert np.isnan(float(_ratio(name, _dark(*num))))


@pytest.mark.parametrize("name", sorted(_RATIOS))
def test_dark_denominator_is_nan(name):
    """A ratio whose denominator is not emitted is undefined, not numerator / floor (#1404)."""
    _, den, _ = _RATIOS[name]
    assert np.isnan(float(_ratio(name, _dark(*den))))


@pytest.mark.parametrize("name", sorted(_RATIOS))
def test_dark_over_dark_is_nan_not_zero_dex(name):
    """Two dark lines have no ratio; 0 dex would read as two equal lines (#1404)."""
    num, den, _ = _RATIOS[name]
    assert np.isnan(float(_ratio(name, _dark(*num, *den))))


@pytest.mark.parametrize("name", sorted(_RATIOS))
def test_gradient_at_a_dark_line_is_zero(name):
    """Where the ratio is NaN it is a constant: its gradient in every line is exactly 0.

    The value carries the undefined mark. A NaN gradient would also spoil the
    derivatives of every other term that shares these luminosities.
    """
    num, den, _ = _RATIOS[name]
    for dark in (num, den, (*num, *den)):
        lums = {key: jnp.asarray(value) for key, value in _dark(*dark).items()}
        grads = jax.grad(lambda x: _ratio(name, x))(lums)
        assert {key: float(g) for key, g in grads.items()} == dict.fromkeys(lums, 0.0)

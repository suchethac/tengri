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
from tengri.components.nebular.component import _line_ratio_floor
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
# The Balmer decrement is linear and clamps only its denominator.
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


def _total(keys) -> float:
    return float(sum(_LIVE[key] for key in keys))


@pytest.mark.parametrize("name", sorted(_RATIOS))
def test_dark_numerator_gives_the_floor(name):
    """A dark numerator clamps to the floor: log10(floor / denominator) for a log ratio.

    The linear Balmer decrement clamps only its denominator, so a dark H-alpha gives 0.
    """
    num, den, is_log = _RATIOS[name]
    with jax.enable_x64(True):
        floor = float(_line_ratio_floor())
        value = float(_ratio(name, _dark(*num)))
    if is_log:
        assert value == pytest.approx(np.log10(floor / _total(den)), rel=1e-12)
    else:
        assert value == 0.0


@pytest.mark.parametrize("name", sorted(_RATIOS))
def test_dark_denominator_gives_the_clamped_ratio(name):
    """A dark denominator clamps to the floor: log10(numerator / floor) for a log ratio.

    The linear Balmer decrement gives numerator / floor, finite and very large.
    """
    num, den, is_log = _RATIOS[name]
    with jax.enable_x64(True):
        floor = float(_line_ratio_floor())
        value = float(_ratio(name, _dark(*den)))
    expected = _total(num) / floor
    if is_log:
        expected = np.log10(expected)
    assert value == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("name", sorted(_RATIOS))
def test_dark_over_dark_is_zero_dex_not_nan(name):
    """A dark line over a dark line is the finite ratio floor / floor = 1: 0 dex, or 0.

    This is the case the floor exists for (#1568): without the clamp it was 0 / 0 = NaN.
    """
    num, den, _ = _RATIOS[name]
    with jax.enable_x64(True):
        value = float(_ratio(name, _dark(*num, *den)))
    assert np.isfinite(value)
    assert value == 0.0


@pytest.mark.parametrize("name", sorted(_RATIOS))
def test_gradient_wrt_the_live_line_is_the_clamped_derivative(name):
    """With one side dark, the gradient in a live line on the other side is finite and exact.

    A log ratio gives -1/(D ln 10) with a dark numerator and 1/(N ln 10) with a dark
    denominator, where D and N are the live totals. The Balmer decrement with a dark
    numerator is identically 0 in the denominator, so its gradient is exactly 0 there.
    """
    num, den, is_log = _RATIOS[name]

    def grad_in(key: str, dark: dict) -> float:
        def value(x):
            return _ratio(name, {**dark, key: x})

        return float(jax.grad(value)(jnp.asarray(_LIVE[key], dtype=jnp.float64)))

    with jax.enable_x64(True):
        floor = float(_line_ratio_floor())
        g_dark_num = grad_in(den[0], _dark(*num))
        g_dark_den = grad_in(num[0], _dark(*den))
    assert np.isfinite(g_dark_num) and np.isfinite(g_dark_den)
    ln10 = np.log(10.0)
    if is_log:
        assert g_dark_num != 0.0 and g_dark_den != 0.0
        np.testing.assert_allclose(
            [g_dark_num, g_dark_den],
            [-1.0 / (_LIVE[den[0]] * ln10), 1.0 / (_total(num) * ln10)],
            rtol=1e-9,
        )
    else:
        assert g_dark_num == 0.0
        assert g_dark_den != 0.0
        np.testing.assert_allclose(g_dark_den, 1.0 / floor, rtol=1e-9)

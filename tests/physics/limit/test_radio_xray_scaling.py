# SPDX-License-Identifier: BSD-3-Clause
"""Radio and X-ray emission scale with their drivers and vanish without them.

Every registered radio and X-ray model is swept from the public menus
(``tengri.list_radio_models`` and ``tengri.list_xray_models``), so a new model is
checked without a test edit. Each statement follows a docstring:

- Star-formation synchrotron is linear in the IR luminosity it is built on
  (``radio_sfr_bell2003``: L_nu proportional to L_IR).
- The HMXB and hot-gas X-ray terms are linear in the SFR, and the LMXB term is
  linear in the stellar mass (``xray_xrb_terms``, ``xray_hotgas``).
- The AGN radio term is linear in the AGN bolometric luminosity and scales as
  10**radio_loudness (``radio_agn``: L_5GHz = L_B * 10**loudness).
- The alpha_OX X-ray corona scales as L_2500**(1 + (-0.137)/0.3838) (``xray_agn_corona``),
  and the alpha_IRX corona is linear in the 12 micron luminosity (``xray_agn_corona_lopez24``).
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

import tengri
from tengri.components.radio import RADIO_MODELS
from tengri.components.radio._params import PARAMS as RADIO_PARAMS
from tengri.components.sed_model_component import SEDModelComponent
from tengri.components.xray import XRAY_MODELS
from tengri.components.xray._params import PARAMS as XRAY_PARAMS
from tengri.forward.component_factory import _REGISTRY
from tengri.protocols.component import declared_default

pytestmark = pytest.mark.limit

_RTOL = 1e-9
_REDSHIFT = 0.1
_L_IR = 1e44  # erg/s
_L_AGN = 1e45  # erg/s
_LOUDNESS_STEP = 0.5  # dex
_L_2500 = 1e30  # erg/s/Hz
_LOG_L_12UM = 43.0  # log10(nu L_nu(12 um) / erg/s)
_SFR = 1.0  # Msun/yr
_M_STAR = 1e10  # Msun
_WAVE_RADIO = np.logspace(2.0, 10.0, 96)  # Angstrom
_WAVE_XRAY = np.logspace(0.5, 10.0, 96)  # Angstrom

# Just et al. (2007) as written in xray.py (xray_agn_corona docstring): alpha_OX = -0.137
# log10(L_2500) + 2.638 and L_2keV = L_2500 * 10**(alpha_OX / 0.3838). The corona is
# then L_2keV ~ L_2500**(1 + (-0.137) / 0.3838).
_ALPHA_OX_EXPONENT = 1.0 + (-0.137) / 0.3838

# How each X-ray model receives its AGN driver. "l2500" is the linear 2500 A luminosity
# [erg/s/Hz]; "l12um" is log10 of nu L_nu(12 um) [erg/s].
_AGN_DRIVER = {
    "simple": "l2500",
    "yang20": "l2500",
    "xray_aird": "l2500",
    "agn_xray_corona": "l2500",
    "lopez24": "l12um",
}
# Corona power in its driver's linear luminosity.
_CORONA_EXPONENT = {"l2500": _ALPHA_OX_EXPONENT, "l12um": 1.0}
# Corona-only component: no SFR or stellar-mass input, so no XRB term to check.
_NO_XRB_TERMS = frozenset({"agn_xray_corona"})
_XRAY_KW = {"l2500": "l_2500_30deg", "l12um": "log_l_12um_erg"}

_RADIO_NAMES = [m["name"] for m in tengri.list_radio_models() if m["name"] != "none"]
_XRAY_NAMES = [m["name"] for m in tengri.list_xray_models() if m["name"] != "none"]
_XRB_NAMES = [n for n in _XRAY_NAMES if n not in _NO_XRB_TERMS]


def _is_component(name):
    cls = _REGISTRY.get(name)
    return isinstance(cls, type) and issubclass(cls, SEDModelComponent)


def _group_defaults(params, prefix):
    """Prefix-stripped default parameter dict of one group's declarations."""
    return {d.name[len(prefix) :]: declared_default(params, d.name) for d in params}


def _radio_sed(name, *, L_ir=0.0, L_agn=0.0, loudness=None):
    """Radio SED [erg/s/Hz] of one registered model on ``_WAVE_RADIO``."""
    wave = _WAVE_RADIO
    if not _is_component(name):
        kwargs = {"L_ir": L_ir, "L_agn_bol": L_agn, "redshift": _REDSHIFT}
        if loudness is not None:
            kwargs["radio_loudness"] = loudness
        return np.asarray(RADIO_MODELS[name].callable(wave, **kwargs))
    p = _group_defaults(RADIO_PARAMS, "radio_")
    p["redshift"] = _REDSHIFT
    if loudness is not None:
        p["loudness"] = loudness
    sed, _ = _REGISTRY[name]().predict(
        p,
        jnp.zeros_like(jnp.asarray(wave)),
        jnp.asarray(wave),
        L_ir=L_ir,
        L_agn_bol=L_agn,
    )
    return np.asarray(sed)


def _xray_sed(name, *, sfr=0.0, stellar_mass=0.0, agn=None):
    """X-ray SED [erg/s/Hz] of one registered model on ``_WAVE_XRAY``.

    ``agn`` is the model's AGN driver (see ``_AGN_DRIVER``); ``None`` leaves the AGN off.
    """
    driver = _AGN_DRIVER[name]
    off = 0.0 if driver == "l2500" else -np.inf
    agn_value = off if agn is None else agn
    wave = _WAVE_XRAY
    if not _is_component(name):
        kwargs = {"sfr": sfr, "stellar_mass": stellar_mass, _XRAY_KW[driver]: agn_value}
        return np.asarray(XRAY_MODELS[name].callable(wave, **kwargs))
    log_mstar = np.log10(stellar_mass) if stellar_mass > 0.0 else -np.inf
    inputs = {"sfr": sfr, "log_mstar": log_mstar}
    if name == "agn_xray_corona":
        inputs["L_2500_intrinsic"] = agn_value
    else:
        inputs["L_2500_30deg"] = agn_value
    p = _group_defaults(XRAY_PARAMS, "xray_")
    sed, _ = _REGISTRY[name]().predict(
        p, jnp.zeros_like(jnp.asarray(wave)), jnp.asarray(wave), **inputs
    )
    return np.asarray(sed)


def _agn_on(name):
    return _L_2500 if _AGN_DRIVER[name] == "l2500" else _LOG_L_12UM


def test_sweeps_cover_the_registries():
    """The sweeps are non-empty, cover every X-ray model, and skip only the off toggles."""
    assert _RADIO_NAMES, "list_radio_models() returned no active model"
    assert _XRAY_NAMES, "list_xray_models() returned no active model"
    assert set(_AGN_DRIVER) == set(_XRAY_NAMES)
    assert set(_XRAY_NAMES) >= _NO_XRB_TERMS
    assert RADIO_MODELS["none"].callable is None
    assert XRAY_MODELS["none"].callable is None


@pytest.mark.parametrize("name", _RADIO_NAMES)
def test_radio_star_formation_term_linear_in_ir(name):
    """Doubling L_IR doubles the radio SED at every frequency (radio_sfr_bell2003)."""
    base = _radio_sed(name, L_ir=_L_IR)
    assert base.max() > 0.0
    np.testing.assert_allclose(
        _radio_sed(name, L_ir=2.0 * _L_IR), 2.0 * base, rtol=_RTOL, atol=0.0
    )


@pytest.mark.parametrize("name", _RADIO_NAMES)
def test_radio_off_without_ir_and_on_with_it(name):
    """With no IR luminosity and no AGN, the radio SED is exactly zero."""
    assert np.all(_radio_sed(name) == 0.0)
    assert _radio_sed(name, L_ir=_L_IR).max() > 0.0


def _bc_b_hopkins(l_bol):
    """Hopkins+2007 B-band bolometric correction L_bol / L_B for L_bol in erg/s."""
    x = l_bol / (1e10 * 3.9e33)
    return 6.25 * x**-0.37 + 9.00 * x**-0.012


@pytest.mark.parametrize("name", _RADIO_NAMES)
def test_radio_agn_term_linear_in_bolometric_luminosity(name):
    """The AGN radio term scales as L_bol / BC_B(L_bol) (no disc anchor, Hopkins+2007 B band).

    The B-band correction is luminosity dependent, so doubling L_bol multiplies the term by
    2 * BC_B(L) / BC_B(2L), not by 2. ``_bc_b_hopkins`` is the Hopkins+2007 Eq. (bolcorr)
    coefficients for L_band = L_B; L_sun = 3.9e33 erg/s.
    """
    base = _radio_sed(name, L_agn=_L_AGN)
    assert base.max() > 0.0
    expected_ratio = 2.0 * _bc_b_hopkins(_L_AGN) / _bc_b_hopkins(2.0 * _L_AGN)
    np.testing.assert_allclose(
        _radio_sed(name, L_agn=2.0 * _L_AGN), expected_ratio * base, rtol=_RTOL, atol=0.0
    )


@pytest.mark.parametrize("name", _RADIO_NAMES)
def test_radio_agn_term_scales_as_ten_to_the_loudness(name):
    """A loudness step of d dex scales the AGN radio term by 10**d (radio_agn: L_B*10**R)."""
    base = _radio_sed(name, L_agn=_L_AGN, loudness=0.0)
    louder = _radio_sed(name, L_agn=_L_AGN, loudness=_LOUDNESS_STEP)
    np.testing.assert_allclose(louder, 10.0**_LOUDNESS_STEP * base, rtol=_RTOL, atol=0.0)


@pytest.mark.parametrize("name", _XRAY_NAMES)
def test_xray_off_without_drivers_and_on_with_them(name):
    """With no SFR, no stellar mass and no AGN, the X-ray SED is exactly zero."""
    assert np.all(_xray_sed(name) == 0.0)
    on = _xray_sed(name, sfr=_SFR, stellar_mass=_M_STAR, agn=_agn_on(name))
    assert on.max() > 0.0


@pytest.mark.parametrize("name", _XRB_NAMES)
def test_xray_sfr_terms_linear_in_sfr(name):
    """Doubling the SFR doubles the HMXB and hot-gas SED (xray_xrb_terms, xray_hotgas)."""
    base = _xray_sed(name, sfr=_SFR)
    assert base.max() > 0.0
    doubled = _xray_sed(name, sfr=2.0 * _SFR)
    np.testing.assert_allclose(doubled, 2.0 * base, rtol=_RTOL, atol=0.0)


@pytest.mark.parametrize("name", _XRB_NAMES)
def test_xray_lmxb_term_linear_in_stellar_mass(name):
    """Doubling the stellar mass doubles the LMXB SED with the SFR at zero (xray_xrb_terms)."""
    base = _xray_sed(name, stellar_mass=_M_STAR)
    assert base.max() > 0.0
    np.testing.assert_allclose(
        _xray_sed(name, stellar_mass=2.0 * _M_STAR), 2.0 * base, rtol=_RTOL, atol=0.0
    )


@pytest.mark.parametrize("name", sorted(_NO_XRB_TERMS))
def test_corona_only_model_ignores_sfr_and_mass(name):
    """The corona-only model has no SFR or mass term: adding them changes nothing (exception)."""
    corona = _xray_sed(name, agn=_agn_on(name))
    assert corona.max() > 0.0
    np.testing.assert_array_equal(
        _xray_sed(name, sfr=_SFR, stellar_mass=_M_STAR, agn=_agn_on(name)), corona
    )


@pytest.mark.parametrize("name", _XRAY_NAMES)
def test_agn_corona_scales_with_its_driver(name):
    """The corona scales as L_2500**(1 - 0.137/0.3838) (alpha_OX), or linearly in L_12um."""
    driver = _AGN_DRIVER[name]
    if driver == "l2500":
        low, high = _L_2500, 2.0 * _L_2500
    else:
        low, high = _LOG_L_12UM, _LOG_L_12UM + np.log10(2.0)
    base = _xray_sed(name, agn=low)
    assert base.max() > 0.0
    expected = 2.0 ** _CORONA_EXPONENT[driver]
    np.testing.assert_allclose(_xray_sed(name, agn=high), expected * base, rtol=_RTOL, atol=0.0)

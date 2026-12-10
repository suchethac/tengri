# SPDX-License-Identifier: BSD-3-Clause
"""Every registered AGN disc and torus block obeys three physical statements.

The sweep is the live registry (``tengri.list_agn_blocks``), so a new block is covered
without an edit here. The ``none`` placeholders emit exactly zero by design. Named exemptions
are listed below with their reasons. Statements per block:

* A: the emitted L_lambda is non-negative and positive somewhere; where the block documents
  its normalization, the integral over frequency equals that power times L_bol.
* B: raising ``agn_log_lbol`` by 1 dex multiplies the SED by 10 (a torus is normalized to the
  disc's 5100 A luminosity, which scales with L_bol, so that keyword is scaled too).
* C: a torus with an ``agn_torus_frac`` keyword emits exactly zero at ``agn_torus_frac = 0``.

Discs and tori that are exempt from a statement are named below with the reason, and each
exemption asserts that it is real so it cannot go stale.
"""

from __future__ import annotations

import inspect

import numpy as np
import pytest

import tengri
from tengri.components.agn.blocks._grahsp_recipe import GRAHSP_DISC_BLOCKS
from tengri.components.agn.blocks._protocol import (
    AGN_BLOCKS,
    DISC_POWER_BLOCKS,
    TORUS_ANISOTROPY_BLOCKS,
)
from tengri.components.agn.blocks.runner import _SELF_CONTAINED_TORI
from tengri.utils.physics_constants import C_AA, L_SUN

_L = 11.0
# Å. Reaches the ADAF hard tail (1e-4 Å) and the radio (1e14 Å); a grid stopping at 0.01 Å
# misses about 1 % of the ADAF power.
_WAVE = np.geomspace(1e-4, 1e14, 40000)
_RTOL_POWER = 1e-3
# Reference inclination at which a 2 cos i disc radiates its angle-integrated power.
_REF_COS_INC = 0.5

_NULL = "none"

_DISC_NAMES = [m["name"] for m in tengri.list_agn_blocks(category="disc")]
_TORUS_NAMES = [m["name"] for m in tengri.list_agn_blocks(category="torus")]
_DISCS = [n for n in _DISC_NAMES if n != _NULL]
_TORI = [n for n in _TORUS_NAMES if n != _NULL]

# Disc power registered with an unrelated normalization (the GRAHSP share of the full recipe,
# disc plus lines plus FeII): the standalone disc spectrum is not normalized to it.
_FULL_RECIPE_POWER = frozenset(GRAHSP_DISC_BLOCKS)
# Disc documented to integrate to L_bol with no power registry entry (disc.py: "normalized to the
# requested bolometric luminosity").
_UNIT_POWER = frozenset({"richards2006"})
# Discs whose shape follows the Eddington ratio, so raising L at a fixed shape is not a pure
# rescaling: multicolor's lambda_Edd and kubota_done's outer radius both depend on L. Their
# ``agn_log_lbol_shape`` keyword pins the shape.
_SHAPE_FOLLOWS_LUMINOSITY = frozenset({"multicolor", "kubota_done"})
# Tori whose sightline carries the library anisotropy: the integral over the sphere is the torus
# power (see test_energy_conservation.py), not the sightline one.
_SIGHTLINE_TORI = frozenset(TORUS_ANISOTROPY_BLOCKS)
# Tori with no ``agn_torus_frac`` keyword: the reprocessed share is internal to the block.
_NO_FRACTION_KEYWORD = frozenset(_SELF_CONTAINED_TORI) - {_NULL}

_DECLARED_DISCS = sorted((set(DISC_POWER_BLOCKS) - _FULL_RECIPE_POWER) | _UNIT_POWER)
_DISCS_LINEAR = [n for n in _DISCS if n not in _SHAPE_FOLLOWS_LUMINOSITY]
_TORI_WITH_FRAC = [n for n in _TORI if n not in _NO_FRACTION_KEYWORD]
_TORI_INTEGRAL = [n for n in _TORI_WITH_FRAC if n not in _SIGHTLINE_TORI]


def _default(fn, keyword):
    return float(inspect.signature(fn).parameters[keyword].default)


def _has_keyword(fn, keyword):
    return keyword in inspect.signature(fn).parameters


def _l5100(log_lbol):
    """λL_λ(5100 Å) [erg/s] of the power-law disc, which is linear in L_bol."""
    powerlaw = AGN_BLOCKS["disc"]["powerlaw"]
    return 5100.0 * float(np.asarray(powerlaw(np.array([5100.0]), agn_log_lbol=log_lbol))[0])


def _bolometric_power(l_lambda):
    """Integral over frequency of L_nu = L_lambda λ²/c [erg/s]."""
    nu = C_AA / _WAVE
    l_nu = np.asarray(l_lambda) * _WAVE**2 / C_AA
    order = np.argsort(nu)
    return float(np.trapezoid(l_nu[order], nu[order]))


def _declared_fraction(name):
    """Disc power over L_acc at the reference inclination, from the registry or the docstring."""
    if name in _UNIT_POWER:
        return 1.0
    return float(np.asarray(DISC_POWER_BLOCKS[name](_L)))


@pytest.fixture(scope="module")
def seds():
    """Each block's SED at default parameters, plus the variants the statements need."""
    out = {}
    for name in _DISC_NAMES:
        fn = AGN_BLOCKS["disc"][name]
        out[("disc", name)] = {
            "default": np.asarray(fn(_WAVE, agn_log_lbol=_L)),
            "plus_dex": np.asarray(fn(_WAVE, agn_log_lbol=_L + 1.0)),
            "ref_cos": np.asarray(fn(_WAVE, agn_log_lbol=_L, agn_cos_inc=_REF_COS_INC)),
        }
    for name in _TORUS_NAMES:
        fn = AGN_BLOCKS["torus"][name]
        entry = {
            "default": np.asarray(fn(_WAVE, agn_log_lbol=_L, l5100_disc=_l5100(_L))),
            "plus_dex": np.asarray(fn(_WAVE, agn_log_lbol=_L + 1.0, l5100_disc=_l5100(_L + 1.0))),
        }
        if _has_keyword(fn, "agn_torus_frac"):
            entry["frac_off"] = np.asarray(
                fn(_WAVE, agn_log_lbol=_L, l5100_disc=_l5100(_L), agn_torus_frac=0.0)
            )
        out[("torus", name)] = entry
    return out


@pytest.mark.contract
def test_sweep_is_the_live_registry():
    """The sweep is the public menu, non-empty, and matches the registry dict."""
    assert _DISCS and _TORI
    assert set(_DISC_NAMES) == set(AGN_BLOCKS["disc"])
    assert set(_TORUS_NAMES) == set(AGN_BLOCKS["torus"])


@pytest.mark.limit
@pytest.mark.parametrize("category", ["disc", "torus"])
def test_null_block_emits_exactly_zero(seds, category):
    """The ``none`` placeholder skips its stage, so it emits zero L_lambda by design."""
    np.testing.assert_array_equal(seds[(category, _NULL)]["default"], 0.0)


@pytest.mark.bounds
@pytest.mark.parametrize("name", _DISCS)
def test_disc_sed_is_nonnegative_and_positive_somewhere(seds, name):
    """A disc's L_lambda at default parameters is non-negative and positive somewhere."""
    sed = seds[("disc", name)]["default"]
    assert np.all(np.isfinite(sed)) and np.all(sed >= 0.0)
    assert np.any(sed > 0.0)


@pytest.mark.bounds
@pytest.mark.parametrize("name", _TORI)
def test_torus_sed_is_nonnegative_and_positive_somewhere(seds, name):
    """A torus's L_lambda at default parameters is non-negative and positive somewhere."""
    sed = seds[("torus", name)]["default"]
    assert np.all(np.isfinite(sed)) and np.all(sed >= 0.0)
    assert np.any(sed > 0.0)


@pytest.mark.conservation
@pytest.mark.parametrize("name", _DECLARED_DISCS)
def test_disc_integrates_to_its_declared_power(seds, name):
    """A disc at the reference inclination radiates its declared share of L_acc (or of L_bol)."""
    target = _declared_fraction(name) * 10.0**_L * L_SUN
    assert _bolometric_power(seds[("disc", name)]["ref_cos"]) == pytest.approx(
        target, rel=_RTOL_POWER
    )


@pytest.mark.conservation
@pytest.mark.parametrize("name", sorted(_FULL_RECIPE_POWER))
def test_grahsp_standalone_disc_is_not_its_declared_share(seds, name):
    """The GRAHSP declared power is the share of the full recipe, not of the bare disc.

    Asserts the gap is real, so this exemption cannot go stale.
    """
    target = _declared_fraction(name) * 10.0**_L * L_SUN
    got = _bolometric_power(seds[("disc", name)]["ref_cos"])
    assert abs(got / target - 1.0) > 0.1, (name, got, target)


@pytest.mark.conservation
@pytest.mark.parametrize("name", _TORI_INTEGRAL)
def test_torus_reprocesses_its_default_fraction(seds, name):
    """A torus with no sightline anisotropy emits ``agn_torus_frac`` times L_bol."""
    fn = AGN_BLOCKS["torus"][name]
    target = _default(fn, "agn_torus_frac") * 10.0**_L * L_SUN
    assert _bolometric_power(seds[("torus", name)]["default"]) == pytest.approx(
        target, rel=_RTOL_POWER
    )


@pytest.mark.conservation
@pytest.mark.parametrize("name", sorted(_SIGHTLINE_TORI & set(_TORI_WITH_FRAC)))
def test_sightline_torus_differs_from_its_sphere_power(seds, name):
    """A sightline-anisotropic torus carries more or less than its share along one line.

    Asserts the exemption is real; the sphere-mean invariant is in test_energy_conservation.py.
    """
    fn = AGN_BLOCKS["torus"][name]
    target = _default(fn, "agn_torus_frac") * 10.0**_L * L_SUN
    got = _bolometric_power(seds[("torus", name)]["default"])
    assert abs(got / target - 1.0) > 1e-2, (name, got, target)


@pytest.mark.conservation
@pytest.mark.parametrize("name", _DISCS_LINEAR)
def test_disc_sed_scales_tenfold_per_dex(seds, name):
    """Raising agn_log_lbol by 1 dex multiplies the disc SED by exactly 10 at every wavelength."""
    entry = seds[("disc", name)]
    np.testing.assert_allclose(entry["plus_dex"], 10.0 * entry["default"], rtol=1e-9, atol=0.0)


@pytest.mark.conservation
@pytest.mark.parametrize("name", sorted(_SHAPE_FOLLOWS_LUMINOSITY))
def test_luminosity_dependent_disc_shape_is_real_and_pins_to_linear(name):
    """Documented exception: the shape follows L/L_Edd, so only a pinned shape scales as 10.

    Asserts the free-shape ratio departs from 10, then that the pinned shape gives exactly 10.
    """
    fn = AGN_BLOCKS["disc"][name]
    base = np.asarray(fn(_WAVE, agn_log_lbol=_L))
    up = np.asarray(fn(_WAVE, agn_log_lbol=_L + 1.0))
    positive = base > 0.0
    free_ratio = np.median(up[positive] / base[positive])
    assert abs(free_ratio / 10.0 - 1.0) > 1e-2, (name, free_ratio)

    pin = {"agn_log_lbol_shape": _L}
    base_p = np.asarray(fn(_WAVE, agn_log_lbol=_L, **pin))
    up_p = np.asarray(fn(_WAVE, agn_log_lbol=_L + 1.0, **pin))
    np.testing.assert_allclose(up_p, 10.0 * base_p, rtol=1e-9, atol=0.0)


@pytest.mark.conservation
@pytest.mark.parametrize("name", _TORI)
def test_torus_sed_scales_tenfold_per_dex(seds, name):
    """Raising L_bol by 1 dex, with the disc 5100 A luminosity scaled too, gives exactly 10."""
    entry = seds[("torus", name)]
    np.testing.assert_allclose(entry["plus_dex"], 10.0 * entry["default"], rtol=1e-9, atol=0.0)


@pytest.mark.limit
@pytest.mark.parametrize("name", _TORI_WITH_FRAC)
def test_torus_emits_nothing_when_its_fraction_is_zero(seds, name):
    """At agn_torus_frac = 0 the torus reprocesses nothing, so its SED is exactly zero."""
    entry = seds[("torus", name)]
    np.testing.assert_array_equal(entry["frac_off"], 0.0)
    assert np.max(entry["default"]) > 0.0


@pytest.mark.limit
@pytest.mark.parametrize("name", sorted(_NO_FRACTION_KEYWORD))
def test_self_contained_torus_has_no_fraction_switch(name):
    """Documented exception: these tori set their own reprocessed share, with no keyword to zero.

    Asserts the keyword is absent, so the exemption cannot go stale.
    """
    assert not _has_keyword(AGN_BLOCKS["torus"][name], "agn_torus_frac")

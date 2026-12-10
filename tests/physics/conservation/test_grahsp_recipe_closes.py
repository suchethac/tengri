# SPDX-License-Identifier: BSD-3-Clause
"""A GRAHSP recipe closes L_bol above the 91.1753 nm cut under every debit it takes.

The GRAHSP recipe normalizes the disc to its share s of the accretion power and the lines to
1 - s, so the disc and the lines already sum to L_bol above the cut. A debiting torus of
fraction t then takes t L_bol from the disc, leaving (s - t) L_bol, and the total stays at
L_bol. The statements are checked in units of L_bol, the total above the cut, for both GRAHSP
discs and both debiting policies. The share s is that of the selected line stages, so the
statements hold for any selection of the GRAHSP narrow, broad and FeII blocks, including none.
"""

from __future__ import annotations

import functools

import jax.numpy as jnp
import numpy as np
import pytest

from tengri.components.agn.blocks._protocol import DISC_POWER_BLOCKS, collect_block_templates
from tengri.components.agn.blocks.runner import composable_agn_l_nu
from tengri.components.agn.grahsp import compute_grahsp_sed
from tengri.components.agn.grahsp.bolometric import BBB_BOL_CUT_NM
from tengri.utils.physics_constants import C_AA, L_SUN
from tests._data_skip import requires_grahsp
from tests._grad_parity import assert_grad_matches_fd

_L = 11.0
_BUDGET = 10.0**_L * L_SUN
# Above the cut (10 x 91.1753 nm, in Å). The grid starts on the cut and reaches past the disc.
_WAVE = np.geomspace(10.0 * BBB_BOL_CUT_NM, 1.0e10, 20_000)
_TOL = 1e-3
_GRAHSP_DISCS = ("grahsp_sbpl", "grahsp_netzer")
_DEBITING_POLICIES = ("cigale_joint", "conserving")
_GRAHSP_LINES = {"agn_nlr_block": "grahsp", "agn_blr_block": "grahsp", "agn_feii_block": "grahsp"}
_NO_LINES = {"agn_nlr_block": "none", "agn_blr_block": "none", "agn_feii_block": "none"}
_LINE_SELECTIONS = {
    "nlr": {**_NO_LINES, "agn_nlr_block": "grahsp"},
    "blr": {**_NO_LINES, "agn_blr_block": "grahsp"},
    "feii": {**_NO_LINES, "agn_feii_block": "grahsp"},
    "nlr_blr": {**_NO_LINES, "agn_nlr_block": "grahsp", "agn_blr_block": "grahsp"},
    "none": _NO_LINES,
}


@functools.cache
def _templates(disc: str, torus: str):
    """The template bundle of one recipe, loaded once per (disc, torus)."""
    recipe = {"disc": disc, "nlr": "grahsp", "blr": "grahsp", "feii": "grahsp", "torus": torus}
    return collect_block_templates(recipe).templates


def _run(disc, torus, policy, t=0.0, wave=_WAVE, lines=_GRAHSP_LINES, **extra):
    """Composable AGN SED and components of a GRAHSP recipe at ``L = 10**_L``.

    ``lines`` selects the line blocks (default: all three GRAHSP lines).
    """
    params = {"agn_norm": policy, **extra}
    if torus == "simple":
        params["agn_torus_frac"] = t
    return composable_agn_l_nu(
        jnp.asarray(wave),
        _L,
        return_components=True,
        template_state=_templates(disc, torus),
        strict_keys=False,
        agn_disc_block=disc,
        agn_torus_block=torus,
        **lines,
        **params,
    )


def _power(l_nu, wave=_WAVE):
    """Frequency integral of L_nu [erg/s/Hz] over the grid [erg/s], trapezoid in ln nu."""
    nu = C_AA / np.asarray(wave)
    return float(-np.trapezoid(np.asarray(l_nu) * nu, np.log(nu)))


def _share(disc: str) -> float:
    """Disc share s of the GRAHSP BBB side, from the registered closed form."""
    return float(np.asarray(DISC_POWER_BLOCKS[disc](_L)))


@functools.cache
def _partial_share(disc: str, selection: str) -> float:
    """Disc share s' of the selected GRAHSP BBB side, from the un-debited recipe.

    The torus is ``none`` and the policy ``independent``, so no debit touches the pieces: s' is
    the disc's power over the disc plus the selected lines, both above the cut.
    """
    _, comps = _run(disc, "none", "independent", lines=_LINE_SELECTIONS[selection])
    p_disc = _power(comps["disc"])
    return p_disc / (p_disc + _power(comps["lines"]))


@requires_grahsp
@pytest.mark.conservation
@pytest.mark.parametrize("policy", _DEBITING_POLICIES)
@pytest.mark.parametrize("torus, t", [("none", 0.0), ("simple", 0.2), ("simple", 0.4)])
@pytest.mark.parametrize("disc", _GRAHSP_DISCS)
def test_grahsp_recipe_closes_l_bol_above_the_cut(disc, torus, t, policy):
    """Disc (s - t) L_bol, lines (1 - s) L_bol and torus t L_bol sum to L_bol above the cut."""
    _, comps = _run(disc, torus, policy, t=t)
    s = _share(disc)
    assert _power(comps["disc"]) / _BUDGET == pytest.approx(s - t, abs=_TOL)
    assert _power(comps["lines"]) / _BUDGET == pytest.approx(1.0 - s, abs=_TOL)
    assert _power(comps["torus"]) / _BUDGET == pytest.approx(t, abs=_TOL)
    total = _power(comps["disc"]) + _power(comps["lines"]) + _power(comps["torus"])
    assert total / _BUDGET == pytest.approx(1.0, abs=_TOL)


@requires_grahsp
@pytest.mark.conservation
@pytest.mark.parametrize("policy", _DEBITING_POLICIES)
@pytest.mark.parametrize("torus, t", [("none", 0.0), ("simple", 0.2), ("simple", 0.4)])
@pytest.mark.parametrize("selection", list(_LINE_SELECTIONS))
@pytest.mark.parametrize("disc", _GRAHSP_DISCS)
def test_grahsp_recipe_with_any_line_selection_closes_l_bol(disc, selection, torus, t, policy):
    """Disc (s' - t) L_bol, selected lines (1 - s') L_bol and torus t L_bol sum to L_bol.

    s' is the disc share of the selected GRAHSP pieces, so the rule holds for every selection
    of the GRAHSP line blocks, not only the full set.
    """
    lines = _LINE_SELECTIONS[selection]
    _, comps = _run(disc, torus, policy, t=t, lines=lines)
    s = _partial_share(disc, selection)
    assert _power(comps["disc"]) / _BUDGET == pytest.approx(s - t, abs=_TOL)
    assert _power(comps["lines"]) / _BUDGET == pytest.approx(1.0 - s, abs=_TOL)
    assert _power(comps["torus"]) / _BUDGET == pytest.approx(t, abs=_TOL)
    total = _power(comps["disc"]) + _power(comps["lines"]) + _power(comps["torus"])
    assert total / _BUDGET == pytest.approx(1.0, abs=_TOL)


@requires_grahsp
@pytest.mark.conservation
@pytest.mark.parametrize("policy", _DEBITING_POLICIES)
@pytest.mark.parametrize("disc", _GRAHSP_DISCS)
def test_grahsp_recipe_torus_beyond_its_share_empties_the_disc(disc, policy):
    """A torus fraction above the disc share takes the disc to zero, not below it.

    The torus is clipped to the share, so the total still closes on L_bol and the torus
    publishes the fraction it applied.
    """
    _, comps = _run(disc, "simple", policy, t=0.9)
    s = _share(disc)
    assert _power(comps["disc"]) / _BUDGET == pytest.approx(0.0, abs=_TOL)
    assert _power(comps["torus"]) / _BUDGET == pytest.approx(s, abs=_TOL)
    # The clip is published, so a user who asked for t = 0.9 can see the fraction that was applied.
    assert float(comps["agn_torus_frac_applied"]) == pytest.approx(s, rel=1e-9)
    total = _power(comps["disc"]) + _power(comps["lines"]) + _power(comps["torus"])
    assert total / _BUDGET == pytest.approx(1.0, abs=_TOL)


@requires_grahsp
@pytest.mark.conservation
@pytest.mark.parametrize("disc", _GRAHSP_DISCS)
def test_grahsp_recipe_independent_policy_keeps_its_scales(disc):
    """Under 'independent' each piece keeps its own scale: disc s, lines 1 - s, torus t."""
    _, comps = _run(disc, "simple", "independent", t=0.4)
    s = _share(disc)
    assert _power(comps["disc"]) / _BUDGET == pytest.approx(s, abs=_TOL)
    assert _power(comps["lines"]) / _BUDGET == pytest.approx(1.0 - s, abs=_TOL)
    assert _power(comps["torus"]) / _BUDGET == pytest.approx(0.4, abs=_TOL)


@requires_grahsp
@pytest.mark.contract
@pytest.mark.parametrize("policy", _DEBITING_POLICIES)
def test_grahsp_disc_and_grahsp_torus_match_the_monolithic_model(policy):
    """A self-contained GRAHSP torus is not debited, so the recipe equals compute_grahsp_sed."""
    recipe = {
        "disc": "grahsp_sbpl",
        "nlr": "grahsp",
        "blr": "grahsp",
        "feii": "grahsp",
        "torus": "grahsp",
        "attenuation": "grahsp_biatten",
    }
    sed, _ = composable_agn_l_nu(
        jnp.asarray(_WAVE),
        _L,
        return_components=True,
        template_state=collect_block_templates(recipe).templates,
        strict_keys=False,
        agn_norm=policy,
        agn_disc_block="grahsp_sbpl",
        agn_nlr_block="grahsp",
        agn_blr_block="grahsp",
        agn_feii_block="grahsp",
        agn_torus_block="grahsp",
        agn_attenuation_block="grahsp_biatten",
    )
    monolith = np.asarray(compute_grahsp_sed(jnp.asarray(_WAVE), agn_log_lbol=_L))
    recipe_sed = np.asarray(sed)
    keep = monolith > 1e-6 * monolith.max()
    np.testing.assert_allclose(recipe_sed[keep], monolith[keep], rtol=1e-8, atol=0.0)


@requires_grahsp
@pytest.mark.conservation
@pytest.mark.parametrize("policy", ("cigale_joint", "conserving"))
def test_powerlaw_simple_torus_is_the_documented_debit(policy):
    """Non-GRAHSP control: disc (1 - t) L_intrinsic and torus t L_bol, as documented."""
    t = 0.4
    sel = {
        "agn_disc_block": "powerlaw",
        "agn_torus_block": "simple",
        "agn_norm": policy,
        "agn_torus_frac": t,
    }
    sed, comps = composable_agn_l_nu(
        jnp.asarray(_WAVE), _L, return_components=True, strict_keys=False, **sel
    )
    _, intrinsic = composable_agn_l_nu(
        jnp.asarray(_WAVE),
        _L,
        return_components=True,
        strict_keys=False,
        agn_disc_block="powerlaw",
        agn_torus_block="none",
        agn_norm="independent",
    )
    np.testing.assert_allclose(
        np.asarray(comps["disc"]),
        (1.0 - t) * np.asarray(intrinsic["disc"]),
        rtol=1e-6,
        atol=0.0,
    )
    np.testing.assert_allclose(
        np.asarray(sed),
        np.asarray(comps["disc"]) + np.asarray(comps["torus"]),
        rtol=1e-6,
        atol=0.0,
    )


def _power_jnp(l_nu):
    """Frequency integral of L_nu [erg/s/Hz] over the grid [erg/s], differentiable in ``l_nu``."""
    nu = C_AA / _WAVE
    return -jnp.trapezoid(l_nu * nu, jnp.log(nu))


@requires_grahsp
@pytest.mark.gradient
@pytest.mark.parametrize("policy", _DEBITING_POLICIES)
def test_grahsp_closure_has_zero_torus_fraction_gradient(policy):
    """Total above the cut is independent of t; the disc falls by exactly L_bol per unit t."""
    disc = "grahsp_sbpl"
    t0 = 0.3

    def total(t):
        _, comps = _run(disc, "simple", policy, t=t)
        return _power_jnp(comps["disc"] + comps["lines"] + comps["torus"]) / _BUDGET

    def disc_piece(t):
        _, comps = _run(disc, "simple", policy, t=t)
        return _power_jnp(comps["disc"]) / _BUDGET

    assert abs(float(assert_grad_matches_fd(total, t0))) < _TOL
    assert float(assert_grad_matches_fd(disc_piece, t0)) == pytest.approx(-1.0, rel=1e-4)


@requires_grahsp
@pytest.mark.gradient
@pytest.mark.parametrize("policy", _DEBITING_POLICIES)
def test_grahsp_partial_selection_closure_has_zero_torus_fraction_gradient(policy):
    """With the NLR alone selected, the total above the cut is still independent of t."""
    disc = "grahsp_sbpl"
    lines = _LINE_SELECTIONS["nlr"]
    t0 = 0.3

    def total(t):
        _, comps = _run(disc, "simple", policy, t=t, lines=lines)
        return _power_jnp(comps["disc"] + comps["lines"] + comps["torus"]) / _BUDGET

    assert abs(float(assert_grad_matches_fd(total, t0))) < _TOL

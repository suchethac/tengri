# SPDX-License-Identifier: BSD-3-Clause
"""Shock light passes through the single_component and wg00 dust screens.

Both dust types screen the accumulated ``sed_intrinsic``. When the shock
component ran after them, its continuum and lines left the galaxy unattenuated
and heated no dust. ``two_component`` with ``tau_bc=0`` is the same screen
written another way, so it is the reference for ``single_component``.
"""

from __future__ import annotations

import functools

import jax
import numpy as np
import pytest

import tengri
from tengri import DEFAULT, Fixed, Observation, Photometry, SEDModel
from tengri.utils.physics_constants import C_AA

pytestmark = pytest.mark.regression_bug

OPTICAL = ("sdss_u", "sdss_g", "sdss_r", "sdss_i")
WIDE = ("galex_nuv", "sdss_g", "sdss_i", "wise_w3", "herschel_100")

DUST = {
    "none": {"type": "none"},
    "single_component": {
        "type": "single_component",
        "law": "calzetti",
        "tau_v": 1.0,
        "other_params": Fixed(DEFAULT),
    },
    "two_component": {
        "type": "two_component",
        "law": "calzetti",
        "tau_bc": 0.0,
        "tau_diff": 1.0,
        "other_params": Fixed(DEFAULT),
    },
    "age_binned": {
        "type": "age_binned",
        "screens": [{"law": "calzetti"}],
        "other_params": Fixed(DEFAULT),
    },
    "wg00": {"type": "wg00", "tau_v": 1.0, "other_params": Fixed(DEFAULT)},
}
SHOCK = {
    "type": "mappings",
    "norm": "lhalpha",
    "log_lhalpha": Fixed(43.0),
    "other_params": Fixed(DEFAULT),
}


@functools.cache
def _ssp():
    return tengri.load_ssp("fsps_prsc_miles_chabrier")


def _build(dust, *, shock, bands=OPTICAL, neb="none", emission=False, h2=False, approx=None):
    groups = {"shock": SHOCK} if shock else {}
    if h2:
        groups["molecular"] = {"h2": {"type": "powerlaw", "all_params": Fixed(DEFAULT)}}
    if emission:
        groups["dust_emission"] = {"type": "dale2014", "all_params": Fixed(DEFAULT)}
    neb_group = (
        {"type": neb, **({"ionizing_combine": "per_age"} if neb == "cue" else {})}
        if neb == "none"
        else {
            "type": neb,
            **({"ionizing_combine": "per_age"} if neb == "cue" else {}),
            "all_params": Fixed(DEFAULT),
        }
    )
    return SEDModel.build(
        ssp_data=_ssp(),
        observation=Observation(photometry=Photometry.from_names(list(bands))),
        sfh={"type": "delayed", "all_params": Fixed(DEFAULT)},
        neb=neb_group,
        dust_attenuation=DUST[dust],
        redshift=Fixed(0.1),
        approx=approx,
        **groups,
    )


def _phot(model, *, approx=False):
    return np.asarray(model.predict({}).photometry(approx=approx))


def _shock_light(dust, **kw):
    """Band fluxes the shock adds to an otherwise identical model."""
    approx = kw.get("approx") is not None
    on, off = (_phot(_build(dust, shock=s, **kw), approx=approx) for s in (True, False))
    return on - off


@pytest.mark.parametrize("dust", ["single_component", "wg00"])
def test_the_screen_dims_and_reddens_the_shock(dust):
    transmitted = _shock_light(dust) / _shock_light("none")
    assert np.all((transmitted > 0.0) & (transmitted < 0.8)), transmitted
    assert np.all(np.diff(transmitted) > 0.0), transmitted


def test_single_component_matches_the_same_screen_in_two_component():
    """Bands, dust heating and screened lines all agree with the reference."""
    kw = {"shock": True, "bands": WIDE, "neb": "cue", "emission": True}
    single, two = (_build(d, **kw) for d in ("single_component", "two_component"))
    np.testing.assert_allclose(_phot(single), _phot(two), rtol=1e-10)

    d_single, d_two = (m.predict_state({}).derived for m in (single, two))
    np.testing.assert_allclose(d_single["log_L_ir"], d_two["log_L_ir"], rtol=0, atol=1e-10)
    lines, ref = (np.asarray(d["log_line_lums_attenuated"]) for d in (d_single, d_two))
    seen = np.isfinite(ref)
    assert seen.sum() >= 5
    np.testing.assert_allclose(lines[seen], ref[seen], rtol=0, atol=1e-10)


@pytest.mark.parametrize("dust", ["single_component", "wg00"])
def test_lines_and_shock_spectrum_share_one_screen(dust):
    """The line catalog loses the same fraction of light as the shock spectrum there."""
    state = _build(dust, shock=True, neb="cue").predict_state({})
    d, wave = state.derived, np.asarray(state.wave)
    shock, screened = np.asarray(d["sed_shock"]), np.asarray(d["sed_shock_attenuated"])
    lit = shock > 0.0
    lines = np.asarray(d["line_waves"])
    # Only lines next to a shock node: the shock spectrum is dark for hundreds of Å between them.
    near = np.min(np.abs(lines[:, None] - wave[lit]), axis=1) < 5.0
    optical = near & (lines > 3000.0) & (lines < 9000.0) & np.isfinite(d["log_line_lums"])
    assert optical.sum() >= 5
    in_spectrum = np.interp(lines[optical], wave[lit], screened[lit] / shock[lit])
    in_catalog = 10.0 ** np.asarray(d["log_line_lums_attenuated"] - d["log_line_lums"])[optical]
    assert np.all(in_catalog < 0.8)
    np.testing.assert_allclose(in_catalog, in_spectrum, rtol=2e-3)


@pytest.mark.parametrize("dust", ["single_component", "wg00"])
def test_absorbed_shock_light_heats_the_dust(dust):
    kw = {"bands": WIDE, "neb": "cue", "emission": True}
    on, off = (
        float(_build(dust, shock=s, **kw).predict_state({}).derived["log_L_ir"])
        for s in (True, False)
    )
    assert on - off > 0.1


@pytest.mark.parametrize("neb", ["none", "cue"])
def test_the_photometry_table_applies_the_screen_to_the_shock(neb):
    table = _shock_light("single_component", neb=neb, approx=tengri.WavePrecomp())
    np.testing.assert_allclose(table, _shock_light("single_component", neb=neb), rtol=1e-6)


def test_the_energy_balance_table_counts_the_absorbed_shock_light():
    kw = {"bands": WIDE, "neb": "cue", "emission": True}
    exact = _build("single_component", shock=True, **kw).predict_state({})
    on, off = (
        _build("single_component", shock=s, approx=tengri.WavePrecomp(), **kw)
        .predict_state({})
        .derived["log_L_ir"]
        for s in (True, False)
    )
    np.testing.assert_allclose(on, exact.derived["log_L_ir"], rtol=0, atol=2e-3)
    # Two paths can miss the shock together, so the added heating is also an absolute number.
    lost = np.asarray(exact.derived["sed_shock"] - exact.derived["sed_shock_attenuated"])
    absorbed = -np.trapezoid(lost, C_AA / np.asarray(exact.wave))
    assert absorbed > 0.0
    np.testing.assert_allclose(10.0**on - 10.0**off, absorbed, rtol=5e-3)


@pytest.mark.parametrize("table", [False, True])
def test_float32_photometry_agrees(table):
    approx = tengri.WavePrecomp() if table else None
    reference = _phot(_build("single_component", shock=True, approx=approx), approx=table)
    with jax.enable_x64(False):
        single = _phot(_build("single_component", shock=True, approx=approx), approx=table)
    assert single.dtype == np.float32
    np.testing.assert_allclose(single, reference, rtol=1e-4)


PARTS = ("sed_attenuated", "sed_nebular", "sed_shock", "sed_dust_ir", "sed_molecular")


@pytest.mark.parametrize("neb", ["none", "cue"])
@pytest.mark.parametrize("dust", list(DUST))
def test_the_parts_add_up_and_sed_attenuated_is_starlight(dust, neb):
    """Every dust type means the same thing by each entry of the decomposition."""
    kw = {"shock": True, "bands": WIDE, "emission": dust != "none"}
    parts = _build(dust, neb=neb, h2=True, **kw).predict({}).sed.components
    total = np.asarray(parts["sed_total"])
    summed = sum(np.asarray(parts[k]) for k in PARTS)
    np.testing.assert_allclose(summed, total, rtol=1e-10, atol=1e-12 * total.max())
    assert np.asarray(parts["sed_molecular"]).max() > 1e-3 * total.max()

    # The nebular grid adds line nodes, so compare with the bare stars where both have nodes.
    stars = _build(dust, neb="none", **{**kw, "shock": False}).predict({}).sed.components
    wave, bare = np.asarray(parts["wavelength"]), np.asarray(stars["wavelength"])
    shared, here, there = np.intersect1d(wave, bare, return_indices=True)
    optical = (shared > 1200.0) & (shared < 2.0e4)
    assert optical.sum() > 1000
    np.testing.assert_allclose(
        np.asarray(parts["sed_attenuated"])[here][optical],
        np.asarray(stars["sed_attenuated"])[there][optical],
        rtol=1e-6,
    )

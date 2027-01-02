# SPDX-License-Identifier: BSD-3-Clause
"""Every screen that multiplies the grid also reaches the lines the exact photometry adds (#4255).

The exact projection takes each rendered line off the node grid and adds it analytically at its
own wavelength. The dust components multiply the nodes by a transmission; the lines are read
through the node-by-node ratio of what the dust republished, and through the IGM and foreground
curves interpolated at the line. A screen stage that multiplied the grid and did not feed the
line path would leave the model's band different from a reference that attenuates the lines
with the screens' own routines at the line wavelengths. The reference here never reads the
republished ratio: the dust component's own line routine gives the transmission at the lines and
at every node, the IGM component's own function gives the IGM curve at the lines.
"""

from __future__ import annotations

import functools

import jax.numpy as jnp
import numpy as np
import pytest

from tengri import DEFAULT, Fixed, Observation, Photometry, SEDModel, Uniform
from tengri.components.dust.foreground import foreground_transmission
from tengri.components.igm.component import igm_absorption_for_component
from tengri.components.nebular._shared import render_nebular_lines
from tengri.forward.sed_model import merge_fixed_internal
from tengri.observation import line_projection
from tengri.observation.line_projection import exact_line_splits
from tengri.observation.photometry import FilterCurve, lnu_filter_integral
from tengri.registry import list_dust_laws
from tengri.units import lnu_to_fnu
from tengri.utils.cosmology import luminosity_distance
from tests._cloudy_grid import synthetic_ionizing_ssp
from tests.contract._band_table_cases import _synthetic_cloudy_grid

pytestmark = pytest.mark.contract

_C_AA_S = 2.99792458e18
#: The diffuse-only law takes the second screen of a two-component model, and the TEA law
#: needs its two shape parameters stated: neither is a plain single-screen law.
_SPECIAL = {"chevallard13", "tea"}
_LAWS = tuple(
    row["name"] for row in list_dust_laws(status="production") if row["name"] not in _SPECIAL
)
#: Laws the birth-cloud + diffuse form takes in this guard: one of each family.
_TWO_COMPONENT_LAWS = ("calzetti", "smc", "salim", "vw07_bc", "reddy15")
#: Points per wavelength cell at which the reference evaluates the IGM transmission.
_IGM_SAMPLES = 65
_MW = {"ebmv_mw": 0.1, "law": "cardelli", "rv": 3.1}


def _edge_filters(z: float, outside: float | None = None):
    """Two sharp-edged bands: Lyman alpha just inside one blue edge, just below the other.

    With the IGM on (z > 1) the first edge sits 30 A clear of the line: the line's IGM average
    and its band response are then separable. At 2.4 A, with the IGM step at the line center,
    the product of the two profile averages differs from the average of the product by 0.17%.
    The second edge then sits ``outside`` = 60 A past the line, clear of the two nodes that
    carry the step; an edge beside them is bounded by
    :func:`test_a_filter_edge_beside_the_lyman_alpha_cell_is_bounded`.
    """
    if outside is None:
        outside = 60.0 if z > 1.0 else 12.0
    lya = 1216.0 * (1.0 + z)
    inside = 30.0 if z > 1.0 else 2.4
    edge_bands = [
        FilterCurve(
            wave=jnp.asarray([edge - 1.0, edge, lya + 400.0, lya + 401.0]),
            trans=jnp.asarray([0.0, 0.6, 0.6, 0.0]),
            name=f"edge_{i}",
        )
        for i, edge in enumerate((lya - inside, lya + outside))
    ]
    optical = FilterCurve(
        wave=jnp.asarray([4000.0, 4500.0, 5500.0, 6500.0]),
        trans=jnp.asarray([0.0, 0.8, 0.8, 0.0]),
        name="optical",
    )
    return (*edge_bands, optical)


@functools.cache
def _model(
    dust: str, law: str, igm: str, foreground: bool, z: float, outside: float | None = None
):
    attenuation = {"type": "none"}
    if dust == "single_component":
        attenuation = {"type": dust, "law": law, "tau_v": 1.0}
    elif dust == "two_component":
        attenuation = {"type": dust, "law": law, "tau_bc": 0.8, "tau_diff": 0.5}
    elif dust == "wg00":
        attenuation = {"type": dust, "all_params": Fixed(DEFAULT)}
    elif dust == "age_binned":
        attenuation = {
            "type": dust,
            "screens": [
                {"law": law, "window_log_yr": (None, 7.0)},
                {"law": law, "window_log_yr": (None, None)},
            ],
            "all_params": Fixed(DEFAULT),
        }
    extra = {"foreground": _MW} if foreground else {}
    return SEDModel.build(
        ssp_data=synthetic_ionizing_ssp(),
        observation=Observation(photometry=Photometry(filters=_edge_filters(z, outside))),
        approx=None,
        redshift=Fixed(z),
        sfh={"type": "dpl", "all_params": Fixed(DEFAULT), "log_total_mass": Uniform(8.0, 12.0)},
        dust_attenuation=attenuation,
        igm={"type": igm},
        neb={"type": "cloudy", "all_params": Fixed(DEFAULT), "grid": _synthetic_cloudy_grid()},
        **extra,
    )


def _line_response(wave0, sigma_kms, z, fw, ft, igm_curve):
    """Band response [1/Hz] of a unit line: plain numpy, Gaussian in ln(lambda), photon weight.

    ``igm_curve(x)`` is the IGM transmission at observed wavelengths ``x`` (the component's
    own function): it enters the profile integral, so a line on the Lyman-alpha step reads
    the profile average rather than the value at its center.
    """
    center = np.log((1.0 + z) * wave0)
    s = max(sigma_kms / 2.99792458e5, 1e-9)
    u = np.linspace(center - 12 * s, center + 12 * s, 200001)
    x = np.exp(u)
    gauss = np.exp(-0.5 * ((u - center) / s) ** 2) / (s * np.sqrt(2.0 * np.pi))
    trans = np.interp(x, fw, ft, left=0.0, right=0.0)
    num = np.trapezoid(gauss * (x / (1.0 + z)) / _C_AA_S * trans * igm_curve(x), u)
    return num / np.trapezoid(ft / fw, fw)


def _reference(model, params, z):
    """The band fluxes with every screen applied to the lines by the screens' own routines."""
    state = model.predict_state(params)
    derived = state.derived
    (neb,) = exact_line_splits(state)
    full = merge_fixed_internal(model.spec, params)
    wave = jnp.asarray(state.wave)
    intrinsic = 10.0 ** jnp.asarray(derived["log_line_band_lums"])
    chain = {c.name: c for c in model._build_component_chain()}

    def igm_curve(obs):
        if "igm" not in chain:
            return np.ones_like(obs)
        return np.asarray(
            igm_absorption_for_component(chain["igm"], full, jnp.asarray(obs), jnp.asarray(z))
        )

    def screens(rest_waves):
        """Dust, IGM and foreground transmission at rest wavelengths, from their own routines."""
        age_binned = next((c for c in chain.values() if hasattr(c, "_nebular_transmission")), None)
        if age_binned is not None:  # the age-binned screens carry no line-catalog routine
            weights = model._nebular_interval_weights(full)
            dust = age_binned._nebular_transmission(full, rest_waves, weights)
        else:
            dust = model._attenuate_line_catalog(full, rest_waves, jnp.ones_like(rest_waves))
        obs = rest_waves * (1.0 + z)
        igm = jnp.asarray(igm_curve(np.asarray(obs)))
        fg = (
            foreground_transmission(obs, 0.1, 3.1, "cardelli")
            if model.spec.foreground_ebmv_mw > 0
            else jnp.ones_like(rest_waves)
        )
        return dust, igm, fg

    dust_n, _, fg_n = screens(wave)
    nodes = render_nebular_lines(neb.waves, intrinsic, wave, neb.sigma_kms)
    # The deposit leaves sed_intrinsic with the dust factor the nebular screen gives it.
    cont = jnp.asarray(state.sed_intrinsic) - nodes * dust_n
    cont = cont * fg_n
    if "igm" in chain:
        # The IGM steps at Lyman alpha inside a cell: sample it there, not only at the nodes.
        nodes_aa = np.asarray(wave)
        fine = np.unique(np.linspace(nodes_aa[:-1], nodes_aa[1:], _IGM_SAMPLES))
        cont = jnp.interp(fine, wave, cont) * igm_curve(fine * (1.0 + z))
        wave = jnp.asarray(fine)
    dust_l, igm_l, fg_l = screens(neb.waves)
    lum = intrinsic * dust_l * fg_l  # the IGM enters through the profile integral
    del igm_l
    photometry = model.observation.photometry
    dl = float(luminosity_distance(z))
    out = []
    for fw, ft in zip(photometry.filter_waves, photometry.filter_trans, strict=True):
        fw, ft = np.asarray(fw, dtype=np.float64), np.asarray(ft, dtype=np.float64)
        band = lnu_filter_integral(
            cont,
            wave,
            jnp.asarray(fw),
            jnp.asarray(ft),
            redshift=z,
            convention=photometry.convention,
        )
        lines = sum(
            float(lum_j) * _line_response(w, s, z, fw, ft, igm_curve)
            for lum_j, w, s in zip(
                np.asarray(lum), np.asarray(neb.waves), np.asarray(neb.sigma_kms), strict=True
            )
        )
        out.append(float(lnu_to_fnu(band, dl, z)) + float(lnu_to_fnu(lines, dl, z)))
    return np.asarray(out)


def _params(model):
    return {"sfh_dpl_log_total_mass": jnp.asarray(10.2)}


def _check(model, z):
    params = _params(model)
    got = np.asarray(model.predict_photometry(params))
    want = _reference(model, params, z)
    np.testing.assert_allclose(got, want, rtol=3e-4, atol=0.0)


@pytest.mark.parametrize("law", _LAWS)
def test_single_screen_reaches_the_lines(law):
    """One screen over all stars: every production law, the Lyman-alpha edge bands, to 3e-4."""
    _check(_model("single_component", law, "none", False, 0.1), 0.1)


@pytest.mark.parametrize("law", _TWO_COMPONENT_LAWS)
def test_two_component_reaches_the_lines(law):
    """Birth cloud and diffuse screens: the nebular screen reaches the lines, to 3e-4."""
    _check(_model("two_component", law, "none", False, 0.1), 0.1)


def test_wg00_reaches_the_lines():
    """The Witt and Gordon radiative-transfer screen reaches the lines, to 3e-4."""
    _check(_model("wg00", "", "none", False, 0.1), 0.1)


def test_age_binned_screens_reach_the_lines():
    """The age-binned screens: their nebular mixture reaches the lines, to 3e-4."""
    _check(_model("age_binned", "calzetti", "none", False, 0.1), 0.1)


@pytest.mark.parametrize("igm", ["inoue14", "madau", "meiksin06", "asada25"])
def test_igm_reaches_the_lines(igm):
    """Each IGM model at z = 2.5, Lyman alpha on the forest, to 3e-4."""
    _check(_model("none", "", igm, False, 2.5), 2.5)


def test_a_filter_edge_beside_the_lyman_alpha_cell_is_bounded():
    """A filter that opens in the cell next to the Lyman-alpha step is off by at most 3e-3.

    The two nodes around the step carry its absorption, and the redder one is also an end of
    the next cell: a filter that starts there sees part of the absorption, 0.17 % here.
    """
    model = _model("none", "", "inoue14", False, 2.5, outside=12.0)
    params = _params(model)
    got = np.asarray(model.predict_photometry(params))
    error = np.abs(got / _reference(model, params, 2.5) - 1.0)
    assert error[1] < 3e-3
    assert np.all(error[[0, 2]] < 3e-4)


def test_foreground_and_every_screen_together():
    """Two-component dust, IGM and the Milky Way foreground at once, to 3e-4."""
    _check(_model("two_component", "calzetti", "inoue14", True, 2.5), 2.5)


def test_a_screen_that_misses_the_lines_is_detected(monkeypatch):
    """Reading every screen as 1 at the lines moves a band by over 1e-3: the guard can fail."""
    model = _model("two_component", "calzetti", "none", False, 0.1)
    params = _params(model)
    want = _reference(model, params, 0.1)
    monkeypatch.setattr(
        line_projection, "_screen_at_lines", lambda _a, _i, _w, waves, *_: jnp.ones_like(waves)
    )
    import jax

    jax.clear_caches()
    fresh = _model.__wrapped__("two_component", "calzetti", "none", False, 0.1)
    got = np.asarray(fresh.predict_photometry(params))
    assert np.max(np.abs(got / want - 1.0)) > 1e-3


def test_line_beyond_the_rest_grid_is_not_added_back():
    """The renderer drops a line centered off the grid and the tail of one at its end node;
    the split must carry only the share the grid holds (#4255)."""
    from tengri.observation.line_projection import nebular_line_split

    wave = jnp.linspace(4000.0, 7000.0, 301)
    sed = jnp.ones_like(wave)
    derived = {
        "line_band_waves": jnp.array([5000.0, 3000.0, 7000.0]),
        "line_sigma_kms": jnp.array([100.0, 100.0, 100.0]),
        "line_band_deposit": jnp.full_like(wave, 0.5),
        "line_band_amp": jnp.ones(3),
        "log_line_band_lums": jnp.array([40.0, 40.0, 40.0]),
        "sed_nebular_intrinsic": sed,
    }
    split = nebular_line_split(derived, sed, wave)
    logs = np.asarray(split.log_lums)
    assert logs[0] == pytest.approx(40.0, abs=1e-12)  # inside: whole line
    assert np.isneginf(logs[1])  # off the grid: nothing was rendered
    assert logs[2] == pytest.approx(40.0 + np.log10(0.5), abs=1e-9)  # end node: half

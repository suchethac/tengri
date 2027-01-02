# SPDX-License-Identifier: BSD-3-Clause
r"""Every reader of the SKIRTOR library's disc is unobscured up to the torus edge (#4093).

A single PCHIP in inclination joins the last dust-free record to the first obscured one, so a
sightline between them was dimmed although it misses the dust: at 46 deg behind a torus whose
edge is at 50 deg the ultraviolet disc kept 14 % of its light. SKIRTOR (Stalevski et al. 2016)
removes the polar cones from the torus, so the transmission there is 1.

The references here are the opening-angle geometry and the stored records, read from the
library arrays directly.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import tengri
from tengri import DEFAULT, Fixed, Observation, Photometry, SEDModel, WavePrecomp
from tengri.components.agn.blocks.runner import compose_l_nu
from tengri.components.agn.blocks.torus_library_transmission import (
    _fritz_disk_grid,
    _skirtor_disc_grid,
    library_torus_sightline,
)
from tengri.components.agn.skirtor import skirtor_disc_attenuation, skirtor_disc_dust_ratio

pytestmark = pytest.mark.regression_bug

_WAVE = np.array([1500.0, 5500.0, 1.0e5])
#: SKIRTOR's direct light follows cos i (1 + 2 cos i)/3 only to this accuracy in the records.
_TOL = 0.02
#: Torus, its opening-angle key, and the public opening angle [deg] as that key's value.
_KEY = {
    "skirtor": ("agn_oa_skirtor", lambda oa: oa),
    "fritz": ("agn_fritz_oa", lambda oa: 90.0 - oa),
}
#: Opening angles [deg from the equator] at the library's nodes and between them.
_TORUS_OA = [
    ("skirtor", 40.0),
    ("skirtor", 25.0),
    ("skirtor", 45.0),
]
_TORI = sorted({t for t, _ in _TORUS_OA})


def _params(torus, oa_deg):
    key, convert = _KEY[torus]
    return {key: convert(oa_deg)}


def _cos(i_deg):
    return float(np.cos(np.radians(i_deg)))


def _sight(torus, oa_deg, i_deg, wave=_WAVE):
    return library_torus_sightline(
        torus, jnp.asarray(wave), cos_inc=_cos(i_deg), params=_params(torus, oa_deg)
    )


@pytest.mark.parametrize("x64", [True, False])
@pytest.mark.parametrize(("torus", "oa_deg"), _TORUS_OA)
def test_transmission_is_one_up_to_the_edge_and_drops_beyond_it(torus, oa_deg, x64):
    """T = 1 within 2 % inside the edge at 90 - oa; well beyond it the UV is absorbed."""
    edge = 90.0 - oa_deg
    with jax.enable_x64(x64):
        for back in (25.0, 10.0, 6.0, 4.0, 1.0, 0.1):
            got = np.asarray(_sight(torus, oa_deg, edge - back).transmission)
            np.testing.assert_allclose(got, 1.0, atol=_TOL, err_msg=f"{back} deg inside")
        beyond = np.asarray(_sight(torus, oa_deg, edge + 12.0).transmission)
        assert beyond[0] < 0.5


@pytest.mark.parametrize("x64", [True, False])
@pytest.mark.parametrize(("torus", "oa_deg"), _TORUS_OA)
def test_the_disc_steps_at_the_requested_edge(torus, oa_deg, x64):
    """The edge is 90 - oa for the angle asked for, between library nodes too.

    A sightline exactly on the edge is obscured, as SKIRTOR's own record there is.
    """
    edge = 90.0 - oa_deg
    with jax.enable_x64(x64):
        inside, on, beyond = (
            float(_sight(torus, oa_deg, edge + d).transmission[0]) for d in (-0.05, 0.0, 0.05)
        )
    np.testing.assert_allclose(inside, 1.0, atol=_TOL)
    assert beyond < 0.9
    np.testing.assert_allclose(on, beyond, atol=0.01)


@pytest.mark.parametrize(("torus", "oa_deg"), [(t, o) for t, o in _TORUS_OA if o in (40.0, 50.0)])
def test_stored_records_are_read_exactly_at_every_inclination_node(torus, oa_deg):
    """At a library node the ratio is ``disk norm`` over the face-on record's."""
    grid = _skirtor_disc_grid(None) if torus == "skirtor" else _fritz_disk_grid(None)
    axes = [np.asarray(a, float) for a in grid.axes]
    oa_axis, key_value = (3, oa_deg) if torus == "skirtor" else (4, 90.0 - oa_deg)
    if not np.any(np.isclose(axes[oa_axis], key_value)):
        pytest.skip("not a node of this library")  # covered by the other opening angle
    names = (
        ("agn_tau_skirtor", "agn_p_skirtor", "agn_q_skirtor", "agn_oa_skirtor", "agn_radius_ratio")
        if torus == "skirtor"
        else (
            "agn_fritz_r_ratio",
            "agn_fritz_tau",
            "agn_fritz_beta",
            "agn_fritz_gamma",
            "agn_fritz_oa",
        )
    )
    index = [a.size // 2 for a in axes[:-1]]
    index[oa_axis] = int(np.argmin(np.abs(axes[oa_axis] - key_value)))
    params = {n: float(a[k]) for n, a, k in zip(names, axes, index, strict=False)}
    phys = (
        np.asarray(grid.disk, float)[tuple(index)]
        * np.asarray(grid.norm, float)[tuple(index)][:, None]
    )
    wave = np.asarray(grid.wave_grid, float)
    face_on = int(np.argmax(axes[-1]))
    lit = np.flatnonzero((phys[face_on] > 0.0) & (wave > 1000.0) & (wave < 1e5))
    for j, node in enumerate(axes[-1]):
        cos_inc = float(node) if torus == "skirtor" else float(np.sin(np.radians(node)))
        expected = phys[j, lit] / phys[face_on, lit]
        keep = expected > 1e-8
        got = np.asarray(
            library_torus_sightline(
                torus, jnp.asarray(wave[lit]), cos_inc=cos_inc, params=params
            ).ratio
        )
        np.testing.assert_allclose(got[keep], expected[keep], rtol=1e-6)


@pytest.mark.parametrize("oa_deg", [40.0, 45.0])
def test_the_disc_block_and_the_tie_read_the_same_curve(oa_deg):
    """``skirtor_disc_attenuation`` equals the tied disc's inclination ratio on both sides."""
    wave = jnp.asarray(np.geomspace(1000.0, 1e5, 60))
    flat = jnp.ones_like(wave)
    for i_deg in (5.0, 33.0, 42.0, 49.0, 57.0, 74.0, 88.0):
        kw = {"agn_oa_skirtor": oa_deg, "agn_cos_inc": _cos(i_deg)}
        tie = skirtor_disc_dust_ratio(wave, flat, flat, incl_wave=wave, **kw)
        np.testing.assert_allclose(
            np.asarray(skirtor_disc_attenuation(wave, **kw)),
            np.asarray(tie.incl_ratio),
            rtol=1e-9,
            atol=1e-14,
        )


def _composed(torus, i_deg, wave, **blocks):
    names = {f"agn_{b}_block": "none" for b in ("nlr", "blr", "feii", "attenuation")}
    return np.asarray(
        compose_l_nu(
            jnp.asarray(wave),
            12.0,
            **{**names, "agn_disc_block": "multicolor", **blocks},
            agn_torus_block=torus,
            agn_norm="independent",
            agn_torus_frac=0.0,
            agn_cos_inc=_cos(i_deg),
            **_params(torus, 40.0),
        )
    )


@pytest.mark.parametrize("torus", _TORI)
def test_disc_and_broad_lines_reach_a_sightline_just_inside_the_edge(torus):
    """From 40 to 46 deg the disc falls as cos i and the broad lines stay (edge at 50 deg)."""
    wave = np.array([1500.0, 4861.3, 5500.0])
    disc = {i: _composed(torus, i, wave) for i in (40.0, 46.0)}
    np.testing.assert_allclose(disc[46.0] / disc[40.0], _cos(46.0) / _cos(40.0), rtol=_TOL)
    lines = {i: _composed(torus, i, wave, agn_blr_block="analytic")[1] - disc[i][1] for i in disc}
    assert lines[40.0] > 0.0
    np.testing.assert_allclose(lines[46.0], lines[40.0], rtol=_TOL)


@pytest.mark.parametrize("torus", _TORI)
def test_no_x_ray_column_just_inside_the_edge(torus):
    """The corona's column follows T(5500 A), so none lies inside the edge."""
    x_ray = [9.5]  # 1.3 keV, below the library's shortest wavelength
    assert float(_sight(torus, 40.0, 46.0, x_ray).transmission[0]) > 0.99
    assert float(_sight(torus, 40.0, 65.0, x_ray).transmission[0]) < 0.5


def _tophat(center):
    wave = np.linspace(0.9 * center, 1.1 * center, 41)
    return tengri.FilterCurve(name=f"tophat_{center:.0f}", wave=wave, trans=np.ones_like(wave))


@pytest.fixture(scope="module")
def ssp():
    return tengri.load_ssp("fsps_prsc_miles_chabrier")


@pytest.mark.parametrize("approx", [None, "wave"])
@pytest.mark.parametrize("torus", _TORI)
def test_public_photometry_follows_the_cosine_law_up_to_the_edge(torus, approx, ssp):
    """A UV and an optical band, exact and with the precomputed tables, at 40 and 46 deg."""
    fixed = Fixed(DEFAULT)

    def flux(i_deg):
        model = SEDModel.build(
            ssp_data=ssp,
            observation=Observation(
                photometry=Photometry(filters=(_tophat(3000.0), _tophat(11000.0)))
            ),
            sfh={"type": "const", "all_params": fixed, "log_total_mass": Fixed(6.0)},
            agn={
                "type": "composable",
                "disc": {"type": "multicolor", "all_params": fixed},
                "torus": {"type": torus, "all_params": fixed, "oa_deg": Fixed(40.0)},
                "norm": "independent",
                "agn_log_lbol": Fixed(12.0),
                "inc_deg": Fixed(i_deg),
                "all_params": fixed,
            },
            redshift=Fixed(1.0),
            approx=WavePrecomp() if approx else None,
        )
        return np.asarray(model.predict_photometry({}))

    # The host and the torus add up to 0.6 % of light with another angle dependence at 11000 A.
    np.testing.assert_allclose(flux(46.0) / flux(40.0), _cos(46.0) / _cos(40.0), rtol=7e-3)

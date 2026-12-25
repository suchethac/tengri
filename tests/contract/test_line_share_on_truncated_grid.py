# SPDX-License-Identifier: BSD-3-Clause
"""An emission line on or beyond the end of the rest-frame grid contributes only
the share of its Gaussian that lies on the grid, and every photometry path
counts that same share.

Halpha (6564.61 A vacuum) falls inside a top-hat band covering rest-frame
6400-6700 A at z = 0.1. The SSP grid is truncated either on the line center
(grid share 0.5) or below it (grid share ~ 0). The exact path (approx=None)
must agree with WavePrecomp and, for the photoionized backends, with the
per-photon nebular grid of FeaturePrecomp. Cue is not a case: a Cue model adds
its own wavelength nodes up to 1 m, so its lines never leave the grid. The
untruncated grid must return materially more band flux, so the test is not
vacuous.
"""

from __future__ import annotations

import h5py
import jax.numpy as jnp
import numpy as np
import pytest

from tengri import DEFAULT, FeaturePrecomp, Fixed, Observation, Photometry, SEDModel, WavePrecomp
from tengri.observation.line_projection import grid_share
from tengri.observation.photometry import FilterCurve
from tests._cloudy_grid import synthetic_ionizing_ssp, write_synthetic_cloudy_grid

pytestmark = pytest.mark.contract

HALPHA = 6564.61  # vacuum [Angstrom]
REDSHIFT = 0.1
BAND_REST_LO = 6400.0  # [Angstrom], rest frame
BAND_REST_HI = 6700.0  # [Angstrom], rest frame
RTOL = 1e-5
CLOUDY_LINE_BOOST = 1e10  # the synthetic grid's lines are too faint to see in a band
SHOCK_LOG_LHALPHA = 44.0  # [log10 erg/s]

CUTS = [
    ("on the last node", HALPHA),  # grid ends on the line: grid_share = 0.5
    ("beyond the end", 6540.0),  # line is off the grid end: grid_share ~ 0
]


def _tophat_filter() -> FilterCurve:
    """One top-hat band: rest-frame 6400-6700 A, observed frame at z = 0.1."""
    wave = jnp.linspace(BAND_REST_LO * (1.0 + REDSHIFT), BAND_REST_HI * (1.0 + REDSHIFT), 201)
    return FilterCurve(wave=wave, trans=jnp.ones_like(wave), name="ha_top_hat")


def _truncate_ssp(ssp, cut):
    """SSP kept on nodes below ``cut`` plus one node exactly at ``cut``.

    The added node's flux is the SSP flux linearly interpolated onto the cut
    wavelength along the wavelength axis, for every (metallicity, age) row.
    """
    wave = np.asarray(ssp.ssp_wave, dtype=float)
    flux = np.asarray(ssp.ssp_flux, dtype=float)
    keep = wave < cut
    new_wave = np.concatenate([wave[keep], np.array([cut])])
    hi = int(np.searchsorted(wave, cut))
    weight = (cut - wave[hi - 1]) / (wave[hi] - wave[hi - 1])
    added = ((1.0 - weight) * flux[..., hi - 1] + weight * flux[..., hi])[..., None]
    new_flux = np.concatenate([flux[..., keep], added], axis=-1)
    return ssp._replace(
        ssp_wave=jnp.asarray(new_wave),
        ssp_flux=jnp.asarray(new_flux),
    )


def _emission_groups(emitter, cloudy_grid):
    """Model groups whose Halpha outshines the band's continuum."""
    fixed = {"all_params": Fixed(DEFAULT)}
    if emitter == "shock":
        shock = {"type": "mappings", "norm": "lhalpha", "log_lhalpha": Fixed(SHOCK_LOG_LHALPHA)}
        return {"neb": {"type": "none"}, "shock": {**shock, **fixed}}
    if emitter == "cb19":
        return {"neb": {"type": "cb19", **fixed}}
    write_synthetic_cloudy_grid(cloudy_grid)
    with h5py.File(cloudy_grid, "r+") as f:
        f["lines/luminosity"][...] *= CLOUDY_LINE_BOOST
    return {"neb": {"type": "cloudy", "grid": str(cloudy_grid), **fixed}}


def _build(ssp, approx, groups):
    return SEDModel.build(
        ssp_data=ssp,
        observation=Observation(photometry=Photometry(filters=(_tophat_filter(),))),
        approx=approx,
        redshift=Fixed(REDSHIFT),
        sfh={
            "type": "delayed",
            "all_params": Fixed(DEFAULT),
            "tau_gyr": 0.5,
            "age_gyr": 0.5,
            "log_total_mass": 10.0,
        },
        **groups,
    )


def _band_flux(model):
    return np.asarray(model.predict_photometry({}), dtype=float)


@pytest.mark.parametrize("cut_name,cut", CUTS)
@pytest.mark.parametrize("emitter", ["cloudy", "cb19", "shock"])
def test_line_share_agrees_on_exact_and_fast_paths(tmp_path, cut_name, cut, emitter):
    groups = _emission_groups(emitter, tmp_path / "cloudy.h5")
    full = synthetic_ionizing_ssp()
    ssp = _truncate_ssp(full, cut)

    exact = _band_flux(_build(ssp, None, groups))
    untruncated = _band_flux(_build(full, None, groups))
    assert untruncated > 1.1 * exact, (
        f"untruncated grid band flux {untruncated} is not more than 10% "
        f"above the truncated-grid flux {exact}"
    )

    np.testing.assert_allclose(_band_flux(_build(ssp, WavePrecomp(), groups)), exact, rtol=RTOL)
    if emitter != "shock":
        grid = _build(ssp, (WavePrecomp(), FeaturePrecomp()), groups)
        assert grid.nebular_grid_can_serve_photometry() is True
        np.testing.assert_allclose(_band_flux(grid), exact, rtol=RTOL)


def test_grid_share_at_grid_edges():
    wave = jnp.linspace(1000.0, HALPHA, 51)
    sigma = jnp.full(3, 100.0)  # km/s
    lines = jnp.array([HALPHA, 5008.24, 6700.0])
    shares = np.asarray(grid_share(wave, lines, sigma), dtype=float)
    np.testing.assert_allclose(shares[0], 0.5, atol=1e-6)
    np.testing.assert_allclose(shares[1], 1.0, atol=1e-6)
    np.testing.assert_allclose(shares[2], 0.0, atol=1e-6)

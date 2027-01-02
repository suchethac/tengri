# SPDX-License-Identifier: BSD-3-Clause
"""The ``molecular`` group on the FeaturePrecomp line path (#4000, PR B2c).

``H2SEDComponent`` is a ``LineContributor``: its lines never enter the per-Q_H
nebular grid (``_resolve_feature_precomp`` strips contributor-only targets from
the tabulated list) and join ``predict_line_fluxes`` at the call through
``join_line_catalog`` -- the same mechanism, and the same code, as the exact
path. Photometry under ``FeaturePrecomp`` alone stays on the exact wave-grid
component chain, so the H2 lines enter the bands there too.

The bands are the ones of ``test_molecular_precompute.py``: at z = 0,
``miri_f1280w`` (11.09-14.61 um) contains S(2) at 12.28 um and ``miri_f1800w``
(15.03-21.03 um) contains S(1) at 17.03 um.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri import (
    DEFAULT,
    FREE,
    FeaturePrecomp,
    Fixed,
    Observation,
    Photometry,
    SEDModel,
    load_ssp,
)
from tengri.observation.line_list import _NAME_TO_WAVELENGTH

pytestmark = pytest.mark.contract

Z = 0.0
BANDS = ["sdss_g", "sdss_r", "miri_f1280w", "miri_f1800w"]
HALPHA = _NAME_TO_WAVELENGTH["Halpha"]
S1_AA = _NAME_TO_WAVELENGTH["H2_S1"]
S2_AA = _NAME_TO_WAVELENGTH["H2_S2"]
#: Line-flux targets: one nebular line the grid serves, two H2 lines it must not.
TARGETS = [HALPHA, S1_AA, S2_AA]

#: Tolerances of the existing FeaturePrecomp parity tests, cited per channel
#: (tests/contract/test_joined_line_catalog.py,
#: TestGridServedTables.test_grid_served_fluxes_join_the_contributor_line):
#: the grid-served nebular line carries the per-Q_H grid's own interpolation
#: error, measured 1.1e-3 at n_grid=4 and bounded by rtol=3e-3 there; a joined
#: contributor line runs identical code on both paths and is bounded by
#: rtol=1e-12. Photometry under FeaturePrecomp alone is the exact chain on both
#: arms (the residual is roundoff; measured 0.0), bounded here by the same
#: rtol=1e-12.
GRID_LINE_TOL = 3e-3
JOINED_TOL = 1e-12

_H2_BLOCK = {"type": "powerlaw", "all_params": FREE}
_PARAMS = {
    "mol_h2_log_mass": 8.0,
    "mol_h2_slope": 4.0,
    "mol_h2_log_density": 5.0,
    "mol_h2_log_h_ratio": -1.0,
    "mol_h2_opr_frac": 0.5,
    "mol_h2_tau_si": 1.0,
}


def _kw(ssp, observation):
    return dict(
        ssp_data=ssp,
        observation=observation,
        sfh={
            "type": "delayed",
            "all_params": Fixed(DEFAULT),
            "tau_gyr": 1.0,
            "log_total_mass": 10.0,
        },
        dust_attenuation={
            "type": "two_component",
            "law": "power_law",
            "all_params": Fixed(DEFAULT),
            "tau_bc": 1.2,
            "tau_diff": 0.6,
        },
        neb={
            "type": "cue",
            "ionizing_combine": "per_age",
            "all_params": Fixed(DEFAULT),
            "logU": -2.5,
        },
        redshift=Fixed(Z),
        molecular={"h2": _H2_BLOCK},
    )


@pytest.fixture(scope="module")
def models():
    ssp = load_ssp("fsps_prsc_miles_chabrier")
    observation = Observation(photometry=Photometry.from_names(BANDS))
    exact = SEDModel.build(**_kw(ssp, observation))
    feat = SEDModel.build(
        approx=FeaturePrecomp(lines=tuple(TARGETS), n_grid=4), **_kw(ssp, observation)
    )
    return exact, feat


def test_feature_precomp_engages(models):
    """Vacuity guard: the feature LUT must be attached and the grid must tabulate the
    nebular line only -- an H2 line on the grid, or no grid at all, would void the
    parity checks below."""
    _, feat = models
    assert feat.approx.feature_precomp, "the FeaturePrecomp LUT did not engage"
    grid = feat._nebular_grid_table
    assert grid is not None, "no per-Q_H grid was built"
    grid_waves = np.asarray(grid.wavelengths, dtype=np.float64)
    assert grid_waves.shape == (1,), f"the grid tabulates {grid_waves}, expected only Halpha"
    # The grid stores the catalog-snapped wavelength (#2235), within a snap
    # distance of the requested target.
    assert np.allclose(grid_waves, [HALPHA], rtol=1e-4)
    assert not any(np.isclose(grid_waves, w, rtol=1e-4).any() for w in (S1_AA, S2_AA)), (
        "an H2 line reached the per-Q_H grid; contributor lines must join at the call"
    )


def test_line_fluxes_match_the_exact_path(models):
    """The grid-served nebular line and the joined H2 lines reproduce the exact path."""
    exact, feat = models
    f = np.asarray(feat.predict_line_fluxes(_PARAMS, TARGETS), dtype=np.float64)
    e = np.asarray(exact.predict_line_fluxes(_PARAMS, TARGETS), dtype=np.float64)
    assert np.all(np.isfinite(f))
    # H2 lines: joined by identical code on both paths (rtol=1e-12, per the
    # contributor parity test above).
    np.testing.assert_allclose(f[1:], e[1:], rtol=JOINED_TOL, err_msg=f"targets={TARGETS[1:]}")
    # Halpha: served by the per-Q_H grid, whose own error is bounded by 3e-3.
    np.testing.assert_allclose(f[0], e[0], rtol=GRID_LINE_TOL, err_msg="Halpha")


def test_the_h2_lines_are_not_vacuous(models):
    """The joined H2 fluxes must be positive: a zero line_contrib would pass the
    parity comparison above while carrying no H2 light at all."""
    _, feat = models
    f = np.asarray(feat.predict_line_fluxes(_PARAMS, TARGETS), dtype=np.float64)
    for wave, flux in zip(TARGETS[1:], f[1:], strict=True):
        assert flux > 0.0, f"no H2 flux at {wave:.2f} A on the FeaturePrecomp path"


def test_photometry_matches_the_exact_path(models):
    """FeaturePrecomp alone leaves photometry on the exact wave-grid chain, H2 lines
    included: the bands must agree with the exact model."""
    exact, feat = models
    e = np.asarray(exact.predict_photometry(_PARAMS), dtype=np.float64)
    f = np.asarray(feat.predict_photometry(_PARAMS), dtype=np.float64)
    assert np.all(np.isfinite(f))
    np.testing.assert_allclose(f, e, rtol=JOINED_TOL, err_msg=f"{BANDS}: {f / e}")


def test_mol_h2_log_mass_gradient_is_finite_and_nonzero(models):
    """The line-flux gradient w.r.t. mol_h2_log_mass on the feature path must be
    finite and nonzero (a NaN would pass a nonzero check; a dropped contribution
    would collapse to zero)."""
    _, feat = models

    def objective(p):
        fluxes = feat.predict_line_fluxes(p, TARGETS)
        return jnp.sum(jnp.asarray(fluxes) ** 2)

    grad = jax.grad(objective)(_PARAMS)
    g = float(np.asarray(grad["mol_h2_log_mass"]))
    assert np.isfinite(g), "mol_h2_log_mass gradient is not finite"
    assert g != 0.0, "mol_h2_log_mass gradient collapsed to zero"

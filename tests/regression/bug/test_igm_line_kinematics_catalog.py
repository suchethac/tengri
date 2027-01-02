# SPDX-License-Identifier: BSD-3-Clause
"""The IGM line stencil matches kinematic groups on the concrete catalog lines it renders.

``predict_line_fluxes`` averages the IGM transmission over each line's profile with the line's
own width, which the observation's kinematic groups set. The group is matched on the catalog
line the flux is read from, not on the requested wavelength (a target 1.4 A from its catalog
line still takes the catalog line's group), and on the fast-grid branch, whose lines are only
the requested ones, it is matched on those.
"""

from __future__ import annotations

from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

import tengri
from tengri import Fixed, LineTreatment, Observation, SEDModel, Spectroscopy, recipes
from tengri.observation.line_list import LineList
from tengri.parameters.translate import LOG10_ZSUN

pytestmark = pytest.mark.regression_bug

_Z = 3.0
_SSP_MET_INDEX = 8
_LINES = np.array([1215.67, 1549.0, 6564.61])


@pytest.fixture(scope="module")
def ssp():
    path = Path("data/fsps_prsc_miles_chabrier.h5")
    if not path.is_file():
        pytest.skip("needs data/fsps_prsc_miles_chabrier.h5")
    return tengri.load_ssp_data(str(path))


def _met_node(ssp):
    """The SSP metallicity node _SSP_MET_INDEX, as the user-facing log10(Z/Zsun)."""
    return float(np.asarray(ssp.ssp_lgmet)[_SSP_MET_INDEX]) - LOG10_ZSUN


def _model(ssp, group_width):
    spectroscopy = Spectroscopy(
        wave_obs=jnp.linspace(4500.0, 7500.0, 50),
        resolution=1500.0,
    )
    recipe = dict(recipes.star_forming_photometry(), redshift=Fixed(_Z))
    recipe["igm"] = {"type": "inoue14"}
    recipe["met"] = {"type": "delta", "logzsol": Fixed(_met_node(ssp))}
    return SEDModel.build(
        ssp_data=ssp,
        observation=Observation(
            spectroscopy=spectroscopy,
            line_treatment=LineTreatment(
                mode="marginalized",
                catalog=LineList.default_uv(),
                prior_sigma=1.0e-14,
                kinematics={"lya": {"lines": ["Lya"]}},
            ),
        ),
        eline_sigma_kms_lya=Fixed(group_width),
        **recipe,
    )


def test_a_target_off_its_catalog_line_takes_the_catalog_lines_group(ssp):
    """Lya asked for 1.4 A from the catalog line reads the broad Lya group's width."""
    model = _model(ssp, 2000.0)
    params = model.spec.sample(jax_key())
    exact = np.asarray(model.predict_line_fluxes(params, target_wavelengths=[1215.67]))
    off = np.asarray(model.predict_line_fluxes(params, target_wavelengths=[1217.07]))
    np.testing.assert_allclose(off, exact, rtol=1e-12)
    narrow = np.asarray(
        _model(ssp, 50.0).predict_line_fluxes(params, target_wavelengths=[1215.67])
    )
    assert abs(float(exact[0]) / float(narrow[0]) - 1.0) > 1e-3  # the width reaches the flux


def test_the_fast_grid_matches_groups_on_its_own_requested_lines(ssp):
    """A grid holding three lines, asked for all of them with no target list, runs and agrees."""
    model = _model(ssp, 2000.0)
    params = model.spec.sample(jax_key())
    exact = np.asarray(model.predict_line_fluxes(params, target_wavelengths=_LINES))
    model.enable_fast_nebular(_LINES)
    fast = np.asarray(model.predict_line_fluxes(params))
    assert fast.shape == exact.shape
    # Metallicity is pinned at an SSP node: off-node the fast grid differs from exact by up to
    # 1.42e-2 on C IV 1549 A, because it interpolates Cue outputs between SSP metallicity
    # nodes while the exact path interpolates the ionizing-table inputs (PCHIP) since #3792.
    # At the node the gap is 9.0e-4 at 1549 A (3.3e-5 at 1215.67 A and 6564.61 A); this test
    # checks kinematic-group matching only.
    np.testing.assert_allclose(fast, exact, rtol=9.5e-3)


def jax_key():
    import jax

    return jax.random.PRNGKey(3)

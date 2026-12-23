# SPDX-License-Identifier: BSD-3-Clause
"""Wiring contract for the Feltre NLR photoionization axes.

Each Feltre+2016 grid axis exposed as a parameter (``agn_nlr_alpha_pl``,
``agn_nlr_logU``, ``agn_nlr_logZ``, ``agn_nlr_xi_d``) must be drivable through
the public path: declared on the ``agn.nlr`` partition, routed by
``SEDModel.build`` into the parameter dict, and read by the ``nlr='feltre'``
block. The test varies one parameter at a time in the
``model.predict(params)`` dict and measures the [O III] 5007 line luminosity of
the published AGN line SED, so a parameter dropped anywhere between the dict
and ``nlr_feltre_block`` (where the block would fall back to its signature
default) fails.

The builder follows ``tests/contract/test_feltre_nlr_grammar.py``:
composable AGN, ``disc='multicolor'``, ``nlr='feltre'``, everything else at its
default. The four NLR axes are freed with ``all_params=FREE`` (declared default
priors), so ``predict`` receives them in the parameter dict.

Requires ``data/feltre_grid.h5`` (skips when absent, like the grammar test).
"""

from __future__ import annotations

import os

import numpy as np
import pytest

pytestmark = [
    pytest.mark.contract,
    pytest.mark.skipif(
        not os.path.exists(os.path.join("data", "feltre_grid.h5")),
        reason="data/feltre_grid.h5 absent (user-built grid)",
    ),
]

from tengri import DEFAULT, FREE, Fixed, SEDModel
from tengri.components.agn._params import PARAMS as AGN_PARAMS
from tengri.protocols.component import declared_default
from tengri.utils.physics_constants import C_AA

#: Half-width [Angstrom] of the window around [O III] 5007 over which the line
#: luminosity is integrated. Wide enough to hold the line core (FWHM 500 km/s
#: is about 8.3 A here); narrow enough to exclude [O III] 4959 (48 A away).
_LINE_WINDOW_HALF_AA = 35.0

_OIII_5007_AA = 5007.0

#: One varied value per Feltre grid axis parameter, inside the grid, next to
#: the declared default. The measured relative change of the [O III] 5007 line
#: luminosity against the default arm is stated per row.
_VARIED_VALUES = (
    # param, varied, measured relative change of the [O III] 5007 luminosity
    ("agn_nlr_alpha_pl", -1.4, 5.1e-1),  # default -1.7, grid nodes -2.0..-1.2
    ("agn_nlr_logU", -3.5, 5.1e-1),  # default -2.0, grid [-5.0, -1.0]
    ("agn_nlr_logZ", -2.5, 2.7e-1),  # default -1.8477 (solar), grid [-4.0, -1.155]
    ("agn_nlr_xi_d", 0.5, 1.9e-1),  # default 0.3, grid nodes 0.1/0.3/0.5
)


@pytest.fixture(scope="module")
def feltre_nlr_model(synthetic_ssp_wide):
    """Composable AGN with the Feltre NLR enabled and its grid axes free.

    Every non-NLR parameter is ``Fixed(DEFAULT)``; the four Feltre grid axes
    plus the NLR covering fraction, line width and density are ``FREE``, so
    ``predict`` takes their values from the parameter dict.
    """
    return SEDModel.build(
        synthetic_ssp_wide,
        sfh={
            "type": "delayed",
            "tau_gyr": Fixed(1.0),
            "age_gyr": Fixed(5.0),
            "log_total_mass": Fixed(0.0),
            "all_params": Fixed(DEFAULT),
        },
        dust_attenuation={
            "law": "power_law",
            "type": "two_component",
            "tau_bc": Fixed(0.0),
            "tau_diff": Fixed(0.0),
            "all_params": Fixed(DEFAULT),
        },
        neb={"type": "none", "all_params": Fixed(DEFAULT)},
        agn={
            "type": "composable",
            "all_params": Fixed(DEFAULT),
            "log_lbol": 13.0,
            "disc": {"type": "multicolor", "all_params": Fixed(DEFAULT)},
            "nlr": {"type": "feltre", "all_params": FREE},
        },
        redshift=Fixed(0.0),
    )


@pytest.fixture(scope="module")
def nlr_default_params(feltre_nlr_model):
    """Parameter dict with every free parameter at its declared default."""
    free = sorted(feltre_nlr_model.spec.free_params)
    assert all(name.startswith("agn_") for name in free), free
    return {name: declared_default(AGN_PARAMS, name) for name in free}


@pytest.fixture(scope="module")
def oiii_5007_default_lum(feltre_nlr_model, nlr_default_params):
    """[O III] 5007 line luminosity [erg/s] with every parameter at its default."""
    lum = _oiii_5007_luminosity(feltre_nlr_model, nlr_default_params)
    assert lum > 0.0, (
        "the Feltre NLR produced no [O III] 5007 flux on the pipeline grid at "
        "the declared defaults; the varied arms below would be vacuous"
    )
    return lum


def _oiii_5007_luminosity(model, params):
    """[O III] 5007 line luminosity [erg/s] from the model's AGN line SED.

    Integrates the published ``sed_agn_lines`` component (NLR + BLR + FeII;
    only the Feltre NLR is enabled here) over a window around 5007 A on the
    model's rest-frame grid, converting ``L_nu`` to ``L_lambda``.
    """
    components = model.predict(params).sed.components
    wave_aa = np.asarray(components["wavelength"])
    l_nu = np.asarray(components["sed_agn_lines"])
    l_lambda = l_nu * C_AA / wave_aa**2
    window = (wave_aa >= _OIII_5007_AA - _LINE_WINDOW_HALF_AA) & (
        wave_aa <= _OIII_5007_AA + _LINE_WINDOW_HALF_AA
    )
    return float(np.trapezoid(l_lambda[window], wave_aa[window]))


@pytest.mark.parametrize(
    ("param_name", "varied_value"),
    [(name, value) for name, value, _ in _VARIED_VALUES],
    ids=[name for name, _, _ in _VARIED_VALUES],
)
def test_agn_nlr_param_moves_oiii_5007(
    feltre_nlr_model, nlr_default_params, oiii_5007_default_lum, param_name, varied_value
):
    """Moving one Feltre grid axis inside the grid changes the [O III] 5007 line.

    The parameter is varied in the ``predict`` dict from its declared default
    to another in-grid value; the relative change of the [O III] 5007 line
    luminosity must exceed 1e-3. A parameter that does not reach
    ``nlr_feltre_block`` leaves the block on its signature default, both arms
    coincide, and the measured change is exactly 0.
    """
    measured = next(change for name, _, change in _VARIED_VALUES if name == param_name)
    varied = {**nlr_default_params, param_name: varied_value}
    lum = _oiii_5007_luminosity(feltre_nlr_model, varied)
    rel = abs(lum - oiii_5007_default_lum) / oiii_5007_default_lum
    assert rel > 1e-3, (
        f"{param_name}: moving the parameter from its default to {varied_value} "
        f"changed the [O III] 5007 line luminosity by a relative {rel:.3e} "
        f"(measured on the wired model: {measured:.1e}); the parameter may not "
        f"reach nlr_feltre_block"
    )

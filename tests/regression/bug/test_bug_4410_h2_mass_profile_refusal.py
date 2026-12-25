# SPDX-License-Identifier: BSD-3-Clause
"""A fit with H2 lines is built with its mass sampled, not stopped by a ``KeyError``.

The H2 lines have their own free mass, so the photometry is ``M f(theta) + g(theta)`` in the
stellar mass: affine, not proportional. ``profile_mass="auto"`` must then leave the mass in the
sampled set and say why. The refusal message looked the H2 component up in a phrase table that
had no entry for it, and ``Fitter(...)`` raised ``KeyError: 'molecular'``.
"""

from __future__ import annotations

import jax.numpy as jnp
import pytest

from tengri import FREE, Observation, Photometry, SEDModel, load_ssp, recipes
from tengri.inference.fitter import Fitter

pytestmark = pytest.mark.regression_bug

_FILTERS = ["sdss_g", "sdss_r", "sdss_i", "miri_f1800w"]


def test_h2_fit_keeps_the_mass_sampled_and_names_the_h2_lines():
    model = SEDModel.build(
        ssp_data=load_ssp("fsps_prsc_miles_chabrier"),
        observation=Observation(photometry=Photometry.from_names(_FILTERS)),
        molecular={"h2": {"type": "powerlaw", "all_params": FREE}},
        **recipes.mock_recovery_minimal(),
    )
    data = jnp.ones(len(_FILTERS))

    fitter = Fitter(model, data=data, noise=0.1)

    assert fitter._profile_mass_resolved is False
    assert any(name.endswith("log_total_mass") for name in fitter._free_names)
    assert "affine" in fitter._profile_mass_reason
    assert "H2" in fitter._profile_mass_reason

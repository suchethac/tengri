# SPDX-License-Identifier: BSD-3-Clause
"""The jitted nebular shape probe does not cache a traced component chain on the model.

``_log10_line_per_qh`` runs ``predict_state`` under ``jax.jit``. A model built on the exact
path has not built its component chain yet, and ``predict_state`` builds and memoizes it on
first use. Built inside the trace, the memoized chain held tracers, and the probe's second
call (the quenched history after the stand-in) raised ``UnexpectedTracerError``. This
reached every ``Fitter(approx="auto")`` that attached ``FeaturePrecomp`` to such a model.
"""

import jax
import numpy as np
import pytest

from tests._data_skip import CUE_WEIGHTS, DATA_DIR

pytestmark = pytest.mark.regression_bug

_SSP_PATH = DATA_DIR / "fsps_prsc_miles_chabrier.h5"
_LINES = np.array([4862.68, 5008.24, 6564.61])  # H-beta, [OIII]5007, H-alpha (vacuum) [Angstrom]


@pytest.mark.skipif(
    not (_SSP_PATH.is_file() and CUE_WEIGHTS.is_file()), reason="needs the SSP grid and Cue"
)
def test_the_probe_runs_twice_on_a_model_without_a_built_chain():
    from tengri import Fixed, Observation, Photometry, SEDModel, recipes
    from tengri.components.nebular.nebular_grid_precompute import (
        _line_per_qh_kernel,
        _log10_line_per_qh,
    )
    from tengri.components.stellar.sps.dsps_wrapper import load_ssp_data
    from tengri.parameters.resolve import merge_fixed_params

    obs = Observation(photometry=Photometry.from_names(["sdss_g", "sdss_r"]))
    cfg = {**recipes.star_forming_photometry(), "redshift": Fixed(0.05)}
    model = SEDModel.build(ssp_data=load_ssp_data(str(_SSP_PATH)), observation=obs, **cfg)
    # The state of a clone from ``with_approx`` when the probe reaches it: no chain built.
    model._cached_component_chain = None
    model._cached_full_state_chain = None
    p = merge_fixed_params(model.spec, dict(model.spec.sample(jax.random.PRNGKey(0))))

    kernel = _line_per_qh_kernel(model)
    first = _log10_line_per_qh(kernel, p, _LINES)
    second = _log10_line_per_qh(kernel, p, _LINES)

    assert np.all(np.isfinite(first)), first
    np.testing.assert_array_equal(second, first)

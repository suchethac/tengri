# SPDX-License-Identifier: BSD-3-Clause
"""A spectrum catalog fit says when a dense metric fell back to the diagonal one.

The dense metric needs D + 1 usable pilot draws. With fewer, a galaxy keeps the draws of
its diagonal pass, and the caller who asked for ``metric="dense"`` has to be told.
"""

import warnings

import pytest

from tengri.inference.batched_spectro import fit_spectra_catalog_mcmc
from tengri.observation.batched import build_spectro_batches
from tests.contract.test_batched_spectro_loglik import _mock_catalog, _record
from tests.contract.test_batched_spectrum_forward import _banded, _free_z_model

pytestmark = pytest.mark.contract

_MESSAGE = "fell back to the diagonal metric"


@pytest.fixture
def fit(synthetic_ssp):
    mock = _mock_catalog(synthetic_ssp)
    template = _free_z_model(synthetic_ssp, mock[0]["wave"], _banded(mock[0]["wave"]))
    batches = build_spectro_batches([_record(mock[0])], quantum=128, model=template)

    def run(metric, n_samples):
        return fit_spectra_catalog_mcmc(
            template,
            batches,
            sampler="chees",
            n_ensemble=4,
            metric=metric,
            n_warmup=20,
            n_samples=n_samples,
            init="prior",
            seed=0,
        )

    return run


def test_too_short_pilot_warns_with_the_counts(fit):
    """One pilot draw cannot define a covariance: one warning, carrying the counts."""
    with pytest.warns(UserWarning, match=_MESSAGE) as record:
        fit("dense", 1)
    (warning,) = [w.message for w in record if _MESSAGE in str(w.message)]
    assert (warning.n_fallback, warning.n_galaxies) == (1, 1)
    assert f"D + 1 = {int(warning.n_dim) + 1} " in str(warning)


@pytest.mark.parametrize(("metric", "n_samples"), [("dense", 60), ("diag", 1)])
def test_no_warning_without_a_fallback(fit, metric, n_samples):
    """A pilot long enough, or a diagonal request, gives no such warning."""
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        fit(metric, n_samples)
    assert not [w for w in record if _MESSAGE in str(w.message)]

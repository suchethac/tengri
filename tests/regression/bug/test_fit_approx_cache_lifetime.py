# SPDX-License-Identifier: BSD-3-Clause
"""Fit-time approximation reuse must not keep discarded models alive."""

import gc
import weakref
from types import SimpleNamespace

import numpy as np
import pytest

from tengri import DEFAULT, Fitter, Fixed, ForwardModel, SEDModel, Uniform
from tengri.components.nebular.nebular_grid_precompute import NebularShapeDriftError
from tengri.inference.fitter import _lut_forward_bias, _memoized_approx_clone

pytestmark = pytest.mark.contract


@pytest.mark.parametrize("approx", ["auto", None], ids=["refused-feature-top-up", "exact-no-op"])
@pytest.mark.parametrize("wrap", [False, True], ids=["sed", "forward"])
def test_fit_approx_cache_releases_discarded_models(
    synthetic_ssp_wide, synthetic_tophat_obs, approx, wrap
):
    """A warm fitter may reuse the same clone without owning its source forever."""
    sed = SEDModel.build(
        ssp_data=synthetic_ssp_wide,
        observation=synthetic_tophat_obs,
        sfh={"type": "dpl", "all_params": Fixed(DEFAULT), "log_total_mass": Uniform(8, 12)},
        dust_attenuation={"type": "none"},
        neb={"type": "none"},
        redshift=Fixed(0.1),
    )
    model = ForwardModel.build(sed=sed, observation=synthetic_tophat_obs) if wrap else sed
    data = np.ones(synthetic_tophat_obs.n_data_phot)
    first = Fitter(model, data, data, approx=approx, compile_modes=())
    second = Fitter(model, 2 * data, data, approx=approx, compile_modes=())
    assert second.model is first.model
    if approx == "auto":
        decline = first.model.band_table_decline("approx", "feature_precomp")
        assert "no emission lines to tabulate" in decline.reason
    else:
        assert first.model is model

    refs = {
        name: weakref.ref(obj)
        for name, obj in {
            "SEDModel": sed,
            "input model": model,
            "fit model": first.model,
            "first Fitter": first,
            "second Fitter": second,
        }.items()
    }
    del first, second, model, sed
    gc.collect()
    survivors = [name for name, ref in refs.items() if ref() is not None]
    assert not survivors, survivors


def test_cached_refusal_is_raised_fresh_with_its_diagnostics():
    """Retrying a refusal neither rebuilds the table nor mutates the original error."""

    class Model:
        calls = 0

        def with_approx(self, cfg):
            self.calls += 1
            raise NebularShapeDriftError("shape drift", line="OIII_5007", ratio=1.5, departure=0.5)

    model = Model()
    with pytest.raises(NebularShapeDriftError, match="shape drift") as first:
        _memoized_approx_clone(model, "feature")
    with pytest.raises(NebularShapeDriftError, match="shape drift") as second:
        _memoized_approx_clone(model, "feature")
    assert model.calls == 1
    assert first.value is not second.value
    error = second.value
    assert (error.line, error.ratio, error.departure) == ("OIII_5007", 1.5, 0.5)


def test_cached_bias_does_not_retain_the_exact_model():
    """Memoizing a bias on the fit clone must not turn its weak key into a strong one."""

    class Model:
        def __init__(self, flux):
            self.flux = flux
            self.spec = SimpleNamespace(free_params=())

        def with_approx(self, cfg):
            return Model(1.5)

        def predict_photometry(self, params):
            return np.array([self.flux])

    exact = Model(1.0)
    lut = _memoized_approx_clone(exact, "wave")
    bias = _lut_forward_bias(exact, lut, "photometry")
    assert bias.tolist() == [0.5]
    assert _lut_forward_bias(exact, lut, "photometry") is bias
    exact_ref, lut_ref = weakref.ref(exact), weakref.ref(lut)
    del exact, lut
    gc.collect()
    assert exact_ref() is None
    assert lut_ref() is None

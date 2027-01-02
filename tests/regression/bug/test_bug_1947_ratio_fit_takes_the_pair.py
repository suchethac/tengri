# SPDX-License-Identifier: BSD-3-Clause
"""A Cue photometry + line-ratio fit takes the ``(WavePrecomp, FeaturePrecomp)`` pair (#1947).

The ``"auto"`` policy withheld ``FeaturePrecomp`` from every fit with a line-ratio channel,
so each gradient ran the Cue emulator over the full grid. The pair serves the photometry of
such a fit from the per-Q_H grid and leaves the ratios on the discrete line catalog. These
tests compare the fit objective itself on the three paths: exact, wave LUT, and pair.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri import DEFAULT, Fixed, Observation, SEDModel, Uniform, WavePrecomp
from tengri.inference import fitter as fitter_module
from tengri.inference.fitter import Fitter
from tengri.inference.loss_functions import build_loss_fn
from tengri.observation import LineRatioData, Photometry, SpectralIndexData
from tengri.observation.spectral_indices import STANDARD_INDICES
from tengri.profiling import compiled_flops
from tests._old_lyc_ssp import ssp_with_old_lyc

pytestmark = pytest.mark.regression_bug

BANDS = ["galex_nuv", "sdss_g", "sdss_r", "sdss_i", "wise_w1"]
HALPHA_HBETA, OIII_HBETA, SIGMA = 3.2, 2.0, 0.1
DUST = {
    "no_dust": {"dust_attenuation": {"type": "none"}, "dust_emission": {"type": "none"}},
    "dusty": {
        "dust_attenuation": {
            "type": "two_component",
            "law": "calzetti",
            "tau_bc": Uniform(0.0, 2.0),
            "tau_diff": Uniform(0.0, 2.0),
            "other_params": Fixed(DEFAULT),
        },
        "dust_emission": {"type": "dale2014", "all_params": Fixed(DEFAULT)},
    },
}


def _ratios(halpha_hbeta=HALPHA_HBETA):
    return LineRatioData.from_dict(
        {
            ("Halpha", "Hbeta"): (halpha_hbeta, SIGMA),
            ("OIII_5007", "Hbeta"): (OIII_HBETA, SIGMA),
        }
    )


def _model(dust, approx=None, **channels):
    return SEDModel.build(
        ssp_data=ssp_with_old_lyc(),
        observation=Observation(photometry=Photometry.from_names(BANDS), **channels),
        sfh={"type": "dpl", "all_params": Fixed(DEFAULT), "log_total_mass": Uniform(9.0, 11.0)},
        met={"type": "delta", "logzsol": Uniform(-1.5, 0.3)},
        neb={
            "type": "cue",
            "all_params": Fixed(DEFAULT),
            "neb_logU": Uniform(-4.0, -1.0),
            "neb_logZ_gas": Uniform(-1.5, 0.3),
            "ionizing_combine": "composite",
        },
        redshift=Fixed(0.1),
        approx=approx,
        **DUST[dust],
    )


def _data(model):
    flux = model.predict_photometry(model.spec.sample(jax.random.PRNGKey(3)))
    return flux, flux / 30.0


def _value_and_grad(fitter):
    loss = jax.value_and_grad(build_loss_fn(fitter))
    return lambda params: loss(params, dict(fitter._data_args))


def _points(fitter):
    start = fitter._initialize_unbounded(jax.random.PRNGKey(0))
    for seed in (10, 11):
        key = jax.random.PRNGKey(seed)
        yield jax.tree.map(lambda x, k=key: x + 0.5 * jax.random.normal(k, x.shape), start)


def _norm(tree):
    return float(jnp.sqrt(sum(jnp.sum(leaf**2) for leaf in jax.tree.leaves(tree))))


@pytest.mark.parametrize("approx", [None, WavePrecomp()], ids=["no_approx", "wave_at_build"])
@pytest.mark.parametrize("dust", list(DUST))
def test_auto_attaches_the_pair_to_a_ratio_fit(dust, approx):
    model = _model(dust, approx=approx, line_ratios=_ratios())
    state = Fitter(model, *_data(model)).model.approx
    assert state.wave_precomp and state.feature_precomp


@pytest.mark.parametrize("dust", list(DUST))
def test_the_objective_gradient_matches_exact_at_a_tenth_of_the_cost(dust, monkeypatch):
    model = _model(dust, line_ratios=_ratios())
    data = _data(model)
    pair, exact = Fitter(model, *data), Fitter(model, *data, approx=None)
    monkeypatch.setattr(fitter_module, "_withholds_feature_lut", lambda _model: True)
    wave = Fitter(model, *data)
    assert wave.model.approx.wave_precomp and not wave.model.approx.feature_precomp
    assert not exact.model.approx.wave_precomp

    for params in _points(exact):
        grad_pair = _value_and_grad(pair)(params)[1]
        grad_exact = _value_and_grad(exact)(params)[1]
        assert all(np.all(np.isfinite(leaf)) for leaf in jax.tree.leaves(grad_pair))
        assert any(np.any(leaf != 0.0) for leaf in jax.tree.leaves(grad_pair))
        difference = jax.tree.map(jnp.subtract, grad_pair, grad_exact)
        assert _norm(difference) < 2e-3 * _norm(grad_exact)

    assert compiled_flops(_value_and_grad(pair), params) < 0.1 * compiled_flops(
        _value_and_grad(wave), params
    )


def test_the_pair_objective_still_carries_the_ratio_chi_square():
    """Shifting one observed ratio by 3 sigma moves the loss by the change in chi^2 / 2."""
    model = _model("no_dust", line_ratios=_ratios())
    data = _data(model)
    base = Fitter(model, *data)
    shifted_ratio = HALPHA_HBETA + 3.0 * SIGMA
    shifted = Fitter(_model("no_dust", line_ratios=_ratios(shifted_ratio)), *data)
    assert base.model.approx.feature_precomp and shifted.model.approx.feature_precomp

    params = next(_points(base))
    physical = base._to_physical(params)
    predicted = float(model.predict_line_ratios(physical, model.observation.line_ratios)[0])
    change = float(_value_and_grad(shifted)(params)[0] - _value_and_grad(base)(params)[0])
    expected = ((predicted - shifted_ratio) ** 2 - (predicted - HALPHA_HBETA) ** 2) / (
        2.0 * SIGMA**2
    )
    assert change == pytest.approx(expected, rel=1e-3)


def test_other_line_adjacent_fits_stay_without_the_feature_lut():
    indices = SpectralIndexData(
        index_defs=(STANDARD_INDICES["Dn4000"],),
        values=jnp.array([1.4]),
        errors=jnp.array([0.02]),
    )
    for channels in (
        {"spectral_indices": indices},
        {"spectral_indices": indices, "line_ratios": _ratios()},
    ):
        model = _model("no_dust", **channels)
        state = Fitter(model, *_data(model)).model.approx
        assert state.wave_precomp and not state.feature_precomp

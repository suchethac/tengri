# SPDX-License-Identifier: BSD-3-Clause
"""The LUT-bias advisory also prices WavePrecomp at the prior's steepest attenuation (#4140).

One policy for the LUT's accuracy: the #1671 advisory's estimate of the posterior-gradient
error, warned on at ``_LUT_BIAS_GRAD_WARN``. At the steepest attenuation corner the error is
``|lut - exact| / sigma`` against the corner model's own flux, because there the model need
not resemble the data. Measured (FSPS grid, CPU):

* two-component TEA, z = 0.1, tau_diff free in [0, 0.15], slope free in [-2.5, -0.5]: at the
  corner (tau_diff 0.15, slope -2.5) galex_fuv is off by 1.35 % at the default sub-band
  count and by 0.065 % at ``n_subbands=32``; with data at the corner model and SNR 20 the
  estimate is 0.27 (warns) and 0.013 (silent);
* the README quickstart model (Calzetti, tau_v free in [0, 4], SDSS ugriz, z = 0.05) at its
  own mock (median SNR 20): the corner estimate is below 1e-3 and the central one 0.032,
  so it stays silent. Pricing the corner as a relative bias times the DATA's SNR instead
  gives 0.086 there and warns on an ordinary dusty fit, which is why that form is not used.

Why the corner is priced against its own model flux: the advisory prices the error on the
data actually fitted. A sampler reaches the corner only where the data look like it, so the
LUT error that can move the posterior there is ``|lut - exact|`` in units of the noise, not
the relative bias at the corner multiplied by the SNR of data that may be orders of
magnitude brighter. The steep-galaxy test therefore uses data at the corner model; with
data at the central model the corner's GALEX FUV flux is too faint to matter (estimate
0.007 at SNR 20), and the advisory correctly stays silent.
"""

from __future__ import annotations

import warnings

import jax
import numpy as np
import pytest

from tengri import (
    DEFAULT,
    FREE,
    Fixed,
    Observation,
    Photometry,
    SEDModel,
    Uniform,
    WavePrecomp,
)
from tengri.components.dust.laws._registry import law_screen_keys
from tengri.config.exceptions import PrecompBiasWarning
from tengri.inference import _precomp_steep_attenuation as steep
from tengri.inference.fitter import (
    Fitter,
    _central_params,
    _corner_estimate,
    _warn_if_lut_bias_amplified,
)

pytestmark = pytest.mark.contract

_TEA_BANDS = ["galex_fuv", "galex_nuv", "sdss_u", "sdss_g", "sdss_r", "sdss_i"]
_SDSS = ["sdss_u", "sdss_g", "sdss_r", "sdss_i", "sdss_z"]


def _observation(bands):
    return Observation(photometry=Photometry.from_names(bands))


def test_corner_estimate_ignores_invalid_noise_channels(monkeypatch):
    """Invalid/masked bands cannot hide the largest valid corner estimate."""
    exact_model = type("Model", (), {"spec": type("Spec", (), {"free_params": ()})()})()
    lut_model = object()
    monkeypatch.setattr(
        steep,
        "corner_lut_error",
        lambda *_args: (np.array([0.1, 0.2, 0.3]), np.array([1.0, 1.0, 1.0]), {}),
    )
    result = _corner_estimate(
        exact_model,
        lut_model,
        np.array([0.01, 0.0, np.nan, np.inf, 0.1, -1.0]),
        3,
        "photometry",
    )
    assert result is not None
    assert result[1] == 0
    assert result[0] == pytest.approx(10.0)


def test_corner_estimate_skips_when_all_noise_is_invalid(monkeypatch):
    exact_model = type("Model", (), {"spec": type("Spec", (), {"free_params": ()})()})()
    monkeypatch.setattr(
        steep,
        "corner_lut_error",
        lambda *_args: (np.array([0.1]), np.array([1.0]), {}),
    )
    result = _corner_estimate(exact_model, object(), np.array([0.0, np.nan]), 1, "photometry")
    assert result is None


@pytest.fixture(scope="module")
def tea_model(ssp_data_fsps):
    return SEDModel.build(
        ssp_data=ssp_data_fsps,
        observation=_observation(_TEA_BANDS),
        sfh={"type": "dpl", "all_params": Fixed(DEFAULT)},
        neb={"type": "none"},
        redshift=Fixed(0.1),
        dust_attenuation={
            "type": "two_component",
            **law_screen_keys("tea"),
            "tau_bc": Fixed(0.0),
            "tau_diff": Uniform(0.0, 0.15),
            "tea_slope": Uniform(-2.5, -0.5),
            "tea_bump": Fixed(1.0),
            "all_params": Fixed(DEFAULT),
        },
    )


@pytest.fixture(scope="module")
def readme_model(ssp_data_fsps):
    """The README quickstart model, built exact so the fitter resolves the LUT."""
    return SEDModel.build(
        ssp_data=ssp_data_fsps,
        observation=_observation(_SDSS),
        sfh={"type": "dpl", "all_params": FREE, "age_frac": Fixed(1.0)},
        dust_attenuation={
            "type": "single_component",
            "law": "calzetti",
            "tau_v": Uniform(0.0, 4.0),
        },
        neb={"type": "none"},
        met={"type": "delta", "logzsol": Uniform(-2.0, 0.2)},
        redshift=Fixed(0.05),
    )


def _advisories(exact_model, approx, data, noise):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _warn_if_lut_bias_amplified(
            exact_model,
            exact_model.with_approx(approx),
            data,
            noise,
            "photometry",
            surface="Fitter",
        )
    return [w for w in caught if issubclass(w.category, PrecompBiasWarning)]


def _corner_data(model, snr):
    corner = steep.steepest_attenuation_corner(model.spec, _central_params(model.spec))
    data = np.asarray(model.predict_photometry(corner), dtype=float)
    return data, data / snr


def test_a_steep_dusty_galaxy_at_snr_20_warns_at_the_default_sub_bands(tea_model):
    data, noise = _corner_data(tea_model, 20.0)
    caught = _advisories(tea_model, WavePrecomp(), data, noise)
    assert len(caught) == 1
    warning = caught[0].message
    assert warning.worst_channel == _TEA_BANDS.index("galex_fuv")
    assert warning.gradient_error_estimate > 0.1, "measured 0.27"
    assert "dust_tea_slope=-2.5" in str(warning) and "dust_tau_diff=0.15" in str(warning)
    assert "n_subbands=32" in str(warning)


def test_thirty_two_sub_bands_are_silent_for_the_same_galaxy(tea_model):
    data, noise = _corner_data(tea_model, 20.0)
    assert not _advisories(tea_model, WavePrecomp(n_subbands=32), data, noise)


def test_the_readme_quickstart_at_its_own_snr_is_silent(readme_model):
    key = jax.random.PRNGKey(0)
    mock = readme_model.mock(readme_model.spec.sample(key), key=key)
    data, noise = np.asarray(mock.flux_obs), np.asarray(mock.noise)
    assert 15.0 < float(np.median(np.abs(data) / noise)) < 25.0, "probe setup: SNR ~20"
    assert not _advisories(readme_model, WavePrecomp(), data, noise)


def test_fit_evaluates_the_corner(tea_model, monkeypatch):
    """``Fitter.run`` on a fitter-resolved LUT reaches the corner evaluation."""

    class Reached(Exception):
        pass

    def stop(*args, **kwargs):
        raise Reached

    monkeypatch.setattr(steep, "corner_lut_error", stop)
    data, noise = _corner_data(tea_model, 20.0)
    fitter = Fitter(tea_model, data, noise, approx=WavePrecomp())
    assert fitter._pre_approx_model is not None, "probe setup: the fitter resolved no LUT"
    with pytest.raises(Reached):
        fitter.run(method="map")

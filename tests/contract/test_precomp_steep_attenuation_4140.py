# SPDX-License-Identifier: BSD-3-Clause
"""A fit warns when WavePrecomp misses the exact path at the steepest prior attenuation (#4140).

Two-component TEA dust at z = 0.1, birth-cloud screen off, ``tau_diff`` free in [0, 0.15],
slope free in [-2.5, -0.5]. At the steep corner (tau_diff 0.15, slope -2.5) GALEX FUV keeps
1.1e-2 of its dust-free flux and the LUT is off the exact path by 1.35 % at the default
sub-band count and by 0.065 % at ``n_subbands=32`` (measured), either side of the 1e-3
threshold. The prior's median (slope -1.5, tau_diff 0.075) is a mild curve, which is why
the central-parameter probe never sees it.
"""

from __future__ import annotations

import warnings

import pytest

from tengri import DEFAULT, Fixed, Observation, Photometry, SEDModel, Uniform, WavePrecomp
from tengri.components.dust.laws._registry import law_screen_keys
from tengri.config.exceptions import PrecompBiasWarning
from tengri.inference import _precomp_steep_attenuation as steep
from tengri.inference.fitter import Fitter, _central_params

pytestmark = pytest.mark.contract

_BANDS = ["galex_fuv", "galex_nuv", "sdss_u", "sdss_g", "sdss_r", "sdss_i"]


@pytest.fixture(scope="module")
def exact_model(ssp_data_fsps):
    return SEDModel.build(
        ssp_data=ssp_data_fsps,
        observation=Observation(photometry=Photometry.from_names(_BANDS)),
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


def _check(exact_model, approx):
    lut_model = exact_model.with_approx(approx)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        hit = steep.warn_if_steep_attenuation_biased(
            exact_model, lut_model, _central_params(exact_model.spec), surface="Fitter"
        )
    return hit, [w for w in caught if issubclass(w.category, PrecompBiasWarning)]


def test_the_default_sub_bands_warn_at_the_steep_corner(exact_model):
    hit, caught = _check(exact_model, WavePrecomp())
    assert hit is not None and len(caught) == 1
    assert _BANDS[hit["band"]] == "galex_fuv"
    assert hit["corner"]["dust_tau_diff"] == 0.15
    assert hit["corner"]["dust_tea_slope"] == -2.5
    assert hit["bias"] > 1e-2, f"measured 1.35 %, got {hit['bias']:.3%}"
    assert "galex_fuv" in str(caught[0].message)
    assert "n_subbands=32" in str(caught[0].message)


def test_thirty_two_sub_bands_are_silent_at_the_steep_corner(exact_model):
    hit, caught = _check(exact_model, WavePrecomp(n_subbands=32))
    assert hit is None and not caught


def test_fit_runs_the_check(exact_model, monkeypatch):
    """``Fitter.run`` on a fitter-resolved LUT reaches the check before sampling."""

    class Reached(Exception):
        pass

    def stop(*args, **kwargs):
        raise Reached

    monkeypatch.setattr(steep, "warn_if_steep_attenuation_biased", stop)
    fitter = Fitter(exact_model, [1.0] * len(_BANDS), [0.1] * len(_BANDS), approx=WavePrecomp())
    assert fitter._pre_approx_model is not None, "probe setup: the fitter resolved no LUT"
    with pytest.raises(Reached):
        fitter.run(method="map")

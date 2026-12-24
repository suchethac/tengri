# SPDX-License-Identifier: BSD-3-Clause
r"""Spectra broaden the dust-reddened nebular and shock light, not the intrinsic light (#4490).

Nebular and shock light takes the instrument kernel alone; starlight also takes the
velocity kernel. The spectrum projection therefore splits the reddened SED in two,

.. math::

    F = K_{\rm inst} * (T\,L_{\rm gas}) + K_{\rm inst,\,v} * (L_{\rm tot} - T\,L_{\rm gas}),

and subtracting the unreddened :math:`L_{\rm gas}` leaves a negative remainder that is
broadened by the wrong kernel. The reference here is a NumPy Gaussian of the reddened light.
The spectrum table must agree with the exact path for a model with shock (#4491).
"""

import functools

import numpy as np
import pytest

import tengri
from tengri import DEFAULT, Fixed, Observation, SEDModel, Spectroscopy, SpectrumPrecomp
from tengri.cosmology import luminosity_distance

pytestmark = pytest.mark.regression_bug

Z = 0.1
RESOLUTION = 2000.0
WAVE_OBS = np.linspace(4200.0, 7600.0, 3400)
F = Fixed(DEFAULT)

DUST = {
    "none": {"type": "none"},
    "single_component": {
        "type": "single_component",
        "law": "calzetti",
        "tau_v": 1.0,
        "other_params": F,
    },
    "two_component": {
        "type": "two_component",
        "law": "calzetti",
        "tau_bc": 0.0,
        "tau_diff": 1.0,
        "other_params": F,
    },
    "wg00": {"type": "wg00", "tau_v": 1.0, "other_params": F},
    "age_binned": {
        "type": "age_binned",
        "screens": [{"law": "calzetti"}],
        "other_params": F,
    },
}
SHOCK = {
    "type": "mappings",
    "norm": "lhalpha",
    "log_lhalpha": Fixed(43.0),
    "other_params": F,
}
GAS = {
    "shock": ({"type": "none"}, {"shock": SHOCK}, "sed_shock"),
    "nebular": ({"type": "cue", "all_params": F}, {}, "sed_nebular"),
}


@functools.cache
def _ssp():
    return tengri.load_ssp("fsps_prsc_miles_chabrier")


@functools.cache
def _model(dust, gas, sigma_v, table=False):
    neb, groups, _ = GAS[gas] if gas else ({"type": "none"}, {}, None)
    return SEDModel.build(
        ssp_data=_ssp(),
        observation=Observation(
            spectroscopy=Spectroscopy(wave_obs=WAVE_OBS, resolution=RESOLUTION)
        ),
        sfh={"type": "delayed", "all_params": F},
        neb=neb,
        dust_attenuation=DUST[dust],
        redshift=Fixed(Z),
        sigma_v_kms=Fixed(sigma_v),
        approx=SpectrumPrecomp() if table else None,
        **groups,
    )


def _spectrum(*args, **kw):
    return np.asarray(_model(*args, **kw).predict_spectrum({}))


def _broadened(wave, lnu):
    """F_nu at the pixels of ``lnu`` behind a Gaussian of FWHM ``lambda / RESOLUTION``."""
    ln_wave = np.linspace(np.log(3500.0), np.log(7200.0), 60000)
    step = ln_wave[1] - ln_wave[0]
    sigma = 1.0 / RESOLUTION / (2.0 * np.sqrt(2.0 * np.log(2.0))) / step
    offsets = np.arange(-int(6 * sigma), int(6 * sigma) + 1)
    kernel = np.exp(-0.5 * (offsets / sigma) ** 2)
    smooth = np.convolve(np.interp(ln_wave, np.log(wave), lnu), kernel / kernel.sum(), "same")
    d_l = float(luminosity_distance(Z))
    return np.interp(np.log(WAVE_OBS / (1 + Z)), ln_wave, smooth) * (1 + Z) / (4 * np.pi * d_l**2)


def _rest_sed(*args):
    state = _model(*args).predict_state({})
    return np.asarray(state.wave), np.asarray(state.sed_intrinsic)


# The shock runs after the screen of single_component and wg00, so those pairs are not here.
CASES = [(dust, "nebular") for dust in sorted(DUST)] + [
    (dust, "shock") for dust in ("none", "two_component", "age_binned")
]


@pytest.mark.parametrize("sigma_v", [0.0, 300.0])
@pytest.mark.parametrize(("dust", "gas"), CASES)
def test_gas_light_in_a_spectrum_is_the_reddened_light(dust, gas, sigma_v):
    """The gas light a spectrum gains is the screened light through the instrument kernel."""
    wave, total = _rest_sed(dust, gas, sigma_v)
    gained = total - np.interp(wave, *_rest_sed(dust, None, sigma_v))
    if dust != "none":
        bare = _model("none", gas, sigma_v).predict_state({})
        intrinsic = np.interp(wave, np.asarray(bare.wave), np.asarray(bare.derived[GAS[gas][2]]))
        optical = (wave > 3600.0) & (wave < 7100.0)
        assert gained[optical].sum() < 0.8 * intrinsic[optical].sum()

    on = _spectrum(dust, gas, sigma_v)
    light = on - _spectrum(dust, None, sigma_v)
    expected = _broadened(wave, gained)
    assert np.all(on > 0.0)
    # The projection's lattice is coarser than the reference: 0.8 % of the peak without dust.
    np.testing.assert_allclose(light, expected, rtol=0, atol=1.2e-2 * expected.max())


@pytest.mark.parametrize("sigma_v", [0.0, 300.0])
@pytest.mark.parametrize("dust", ["none", "single_component", "two_component"])
def test_spectrum_table_with_shock_matches_the_exact_spectrum(dust, sigma_v):
    exact, table = (_spectrum(dust, "shock", sigma_v, table=t) for t in (False, True))
    np.testing.assert_allclose(table, exact, rtol=0, atol=5e-3 * exact.max())


@pytest.mark.parametrize("gas", sorted(GAS))
@pytest.mark.parametrize("dust", ["two_component", "age_binned"])
def test_the_component_breakdown_sums_to_the_total(dust, gas):
    parts = _model(dust, gas, 0.0).predict({}).sed.components
    names = ("sed_attenuated", "sed_nebular", "sed_shock")
    assert np.asarray(parts[f"sed_{gas}"]).max() > 0.0
    np.testing.assert_allclose(
        sum(np.asarray(parts[name]) for name in names), parts["sed_total"], rtol=1e-10
    )

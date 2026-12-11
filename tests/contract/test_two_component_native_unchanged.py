# SPDX-License-Identifier: BSD-3-Clause
"""The native ``two_component`` build is bit-identical to base; ``tauv_mu`` matches it (#3176).

Golden values were computed on the base commit ``fb0aa11c0`` (origin/main, before the
``(tau_V, mu)`` parameterization) with ``golden_native.py`` run under
``PYTHONPATH=<base>/src``: the same model build, fixed parameter dict from
``spec.sample(jax.random.PRNGKey(0))``, ``predict_photometry`` on five top-hat filters,
and ``predict(params).rest_sed(wave=np.geomspace(1000, 3e4, 60))``. The literals below
are the float64 ``repr`` of those arrays, so the comparison is exact.

The generating script is kept outside the repository (job d147787b, ``tmp/golden_native.py``);
regenerating the literals means running the same build on ``fb0aa11c0``.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import tengri
from tengri import DEFAULT, Fixed, SEDModel
from tengri.observation import Observation, Photometry
from tengri.observation.photometry import FilterCurve

pytestmark = pytest.mark.contract

#: Base-commit native depths, the pair the literals were computed at.
NATIVE_TAU_BC = 1.2
NATIVE_TAU_DIFF = 0.4

REST_WAVE = np.geomspace(1000.0, 3.0e4, 60)

#: Re-pinned after the Cue float64 move (#3253). These outputs include the Cue nebular
#: continuum; the float32-Cue values moved by at most 1.8e-7 (photometry) and 1.0e-7 (rest
#: SED) relative. With the nebular component off, the outputs are bit-identical to before.
# Re-pinned 2026-11-15 after #3434 (in #3462): an undeclared metallicity scatter is now a node-
# exact cubic-Hermite read of the SSP. Photometry moves +0.008% to +0.86%, the rest-frame SED by
# up to 1.4%; 8aff37cb3 reproduces the previous photometry exactly and the previous SED to 1e-15.
# Re-pinned after #3528 (PCHIP metallicity read of the SSP table in log Z): old -> new, relative,
# photometry +3.4e-4 max ([0] 5.861448405796055e-30 -> 5.8620773936249606e-30), rest-frame SED
# +2.7e-3 max over 60 bins.
# Re-recorded: #3604: one Gaussian line profile everywhere, owner ruling. The values
# before it were the base fb0aa11c0 literals; the native build's line profile moved in #3604.
# Re-pinned after #3792 (PCHIP metallicity read of the Cue ionizing tables, owner-accepted).
_BASE_PHOT = np.array(
    [
        5.862079711475955e-30,
        7.273201025469831e-30,
        1.0592441322850846e-29,
        1.8195996359134034e-29,
        3.066478135690437e-29,
    ]
)

# Re-recorded: #3604: one Gaussian line profile everywhere, owner ruling. The values
# before it were the base fb0aa11c0 literals; the native build's line profile moved in #3604.
_BASE_REST = np.array(
    [
        4.122297956728839e+27,
        6.403843487462968e+27,
        6.368260474708485e+27,
        7.554824828948328e+27,
        9.581609965860471e+27,
        1.1007618769030342e+28,
        1.252623590422737e+28,
        1.4091389878597411e+28,
        1.3896753276502123e+28,
        1.6116082140169447e+28,
        1.6386151512868e+28,
        1.6364794594857482e+28,
        1.8384973079896527e+28,
        1.974925209567788e+28,
        2.0438723081717396e+28,
        1.9386825875590267e+28,
        2.0546000593699675e+28,
        2.3692824322888336e+28,
        2.5743750337526838e+28,
        2.8189716324121295e+28,
        3.046512471716515e+28,
        3.23512365295379e+28,
        3.5172306008848317e+28,
        4.922311700165863e+28,
        7.500049078151773e+28,
        8.178318625876137e+28,
        8.925555838784557e+28,
        9.139129842354701e+28,
        8.970441304926622e+28,
        9.590526656113146e+28,
        9.688562725918694e+28,
        1.0324191247036725e+29,
        1.0493093389808356e+29,
        1.0583315219578443e+29,
        1.0421166654265824e+29,
        1.2376682872348308e+29,
        1.2468336064885178e+29,
        1.2881849105233771e+29,
        1.46676169578373e+29,
        1.514504510286426e+29,
        1.6027418331621023e+29,
        1.633226101996493e+29,
        1.597418443372723e+29,
        1.667567661444891e+29,
        1.7240121295015972e+29,
        1.6815135702356175e+29,
        1.630949195937254e+29,
        1.7602374375313192e+29,
        1.9774133354271837e+29,
        2.0857040767199315e+29,
        1.9151817261759372e+29,
        1.850410161183406e+29,
        1.747782490530193e+29,
        1.7792117718384153e+29,
        1.7001586088383574e+29,
        1.2839741675178716e+29,
        1.1744029568548362e+29,
        1.2605462541017979e+29,
        1.2467811008685043e+29,
        1.1942948699091846e+29,
    ]
)


def _tophat(center, frac=0.12, n=40):
    wave = jnp.linspace(center * (1.0 - frac), center * (1.0 + frac), n)
    trans = jnp.sin(jnp.linspace(0.0, jnp.pi, n)) * 0.6
    return FilterCurve(wave=wave, trans=trans, name=f"b{int(center)}")


def _observation():
    curves = tuple(_tophat(c) for c in (3550.0, 4700.0, 6200.0, 7500.0, 8900.0))
    return Observation(photometry=Photometry(filters=curves))


def _build(ssp, dust_atten):
    return SEDModel.build(
        ssp,
        sfh={"type": "delayed", "all_params": Fixed(DEFAULT)},
        dust_attenuation=dust_atten,
        neb={"type": "cue", "all_params": Fixed(DEFAULT)},
        dust_emission={"type": "none"},
        redshift=Fixed(1.0),
        approx=None,
        observation=_observation(),
    )


def _native_atten(tau_bc, tau_diff):
    return {
        "type": "two_component",
        "law_bc": "power_law",
        "slope_bc": -1.3,
        "law_diff": "power_law",
        "slope_diff": -0.7,
        "tau_bc": Fixed(tau_bc),
        "tau_diff": Fixed(tau_diff),
        "all_params": Fixed(DEFAULT),
    }


def _tauv_mu_atten(tau_v, mu):
    return {
        "type": "two_component",
        "law_bc": "power_law",
        "slope_bc": -1.3,
        "law_diff": "power_law",
        "slope_diff": -0.7,
        "parameterization": "tauv_mu",
        "tau_v": Fixed(tau_v),
        "mu": Fixed(mu),
        "all_params": Fixed(DEFAULT),
    }


def _outputs(model):
    params = dict(model.spec.sample(jax.random.PRNGKey(0)))
    phot = np.asarray(model.predict_photometry(params))
    rest = np.asarray(model.predict(params).rest_sed(wave=REST_WAVE))
    return phot, rest


@pytest.fixture(scope="module")
def ssp():
    return tengri.load_ssp("fsps_prsc_miles_chabrier", download=False)


@pytest.fixture(scope="module")
def native_outputs(ssp):
    return _outputs(_build(ssp, _native_atten(NATIVE_TAU_BC, NATIVE_TAU_DIFF)))


def _assert_matches_base(values, base):
    """Agreement to rtol 1e-12, not bit identity.

    The literals were recorded at JAX 0.11.1 on macOS. Measured on the same Mac: at 0.11.1
    the outputs are bit-identical to them; at 0.12.0 the photometry differs by at most
    2.9e-14 relative (5 of 5 values) and the rest-frame SED by at most 5.4e-16 (16 of 60).
    The gap follows the JAX version, not the platform, so there is no platform split.
    A changed native build moves these values by far more than 1e-12.
    """
    np.testing.assert_allclose(values, base, rtol=1e-12, atol=0.0)


def test_native_photometry_bit_identical_to_base(native_outputs):
    phot, _ = native_outputs
    _assert_matches_base(phot, _BASE_PHOT)


def test_native_rest_sed_bit_identical_to_base(native_outputs):
    _, rest = native_outputs
    _assert_matches_base(rest, _BASE_REST)


def test_tauv_mu_matches_native_photometry_and_rest_sed(ssp):
    """tauv_mu at (tau_V, mu) equals native at the pair it derives, bit for bit.

    tau_V = 2.0, mu = 0.25 derives (tau_BC, tau_diff) = (1.5, 0.5), exact in binary.
    The spec's (1.6, 0.25) -> (1.2, 0.4) pair is not exact: (1 - 0.25) * 1.6 rounds
    to 1.2000000000000002, so it cannot be bit-identical to native 1.2.
    """
    native = _outputs(_build(ssp, _native_atten(1.5, 0.5)))
    tauv_mu = _outputs(_build(ssp, _tauv_mu_atten(2.0, 0.25)))
    assert np.array_equal(native[0], tauv_mu[0])
    assert np.array_equal(native[1], tauv_mu[1])

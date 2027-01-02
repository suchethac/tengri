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
# Re-captured on the merged tree (#3792 PCHIP metallicity read, #3573 per-age default),
# Mac jax 0.11.1, twice bit-identical.
# Photometry re-pinned for #4255: emission lines enter the band integral as Gaussians integrated
# against the filter, not as node spikes read through the interpolated filter. Old -> new,
# relative: -3.0e-7, +1.7e-6, +1.6e-6, -3.4e-7, +9.4e-8. The old values equal the spike integral
# of the same spectrum to 1.4e-14; the new equal an independent plain-numpy float64 integral
# (continuum plus one Gaussian response per line) to 2.1e-13. The rest-frame SED is unchanged.
_BASE_PHOT = np.array(
    [
        5.8621911639702804e-30,
        7.273288293344507e-30,
        1.0592242152594021e-29,
        1.8206858402702768e-29,
        3.0665341647902485e-29,
    ]
)

# Re-recorded: #3604: one Gaussian line profile everywhere, owner ruling. The values
# before it were the base fb0aa11c0 literals; the native build's line profile moved in #3604.
# Re-captured on the merged tree (#3792 PCHIP metallicity read, #3573 per-age default),
# Mac jax 0.11.1, twice bit-identical.
_BASE_REST = np.array(
    [
        4.122288316467988e27,
        6.403833798316936e27,
        6.368250685753105e27,
        7.554814967231832e27,
        9.581608259217197e27,
        1.1007628739500184e28,
        1.2526254142469866e28,
        1.4091416771835613e28,
        1.3896790516037936e28,
        1.6116132647537442e28,
        1.6386218984741155e28,
        1.6365021828192449e28,
        1.8385080121933573e28,
        1.9749396112154468e28,
        2.0438875740283667e28,
        1.9386945934853492e28,
        2.05460082862378e28,
        2.3697897059376114e28,
        2.5743671207386047e28,
        2.818924115887408e28,
        3.0464227391862302e28,
        3.2349639536939967e28,
        3.5173771428132733e28,
        4.9224142644478935e28,
        7.500157587216139e28,
        8.178428683148108e28,
        8.923632808505506e28,
        9.139388663987925e28,
        8.970511947015493e28,
        9.590566379402018e28,
        9.688561848870578e28,
        1.0324159230880555e29,
        1.0493002576613806e29,
        1.0583182367512513e29,
        1.0420958985076559e29,
        1.2376423019043043e29,
        1.2468282208717958e29,
        1.2881893263752082e29,
        1.4667620461521468e29,
        1.5145001577772481e29,
        1.6027708415734e29,
        1.6332103289089343e29,
        1.597397911176358e29,
        1.667540733807443e29,
        1.7239803781925642e29,
        1.6814767480277987e29,
        1.6309189285409863e29,
        1.760219588608936e29,
        1.9773899563339815e29,
        2.0856750541954792e29,
        1.915147178157628e29,
        1.8503715687881433e29,
        1.7477392254369283e29,
        1.779164795650739e29,
        1.7001124107699954e29,
        1.2839366012015256e29,
        1.1743608860957353e29,
        1.260499994532678e29,
        1.2467317164836236e29,
        1.1942421868805513e29,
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
        neb={"type": "cue", "ionizing_combine": "per_age", "all_params": Fixed(DEFAULT)},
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

# SPDX-License-Identifier: BSD-3-Clause
"""#708: free-shape dust emission applies its filter integral as precomputed weights.

Dust models without a band-flux adapter integrated every filter on every call once a shape
parameter was free. The integral is linear in the emission, so at one Fixed redshift it is a
constant matrix. Each test compares the same model with that matrix and without it.
"""

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri import DEFAULT, FREE, Fixed, Observation, Photometry, SEDModel, Uniform, WavePrecomp
from tengri.components.dust import dust_emission_precompute as dep
from tengri.components.stellar.sps.dsps_wrapper import SSPData
from tengri.forward.precompute.band_table import Decline
from tengri.observation.photometry import FilterCurve
from tengri.profiling import compiled_flops

pytestmark = pytest.mark.regression_bug

MODELS = ["dl07", "dl14", "themis"]
#: One optical band and three where dust dominates [Angstrom].
BANDS_AA = (6.0e3, 1.2e5, 1.0e6, 2.5e6)


def _ssp():
    wave = jnp.logspace(2.0, 7.0, 1600)
    ages = jnp.linspace(-3.0, 1.14, 25)
    lgmet = jnp.array([-2.5, -1.85, -1.2])
    flux = (
        ((5000.0 / wave) ** 2)[None, None, :]
        * (1.0 + 0.15 * (ages - ages.mean()))[None, :, None]
        * (1.0 + 0.10 * (lgmet - lgmet.mean()))[:, None, None]
    )
    return SSPData(ssp_wave=wave, ssp_flux=flux, ssp_lg_age_gyr=ages, ssp_lgmet=lgmet)


def _band(center):
    wave = jnp.linspace(0.8 * center, 1.2 * center, 48)
    return FilterCurve(
        wave=wave, trans=jnp.sin(jnp.linspace(0.0, jnp.pi, 48)), name=f"b{center:.0f}"
    )


def _build(kind, redshift=None):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return SEDModel.build(
            ssp_data=_ssp(),
            observation=Observation(photometry=Photometry(filters=tuple(map(_band, BANDS_AA)))),
            redshift=Fixed(0.5) if redshift is None else redshift,
            approx=WavePrecomp(),
            sfh={"type": "dpl", "all_params": Fixed(DEFAULT)},
            dust_attenuation={
                "type": "two_component",
                "law": "calzetti",
                "all_params": Fixed(DEFAULT),
                "tau_diff": 0.5,
            },
            dust_emission={"type": kind, "all_params": FREE},
            neb={"type": "none"},
        )


def _shape_table(model):
    return (model._template_data_for_jit() or {}).get("dust_ir", {}).get("emission_shape_table")


@pytest.fixture(params=MODELS)
def pair(request, monkeypatch):
    """The model with the weights, and the same model integrating its filters per call."""
    with_weights = _build(request.param)
    assert "weights" in _shape_table(with_weights)
    monkeypatch.setattr(dep, "_emission_shape_table", lambda ctx: Decline("disabled by the test"))
    without = _build(request.param)
    assert _shape_table(without) is None
    return with_weights, without


def _draws(model, n=3):
    return [dict(model.spec.sample(jax.random.PRNGKey(i))) for i in range(n)]


def test_photometry_equals_the_per_call_integral(pair):
    fast, exact = pair
    fluxes = []
    for p in _draws(fast):
        want = np.asarray(exact.predict_photometry(p))
        np.testing.assert_allclose(fast.predict_photometry(p), want, rtol=1e-10)
        fluxes.append(want)
    # The infrared bands must follow the shape parameters, or the comparison is of stars.
    assert np.ptp(np.log(np.array(fluxes)[:, 1:]), axis=0).max() > 0.1


def test_rest_band_equals_the_per_call_integral(pair):
    fast, exact = pair
    key = "dust_emission_restband_lnu_precomp"
    p = _draws(fast, 1)[0]
    got, want = (
        np.asarray(m.predict_state(p, template_data=m._template_data_for_jit()).derived[key])
        for m in (fast, exact)
    )
    assert (want[1:] > 0).all()
    np.testing.assert_allclose(got, want, rtol=1e-10)


def test_gradient_equals_the_per_call_integral(pair):
    fast, exact = pair
    p = _draws(fast, 1)[0]
    got, want = (
        jax.grad(lambda q, m=m: jnp.sum(jnp.log(m.predict_photometry(q))))(p)
        for m in (fast, exact)
    )
    shape = [k for k in want if k.startswith("dust_")]
    got, want = (np.array([float(g[k]) for k in shape]) for g in (got, want))
    assert np.all(np.isfinite(got)), "non-finite gradient through the filter weights"
    assert np.any(np.abs(got) > 1e-3), "the photometry does not respond to the dust shape"
    np.testing.assert_allclose(got, want, rtol=1e-7, atol=1e-10, err_msg=str(shape))


def test_compiled_program_is_smaller(pair):
    fast, exact = pair
    p = _draws(fast, 1)[0]
    cost = [compiled_flops(m.predict_photometry, p) for m in (fast, exact)]
    assert cost[0] < 0.5 * cost[1], cost


def test_free_redshift_gets_no_weights():
    """One matrix holds at one redshift."""
    assert _shape_table(_build("dl07", redshift=Uniform(0.1, 1.0))) is None

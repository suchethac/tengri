# SPDX-License-Identifier: BSD-3-Clause
"""The DLA parameters reach the photometry, not only the observed spectrum (#4418).

The orchestrator hands a component the keys with its own prefixes. The IGM component
named ``igm_`` only, so every ``dla_*`` value was replaced by its declared default.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri import DEFAULT, Fixed, SEDModel, Uniform, WavePrecomp
from tengri.components.stellar.sps.dsps_wrapper import with_flux
from tests._hidden_params import recorded_hidden_reads

pytestmark = pytest.mark.regression_bug

#: Lyman alpha falls at 3769 A, inside the bluest band (2940-4060 A).
Z = 2.1
_DEFAULTS = Fixed(DEFAULT)


def _build(ssp, obs, igm, *, approx=None, **groups):
    return SEDModel.build(
        ssp_data=ssp,
        observation=obs,
        sfh={"type": "dpl", "all_params": Fixed(DEFAULT)},
        **{"neb": {"type": "none"}, **groups},
        igm=igm,
        redshift=Fixed(Z),
        approx=approx,
    )


def _dla(**keys):
    return {"type": "inoue14", "dla": keys}


@pytest.mark.parametrize(
    "change",
    [{"log_n_hi": 21.8}, {"z": 2.0}, {"b_turb": 5000.0}],
    ids=["column", "redshift", "turbulence"],
)
def test_fixed_dla_value_moves_the_exact_photometry_as_the_spectrum(
    synthetic_ssp_wide, synthetic_tophat_obs, change
):
    """Band 0 changes by the ratio of the two observed spectra integrated over the band."""
    base = {"log_n_hi": Fixed(20.3), "z": Fixed(0.0), "b_turb": Fixed(0.0)}
    band = synthetic_tophat_obs.photometry.filters[0]

    def flux(keys):
        prediction = _build(synthetic_ssp_wide, synthetic_tophat_obs, _dla(**keys)).predict({})
        wave = np.asarray(prediction.wave_obs)
        weight = np.interp(wave, np.asarray(band.wave), np.asarray(band.trans), left=0, right=0)
        integrated = np.trapezoid(np.asarray(prediction.obs_sed()) * weight / wave, wave)
        return float(prediction.photometry(approx=False)[0]), integrated

    before = flux(base)
    after = flux({**base, **{k: Fixed(v) for k, v in change.items()}})
    assert abs(after[1] / before[1] - 1) > 1e-3
    np.testing.assert_allclose(after[0] / before[0], after[1] / before[1], rtol=2e-3)


@pytest.mark.parametrize("approx", [None, WavePrecomp()], ids=["exact", "precomputed"])
def test_free_column_density_has_a_gradient(synthetic_ssp_wide, synthetic_tophat_obs, approx):
    model = _build(
        synthetic_ssp_wide,
        synthetic_tophat_obs,
        _dla(log_n_hi=Uniform(19.0, 22.0)),
        approx=approx,
    )

    def flux(column):
        return model.predict_photometry({"dla_log_n_hi": column})[0] * 1e30

    slope = float(jax.grad(flux)(21.0))
    step = float(flux(21.01) - flux(20.99)) / 0.02
    assert slope < 0
    np.testing.assert_allclose(slope, step, rtol=1e-3)


@pytest.mark.parametrize(
    "igm",
    [
        _dla(log_n_hi=Fixed(21.0)),
        {"type": "inoue14", "patchy": True, "all_params": _DEFAULTS},
    ],
    ids=["dla", "patchy"],
)
def test_igm_component_is_given_every_parameter_it_reads(
    synthetic_ssp_wide, synthetic_tophat_obs, monkeypatch, igm
):
    """The registry census checks the other components the same way."""
    with recorded_hidden_reads(monkeypatch) as (hidden, unseen):
        model = _build(synthetic_ssp_wide, synthetic_tophat_obs, igm)
        model.predict({}).photometry(approx=False)
    assert hidden == set()
    assert unseen == set()


@pytest.fixture(scope="module")
def line_ssp(synthetic_ssp_wide):
    """The wide SSP with a Lyman-alpha line one node wide in its youngest ages.

    The line holds most of the light at the break in young ages and none in old ones,
    so an average weighted by the filter alone, or shared by all ages, is wrong.
    """
    wave = np.asarray(synthetic_ssp_wide.ssp_wave)
    flux = np.array(synthetic_ssp_wide.ssp_flux)
    flux[:, :10, np.argmin(np.abs(wave - 1216.5))] *= 30.0
    return with_flux(synthetic_ssp_wide, jnp.asarray(flux))


@pytest.mark.parametrize("dust", [False, True], ids=["dust_free", "dusty"])
@pytest.mark.parametrize("redshift", [Fixed, Uniform], ids=["fixed_z", "free_z"])
@pytest.mark.parametrize(
    ("z", "band", "igm", "points"),
    [
        (Z, 0, _dla(log_n_hi=Uniform(18.0, 23.0)), [{"dla_log_n_hi": n} for n in (20.0, 22.0)]),
        (
            6.6,
            4,
            {"type": "inoue14", "patchy": True, "x_HI": Uniform(0.0, 1.0)},
            [{"igm_x_HI": x} for x in (0.0, 0.3, 1.0)],
        ),
    ],
    ids=["dla", "patchy"],
)
def test_precomputed_photometry_matches_the_exact_route_at_lyman_alpha(
    line_ssp, synthetic_tophat_obs, z, band, igm, points, redshift, dust
):
    """The band that holds the break agrees to the accuracy of the precomputed table."""
    prior = Fixed(z) if redshift is Fixed else Uniform(z - 0.2, z + 0.2)
    groups = (
        {
            "dust_attenuation": {
                "type": "single_component",
                "law": "calzetti",
                "all_params": _DEFAULTS,
            }
        }
        if dust
        else {}
    )
    exact, fast = (
        SEDModel.build(
            ssp_data=line_ssp,
            observation=synthetic_tophat_obs,
            sfh={"type": "dpl", "all_params": _DEFAULTS},
            neb={"type": "none"},
            igm=igm,
            redshift=prior,
            approx=approx,
            **groups,
        )
        for approx in (None, WavePrecomp())
    )
    for point in points:
        params = point if redshift is Fixed else {**point, "redshift": z}
        want, got = (np.asarray(m.predict_photometry(params))[band] for m in (exact, fast))
        assert want > 0
        np.testing.assert_allclose(got, want, rtol=3e-3, err_msg=str(params))

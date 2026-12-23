# SPDX-License-Identifier: BSD-3-Clause
"""D8 B2 equivalence: ``NoiseModel(calibration_floor=f, scale='observed')`` is the
pre-inflated error, on the per-galaxy path AND on the batched Catalog path.

The reference below is the plain Gaussian log-density (up to the 2*pi constant,
the house convention of ``test_noise_floor_scale_and_array.py``) with the
uncertainty pre-inflated on every detected band,

    sigma_eff^2 = sigma_obs^2 + (f * |obs|)^2,

written out in numpy, not read back from tengri. The per-galaxy arm scores it
through a ``Fitter``; the Catalog arm runs a real ``Catalog.fit("map")`` on
both sides -- the model with the ``NoiseModel`` and a plain model on a table
whose errors are pre-inflated -- and requires the two MAP fits to land on the
same point and the fitted likelihood to equal the reference.
"""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

pytestmark = pytest.mark.contract

F = 0.1


def _observed_floor_loglik(data, model, sigma_obs):
    """Plain Gaussian log-density (no 2*pi constant), err pre-inflated on detections."""
    sigma = np.hypot(np.asarray(sigma_obs), F * np.abs(np.asarray(data)))
    return -0.5 * np.sum(((np.asarray(data) - np.asarray(model)) / sigma) ** 2) - np.sum(
        np.log(sigma)
    )


def _model_flux_loglik(data, model, sigma_obs):
    """The same density with the floor scaled by the MODEL flux: the mutation target."""
    sigma = np.hypot(np.asarray(sigma_obs), F * np.abs(np.asarray(model)))
    return -0.5 * np.sum(((np.asarray(data) - np.asarray(model)) / sigma) ** 2) - np.sum(
        np.log(sigma)
    )


def _observation(simple_observation, noise_model):
    from tengri.observation import Observation

    return Observation(photometry=simple_observation.photometry, noise=noise_model)


def _model(synthetic_ssp_wide, simple_observation, noise_model, sfh):
    from tengri import Fixed, ForwardModel, SEDModel

    obs = _observation(simple_observation, noise_model)
    sed = SEDModel.build(
        ssp_data=synthetic_ssp_wide,
        observation=obs,
        sfh=sfh,
        dust_attenuation={"type": "none"},
        neb={"type": "none"},
        redshift=Fixed(0.3),
        approx=None,
    )
    return ForwardModel.build(sed=sed, observation=obs)


def test_per_galaxy_path_observed_floor_equals_pre_inflated_error(
    synthetic_ssp_wide, simple_observation
):
    """A Fitter on the NoiseModel scores the pre-inflated Gaussian, at rtol 1e-12."""
    from tengri import DEFAULT, Fixed, NoiseModel
    from tengri.inference.fitter import Fitter

    sfh = {"type": "dpl", "all_params": Fixed(DEFAULT)}
    fwd = _model(synthetic_ssp_wide, simple_observation, None, sfh)
    pred = np.asarray(fwd.predict_photometry({}))
    data = pred * np.array([1.03, 0.97, 1.01])
    err = 0.01 * np.abs(data)

    fwd_nm = _model(
        synthetic_ssp_wide,
        simple_observation,
        NoiseModel(calibration_floor=F, scale="observed"),
        sfh,
    )
    fitter = Fitter(fwd_nm, jnp.asarray(data), jnp.asarray(err), approx=None)
    ll = float(fitter._get_or_build_loglikelihood_fn()({}, fitter._data_args))

    expected = _observed_floor_loglik(data, pred, err)
    np.testing.assert_allclose(ll, expected, rtol=1e-12)
    # The observed and model scalings are different objectives here: the floor
    # must not silently fall back to the model flux.
    assert abs(ll - _model_flux_loglik(data, pred, err)) > 1e-3


def test_batched_catalog_observed_floor_equals_pre_inflated_error(
    synthetic_ssp_wide, simple_observation
):
    """A real Catalog fit reads the model's NoiseModel: its MAP matches the
    pre-inflated table's MAP, and its fitted log-likelihood equals the
    pre-inflated Gaussian at rtol 1e-12."""
    from tengri import DEFAULT, FREE, Catalog, Fixed, NoiseModel

    # One free parameter (the mass): the 3-band MAP is then unique, so the two
    # arms must land on the same point, not merely on likelihood-equal points
    # of a degenerate manifold.
    sfh = {"type": "dpl", "all_params": Fixed(DEFAULT), "log_total_mass": FREE}
    fwd_nm = _model(
        synthetic_ssp_wide,
        simple_observation,
        NoiseModel(calibration_floor=F, scale="observed"),
        sfh,
    )
    fwd_plain = _model(synthetic_ssp_wide, simple_observation, None, sfh)

    params0 = dict(fwd_nm.spec.sample(jax.random.PRNGKey(1)))
    flux = np.asarray(fwd_nm.predict_photometry(params0))
    err = 0.02 * np.abs(flux)
    obs_flux = flux * np.array([1.04, 0.95, 1.02])

    names = simple_observation.photometry.names
    table = {"z": np.array([0.3, 0.3])}
    for i, name in enumerate(names):
        table[name] = np.array([obs_flux[i], obs_flux[i] * 1.05])
        table[f"{name}_err"] = np.array([err[i], err[i]])
    table_inflated = dict(table)
    for name in names:
        table_inflated[f"{name}_err"] = np.hypot(table[f"{name}_err"], F * np.abs(table[name]))

    key = jax.random.PRNGKey(0)
    post_nm = Catalog(fwd_nm, table, flux_unit="cgs_fnu", redshift_col="z").fit(
        method="map", key=key, approx=None
    )
    post_plain = Catalog(fwd_plain, table_inflated, flux_unit="cgs_fnu", redshift_col="z").fit(
        method="map", key=key, approx=None
    )

    for i in range(post_nm.n_galaxies):
        pa = post_nm.posteriors[i].params
        pb = post_plain.posteriors[i].params
        assert set(pa) == set(pb)
        for name in pa:
            np.testing.assert_allclose(float(pa[name]), float(pb[name]), rtol=1e-6)

        # The fitted log-likelihood of the NoiseModel catalog, at its own MAP,
        # through the Fitter the catalog engine built for this galaxy.
        fitr = post_nm.posteriors[i]._fitter
        ll = float(fitr._get_or_build_loglikelihood_fn()(pa, fitr._data_args))
        pred = np.asarray(fwd_nm.predict_photometry(pa))
        data = np.asarray([table[n][i] for n in names])
        sigma_obs = np.asarray([table[f"{n}_err"][i] for n in names])
        expected = _observed_floor_loglik(data, pred, sigma_obs)
        np.testing.assert_allclose(ll, expected, rtol=1e-12)
        assert abs(ll - _model_flux_loglik(data, pred, sigma_obs)) > 1e-3

        # Cross-arm identity at the same parameters: the NoiseModel arm and the
        # pre-inflated arm differ only by the -sum(ln sigma_eff) term the plain
        # diagonal channel drops (the evidence-normalization convention), never
        # by a chi2 or a noise-array difference.
        fitr_b = post_plain.posteriors[i]._fitter
        ll_b = float(fitr_b._get_or_build_loglikelihood_fn()(pa, fitr_b._data_args))
        sigma_eff = np.hypot(sigma_obs, F * np.abs(data))
        np.testing.assert_allclose(ll, ll_b - np.sum(np.log(sigma_eff)), rtol=1e-12)


def test_retired_names_raise_naming_the_replacement():
    """The sweep: every retired entry point raises, naming the NoiseModel spelling."""
    from tengri import observation, preprocessing

    replacement = "NoiseModel(calibration_floor=f, scale='observed')"
    for getter in (
        lambda: preprocessing.add_systematic_floor,
        lambda: observation.apply_zp_floor,
        lambda: observation.physics.apply_zp_floor,
    ):
        with pytest.raises(AttributeError) as excinfo:
            getter()
        assert replacement in str(excinfo.value)

    from tengri.inference.catalog_ingest import ingest_catalog

    with pytest.raises(TypeError) as excinfo:
        ingest_catalog(
            {"a": np.array([1.0]), "a_err": np.array([0.1])},
            photometry=SimpleNamespace(names=("a",), n_filters=1),
            flux_unit="cgs_fnu",
            observed_relative_error=0.1,
        )
    assert replacement in str(excinfo.value)

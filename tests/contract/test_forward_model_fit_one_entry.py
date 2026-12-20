# SPDX-License-Identifier: BSD-3-Clause
"""ForwardModel.fit is the one fit implementation (#3547 D2).

``fit_model`` used to carry ``photometry=`` / ``spectrum=`` tuples, ``data_type=``
and ``init="map"``; they now live on ``ForwardModel.fit`` and ``SEDModel.fit`` is
sugar over it. Each path is compared with the hand-built ``Fitter`` it stands for
(values, not repr), and the removed ``fit_model`` raises with the new spelling.
"""

from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri.cosmology import age_at_z

pytestmark = pytest.mark.contract

_SSP_FILES = sorted((Path(__file__).resolve().parents[2] / "data").glob("ssp_*.h5"))
_needs_ssp = pytest.mark.skipif(not _SSP_FILES, reason="SSP data not found")
_AGE = float(age_at_z(0.1))


def test_fit_model_is_removed_and_names_the_replacement():
    from tengri.config.exceptions import ConfigError
    from tengri.forward.convenience import fit_model

    with pytest.raises(ConfigError, match=r"ForwardModel.*\.fit\("):
        fit_model(object(), [1.0], [1.0])


def test_joint_tuples_concatenate_photometry_first():
    from tengri.forward.forward_model import _resolve_channel_tuples

    data, noise, dtype = _resolve_channel_tuples(
        None,
        None,
        None,
        (jnp.array([1.0, 2.0]), jnp.array([0.1, 0.2])),
        (jnp.array([3.0]), jnp.array([0.3])),
    )
    np.testing.assert_array_equal(np.asarray(data), [1.0, 2.0, 3.0])
    np.testing.assert_array_equal(np.asarray(noise), [0.1, 0.2, 0.3])
    assert dtype == "joint"
    with pytest.raises(TypeError, match="not both"):
        _resolve_channel_tuples(jnp.ones(2), None, None, (jnp.ones(2), jnp.ones(2)), None)


@_needs_ssp
class TestPaths:
    @pytest.fixture(scope="class")
    def case(self):
        import tengri

        model = tengri.SEDModel.from_config(
            ssp=str(_SSP_FILES[0]),
            sfh="dpl",
            filters=["sdss_u", "sdss_g", "sdss_r"],
            redshift=0.1,
            priors=dict(
                alpha=tengri.Uniform(0.5, 3.0),
                beta=tengri.Uniform(0.3, 2.0),
                tau_gyr=tengri.Uniform(0.5, 10.0),
                log_total_mass=tengri.Uniform(-1, 2.5),
                logzsol=tengri.Uniform(-1.5, 0.2),
                tau_bc=tengri.Uniform(0, 3.0),
            ),
        )
        truth = {
            "sfh_dpl_alpha": 1.2, "sfh_dpl_beta": 1.0, "sfh_dpl_tau_gyr": 4.0,
            "sfh_dpl_age_frac": 8.0 / _AGE, "sfh_dpl_log_total_mass": 0.9,
            "met_logzsol": -0.3, "dust_tau_bc": 1.0, "dust_tau_diff": 0.3,
            "dust_slope": -0.7, "redshift": 0.1,
        }  # fmt: skip
        truth = {k: v for k, v in truth.items() if k in model.spec.free_params}
        mock = model.mock(truth, snr=10.0, key=jax.random.PRNGKey(0))
        return model, mock

    @staticmethod
    def _reference(model, mock, *, warm):
        from tengri.forward.forward_model import ForwardModel
        from tengri.inference.fitter import Fitter

        fitter = Fitter(
            ForwardModel.build(sed=model), mock.flux_obs, mock.noise, data_type="photometry"
        )
        init = fitter.run("map") if warm else None
        return fitter.run("map", init_from=init)

    @staticmethod
    def _same(a, b):
        assert a.params.keys() == b.params.keys()
        for k in a.params:
            np.testing.assert_allclose(np.asarray(a.params[k]), np.asarray(b.params[k]), rtol=1e-6)

    def test_photometry_tuple_equals_positional_equals_fitter(self, case):
        from tengri.forward.forward_model import ForwardModel

        model, mock = case
        fwd = ForwardModel.build(sed=model)
        by_tuple = fwd.fit(photometry=(mock.flux_obs, mock.noise), method="map")
        by_args = fwd.fit(mock.flux_obs, mock.noise, method="map", data_type="photometry")
        ref = self._reference(model, mock, warm=False)
        self._same(by_tuple, ref)
        self._same(by_args, ref)

    def test_init_map_warm_starts_from_a_map_fit(self, case):
        from tengri.forward.forward_model import ForwardModel

        model, mock = case
        got = ForwardModel.build(sed=model).fit(
            mock.flux_obs, mock.noise, method="map", init="map"
        )
        self._same(got, self._reference(model, mock, warm=True))

    def test_init_map_runs_map_first_then_the_requested_method(self, case, monkeypatch):
        from tengri.forward.forward_model import ForwardModel
        from tengri.inference.fitter import Fitter

        model, mock = case
        calls = []
        real = Fitter.run

        def spy(self, method, *args, **kwargs):
            calls.append((method, kwargs.get("init_from") is not None))
            return real(self, method, *args, **kwargs)

        monkeypatch.setattr(Fitter, "run", spy)
        fwd = ForwardModel.build(sed=model)
        fwd.fit(mock.flux_obs, mock.noise, method="map", init="map")
        assert calls == [("map", False), ("map", True)]
        calls.clear()
        fwd.fit(mock.flux_obs, mock.noise, method="map")
        assert calls == [("map", False)]

    def test_bad_init_and_data_record_guards(self, case):
        from tengri.forward.forward_model import ForwardModel
        from tengri.observation.data import Data

        model, mock = case
        fwd = ForwardModel.build(sed=model)
        with pytest.raises(ValueError, match="init"):
            fwd.fit(mock.flux_obs, mock.noise, method="map", init="nope")
        record = Data(photometry=(mock.flux_obs, mock.noise))
        with pytest.raises(TypeError, match="ambiguous"):
            fwd.fit(record, photometry=(mock.flux_obs, mock.noise), method="map")
        with pytest.raises(TypeError, match="redundant"):
            fwd.fit(record, data_type="photometry", method="map")

    def test_sed_model_fit_is_the_same_path_and_keeps_fitter_attribute(self, case):
        from tengri.forward.forward_model import ForwardModel

        model, mock = case
        via_sed = model.fit(photometry=(mock.flux_obs, mock.noise), method="map", init="map")
        via_fwd = ForwardModel.build(sed=model).fit(
            photometry=(mock.flux_obs, mock.noise), method="map", init="map"
        )
        self._same(via_sed, via_fwd)
        assert model.fitter_ is via_sed._fitter


def _joint_case():
    """Small joint photometry + spectrum model and wiggled mock data (as test_joint_presence)."""
    from tengri import Observation, Parameters, Photometry, SEDModel, Uniform
    from tengri.observation.spectroscopy import Spectroscopy
    from tests.contract.test_inference_cache_keys import _small_ssp

    wave = np.linspace(4000.0, 8000.0, 50)
    model = SEDModel(
        Parameters(redshift=0.1, sfh_dpl_alpha=Uniform(0.5, 4.0), sfh_dpl_beta=Uniform(0.3, 3.0)),
        _small_ssp(),
        observation=Observation(
            photometry=Photometry.from_names(["sdss_u", "sdss_g", "sdss_r", "sdss_i"]),
            spectroscopy=Spectroscopy(wave_obs=wave),
        ),
    )
    point = dict(model.spec.sample(jax.random.PRNGKey(0)))
    wiggle = lambda a: a * (1.0 + 0.05 * np.sin(np.arange(a.size)))  # noqa: E731
    phot = wiggle(np.asarray(model.predict_photometry(point)))
    spec = wiggle(np.asarray(model.predict_spectrum(point)))
    return model, (phot, 0.1 * np.abs(phot)), (spec, 0.1 * np.abs(spec))


@pytest.mark.parametrize(("approx", "rtol"), [(None, 1e-12), ("auto", 1e-5)])
def test_joint_fit_end_to_end_equals_the_hand_built_joint_fitter(approx, rtol):
    """photometry= + spectrum= through ``ForwardModel.fit`` is the joint Fitter on the
    photometry-first concatenation (the path ``fit_model`` used on SEDModel).

    The exact route (``approx=None``) agrees to 1e-12. Under ``approx="auto"`` the
    SEDModel-built and ForwardModel-built Fitters resolve the spectrum LUT differently
    and the MAP mass differs by 7e-7 relative (measured: 12.719369 vs 12.719378, while
    the photometry-only fits are array_equal); that is why the auto row is 1e-5.
    """
    from tengri.forward.forward_model import ForwardModel
    from tengri.inference.fitter import Fitter

    model, phot, spec = _joint_case()
    got = ForwardModel.build(sed=model).fit(
        photometry=phot, spectrum=spec, method="map", approx=approx
    )
    ref = Fitter(
        model,
        jnp.concatenate([jnp.asarray(phot[0]), jnp.asarray(spec[0])]),
        jnp.concatenate([jnp.asarray(phot[1]), jnp.asarray(spec[1])]),
        data_type="joint",
        approx=approx,
    ).run("map")
    assert got.params.keys() == ref.params.keys() and got.params
    for k in ref.params:
        np.testing.assert_allclose(
            np.asarray(got.params[k]), np.asarray(ref.params[k]), rtol=rtol, err_msg=k
        )
    # Order matters: a different photometry block is a different vector, so the fit differs.
    swapped = ForwardModel.build(sed=model).fit(
        photometry=(spec[0][:4], spec[1][:4]), spectrum=spec, method="map", approx=approx
    )
    assert any(
        not np.allclose(np.asarray(swapped.params[k]), np.asarray(ref.params[k]), rtol=1e-3)
        for k in ref.params
    )

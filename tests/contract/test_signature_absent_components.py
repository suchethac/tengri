# SPDX-License-Identifier: BSD-3-Clause
"""A parameter of a component the model does not contain stays out of its compile signature.

``_param_map`` holds an identity entry for every registered parameter (#4244), and two Cue
settings used to sit on every spec (#3667). Either one moved the signature of every model.
"""

from __future__ import annotations

import types

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri import CatalogFitter, Fitter, Parameters, SEDModel, Uniform
from tengri.components.stellar.sps.dsps_wrapper import SSPData
from tengri.config.exceptions import UnknownParameterError
from tengri.inference import jit_engine
from tengri.observation.observation import Observation
from tengri.observation.photometry_config import Photometry
from tengri.parameters import registry
from tests.contract._nonsplat_ssp import nonsplat_flux

pytestmark = pytest.mark.contract

ABSENT = "zz_absent_component_strength"


def _model(**spec_kwargs):
    ssp = SSPData(
        ssp_wave=jnp.logspace(3, 4.5, 200),
        ssp_flux=nonsplat_flux((8, 15, 200)),
        ssp_lg_age_gyr=jnp.linspace(-3.0, 1.1, 15),
        ssp_lgmet=jnp.linspace(-2.0, 0.3, 8),
    )
    spec = Parameters(
        redshift=0.1,
        sfh_dpl_alpha=Uniform(0.5, 4.0),
        sfh_dpl_beta=Uniform(0.3, 3.0),
        **spec_kwargs,
    )
    return SEDModel(
        spec, ssp, observation=Observation(photometry=Photometry.from_names(["sdss_g", "sdss_r"]))
    )


@pytest.fixture
def model_with_extra_record(monkeypatch):
    """Build a model while the registry also declares ``ABSENT``, which no component reads."""

    def build():
        original = registry.as_param_map
        with monkeypatch.context() as patch:
            patch.setattr(
                registry, "as_param_map", lambda: {**original(), ABSENT: (ABSENT, 1.0, 0.0, "")}
            )
            return _model()

    return build


def _with_entry(model, name, entry):
    """``model`` with one map entry replaced and its memoized signature cleared."""
    model._param_map = types.MappingProxyType({**model._param_map, name: entry})
    model._signature_memo = None
    return model


def test_parameter_of_an_absent_component_keeps_the_signature(model_with_extra_record):
    extended = model_with_extra_record()
    assert ABSENT in extended._param_map
    assert extended.compile_signature() == _model().compile_signature()


@pytest.mark.parametrize("name", ["sfh_dpl_alpha", ABSENT], ids=["in_spec", "not_in_spec"])
@pytest.mark.parametrize("change", ["internal", "scale", "offset"])
def test_a_converting_entry_moves_the_signature(name, change):
    reference = _model()
    internal, scale, offset = reference._param_map.get(name, (name, 1.0, 0.0))
    entry = {
        "internal": (internal + "_renamed", scale, offset),
        "scale": (internal, scale * 2.0, offset),
        "offset": (internal, scale, offset + 1.0),
    }[change]
    changed = _with_entry(_model(), name, entry)
    assert changed.compile_signature() != reference.compile_signature()


def test_an_identity_entry_of_a_spec_parameter_keys_the_model():
    reference, changed = _model(), _model()
    name = next(
        n for n in reference.spec.all_params if reference._param_map.get(n) == (n, 1.0, 0.0)
    )
    changed._param_map = types.MappingProxyType(
        {k: v for k, v in changed._param_map.items() if k != name}
    )
    changed._signature_memo = None
    assert changed.compile_signature() != reference.compile_signature()


@pytest.mark.parametrize("extended_first", [True, False])
def test_models_sharing_a_signature_accept_only_their_own_names(
    model_with_extra_record, extended_first
):
    """The one that lacks the entry still refuses the name after the other compiled with it."""
    extended, plain = model_with_extra_record(), _model()
    assert extended.compile_signature() == plain.compile_signature()
    own = plain.spec.sample(jax.random.PRNGKey(0))
    point = {**own, ABSENT: 0.5}

    def check_extended():
        with_name = np.asarray(extended.predict_photometry(point))
        without = np.asarray(extended.predict_photometry(own))
        np.testing.assert_array_equal(with_name, without)

    def check_plain():
        with pytest.raises(UnknownParameterError, match=ABSENT):
            plain.predict_photometry(point)

    checks = (check_extended, check_plain) if extended_first else (check_plain, check_extended)
    for check in (*checks, *checks):
        check()
    np.testing.assert_array_equal(
        np.asarray(plain.predict_photometry(own)), np.asarray(extended.predict_photometry(own))
    )


def _fit(kind, model, flux, noise):
    """A few NUTS draws; enough to run the shared programs, far too few to be a posterior."""
    settings = {"key": jax.random.PRNGKey(3), "n_warmup": 8, "n_samples": 8, "verbose": False}
    if kind == "fitter":
        result = Fitter(model, flux, noise, approx=None).run("mcmc_nuts", n_chains=1, **settings)
        return [result.samples]
    galaxies = [{"flux_obs": f, "noise": noise} for f in (flux, 1.5 * flux)]
    result = CatalogFitter(model, galaxies, approx=None).run("mcmc_nuts", n_chains=1, **settings)
    return [result[i].samples for i in range(len(galaxies))]


def _cached_programs():
    return {
        "engine": set(jit_engine._SHARED_ENGINE_CACHE),
        **{kind: set(cache) for kind, (cache, _) in jit_engine._SHARED_CACHES.items()},
    }


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("kind", ["fitter", "catalog"])
@pytest.mark.parametrize("extended_first", [True, False])
def test_fits_sharing_programs_match_a_fit_that_built_its_own(
    model_with_extra_record, kind, extended_first
):
    models = [model_with_extra_record(), _model()]
    first, second = models if extended_first else models[::-1]
    flux = second.predict_photometry(second.spec.sample(jax.random.PRNGKey(0)))
    noise = 0.05 * jnp.abs(flux)

    jit_engine.clear_shared_caches()
    own = _fit(kind, second, flux, noise)
    jit_engine.clear_shared_caches()
    _fit(kind, first, flux, noise)
    before = _cached_programs()
    assert any(before.values())
    shared = _fit(kind, second, flux, noise)
    assert _cached_programs() == before

    for own_draws, shared_draws in zip(own, shared, strict=True):
        assert own_draws.keys() == shared_draws.keys()
        for name in own_draws:
            np.testing.assert_array_equal(
                np.asarray(own_draws[name]), np.asarray(shared_draws[name]), err_msg=name
            )


@pytest.mark.parametrize(
    ("setting", "value"), [("cue_lyc_max_age_yr", 1e8), ("cue_balmer_series_n_max", 20)]
)
def test_cue_settings_key_only_cue_specs(setting, value):
    assert (
        Parameters(mean_sfh_type=["dpl", "field"], **{setting: value}).cache_key()
        == Parameters(mean_sfh_type=["dpl", "field"]).cache_key()
    )
    assert not hasattr(Parameters(mean_sfh_type=["dpl", "field"]), setting)
    cue = Parameters(
        nebular_cue=True, cue_ionizing_combine="per_age", mean_sfh_type=["dpl", "field"]
    )
    assert (
        Parameters(
            nebular_cue=True,
            cue_ionizing_combine="per_age",
            mean_sfh_type=["dpl", "field"],
            **{setting: value},
        ).cache_key()
        != cue.cache_key()
    )

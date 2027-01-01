# SPDX-License-Identifier: BSD-3-Clause
"""Data and errors that share a wrong flux unit are refused when a fit runs (#4356).

The #1495 check reads the log-probability, which stays ordinary when the errors carry the
same unit mistake as the data: chi-squared is about (S/N)^2 per band and the model is absent
from it.
"""

import dataclasses

import jax
import numpy as np
import pytest

from tengri import FREE, Fixed, ForwardModel, SEDModel, Uniform
from tengri.config.exceptions import ParameterError
from tengri.forward.population_sed_model import PopulationSEDModel
from tengri.inference import Fitter
from tengri.inference._unit_check import refuse_other_units
from tengri.inference.catalog_fitter import CatalogFitter
from tengri.inference.hierarchical import PopulationFitter

pytestmark = pytest.mark.contract

#: One microjansky in erg/s/cm^2/Hz.
_UJY = 1e-29
_REFUSED = "The photometry and their errors are not in the model's units"


@pytest.fixture(scope="module")
def model(synthetic_ssp_wide_physical, synthetic_tophat_obs):
    return SEDModel.build(
        ssp_data=synthetic_ssp_wide_physical,
        observation=synthetic_tophat_obs,
        sfh={"type": "dpl", "all_params": FREE, "log_total_mass": Uniform(9.0, 12.0)},
        redshift=Fixed(0.5),
    )


@pytest.fixture(scope="module")
def mock(model):
    """Noise-free fluxes [erg/s/cm^2/Hz] and 10 % errors at one parameter point."""
    free = model.spec.free_params
    params = {name: 0.5 * sum(model.spec.get_distribution(name).bounds) for name in free}
    flux = np.asarray(model.predict_photometry(params))
    return flux, 0.1 * flux


@pytest.mark.parametrize("profile_mass", [False, True, "auto"])
def test_microjanskys_passed_as_cgs_are_refused(model, mock, profile_mass):
    flux, err = mock
    with pytest.raises(ValueError, match=_REFUSED):
        Fitter(model, flux / _UJY, err / _UJY, profile_mass=profile_mass).run("map", n_steps=2)


def test_a_good_fit_does_not_hide_a_later_bad_one(model, mock):
    """The second fit reuses the first one's compiled objective."""
    flux, err = mock
    Fitter(model, flux, err).run("map", n_steps=2)
    with pytest.raises(ValueError, match=_REFUSED):
        Fitter(model, flux / _UJY, err / _UJY).run("map", n_steps=2)


def test_a_population_fit_is_checked_against_its_template(model, mock):
    def fit(unit):
        flux, err = (x / unit for x in mock)
        population = PopulationSEDModel(sed=model, galaxies=[{"flux_obs": flux, "noise": err}] * 2)
        forward = ForwardModel.build(population=population, observation=model.observation)
        return Fitter(forward).run("map", key=jax.random.PRNGKey(0), n_steps=2)

    assert fit(1.0) is not None
    with pytest.raises(ValueError, match=_REFUSED):
        fit(_UJY)


def test_population_fitter_checks_each_galaxy_units_before_running(
    synthetic_ssp_wide_physical, synthetic_tophat_obs, mock, monkeypatch
):
    def factory(psd_sigma, psd_tau_myr):
        return SEDModel.build(
            ssp_data=synthetic_ssp_wide_physical,
            observation=synthetic_tophat_obs,
            sfh={
                "type": ["dpl", "field"],
                "all_params": FREE,
                "log_total_mass": Uniform(9.0, 12.0),
                "psd_sigma": Uniform(0.1, 4.0, default=float(psd_sigma)),
                "psd_tau_myr": Uniform(1.0, 300.0, default=float(psd_tau_myr)),
            },
            redshift=Fixed(0.5),
        )

    flux, err = mock
    galaxies = [
        {"flux_obs": flux, "noise": err},
        {"flux_obs": flux / _UJY, "noise": err / _UJY},
    ]
    with pytest.warns(DeprecationWarning):
        bad = PopulationFitter(factory, galaxies)
    with pytest.raises(ParameterError, match=f"^galaxy 1: {_REFUSED}"):
        bad.run("mcmc_nuts")

    reached = []
    monkeypatch.setattr(
        "tengri.inference.hierarchical.run_flat_sampler",
        lambda *args, **kwargs: reached.append(True),
    )
    galaxies[1] = {"flux_obs": flux, "noise": err}
    with pytest.warns(DeprecationWarning):
        good = PopulationFitter(factory, galaxies)
    good.run("mcmc_nuts")
    assert reached


@pytest.mark.parametrize("method", ["map", "mcmc_nuts"])
def test_a_catalog_names_the_galaxy(model, mock, method):
    flux, err = mock
    galaxies = [
        {"flux_obs": flux, "noise": err},
        {"flux_obs": flux / _UJY, "noise": err / _UJY},
    ]
    with pytest.raises(ValueError, match=f"^galaxy 1: {_REFUSED}"):
        CatalogFitter(model, galaxies).run(method, key=jax.random.PRNGKey(0))


def test_a_saved_catalog_is_checked_before_its_first_block(model, mock, tmp_path, monkeypatch):
    """The error names the row of the whole catalog, and no block is fitted first."""
    monkeypatch.setattr("tengri.inference.catalog_checkpoint.CHECKPOINT_BLOCK", 2)
    flux, noise = mock
    good = {"flux_obs": flux, "noise": noise}
    bad = {"flux_obs": flux / _UJY, "noise": noise / _UJY}
    fitter = CatalogFitter(model, [good, good, good, bad])
    with pytest.raises(ValueError, match=f"^galaxy 3: {_REFUSED}"):
        fitter.run("map", key=jax.random.PRNGKey(0), output_dir=str(tmp_path))
    assert not list(tmp_path.glob("*.h5"))


def test_one_error_for_every_band_is_read(model, mock):
    flux, err = mock
    refuse_other_units(model, flux, err.max(), "photometry")
    with pytest.raises(ValueError, match=_REFUSED):
        refuse_other_units(model, flux / _UJY, err.max() / _UJY, "photometry")


def test_data_the_fit_does_not_weigh_are_not_unit_mistakes(model, mock):
    """A muted channel, absent photometry and one unconstrained band all pass."""
    flux, err = mock
    refuse_other_units(model, flux, np.full_like(err, 1e10), "photometry")
    sentinel = np.full_like(flux, 99.0)
    refuse_other_units(model, sentinel, sentinel, "photometry", presence=np.zeros_like(flux))
    one_loose = np.where(np.arange(err.size) == 0, 1e30, err)
    refuse_other_units(model, flux, one_loose, "photometry")


class _Joint:
    """Two bands, three pixels and two lines at fixed fluxes."""

    class spec:
        free_params = ()

    class observation:
        n_data_phot = 2

    def __init__(self, fnu=1e-28):
        self._fnu = fnu

    def predict_photometry(self, params):
        return np.full(2, self._fnu)

    def predict_spectrum(self, params):
        return np.full(3, self._fnu)

    def predict_line_fluxes(self, params, wave):
        return np.full(len(wave), 1e-16)


@dataclasses.dataclass
class _Data:
    phot: float = 1e-29
    spec: float = 1e-29
    line: float = 1e-17

    def check(self, model, noise=None):
        data = np.array([self.phot] * 2 + [self.spec] * 3)
        line = np.full(2, self.line)
        refuse_other_units(
            model, data, data if noise is None else noise, "joint", lines=(line, line, line)
        )


@pytest.mark.parametrize(
    ("data", "channel", "unit"),
    [
        (_Data(phot=1.0), "photometry", "erg/s/cm^2/Hz"),
        (_Data(spec=1.0), "spectrum", "erg/s/cm^2/Hz"),
        (_Data(line=1e6), "line fluxes", "erg/s/cm^2"),
        # An error of 0.1 in a table of 1e-17 erg/s/cm^2; the model line is 10 in that unit.
        (_Data(line=0.1), "line fluxes", "erg/s/cm^2"),
    ],
)
def test_the_wrong_channel_of_a_joint_fit_is_named(data, channel, unit):
    with pytest.raises(ParameterError, match=f"The {channel} and their errors") as refusal:
        data.check(_Joint())
    assert str(refusal.value).endswith(f"errors to {unit}.")


def test_placeholder_errors_and_dark_models_are_not_unit_mistakes():
    """Unit errors stand in for a spectrum's covariance; a dark model has no flux scale."""
    _Data().check(_Joint())
    _Data().check(_Joint(), noise=np.array([1e-30, 1e-30, 1.0, 1.0, 1.0]))
    _Data(phot=1.0, spec=1.0).check(_Joint(fnu=0.0))

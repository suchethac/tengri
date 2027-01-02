# SPDX-License-Identifier: BSD-3-Clause
"""Contract: the per-Q_H nebular grid is not used for a free metallicity history (#4412).

The grid is built at one stellar metallicity history, with ``met_logzsol`` as its only
metallicity axis. A free history or scatter parameter would be held at its build value,
which put the default Cue fit up to 2% off the exact band fluxes with no warning.
"""

import types
import warnings
from pathlib import Path

import numpy as np
import pytest

from tengri import (
    DEFAULT,
    FREE,
    FeaturePrecomp,
    Fitter,
    Fixed,
    Observation,
    Photometry,
    SEDModel,
    Uniform,
    WavePrecomp,
    load_ssp_data,
)
from tengri.components.nebular.nebular_grid_precompute import grid_baked_free_params
from tengri.config.exceptions import PrecomputeRefusal
from tengri.observation.line_flux_data import LineFluxData

pytestmark = pytest.mark.contract

_SSP = "data/fsps_prsc_miles_chabrier.h5"
_BANDS = ["galex_nuv", "sdss_g", "sdss_r", "sdss_z", "wise_w1", "wise_w3"]
_HISTORIES = ["ramp", "two_step", "massmap_lin", "massmap_box", "bins"]


@pytest.fixture(scope="module")
def ssp():
    if not Path(_SSP).is_file():
        pytest.skip(f"missing {_SSP}")
    return load_ssp_data(_SSP)


def _build(ssp, met, *, lines=None, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return SEDModel.build(
            ssp_data=ssp,
            observation=Observation(photometry=Photometry.from_names(_BANDS), line_fluxes=lines),
            redshift=Fixed(0.1),
            sfh={
                "type": "delayed",
                "all_params": Fixed(DEFAULT),
                "log_total_mass": Uniform(8, 12),
            },
            met=met,
            neb={"type": "cue", "ionizing_combine": "per_age", "all_params": Fixed(DEFAULT)},
            dust_attenuation={
                "type": "two_component",
                "law": "calzetti",
                "all_params": Fixed(DEFAULT),
            },
            dust_emission={"type": "dale2014", "all_params": Fixed(DEFAULT)},
            **kwargs,
        )


def _fit_model(model):
    data = np.full(len(_BANDS), 1e-28)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return Fitter(model, data=data, noise=0.1 * data, data_type="photometry").model


def _contrasting_points(model):
    """Two points with the metallicity parameters at alternating ends of their priors."""
    met = sorted(n for n in model.spec.free_params if n.startswith("met_"))
    for flip in (0, 1):
        point = {"sfh_delayed_log_total_mass": 10.0}
        for i, name in enumerate(met):
            prior = model.spec.get_distribution(name)
            f = 0.85 if (i + flip) % 2 else 0.15
            point[name] = prior.lo + f * (prior.hi - prior.lo)
        yield point


def _worst_band_error(fit, exact):
    return max(
        float(np.max(np.abs(fit.predict_photometry(p) / exact.predict_photometry(p) - 1)))
        for p in _contrasting_points(exact)
    )


@pytest.mark.parametrize("kind", _HISTORIES)
def test_free_history_drops_the_grid(ssp, kind):
    # massmap_box: fix the start at its default (-2.0) so the start prior's
    # upper bound equals the final prior's lower bound; freeing both on the
    # full Uniform(-2.0, 0.2) support would cross and the build refuses a
    # falling history (issue #4561). final stays free, so a free history is
    # still exercised.
    if kind == "massmap_box":
        met = {"type": "massmap_box", "logzsol_start": Fixed(-2.0), "all_params": FREE}
    else:
        met = {"type": kind, "all_params": FREE}
    model = _build(ssp, met)
    free_met = {n for n in model.spec.free_params if n.startswith("met_")}
    assert free_met - {"met_logzsol"}
    assert set(grid_baked_free_params(model.spec)) == free_met - {"met_logzsol"}

    fit = _fit_model(model)
    assert fit.approx.wave_precomp and not fit.approx.feature_precomp


@pytest.mark.parametrize("kind", ["ramp", "bins"])
def test_fit_model_matches_exact_for_a_free_history(ssp, kind):
    model = _build(ssp, {"type": kind, "all_params": FREE}, approx=None)
    fit = _fit_model(_build(ssp, {"type": kind, "all_params": FREE}))
    assert _worst_band_error(fit, model) < 1e-3


def test_constant_metallicity_keeps_the_grid(ssp):
    met = {"type": "delta", "logzsol": Uniform(-1.0, 0.2)}
    fit = _fit_model(_build(ssp, met))
    assert fit.approx.wave_precomp and fit.approx.feature_precomp
    assert _worst_band_error(fit, _build(ssp, met, approx=None)) < 1e-3


def test_free_scatter_drops_the_grid(ssp):
    met = {"type": "delta", "logzsol": Uniform(-1.0, 0.2), "logzsol_scatter": Uniform(0.05, 0.5)}
    model = _build(ssp, met)
    assert grid_baked_free_params(model.spec) == ("met_logzsol_scatter",)
    assert not _fit_model(model).approx.feature_precomp


def test_chem_evol_parameters_count_as_baked():
    spec = types.SimpleNamespace(
        free_params=["chem_yield", "met_logzsol", "neb_logU"], untied=lambda: spec
    )
    assert grid_baked_free_params(spec) == ("chem_yield",)


def test_explicit_grid_with_line_fluxes_is_refused_with_met_advice(ssp):
    lines = LineFluxData(
        names=("Halpha", "OIII_5007"),
        fluxes=np.array([1e-15, 1e-15]),
        errors=np.array([1e-16, 1e-16]),
        wavelengths=np.array([6564.61, 5008.24]),
    )
    approx = (WavePrecomp(), FeaturePrecomp())
    with pytest.raises(PrecomputeRefusal, match=r"met=\{\.\.\., 'logzsol_0': Fixed"):
        _build(ssp, {"type": "ramp", "all_params": FREE}, lines=lines, approx=approx)

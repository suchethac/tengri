# SPDX-License-Identifier: BSD-3-Clause
r"""Regression: a default fit's nebular emission follows the model's own star formation history.

The CLOUDY per-Q_H table holds line output per ionizing photon for one star formation
history, and CLOUDY line output per photon depends on the stellar age. The table was built
on a history whose timing fractions had been converted with the age of the universe at
z = 0, not at the evaluation redshift, and it also served free histories. A young burst
came out too faint, in photometry and in line fluxes. A table now serves only the history
it was built on; any other history takes the exact path and records why.
"""

from __future__ import annotations

import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri import (
    DEFAULT,
    FeaturePrecomp,
    Fitter,
    Fixed,
    Parameters,
    SEDModel,
    Uniform,
    WavePrecomp,
)
from tengri.components.nebular import nebular_grid_precompute
from tengri.components.stellar.sps.dsps_wrapper import load_ssp_data
from tengri.config.exceptions import PrecomputeRefusal
from tengri.cosmology import age_at_z
from tengri.observation import Observation, Photometry
from tengri.observation.line_flux_data import LineFluxData
from tests._cloudy_grid import synthetic_ionizing_ssp, write_synthetic_cloudy_grid
from tests._data_skip import CLOUDY_GRID_MIST, DATA_DIR, requires_cloudy_grid
from tests._old_lyc_ssp import young_ionizing_only

pytestmark = pytest.mark.regression_bug

#: The tolerance of the grid-against-exact tests.
_RTOL = 1e-3
_BURSTS_GYR = (0.001, 0.003, 0.005)
_BANDS = {
    0.1: ["galex_fuv", "sdss_g", "sdss_r", "sdss_i"],
    2.0: ["jwst_f115w", "jwst_f150w", "jwst_f200w"],
    6.0: ["jwst_f090w", "jwst_f150w", "jwst_f356w", "jwst_f444w"],
    8.0: ["jwst_f115w", "jwst_f356w", "jwst_f444w"],
}
_LINES = (("Hb", "OIII5007", "Ha"), (4862.7, 5008.24, 6564.6))
_TAU_GYR = 0.01
_GRID_UNITS = 1e-50
_MASS = {"sfh_delayed_log_total_mass": jnp.asarray(10.0)}
_TRUTH = {
    **_MASS,
    "sfh_delayed_tau_gyr": jnp.asarray(1.0),
    "sfh_delayed_age_frac": jnp.asarray(0.3),
}


@pytest.fixture(scope="module")
def grid_path(tmp_path_factory):
    """A synthetic CLOUDY grid whose lines per photon fall steeply with age."""
    path = write_synthetic_cloudy_grid(tmp_path_factory.mktemp("cloudy_4569") / "grid.h5")
    with h5py.File(path, "r+") as f:
        log_age = f["lines/axes/log_age_yr"][:]
        # The writer's values are not in the units of a real grid; rescale them to the
        # magnitude of one, so that float32 evaluates them.
        steep = 10.0 ** (4.0 - 1.0 * (log_age - 6.0))
        f["lines/luminosity"][...] = (
            f["lines/luminosity"][:] * _GRID_UNITS * steep[None, :, None, None]
        )
        f["continuum/luminosity"][...] = f["continuum/luminosity"][:] * _GRID_UNITS
        # Without the writer's boosted Ly-alpha: at z = 0.1 it puts almost all of one
        # band in a single line, which the float32 sub-band check does not resolve.
        lines = f["lines/luminosity"][:]
        lines[..., 0] *= 1e-12
        f["lines/luminosity"][...] = lines
    return str(path)


@pytest.fixture(scope="module")
def ssp():
    return synthetic_ionizing_ssp()


def _frac(z, age_gyr):
    return age_gyr / float(age_at_z(z))


def _observation(z, lines):
    photometry = Photometry.from_names(_BANDS[z])
    if not lines:
        return Observation(photometry=photometry)
    names, waves = _LINES
    return Observation(
        photometry=photometry,
        line_fluxes=LineFluxData(
            names=names,
            wavelengths=waves,
            fluxes=jnp.full(len(names), 1e-17),
            errors=jnp.full(len(names), 1e-18),
        ),
    )


def _build(ssp, grid, z, tau, age_frac, lines=False, **kwargs):
    return SEDModel.build(
        ssp_data=ssp,
        observation=_observation(z, lines),
        sfh={
            "type": "delayed",
            "all_params": Fixed(DEFAULT),
            "log_total_mass": Uniform(8.0, 12.0),
            "tau_gyr": tau,
            "age_frac": age_frac,
        },
        neb={"type": "cloudy", "all_params": Fixed(DEFAULT), "grid": grid},
        dust_attenuation={"type": "none"},
        igm={"type": "inoue14", "all_params": Fixed(DEFAULT)},
        redshift=Fixed(z),
        **kwargs,
    )


def _default_fit_and_exact(ssp, grid, z, tau, age_frac, truth, lines=False):
    """The model a default fit evaluates, and the exact-path model."""
    model = _build(ssp, grid, z, tau, age_frac, lines=lines)
    y = model.predict_photometry(truth)
    fit_model = Fitter(model, data=y, noise=0.05 * y, data_type="photometry").model
    return fit_model, _build(ssp, grid, z, tau, age_frac, lines=lines, approx=None)


def _decline(model):
    entry = model._band_tables.get("approx", {}).get("feature_precomp")
    return "" if entry is None else entry.reason


def _assert_agrees(fit_model, exact, params, label, lines):
    ratio = np.asarray(fit_model.predict_photometry(params), np.float64) / np.asarray(
        exact.predict_photometry(params), np.float64
    )
    np.testing.assert_allclose(ratio, 1.0, rtol=_RTOL, err_msg=f"photometry {label}")
    if lines:
        waves = jnp.asarray(_LINES[1])
        served = fit_model.predict_line_fluxes(params, target_wavelengths=waves)
        truth = exact.predict_line_fluxes(params, target_wavelengths=waves)
        np.testing.assert_allclose(
            np.asarray(served, np.float64) / np.asarray(truth, np.float64),
            1.0,
            rtol=_RTOL,
            err_msg=f"lines {label}",
        )


def _matrix(cases, gating):
    """Parameter sets; all but the ``gating`` ones carry the ``slow`` marker."""
    return [
        pytest.param(*case, marks=() if case in gating else pytest.mark.slow) for case in cases
    ]


@pytest.mark.parametrize(
    ("z", "age", "x64"),
    _matrix(
        [(z, age, x64) for z in sorted(_BANDS) for age in _BURSTS_GYR for x64 in (True, False)],
        gating=[(2.0, 0.003, True), (2.0, 0.003, False)],
    ),
)
def test_fixed_history_keeps_the_table_and_matches_exact(ssp, grid_path, z, age, x64):
    with jax.enable_x64(x64):
        fit_model, exact = _default_fit_and_exact(
            ssp, grid_path, z, Fixed(_TAU_GYR), Fixed(_frac(z, age)), _MASS, lines=True
        )
        assert getattr(fit_model, "_nebular_grid_table", None) is not None
        _assert_agrees(fit_model, exact, _MASS, f"z={z} burst {age} Gyr", lines=True)


def _assert_free_history_declines(monkeypatch, ssp, grid, z, lines):
    # The #3526 probe refuses this synthetic grid first. Real CLOUDY grids pass it, so it is
    # switched off to reach the path they take.
    monkeypatch.setattr(nebular_grid_precompute, "_SHAPE_DRIFT_TOL", np.inf)
    fit_model, exact = _default_fit_and_exact(
        ssp, grid, z, Uniform(0.01, 5.0), Uniform(1e-4, 0.99), _TRUTH, lines
    )
    assert getattr(fit_model, "_nebular_grid_table", None) is None
    assert "free shape parameters" in _decline(fit_model)
    assert "cloudy_grid" in _decline(fit_model)
    for age in _BURSTS_GYR:
        params = {
            **_TRUTH,
            "sfh_delayed_tau_gyr": jnp.asarray(_TAU_GYR),
            "sfh_delayed_age_frac": jnp.asarray(_frac(z, age)),
        }
        _assert_agrees(fit_model, exact, params, f"z={z} burst {age} Gyr", lines)


@pytest.mark.parametrize(
    ("z", "x64"),
    _matrix(
        [(z, x64) for z in sorted(_BANDS) for x64 in (True, False)],
        gating=[(2.0, True)],
    ),
)
def test_free_history_declines_the_table_and_matches_exact(monkeypatch, ssp, grid_path, z, x64):
    with jax.enable_x64(x64):
        _assert_free_history_declines(monkeypatch, ssp, grid_path, z, lines=True)


@pytest.mark.slow
def test_photometry_only_fit_follows_the_same_rule(monkeypatch, ssp, grid_path):
    """Without line data the default fit takes, or declines, the same table."""
    z, age = 2.0, 0.003
    fit_model, exact = _default_fit_and_exact(
        ssp, grid_path, z, Fixed(_TAU_GYR), Fixed(_frac(z, age)), _MASS
    )
    assert getattr(fit_model, "_nebular_grid_table", None) is not None
    _assert_agrees(fit_model, exact, _MASS, "fixed, photometry only", lines=False)
    _assert_free_history_declines(monkeypatch, ssp, grid_path, z, lines=False)


def test_fixed_older_population_at_high_redshift_matches_exact(ssp, grid_path):
    """At z = 6 the two conversions of a timing fraction differ by a factor of 14."""
    z, age = 6.0, 0.03
    fit_model, exact = _default_fit_and_exact(
        ssp, grid_path, z, Fixed(_TAU_GYR), Fixed(_frac(z, age)), _MASS, lines=True
    )
    _assert_agrees(fit_model, exact, _MASS, f"z={z} burst {age} Gyr", lines=True)


def test_catalog_and_plain_models_each_match_exact(ssp, grid_path):
    """A catalog-redshift model declines the table a plain model keeps; both match exact."""
    z, tau, frac = 2.0, Fixed(_TAU_GYR), Fixed(_frac(2.0, 0.003))
    catalog = WavePrecomp(catalog_z_range=(1.5, 2.5), n_z=50)
    with pytest.raises(PrecomputeRefusal, match="redshift is free or per-galaxy"):
        _build(ssp, grid_path, z, tau, frac, lines=True, approx=(catalog, FeaturePrecomp()))
    exact = _build(ssp, grid_path, z, tau, frac, lines=True, approx=None)
    plain = _build(
        ssp, grid_path, z, tau, frac, lines=True, approx=(WavePrecomp(), FeaturePrecomp())
    )
    wave_only = _build(ssp, grid_path, z, tau, frac, lines=True, approx=catalog)
    assert getattr(plain, "_nebular_grid_table", None) is not None
    _assert_agrees(plain, exact, _MASS, "plain", lines=True)
    _assert_agrees(wave_only, exact, _MASS, "catalog", lines=True)


def test_composite_cue_follows_the_same_rule(ssp):
    """Composite Cue collapses the ages too: auto declines it, an explicit request raises."""
    z = 2.0

    def build(**kwargs):
        return SEDModel.build(
            ssp_data=ssp,
            observation=_observation(z, lines=True),
            sfh={
                "type": "delayed",
                "all_params": Fixed(DEFAULT),
                "log_total_mass": Uniform(8.0, 12.0),
                "tau_gyr": Uniform(0.01, 5.0),
                "age_frac": Uniform(1e-4, 0.99),
            },
            neb={"type": "cue", "ionizing_combine": "composite", "all_params": Fixed(DEFAULT)},
            dust_attenuation={"type": "none"},
            redshift=Fixed(z),
            **kwargs,
        )

    with pytest.raises(PrecomputeRefusal, match="WavePrecomp without FeaturePrecomp"):
        build(approx=(WavePrecomp(), FeaturePrecomp()))
    model = build()
    y = model.predict_photometry(_TRUTH)
    fit_model = Fitter(model, data=y, noise=0.05 * y, data_type="photometry").model
    assert getattr(fit_model, "_nebular_grid_table", None) is None
    assert "free shape parameters" in _decline(fit_model)


_MASS_PRIOR = Uniform(8.0, 12.0)


@pytest.mark.parametrize(
    ("sfh", "changes"),
    [
        ({"type": ["const", "field"]}, True),
        ({"type": ["const", "delayed"], "sfh_delayed_log_total_mass": _MASS_PRIOR}, True),
        ({"type": "delayed", "log_total_mass": _MASS_PRIOR}, False),
    ],
    ids=["stochastic_field", "one_free_mass_of_two", "single_mass"],
)
def test_every_way_the_history_can_change_shape_refuses_the_table(ssp, sfh, changes):
    """Not only a free ``sfh_*`` shape parameter: the field latent and a mixture too."""

    def build(**kwargs):
        return SEDModel.build(
            ssp_data=ssp,
            observation=_observation(2.0, lines=True),
            sfh={"all_params": Fixed(DEFAULT), **sfh},
            neb={"type": "cue", "ionizing_combine": "composite", "all_params": Fixed(DEFAULT)},
            dust_attenuation={"type": "none"},
            redshift=Fixed(2.0),
            **kwargs,
        )

    pair = (WavePrecomp(), FeaturePrecomp())
    if not changes:
        assert getattr(build(approx=pair), "_nebular_grid_table", None) is not None
        return
    with pytest.raises(PrecomputeRefusal, match="free shape parameters, a stochastic field"):
        build(approx=pair)
    model = build()
    y = model.predict_photometry(model.spec.sample(jax.random.PRNGKey(0)))
    fit_model = Fitter(model, data=y, noise=0.05 * y, data_type="photometry").model
    assert getattr(fit_model, "_nebular_grid_table", None) is None
    assert "a stochastic field" in _decline(fit_model)


def test_a_tie_counts_as_its_source():
    """A tie is stored as a Fixed placeholder, so ``free_params`` alone misses it."""
    changes = nebular_grid_precompute._sfh_shape_can_change
    assert changes(
        Parameters(
            mean_sfh_type="delayed",
            sfh_delayed_tau_gyr="dust_tau_bc",
            dust_tau_bc=Uniform(0.1, 2.0),
            sfh_delayed_age_frac=Fixed(0.5),
            sfh_delayed_log_total_mass=Fixed(10.0),
        )
    )
    # Two masses tied together keep the mixture fixed.
    assert not changes(
        Parameters(
            mean_sfh_type=["const", "delayed"],
            sfh_delayed_log_total_mass=_MASS_PRIOR,
            sfh_const_log_total_mass="sfh_delayed_log_total_mass",
            sfh_delayed_tau_gyr=Fixed(1.0),
            sfh_delayed_age_frac=Fixed(0.5),
            sfh_const_start_frac=Fixed(0.5),
            sfh_const_end_gyr=Fixed(0.0),
        )
    )


@pytest.mark.parametrize("old_ionizing_light", [True, False])
def test_gutkin16_at_a_free_redshift_is_served_only_without_old_ionizing_light(
    ssp, old_ionizing_light
):
    """Gutkin16 takes its lines from stars under 100 Myr, but divides by all ionizing photons.

    Where older stars also emit ionizing light (the test SSP, BC03) its lines per photon
    follow the history, and so the redshift.
    """

    def build():
        return SEDModel.build(
            ssp_data=ssp if old_ionizing_light else young_ionizing_only(ssp),
            observation=_observation(0.1, lines=True),
            sfh={
                "type": "delayed",
                "all_params": Fixed(DEFAULT),
                "log_total_mass": Uniform(8.0, 12.0),
            },
            neb={"type": "gutkin16", "all_params": Fixed(DEFAULT)},
            dust_attenuation={"type": "none"},
            redshift=Uniform(0.05, 2.0),
            approx=(WavePrecomp(), FeaturePrecomp()),
        )

    if old_ionizing_light:
        with pytest.raises(PrecomputeRefusal, match="a redshift that is an input"):
            build()
    else:
        assert getattr(build(), "_nebular_grid_table", None) is not None


@pytest.mark.slow
@requires_cloudy_grid
@pytest.mark.parametrize("free", [False, True], ids=["fixed", "free"])
def test_real_grid_matches_exact(free):
    """The same comparison on the FSPS CLOUDY grid."""
    real_ssp = load_ssp_data(DATA_DIR / "fsps_prsc_miles_chabrier.h5")
    z, age = 2.0, 0.003
    young = {
        "sfh_delayed_tau_gyr": jnp.asarray(_TAU_GYR),
        "sfh_delayed_age_frac": jnp.asarray(_frac(z, age)),
    }
    if free:
        tau, frac, truth, params = (
            Uniform(0.01, 5.0),
            Uniform(1e-4, 0.99),
            _TRUTH,
            {**_MASS, **young},
        )
    else:
        tau, frac, truth, params = Fixed(_TAU_GYR), Fixed(_frac(z, age)), _MASS, _MASS
    fit_model, exact = _default_fit_and_exact(
        real_ssp, str(CLOUDY_GRID_MIST), z, tau, frac, truth, lines=True
    )
    _assert_agrees(fit_model, exact, params, f"real grid z={z} burst {age} Gyr", lines=True)

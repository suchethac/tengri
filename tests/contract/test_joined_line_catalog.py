# SPDX-License-Identifier: BSD-3-Clause
"""One emission-line list from the nebular backend and every line contributor (#3997).

A component that owns lines (``tests/contract/_line_contributor.py`` is a test-only one,
with H2 S(1) at 170348.46 A and log10 L = 40) reaches ``predict_line_fluxes``, line
ratios, ``pred.lines``, the spectrum and the photometry without an edit in ``sed_model.py``.
Its lines match within their own catalog and add in log10, take only their own screen, and
never enter the per-Q_H tables, which tabulate the nebular lines alone.
"""

from __future__ import annotations

import gc

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri import (
    DEFAULT,
    FeaturePrecomp,
    Fixed,
    Observation,
    Photometry,
    Spectroscopy,
    SpectrumPrecomp,
    Uniform,
    WavePrecomp,
    load_ssp,
)
from tengri.cosmology import luminosity_distance
from tengri.forward.properties import _published_line_wavelengths_static
from tests.contract._line_contributor import (
    H2_S1_AA,
    H2_S1_LOG_L,
    build_model,
    install,
    make_contributor,
)

pytestmark = pytest.mark.contract

Z = 0.1
HALPHA = 6564.61
OIII = 5008.24
C_AA = 2.99792458e18

#: ``predict_line_fluxes`` of the dusty Cue model of :func:`_kw` (tau_bc 1.2, tau_diff 0.6) at
#: Hbeta, [OIII] 5007, Halpha and [NII] 6584, recorded before the join existed.
_CUE_STORED = {
    4862.68: 2.4434428291126564e-16,
    5008.24: 3.0869943875155363e-16,
    6564.61: 9.862839965431594e-16,
    6585.28: 3.1097177460372073e-16,
}


@pytest.fixture(scope="module", autouse=True)
def _contributors_in_chain():
    with pytest.MonkeyPatch.context() as patch:
        install(patch)
        yield


@pytest.fixture(scope="module")
def ssp():
    return load_ssp("fsps_prsc_miles_chabrier")


def _kw(ssp, *, free=False, neb=None, observation=None, **extra):
    """The dusty Cue model of the stored values; ``free`` frees both dust depths and logU."""
    dust = {"type": "two_component", "law": "power_law", "all_params": Fixed(DEFAULT)}
    if free:
        dust.update(tau_bc=Uniform(0.0, 4.0), tau_diff=Uniform(0.0, 4.0))
    else:
        dust.update(tau_bc=Fixed(1.2), tau_diff=Fixed(0.6))
    cue = {"type": "cue", "all_params": Fixed(DEFAULT)}
    if free:
        cue["logU"] = Uniform(-3.5, -1.5)
    return dict(
        ssp_data=ssp,
        observation=observation
        or Observation(photometry=Photometry.from_names(["sdss_g", "sdss_r", "sdss_i"])),
        sfh={
            "type": "delayed",
            "all_params": Fixed(DEFAULT),
            "tau_gyr": 1.0,
            "log_total_mass": 10.0,
        },
        dust_attenuation=dust,
        neb=cue if neb is None else neb,
        redshift=Fixed(Z),
        **extra,
    )


_FREE_PARAMS = {"dust_tau_bc": 1.2, "dust_tau_diff": 0.6, "neb_logU": -2.5}


@pytest.fixture(scope="module")
def plain(ssp):
    return build_model([], **_kw(ssp))


@pytest.fixture(scope="module")
def free_plain(ssp):
    return build_model([], **_kw(ssp, free=True))


@pytest.fixture(scope="module")
def free_h2(ssp):
    return build_model([make_contributor()], **_kw(ssp, free=True))


def _flux_h2():
    """The H2 line's observed flux, from the package's own luminosity distance."""
    dl_cm = float(luminosity_distance(Z))
    return 10.0**H2_S1_LOG_L / (4.0 * np.pi * dl_cm**2)


def _line_integral(wave_obs, fnu_difference):
    """Integral of F_nu over the line, ``-int F_nu dnu`` on the increasing wavelength grid."""
    return -np.trapezoid(fnu_difference, C_AA / wave_obs)


class TestNoContributor:
    """Without a contributor every line surface is what it was before the join."""

    def test_cue_stored_values(self, plain):
        flux = plain.predict_line_fluxes({}, target_wavelengths=list(_CUE_STORED))
        np.testing.assert_allclose(np.asarray(flux), list(_CUE_STORED.values()), rtol=1e-12)

    def test_flag_off_is_the_same_call(self, plain):
        waves = [4862.68, OIII, HALPHA]
        for redden in (True, False):
            joined = plain.predict_line_fluxes({}, redden=redden)
            nebular = plain.predict_line_fluxes({}, redden=redden, contributors=False)
            assert np.array_equal(np.asarray(joined), np.asarray(nebular))
            joined = plain.predict_line_fluxes({}, waves, redden=redden)
            nebular = plain.predict_line_fluxes({}, waves, redden=redden, contributors=False)
            assert np.array_equal(np.asarray(joined), np.asarray(nebular))

    def test_pred_lines_are_the_published_catalog(self, plain):
        from tengri.utils.scale import pow10

        pred = plain.predict({})
        derived = pred._ensure_state().derived
        assert np.array_equal(np.asarray(pred.lines.all_waves), np.asarray(derived["line_waves"]))
        assert np.array_equal(
            np.asarray(pred.lines.all_lums),
            np.asarray(pow10(derived["log_line_lums_attenuated"])),
        )

    def test_missing_target_still_raises_as_before(self, plain):
        with pytest.raises(ValueError, match=r"have no match within tolerance_aa=5\.0"):
            plain.predict_line_fluxes({}, target_wavelengths=[H2_S1_AA])


class TestJoin:
    def test_flux_is_luminosity_over_four_pi_dl2(self, free_h2):
        flux = free_h2.predict_line_fluxes(_FREE_PARAMS, target_wavelengths=[H2_S1_AA])
        np.testing.assert_allclose(float(flux[0]), _flux_h2(), rtol=1e-10)

    def test_nebular_lines_are_untouched_by_a_contributor_elsewhere(self, free_plain, free_h2):
        waves = [4862.68, OIII, HALPHA, 6585.28]
        after = free_h2.predict_line_fluxes(_FREE_PARAMS, target_wavelengths=waves)
        reference = free_plain.predict_line_fluxes(_FREE_PARAMS, target_wavelengths=waves)
        assert np.array_equal(np.asarray(after), np.asarray(reference))

    def test_all_lines_are_nebular_then_contributor(self, free_h2, free_plain):
        joined = np.asarray(free_h2.predict_line_fluxes(_FREE_PARAMS))
        nebular = np.asarray(free_plain.predict_line_fluxes(_FREE_PARAMS))
        assert joined.shape[0] == nebular.shape[0] + 1
        assert np.array_equal(joined[:-1], nebular)
        np.testing.assert_allclose(joined[-1], _flux_h2(), rtol=1e-10)

    def test_two_contributors_at_one_wavelength_sum(self, ssp):
        pair = [make_contributor("test_a"), make_contributor("test_b")]
        model = build_model(pair, **_kw(ssp))
        flux = model.predict_line_fluxes({}, target_wavelengths=[H2_S1_AA])
        np.testing.assert_allclose(float(flux[0]), 2.0 * _flux_h2(), rtol=1e-10)

    def test_a_line_in_both_catalogs_adds_to_the_nebular_line(self, ssp, plain):
        extra = make_contributor("test_ha", waves=(HALPHA,), log_lums=(40.0,))
        model = build_model([extra], **_kw(ssp))
        nebular = float(plain.predict_line_fluxes({}, target_wavelengths=[HALPHA])[0])
        joined = float(model.predict_line_fluxes({}, target_wavelengths=[HALPHA])[0])
        np.testing.assert_allclose(joined, nebular + _flux_h2(), rtol=1e-10)

    def test_neb_off_returns_the_contributor_line(self, ssp):
        model = build_model([make_contributor()], **_kw(ssp, neb={"type": "none"}))
        flux = model.predict_line_fluxes({})
        assert flux.shape == (1,)
        np.testing.assert_allclose(float(flux[0]), _flux_h2(), rtol=1e-10)
        target = model.predict_line_fluxes({}, target_wavelengths=[H2_S1_AA])
        assert np.array_equal(np.asarray(target), np.asarray(flux))

    def test_the_contributors_screen_applies_only_with_redden(self, ssp):
        model = build_model([make_contributor(screen_tau=0.5)], **_kw(ssp))
        reddened = float(model.predict_line_fluxes({}, [H2_S1_AA])[0])
        intrinsic = float(model.predict_line_fluxes({}, [H2_S1_AA], redden=False)[0])
        np.testing.assert_allclose(intrinsic, _flux_h2(), rtol=1e-10)
        np.testing.assert_allclose(reddened, _flux_h2() * np.exp(-0.5), rtol=1e-10)

    def test_stellar_dust_depth_leaves_the_contributor_line_alone(self, free_h2):
        targets = [H2_S1_AA, HALPHA]
        flux = {
            tau: np.asarray(
                free_h2.predict_line_fluxes(
                    {**_FREE_PARAMS, "dust_tau_bc": tau, "dust_tau_diff": tau}, targets
                )
            )
            for tau in (0.0, 3.0)
        }
        assert flux[0.0][0] == flux[3.0][0]
        assert flux[3.0][1] < 0.5 * flux[0.0][1], "the nebular line must feel the dust"

    def test_missing_target_names_the_closest_line(self, free_h2):
        target = 1.0e5
        every = np.concatenate(
            [
                np.asarray(_published_line_wavelengths_static(free_h2, free_h2._nebular_backend)),
                [H2_S1_AA],
            ]
        )
        closest = every[np.argmin(np.abs(every - target))]
        with pytest.raises(ValueError, match="have no match") as error:
            free_h2.predict_line_fluxes(_FREE_PARAMS, target_wavelengths=[target])
        assert f"closest={closest:.3f}" in str(error.value)

    def test_disabled_tolerance_does_not_pull_in_a_far_contributor_line(self, free_h2):
        nebular = free_h2.predict_line_fluxes(
            _FREE_PARAMS, [HALPHA], tolerance_aa=None, contributors=False
        )
        joined = free_h2.predict_line_fluxes(_FREE_PARAMS, [HALPHA], tolerance_aa=None)
        assert np.array_equal(np.asarray(nebular), np.asarray(joined))

    def test_contributor_match_window_is_relative(self, ssp):
        """At 300 um the window is 1e-4 of the wavelength, 300 A, not the 5 A floor."""
        far = 3.0e6  # no nebular line within 1e-3 of it
        model = build_model([make_contributor(waves=(far,))], **_kw(ssp))
        flux = model.predict_line_fluxes({}, target_wavelengths=[far + 200.0])
        np.testing.assert_allclose(float(flux[0]), _flux_h2(), rtol=1e-10)
        with pytest.raises(ValueError, match="no match"):
            model.predict_line_fluxes({}, target_wavelengths=[far + 400.0])

    def test_line_ratio_and_pred_lines(self, free_h2):
        class Ratio:
            n_ratios = 1
            numerator_waves = np.array([H2_S1_AA])
            denominator_waves = np.array([HALPHA])

            @staticmethod
            def model_ratio(num, den):
                return num / den

        ratio = free_h2.predict_line_ratios(_FREE_PARAMS, Ratio)
        flux = free_h2.predict_line_fluxes(_FREE_PARAMS, [H2_S1_AA, HALPHA])
        np.testing.assert_allclose(float(ratio[0]), float(flux[0] / flux[1]), rtol=1e-12)

        pred = free_h2.predict(_FREE_PARAMS)
        waves = np.asarray(pred.lines.all_waves)
        assert waves[-1] == H2_S1_AA
        np.testing.assert_allclose(float(pred.lines.all_lums[-1]), 10.0**H2_S1_LOG_L, rtol=1e-12)
        np.testing.assert_allclose(float(pred.lines.get(H2_S1_AA)), 10.0**H2_S1_LOG_L, rtol=1e-12)
        assert waves.shape[0] == pred.lines.all_lums.shape[0]

    def test_model_sigma_is_zero_for_a_contributor_line(self, free_h2, free_plain):
        sigma = free_h2.line_model_sigma_frac([H2_S1_AA, HALPHA])
        reference = free_plain.line_model_sigma_frac([HALPHA])
        assert sigma[0] == 0.0
        assert sigma[1] == reference[0]
        assert reference[0] > 0.0, "the Cue weights must carry a model sigma for this check"
        with pytest.raises(ValueError, match="no match"):
            free_plain.line_model_sigma_frac([H2_S1_AA])


class TestTables:
    """The per-Q_H tables hold the nebular lines whatever else the chain carries."""

    @staticmethod
    def _build(ssp, contributors):
        model = build_model(contributors, **_kw(ssp, free=True))
        model.enable_fast_nebular(np.array([HALPHA, OIII]), n_grid=4)
        return model._nebular_grid_table

    def test_grid_is_identical_with_and_without_a_contributor(self, ssp):
        own = make_contributor("test_ha", waves=(HALPHA, OIII), log_lums=(40.0, 40.0))
        with_line = self._build(ssp, [own])
        without = self._build(ssp, [])
        assert np.array_equal(
            np.asarray(with_line.per_age_log_line_per_qh),
            np.asarray(without.per_age_log_line_per_qh),
        )

    def test_metallicity_table_is_identical_with_and_without_a_contributor(self, ssp):
        from tengri import recipes
        from tengri.components.nebular.line_precompute import precompute_line_per_qh

        own = make_contributor("test_ha", waves=(HALPHA, OIII), log_lums=(40.0, 40.0))
        recipe = recipes.star_forming_photometry()
        recipe.pop("approx", None)
        recipe.pop("redshift", None)
        observation = Observation(photometry=Photometry.from_names(["des_g", "des_r"]))
        tables = []
        for contributors in ([own], []):
            model = build_model(
                contributors, ssp_data=ssp, observation=observation, redshift=Fixed(Z), **recipe
            )
            tables.append(
                precompute_line_per_qh(model, jnp.array([HALPHA, OIII]), n_met=3).line_per_qh
            )
        assert np.array_equal(np.asarray(tables[0]), np.asarray(tables[1]))

    def test_grid_served_fluxes_join_the_contributor_line(self, ssp, free_h2):
        model = build_model(
            [make_contributor()],
            **_kw(
                ssp,
                free=True,
                approx=FeaturePrecomp(lines=[HALPHA, H2_S1_AA], n_grid=4),
            ),
        )
        grid = model._nebular_grid_table
        assert model._lines_served_state_free()
        assert np.asarray(grid.wavelengths).shape == (1,), "the contributor's line is off the grid"
        targets = [HALPHA, H2_S1_AA]
        served = np.asarray(model.predict_line_fluxes(_FREE_PARAMS, targets))
        exact = np.asarray(free_h2.predict_line_fluxes(_FREE_PARAMS, targets))
        np.testing.assert_allclose(served[1], exact[1], rtol=1e-12)
        # The per-Q_H grid's own error on Halpha at n_grid=4 is 1.1e-3 (measured).
        np.testing.assert_allclose(served[0], exact[0], rtol=3e-3)


@pytest.fixture(scope="module")
def sed_observation():
    wave_obs = np.linspace(18.3e4, 19.2e4, 1800)
    return Observation(
        photometry=Photometry.from_names(["miri_f1800w", "sdss_r"]),
        spectroscopy=Spectroscopy(wave_obs=wave_obs, resample="conserving"),
    )


@pytest.fixture(scope="module")
def sed_models(ssp, sed_observation):
    contributor = make_contributor()
    out = {}
    for key, contributors, approx in (
        ("base", [], None),
        ("exact", [contributor], None),
        ("wave", [contributor], WavePrecomp()),
        ("spec", [contributor], SpectrumPrecomp()),
        ("spec_base", [], SpectrumPrecomp()),
    ):
        out[key] = build_model(
            contributors, **_kw(ssp, observation=sed_observation, approx=approx)
        )
    assert out["spec"]._approx.get("spectrum_precomp"), "the spectrum table must engage"
    return out


class TestSedSurfaces:
    """The spectrum and the photometry carry the same line, on every path."""

    @staticmethod
    def _integral(model, base, wave_obs):
        return _line_integral(
            wave_obs,
            np.asarray(model.predict_spectrum({})) - np.asarray(base.predict_spectrum({})),
        )

    def test_exact_spectrum_integrates_to_the_line_flux(self, sed_models, sed_observation):
        wave_obs = np.asarray(sed_observation.spectroscopy.wave_obs)
        integral = self._integral(sed_models["exact"], sed_models["base"], wave_obs)
        np.testing.assert_allclose(integral, _flux_h2(), rtol=1e-3)

    def test_spectrum_table_integrates_to_the_line_flux(self, sed_models, sed_observation):
        wave_obs = np.asarray(sed_observation.spectroscopy.wave_obs)
        integral = self._integral(sed_models["spec"], sed_models["spec_base"], wave_obs)
        np.testing.assert_allclose(integral, _flux_h2(), rtol=1e-3)

    def test_line_flux_is_the_same_on_every_path(self, sed_models):
        flux = {
            key: float(sed_models[key].predict_line_fluxes({}, target_wavelengths=[H2_S1_AA])[0])
            for key in ("exact", "wave", "spec")
        }
        assert flux["wave"] == flux["exact"] == flux["spec"]

    def test_band_photometry_integrates_the_line_through_the_filter(self, sed_models):
        gain = {
            key: np.asarray(sed_models[key].predict_photometry({}))[0]
            - np.asarray(sed_models["base"].predict_photometry({}))[0]
            for key in ("exact", "wave")
        }
        assert gain["exact"] > 0.0
        np.testing.assert_allclose(gain["wave"], gain["exact"], rtol=1e-3)
        # The band that does not see the line moves by the LUT's own error only.
        other = np.asarray(sed_models["exact"].predict_photometry({}))[1]
        assert other == np.asarray(sed_models["base"].predict_photometry({}))[1]


class TestBatched:
    """The batched spectrum forward carries the contributor's line, instrument-only."""

    def test_batched_spectrum_matches_the_model(self, ssp):
        from tengri.forward.batched_spectrum import predict_batched_observables
        from tengri.observation.banded import gaussian_resolution_bands
        from tengri.observation.batched import GalaxySpectrum, build_spectro_batches

        wave = np.linspace(17.4e4, 20.0e4, 200)
        bm = gaussian_resolution_bands(jnp.asarray(wave), 300.0, 41)
        spectroscopy = Spectroscopy(
            wave_obs=jnp.asarray(wave), resample="conserving", resolution_matrix=bm
        )
        kw = dict(
            ssp_data=ssp,
            observation=Observation(spectroscopy=spectroscopy),
            sfh={"type": "delayed", "all_params": Fixed(DEFAULT)},
            neb={"type": "none"},
            redshift=Uniform(0.0, 0.5),
        )
        template = build_model([make_contributor()], **kw)
        spec, batch, _ = build_spectro_batches(
            [GalaxySpectrum(wave=wave, flux=np.ones(200), ivar=np.ones(200), resolution=bm, z=Z)],
            model=template,
        )[0]
        params = dict(template.spec.sample(jax.random.PRNGKey(0)))
        out = predict_batched_observables(template, params, batch.galaxy(0), spec)["spec_fnu"]
        reference = template.predict_spectrum({**params, "redshift": Z})
        np.testing.assert_allclose(np.asarray(out), np.asarray(reference), rtol=1e-10)
        without = build_model([], **kw).predict_spectrum({**params, "redshift": Z})
        np.testing.assert_allclose(
            _line_integral(wave, np.asarray(out) - np.asarray(without)), _flux_h2(), rtol=1e-3
        )


class TestFloat32:
    """Pure float32 carries the line as a log10 luminosity: finite, non-zero, in range."""

    def test_values_and_gradients(self, ssp):
        def run():
            model = build_model(
                [make_contributor()],
                **{**_kw(ssp), "redshift": Uniform(0.05, 0.2)},
            )
            targets = [H2_S1_AA, HALPHA]

            def flux(z):
                return model.predict_line_fluxes({"redshift": z}, targets)

            value = flux(jnp.asarray(Z))
            slope = jax.jacfwd(flux)(jnp.asarray(Z))
            return value, slope

        jax.clear_caches()
        gc.collect()
        with jax.enable_x64(True):
            value64, slope64 = run()
        with jax.enable_x64(False):
            value32, slope32 = run()
        assert value32.dtype == jnp.float32 and value64.dtype == jnp.float64
        for array in (value32, slope32):
            assert np.all(np.isfinite(np.asarray(array)))
            assert np.all(np.asarray(array) != 0.0)
        np.testing.assert_allclose(np.asarray(value32), np.asarray(value64), rtol=3e-3)
        # float32 against float64: 1.1e-5 in value and slope (measured).
        np.testing.assert_allclose(np.asarray(slope32), np.asarray(slope64), rtol=1e-4)


class TestFit:
    """A line-flux fit reaches the contributor line through the fit's own objective."""

    def test_line_flux_objective_value_and_gradient(self, ssp):
        from tengri import Fitter
        from tengri.observation import LineFluxData

        lines = LineFluxData(
            names=("H2_S1", "Halpha"),
            fluxes=jnp.array([_flux_h2(), 1e-15]),
            errors=jnp.array([0.1 * _flux_h2(), 1e-16]),
            wavelengths=jnp.array([H2_S1_AA, 6564.61]),
        )
        obs = Observation(
            photometry=Photometry.from_names(["sdss_g", "sdss_r", "sdss_i"]), line_fluxes=lines
        )
        model = build_model([make_contributor()], **_kw(ssp, free=True, observation=obs))
        flux = jnp.full((3,), 1e-28)
        from tengri.inference.context import InferenceContext

        ctx = InferenceContext.from_target(Fitter(model, flux, 0.1 * flux, approx=None))
        x0 = ctx.initial_params(jax.random.PRNGKey(1))
        value, grad = jax.jit(jax.value_and_grad(ctx.neg_log_posterior_fn))(x0, ctx.data_args)
        assert np.isfinite(float(value)) and float(value) != 0.0
        g = np.concatenate([np.ravel(np.asarray(leaf)) for leaf in jax.tree.leaves(grad)])
        assert np.all(np.isfinite(g)) and np.any(g != 0.0)

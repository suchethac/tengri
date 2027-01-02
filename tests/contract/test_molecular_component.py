# SPDX-License-Identifier: BSD-3-Clause
"""The ``molecular`` group and the H2 component (#4000, ADR-0025).

The WavePrecomp path is tested in ``test_molecular_precompute.py``.

The H2 lines reach ``predict_line_fluxes``, the spectrum and the fit objective through the
joined line list, behind the silicate screen of the component and not the stellar one.
``SpectrumPrecomp`` is supported on the spectrum path (#4000 B2b) and ``FeaturePrecomp``
on the line path when it tabulates lines (#4000 B2c).
"""

from __future__ import annotations

from importlib.resources import as_file, files

import h5py
import jax
import jax.numpy as jnp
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
    Spectroscopy,
    SpectrumPrecomp,
    Uniform,
    WavePrecomp,
    load_ssp,
    parse_groups,
)
from tengri.components.molecular import (
    H2_K_RATIO,
    H2SEDComponent,
    build_static,
    load_line_data,
    silicate_log_transmission,
)
from tengri.config.exceptions import ConfigError
from tengri.cosmology import luminosity_distance
from tengri.inference.context import InferenceContext
from tengri.observation import LineFluxData
from tengri.observation.line_list import _NAME_TO_WAVELENGTH

pytestmark = pytest.mark.contract

Z = 0.1
C_AA = 2.99792458e18
HALPHA = _NAME_TO_WAVELENGTH["Halpha"]
H2_NAMES = tuple(f"H2_S{i}" for i in range(8))
H2_WAVES = [_NAME_TO_WAVELENGTH[n] for n in H2_NAMES]
S1 = H2_WAVES[1]

#: Values of the H2 parameters used by the checks below: log mass [log10 Msun], slope,
#: log density [log10 cm^-3], log n(H)/n(H2), OPR fraction, silicate tau at 9.7 um.
_MOL = {
    "mol_h2_log_mass": 8.0,
    "mol_h2_slope": 4.0,
    "mol_h2_log_density": 5.0,
    "mol_h2_log_h_ratio": -1.0,
    "mol_h2_opr_frac": 0.5,
    "mol_h2_tau_si": 1.0,
}
_DUST = {"dust_tau_bc": 1.2, "dust_tau_diff": 0.6}
_PARAMS = {**_DUST, "neb_logU": -2.5, **_MOL}
_NEBULAR_PARAMS = {**_DUST, "neb_logU": -2.5}
_H2_BLOCK = {"type": "powerlaw", "all_params": FREE}


@pytest.fixture(scope="module")
def ssp():
    return load_ssp("fsps_prsc_miles_chabrier")


@pytest.fixture(scope="module")
def sed_observation():
    wave_obs = np.linspace(18.3e4, 19.2e4, 1800)
    return Observation(
        photometry=Photometry.from_names(["miri_f1800w", "sdss_r"]),
        spectroscopy=Spectroscopy(wave_obs=wave_obs, resample="conserving"),
    )


def _kw(ssp, observation, **extra):
    """A dusty Cue model with free dust depths and ionization parameter."""
    return dict(
        ssp_data=ssp,
        observation=observation,
        sfh={
            "type": "delayed",
            "all_params": Fixed(DEFAULT),
            "tau_gyr": 1.0,
            "log_total_mass": 10.0,
        },
        dust_attenuation={
            "type": "two_component",
            "law": "power_law",
            "all_params": Fixed(DEFAULT),
            "tau_bc": Uniform(0.0, 4.0),
            "tau_diff": Uniform(0.0, 4.0),
        },
        neb={
            "type": "cue",
            "ionizing_combine": "per_age",
            "all_params": Fixed(DEFAULT),
            "logU": Uniform(-3.5, -1.5),
        },
        redshift=Fixed(Z),
        **extra,
    )


@pytest.fixture(scope="module")
def plain(ssp, sed_observation):
    return SEDModel.build(**_kw(ssp, sed_observation))


@pytest.fixture(scope="module")
def h2(ssp, sed_observation):
    return SEDModel.build(**_kw(ssp, sed_observation, molecular={"h2": _H2_BLOCK}))


def _flux_of(log_lum):
    """Observed flux [erg/s/cm^2] of a line of ``log10(L / [erg/s])`` at the model redshift."""
    return 10.0**log_lum / (4.0 * np.pi * float(luminosity_distance(Z)) ** 2)


def _published(model, params):
    return model.predict(params)._ensure_state().derived


def _line_integral(wave_obs, fnu_difference):
    """Integral of F_nu over the line, ``-int F_nu dnu`` on the increasing wavelength grid."""
    return -np.trapezoid(fnu_difference, C_AA / wave_obs)


class TestGrammar:
    def test_no_group_and_none_block_are_the_same_model(self, ssp, sed_observation, plain):
        off = SEDModel.build(**_kw(ssp, sed_observation, molecular={"h2": {"type": "none"}}))
        for model in (plain, off):
            names = [c.name for c in model._build_component_chain()]
            assert "molecular" not in names
        params = {**_DUST, "neb_logU": -2.5}
        assert np.array_equal(
            np.asarray(plain.predict_spectrum(params)), np.asarray(off.predict_spectrum(params))
        )
        assert np.array_equal(
            np.asarray(plain.predict_photometry(params)),
            np.asarray(off.predict_photometry(params)),
        )

    def test_flat_type_raises_and_shows_the_sub_block(self):
        with pytest.raises(ValueError, match=r"molecular=\{'h2': \{'type': 'powerlaw'"):
            parse_groups(
                redshift=Fixed(Z),
                molecular={"type": "powerlaw"},
                sfh={"type": ["dpl", "field"], "all_params": FREE},
            )

    def test_a_group_without_a_tracer_block_raises(self):
        with pytest.raises(ValueError, match=r"molecular=\{'h2'"):
            parse_groups(
                redshift=Fixed(Z),
                molecular={"all_params": Fixed(DEFAULT)},
                sfh={"type": ["dpl", "field"], "all_params": FREE},
            )

    @pytest.mark.parametrize(
        ("block", "valid"),
        [
            ({"type": "bogus"}, ("powerlaw", "none")),
            ({"type": "powerlaw", "rates": "bogus"}, ("wan2018", "flower_roueff1998")),
            ({"type": "powerlaw", "geometry": "bogus"}, ("screen", "mixed")),
        ],
    )
    def test_unknown_names_raise_naming_the_valid_ones(self, block, valid):
        with pytest.raises(ValueError) as error:
            parse_groups(
                redshift=Fixed(Z),
                molecular={"h2": block},
                sfh={"type": ["dpl", "field"], "all_params": FREE},
            )
        for name in valid:
            assert name in str(error.value)

    def test_the_level_count_is_not_a_grammar_key(self):
        with pytest.raises(ValueError, match=r"Unknown key 'k' in group 'molecular\.h2'"):
            parse_groups(
                redshift=Fixed(Z),
                molecular={"h2": {"type": "powerlaw", "k": 8}},
                sfh={"type": ["dpl", "field"], "all_params": FREE},
            )

    def test_every_parameter_is_free_unless_the_block_says_otherwise(self):
        def free(block):
            spec = parse_groups(
                redshift=Fixed(Z),
                molecular={"h2": block},
                sfh={"type": ["dpl", "field"], "all_params": FREE},
            )
            return {n for n in spec.free_params if n.startswith("mol_h2_")}

        assert free({"type": "powerlaw"}) == set(_MOL)
        assert free({"type": "powerlaw", "all_params": Fixed(DEFAULT)}) == set()
        assert free({"type": "powerlaw", "tau_si": Fixed(0.0)}) == set(_MOL) - {"mol_h2_tau_si"}

    def test_round_trip_keeps_free_parameters_and_structure(self):
        block = {
            **_H2_BLOCK,
            "t_low": 150.0,
            "t_eq": 900.0,
            "t_high": 1800.0,
            "geometry": "mixed",
            "rates": "flower_roueff1998",
            "tau_si": Uniform(0.0, 3.0),
        }
        spec = parse_groups(
            redshift=Fixed(Z),
            molecular={"h2": block},
            sfh={"type": ["dpl", "field"], "all_params": FREE},
        )
        again = parse_groups(**spec.to_groups())
        assert set(again.free_params) == set(spec.free_params)
        assert {n for n in spec.free_params if n.startswith("mol_h2_")} == set(_MOL)
        for attr in (
            "molecular_h2",
            "h2_t_low",
            "h2_t_eq",
            "h2_t_high",
            "h2_geometry",
            "h2_rates",
        ):
            assert getattr(again, attr) == getattr(spec, attr), attr
        assert again.get_distribution("mol_h2_tau_si") == spec.get_distribution("mol_h2_tau_si")
        assert spec.h2_geometry == "mixed" and spec.h2_t_eq == 900.0

    def test_the_chain_places_the_component_after_dust_and_before_igm(self, ssp, sed_observation):
        model = SEDModel.build(
            **_kw(ssp, sed_observation, molecular={"h2": _H2_BLOCK}, igm={"type": "inoue"})
        )
        names = [c.name for c in model._build_component_chain()]
        assert names.index("dust") < names.index("molecular") < names.index("igm")


class TestLines:
    def test_every_line_flux_is_luminosity_over_four_pi_dl2_with_cue_and_halpha(self, h2, plain):
        derived = _published(h2, _PARAMS)
        log_lums = np.asarray(derived["log_line_lums_molecular_attenuated"])
        targets = [*H2_WAVES, HALPHA]
        flux = np.asarray(h2.predict_line_fluxes(_PARAMS, target_wavelengths=targets))
        np.testing.assert_allclose(flux[1], _flux_of(log_lums[1]), rtol=1e-10)
        np.testing.assert_allclose(flux[:8], _flux_of(log_lums), rtol=1e-10)
        nebular = np.asarray(
            plain.predict_line_fluxes(_NEBULAR_PARAMS, target_wavelengths=[HALPHA])
        )
        assert np.array_equal(flux[8:], nebular), "Halpha must stay a nebular line"

    def test_the_h2_lines_are_in_the_joined_catalog_after_the_nebular_ones(self, h2, plain):
        joined = h2.predict_line_fluxes(_PARAMS)
        nebular = plain.predict_line_fluxes(_NEBULAR_PARAMS)
        assert joined.shape[0] == nebular.shape[0] + 8
        assert np.array_equal(np.asarray(joined[:-8]), np.asarray(nebular))

    def test_stellar_dust_depth_leaves_the_h2_lines_alone(self, h2):
        flux = {
            tau: np.asarray(
                h2.predict_line_fluxes(
                    {**_PARAMS, "dust_tau_bc": tau, "dust_tau_diff": tau}, [*H2_WAVES, HALPHA]
                )
            )
            for tau in (0.0, 3.0)
        }
        assert np.array_equal(flux[0.0][:8], flux[3.0][:8])
        assert flux[3.0][8] < 0.5 * flux[0.0][8], "the nebular line must feel the dust"

    def test_s3_in_the_silicate_feature_follows_a_screen_of_the_published_curve(self, h2):
        # Independent of silicate.py: k(lambda)/k(9.7 um) of the Gordon et al. (2023) Milky
        # Way curve (dust_extinction 1.7, G23(Rv=3.1)) at H2 S(3), 9.6649 um, is 0.9928314
        # (computed 2026-12-20). A screen of tau(9.7) = 2 transmits exp(-2 k) of S(3).
        k_s3 = 0.9928314
        flux = {
            tau: np.asarray(
                h2.predict_line_fluxes(
                    {**_PARAMS, "mol_h2_tau_si": tau}, target_wavelengths=H2_WAVES
                )
            )[3]
            for tau in (0.0, 2.0)
        }
        np.testing.assert_allclose(flux[2.0] / flux[0.0], np.exp(-2.0 * k_s3), rtol=1e-6)

    def test_silicate_depth_changes_the_lines_by_the_transmission(self, h2):
        flux = {
            tau: np.asarray(
                h2.predict_line_fluxes(
                    {**_PARAMS, "mol_h2_tau_si": tau}, target_wavelengths=H2_WAVES
                )
            )
            for tau in (0.0, 2.0)
        }
        transmission = np.asarray(silicate_log_transmission(2.0, H2_K_RATIO, "screen"))
        assert np.all(transmission < 0.0)
        np.testing.assert_allclose(flux[2.0] / flux[0.0], 10.0**transmission, rtol=1e-12)

    def test_redden_false_gives_the_intrinsic_lines(self, h2):
        derived = _published(h2, _PARAMS)
        intrinsic = h2.predict_line_fluxes(_PARAMS, H2_WAVES, redden=False)
        np.testing.assert_allclose(
            np.asarray(intrinsic),
            _flux_of(np.asarray(derived["log_line_lums_molecular"])),
            rtol=1e-10,
        )

    def test_the_spectrum_integrates_over_s1_to_the_s1_flux(self, h2, plain, sed_observation):
        wave_obs = np.asarray(sed_observation.spectroscopy.wave_obs)
        for tau_dust in (0.0, 3.0):
            dust = {"dust_tau_bc": tau_dust, "dust_tau_diff": tau_dust}
            with_lines = np.asarray(h2.predict_spectrum({**dust, "neb_logU": -2.5, **_MOL}))
            without = np.asarray(plain.predict_spectrum({**dust, "neb_logU": -2.5}))
            integral = _line_integral(wave_obs, with_lines - without)
            expected = float(h2.predict_line_fluxes({**dust, "neb_logU": -2.5, **_MOL}, [S1])[0])
            np.testing.assert_allclose(integral, expected, rtol=1e-3, err_msg=f"tau={tau_dust}")

    def test_a_single_screen_leaves_the_h2_light_alone(self, ssp, sed_observation):
        """A single screen reddens the whole ``sed_intrinsic`` it is applied to."""
        kw = _kw(ssp, sed_observation)
        kw["dust_attenuation"] = {
            "type": "single_component",
            "law": "power_law",
            "all_params": Fixed(DEFAULT),
            "tau_v": Uniform(0.0, 4.0),
        }
        base = SEDModel.build(**kw)
        with_h2 = SEDModel.build(**kw, molecular={"h2": _H2_BLOCK})
        wave_obs = np.asarray(sed_observation.spectroscopy.wave_obs)
        for tau_v in (0.0, 3.0):
            params = {"dust_tau_v": tau_v, "neb_logU": -2.5}
            difference = np.asarray(with_h2.predict_spectrum({**params, **_MOL})) - np.asarray(
                base.predict_spectrum(params)
            )
            expected = float(with_h2.predict_line_fluxes({**params, **_MOL}, [S1])[0])
            np.testing.assert_allclose(
                _line_integral(wave_obs, difference), expected, rtol=1e-3, err_msg=f"tau_v={tau_v}"
            )

    def test_published_keys_and_the_shared_line_contributor_sed(self, h2):
        derived = _published(h2, _PARAMS)
        assert derived["sed_line_contrib"] is not None
        assert np.array_equal(
            np.asarray(derived["sed_line_contrib"]), np.asarray(derived["sed_molecular"])
        )
        np.testing.assert_allclose(
            float(derived["log_warm_h2_mass"]), _MOL["mol_h2_log_mass"], rtol=1e-12
        )
        total = np.log10(np.sum(10.0 ** np.asarray(derived["log_line_lums_molecular_attenuated"])))
        np.testing.assert_allclose(float(derived["L_H2"]), total, rtol=1e-12)

    def test_the_decomposition_carries_the_h2_light_that_the_total_gained(self, h2, plain):
        comp = h2.predict(_PARAMS).sed.components
        without = plain.predict(_NEBULAR_PARAMS).sed.components
        h2_sed = np.asarray(comp["sed_molecular"])
        assert h2_sed.max() > 0.0
        assert not np.any(np.asarray(without["sed_molecular"]))
        gained = np.asarray(comp["sed_total"]) - np.asarray(without["sed_total"])
        np.testing.assert_allclose(
            gained, h2_sed, rtol=0, atol=1e-9 * float(np.max(np.asarray(comp["sed_total"])))
        )


class TestLineWidth:
    """``predict`` renders each line with the ``eline_`` width it is given.

    The keys are passed to a bare component here; that a built model's observation
    supplies them through ``slice_params`` is not exercised.
    """

    @staticmethod
    def _peak(p):
        component = H2SEDComponent()
        component.precompute()
        wave = jnp.linspace(S1 - 700.0, S1 + 700.0, 2801)
        p = {**{k.removeprefix("mol_h2_"): v for k, v in _MOL.items()}, **p}
        sed, _ = component.predict(p, jnp.zeros_like(wave), wave)
        return float(jnp.max(sed))

    def test_peak_scales_inversely_with_the_declared_width(self):
        default = self._peak({})
        explicit = self._peak({"eline_sigma_kms": 100.0, "eline_delta_v_kms": 0.0})
        wide = self._peak({"eline_sigma_kms": 300.0})
        np.testing.assert_allclose(default, explicit, rtol=1e-12)
        # Measured 4.6e-6: the 0.5 A grid resolves a 57 A sigma well.
        np.testing.assert_allclose(wide, default / 3.0, rtol=1e-4)


def _equilibrium_opr(temperature):
    """Z_ortho / Z_para at ``temperature`` [K] from the level file's own table."""
    with as_file(files("tengri.data.h2_levels") / "h2_levels.h5") as path, h5py.File(path) as f:
        g = f["g"][()].astype(float)
        energy = f["E_K"][()].astype(float)
    # The level file is indexed by J = 0..15: para levels are the even J, ortho the odd J.
    para, ortho = np.arange(0, 16, 2), np.arange(1, 16, 2)
    z = lambda levels: np.sum(g[levels] * np.exp(-energy[levels] / temperature), axis=-1)  # noqa: E731
    return z(ortho) / z(para)


class TestOrthoParaRatio:
    @staticmethod
    def _expected(slope, opr_frac):
        einstein_a, wave_um = load_line_data()
        s = build_static(einstein_a, wave_um)
        t = np.exp(np.asarray(s.lnT))
        warm = t < 1000.0
        weight = np.exp(np.asarray(s.lnw) + (1.0 - slope) * np.asarray(s.lnT))[warm]
        opr = np.array([_equilibrium_opr(x) for x in t[warm]])
        return opr_frac * np.sum(weight * opr) / np.sum(weight), opr

    def test_the_published_value_is_the_weighted_equilibrium_ratio_of_the_warm_gas(self, h2):
        for opr_frac in (1.0, 0.5):
            params = {**_PARAMS, "mol_h2_opr_frac": opr_frac}
            expected, opr = self._expected(_MOL["mol_h2_slope"], opr_frac)
            assert 1.0 < opr.min() < opr.max() < 3.0, "ortho over para, rising to 3 with T"
            np.testing.assert_allclose(
                float(_published(h2, params)["h2_opr"]), expected, rtol=1e-10
            )

    def test_it_scales_with_the_opr_fraction(self, h2):
        full = float(_published(h2, {**_PARAMS, "mol_h2_opr_frac": 1.0})["h2_opr"])
        half = float(_published(h2, {**_PARAMS, "mol_h2_opr_frac": 0.5})["h2_opr"])
        np.testing.assert_allclose(half, 0.5 * full, rtol=1e-12)


class TestExactPathOnly:
    def test_feature_precomp_builds_with_line_targets(self, ssp, sed_observation):
        """FeaturePrecomp is supported when it tabulates lines (#4000 B2c): the nebular
        lines go on the per-Q_H grid and the H2 lines join at the call."""
        approx = FeaturePrecomp(lines=[HALPHA])
        model = SEDModel.build(
            **_kw(ssp, sed_observation, molecular={"h2": _H2_BLOCK}, approx=approx)
        )
        assert model.approx.feature_precomp

    def test_feature_precomp_with_no_line_targets_still_refuses(self, ssp, sed_observation):
        """A FeaturePrecomp that tabulates nothing for this model's line channel is
        refused, not silently attached (#4000 B2c)."""
        with pytest.raises(ConfigError, match="only when it tabulates emission lines"):
            SEDModel.build(
                **_kw(ssp, sed_observation, molecular={"h2": _H2_BLOCK}, approx=FeaturePrecomp())
            )

    def test_spectrum_precomp_no_longer_raises(self, ssp, sed_observation):
        """SpectrumPrecomp is supported (#4000 B2b): the lattice table carries the H2 lines."""
        SEDModel.build(
            **_kw(ssp, sed_observation, molecular={"h2": _H2_BLOCK}, approx=SpectrumPrecomp())
        )

    def test_wave_precomp_no_longer_raises(self, ssp, sed_observation):
        """WavePrecomp is supported (#4000 B2a): the band tables carry the H2 lines."""
        SEDModel.build(
            **_kw(ssp, sed_observation, molecular={"h2": _H2_BLOCK}, approx=WavePrecomp())
        )

    def test_the_fitter_auto_policy_resolves_to_the_exact_path(self, ssp):
        observation = Observation(photometry=Photometry.from_names(["sdss_g", "sdss_r"]))
        model = SEDModel.build(**_kw(ssp, observation, molecular={"h2": _H2_BLOCK}))
        flux = jnp.full((2,), 1e-28)
        resolved = Fitter(model, flux, 0.1 * flux).model
        assert not resolved.approx_configs
        assert not (resolved.approx.wave_precomp or resolved.approx.spectrum_precomp)


class TestLevelFile:
    def test_a_mismatched_wavelength_fails_the_build(self, monkeypatch):
        from tengri.components.molecular import h2_model

        wrong = np.array(h2_model._line_waves_aa()) * (1.0 + 1e-3)
        monkeypatch.setattr(h2_model, "_line_waves_aa", lambda: wrong)
        with pytest.raises(ConfigError, match="H2_S0"):
            H2SEDComponent().load()

    def test_the_level_file_agrees_with_the_shared_line_list(self):
        component = H2SEDComponent()
        np.testing.assert_allclose(component.line_catalog_waves(), H2_WAVES, rtol=1e-5)
        assert component.load() is not None

    def test_a_component_that_was_never_built_refuses_to_predict(self):
        with pytest.raises(ConfigError, match="not built"):
            H2SEDComponent().line_catalog_log_lums(_MOL)


class TestFit:
    def test_line_flux_objective_value_and_gradient_in_every_h2_parameter(self, ssp):
        names = ["H2_S1", "H2_S3", "H2_S5", "H2_S7", "Halpha"]
        waves = [_NAME_TO_WAVELENGTH[n] for n in names]
        guess = [_flux_of(40.3), _flux_of(40.3), _flux_of(40.0), _flux_of(39.8), 1e-15]
        lines = LineFluxData(
            names=tuple(names),
            fluxes=jnp.array(guess),
            errors=jnp.array([0.1 * f for f in guess]),
            wavelengths=jnp.array(waves),
        )
        obs = Observation(
            photometry=Photometry.from_names(["sdss_g", "sdss_r", "sdss_i"]), line_fluxes=lines
        )
        model = SEDModel.build(**_kw(ssp, obs, molecular={"h2": _H2_BLOCK}))
        flux = jnp.full((3,), 1e-28)
        ctx = InferenceContext.from_target(Fitter(model, flux, 0.1 * flux, approx=None))
        x0 = ctx.initial_params(jax.random.PRNGKey(1))
        value, grad = jax.jit(jax.value_and_grad(ctx.neg_log_posterior_fn))(x0, ctx.data_args)
        assert np.isfinite(float(value)) and float(value) != 0.0
        for name in _MOL:
            g = np.asarray(grad[name])
            assert np.all(np.isfinite(g)) and np.all(g != 0.0), name


class TestFloat32:
    """No erg/s-scale linear intermediate: a 1e9 Msun warm-H2 mass works in float32."""

    @staticmethod
    def _run(dtype):
        component = H2SEDComponent()
        component.precompute()
        wave = jnp.geomspace(5.0e4, 3.0e5, 4000).astype(dtype)
        base = {k.removeprefix("mol_h2_"): v for k, v in _MOL.items()}
        base["log_mass"] = 9.0  # lines of ~1e41-1e43 erg/s, above float32's 3.4e38

        def outputs(tau_si, slope):
            p = {k: jnp.asarray(v, dtype) for k, v in base.items()}
            p.update(tau_si=tau_si, slope=slope)
            sed, pub = component.predict(p, jnp.zeros_like(wave), wave)
            return pub["L_H2"], sed

        def l_h2(tau_si, slope):
            return outputs(tau_si, slope)[0]

        tau, slope = jnp.asarray(base["tau_si"], dtype), jnp.asarray(base["slope"], dtype)
        l_value, sed = outputs(tau, slope)
        grads = jax.grad(l_h2, argnums=(0, 1))(tau, slope)
        return float(l_value), np.asarray(sed, dtype=np.float64), [float(g) for g in grads]

    def test_float32_is_finite_and_matches_float64(self):
        with jax.enable_x64(False):
            l32, sed32, g32 = self._run(jnp.float32)
        l64, sed64, g64 = self._run(jnp.float64)
        assert np.isfinite(l32) and np.all(np.isfinite(sed32))
        assert all(np.isfinite(g) and g != 0.0 for g in g32), g32
        np.testing.assert_allclose(l32, l64, rtol=1e-6)
        peak = sed64.max()
        # Measured 7.2e-4 of the peak: float32 rounding of the wavelength grid moves the
        # steep wings of the narrow lines; L_H2 agrees to 6e-8, the gradients to 2e-6.
        np.testing.assert_allclose(sed32, sed64, rtol=0, atol=2e-3 * peak)
        np.testing.assert_allclose(g32, g64, rtol=1e-4)

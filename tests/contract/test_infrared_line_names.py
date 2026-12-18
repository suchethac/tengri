# SPDX-License-Identifier: BSD-3-Clause
"""Infrared line names, the shared name lookup, and the relative match tolerance (#3998).

Every expected value is written out here from the published frequencies and
wavelengths, not read back from the code under test. The ``DIGESTS`` were recorded
from the code before the infrared names were added.
"""

from __future__ import annotations

import hashlib
import types

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri import Fixed, SEDModel, recipes
from tengri.observation import (
    LineFluxData,
    LineList,
    LineRatioData,
    line_flux_data as lfd_module,
    line_ratio_data as lrd_module,
)

pytestmark = pytest.mark.contract

C_M_S = 299792458.0

# H2 pure rotational lines, Roueff et al. 2019 (A&A 630, A58) Table 2 [um].
H2_UM = {
    "H2_S0": 28.218843793,
    "H2_S1": 17.034845756,
    "H2_S2": 12.278611991,
    "H2_S3": 9.664910918,
    "H2_S4": 8.025041036,
    "H2_S5": 6.909508549,
    "H2_S6": 6.108563840,
    "H2_S7": 5.511183259,
}
# CO rotational ladder, CDMS entry 28503 [GHz]; atoms, Leiden LAMDA [GHz].
FREQ_GHZ = {
    "CO_1_0": 115.2712018,
    "CO_2_1": 230.5380000,
    "CO_3_2": 345.7959899,
    "CO_4_3": 461.0407682,
    "CO_5_4": 576.2679305,
    "CO_6_5": 691.4730763,
    "CO_7_6": 806.6518060,
    "CO_8_7": 921.7997000,
    "CO_9_8": 1036.9123930,
    "CO_10_9": 1151.9854520,
    "CO_11_10": 1267.0144860,
    "CO_12_11": 1381.9951050,
    "CO_13_12": 1496.9229090,
    "CI_609": 492.160651,
    "CI_370": 809.34197,
    "CII_158": 1900.5369,
    "OI_145": 2060.06909,
    "OI_63": 4744.77749,
    "NII_205": 1461.1338,
    "NII_122": 2459.374,
    "OIII_88": 3393.01,
    "OIII_52": 5785.88,
}
EXPECTED_AA = {
    **{name: um * 1.0e4 for name, um in H2_UM.items()},
    **{name: C_M_S / (ghz * 1.0e9) * 1.0e10 for name, ghz in FREQ_GHZ.items()},
}
IR_NAMES = sorted(EXPECTED_AA)

# sha256 of repr(LineList.cache_key()), recorded before the infrared names existed.
DIGESTS = {
    "default_optical": "c5f1a7725c29f68d931aa5ccc33eb8082710a6ed4933230e8705348d3dfb6bb9",
    "default_uv": "07417ec83d4f6090441fc3fc58b057e6f082da4cc8a0add16431ad932fe9bde6",
    "default_13": "f42125165f5aa06027ce2ba94bb93f174c89ffbf27694052a7b179bd809d9dcb",
    "from_names": "895b654d4f0b181ab14c9a2e1ca49e46565bba413233444ba9b567ed9769f601",
}
FROM_NAMES_OPTICAL = [
    "Halpha",
    "Hbeta",
    "OIII_5007",
    "OIII_4959",
    "NII_6584",
    "NII_6548",
    "SII_6717",
    "Lya",
    "MgII_2796",
    "MgII_2803",
]


def _digest(line_list):
    return hashlib.sha256(repr(line_list.cache_key()).encode()).hexdigest()


def _tolerance(wavelength):
    return max(5.0, 1.0e-4 * wavelength)


class TestNames:
    def test_wavelength_is_c_over_frequency(self):
        data = LineFluxData.from_dict({n: (1e-17, 1e-18) for n in IR_NAMES})
        for name, wave in zip(data.names, np.asarray(data.wavelengths), strict=True):
            if name in H2_UM:
                np.testing.assert_allclose(wave, H2_UM[name] * 1.0e4, rtol=1e-12)
            else:
                nu_hz = FREQ_GHZ[name] * 1.0e9
                np.testing.assert_allclose(nu_hz * wave * 1.0e-10, C_M_S, rtol=1e-7)

    def test_names_round_trip_through_every_constructor(self):
        flux = LineFluxData.from_dict({n: (1e-17, 1e-18) for n in IR_NAMES})
        listed = LineList.from_names(IR_NAMES)
        by_name = dict(zip(listed.names, np.asarray(listed.wavelengths), strict=True))
        for name, wave in zip(flux.names, np.asarray(flux.wavelengths), strict=True):
            np.testing.assert_allclose(wave, EXPECTED_AA[name], rtol=1e-12)
            np.testing.assert_allclose(by_name[name], EXPECTED_AA[name], rtol=1e-12)
        assert sorted(listed.names) == IR_NAMES
        assert list(np.asarray(listed.wavelengths)) == sorted(np.asarray(listed.wavelengths))
        pairs = list(zip(IR_NAMES, IR_NAMES[1:] + IR_NAMES[:1], strict=True))
        ratios = LineRatioData.from_dict({p: (1.0, 0.1) for p in pairs})
        for (num, den), wn, wd in zip(
            pairs,
            np.asarray(ratios.numerator_waves),
            np.asarray(ratios.denominator_waves),
            strict=True,
        ):
            np.testing.assert_allclose(wn, EXPECTED_AA[num], rtol=1e-12)
            np.testing.assert_allclose(wd, EXPECTED_AA[den], rtol=1e-12)

    def test_default_infrared_is_every_new_name(self):
        listed = LineList.default_infrared()
        assert sorted(listed.names) == IR_NAMES
        assert list(np.asarray(listed.wavelengths)) == sorted(np.asarray(listed.wavelengths))

    def test_the_three_name_lookups_are_one_object(self):
        assert lfd_module._NAME_TO_WAVELENGTH is lrd_module._NAME_TO_WAVELENGTH

    def test_no_two_infrared_names_share_a_match_window(self):
        for i, a in enumerate(IR_NAMES):
            for b in IR_NAMES[i + 1 :]:
                gap = abs(EXPECTED_AA[a] - EXPECTED_AA[b])
                assert gap > max(_tolerance(EXPECTED_AA[a]), _tolerance(EXPECTED_AA[b])), (a, b)

    @pytest.mark.parametrize(
        "constructor",
        [
            lambda bad: LineFluxData.from_dict({bad: (1.0, 0.1)}),
            lambda bad: LineRatioData.from_dict({(bad, "Halpha"): (1.0, 0.1)}),
            lambda bad: LineList.from_names([bad]),
            lambda bad: LineFluxData.from_jy_km_s({bad: (1.0, 0.1)}, 0.0),
        ],
        ids=["from_dict", "ratio", "from_names", "from_jy_km_s"],
    )
    def test_unknown_name_raises_and_suggests(self, constructor):
        with pytest.raises(ValueError, match="Unknown line name") as err:
            constructor("CO_1_O")
        assert "CO_1_0" in str(err.value)
        assert len(str(err.value)) < 300


class TestOpticalDefaultsUnchanged:
    @pytest.mark.parametrize(
        ("label", "build"),
        [
            ("default_optical", LineList.default_optical),
            ("default_uv", LineList.default_uv),
            ("default_13", LineList.default_13),
            ("from_names", lambda: LineList.from_names(FROM_NAMES_OPTICAL)),
        ],
    )
    def test_cache_key_digest(self, label, build):
        assert _digest(build()) == DIGESTS[label]


class TestUnitConstructors:
    def test_one_jy_km_s_of_co_1_0_at_z0(self):
        data = LineFluxData.from_jy_km_s({"CO_1_0": (1.0, 0.1)}, 0.0)
        np.testing.assert_allclose(float(data.fluxes[0]), 3.845e-18, rtol=1e-3)
        np.testing.assert_allclose(float(data.errors[0]), 3.845e-19, rtol=1e-3)

    def test_flux_follows_the_observed_frequency(self):
        z = 2.0
        data = LineFluxData.from_jy_km_s({"CII_158": (2.5, 0.5, "upper")}, z)
        nu_obs = FREQ_GHZ["CII_158"] * 1.0e9 / (1.0 + z)
        np.testing.assert_allclose(
            float(data.fluxes[0]), 1e-23 * 2.5 * nu_obs / 299792.458, rtol=1e-12
        )
        assert bool(data.is_upper_limit[0])

    def test_k_km_s_pc2_round_trip(self):
        z, d_l, lprime = 0.5, 2800.0, 4.0e9
        data = LineFluxData.from_k_km_s_pc2({"CO_3_2": (lprime, 0.4e9)}, z, d_l)
        nu_obs_ghz = FREQ_GHZ["CO_3_2"] / (1.0 + z)
        s_dv = lprime * nu_obs_ghz**2 * (1.0 + z) ** 3 / (3.25e7 * d_l**2)
        flux = 1e-23 * s_dv * nu_obs_ghz * 1.0e9 / 299792.458
        np.testing.assert_allclose(float(data.fluxes[0]), flux, rtol=1e-12)
        back = float(data.fluxes[0]) * 299792.458 / (1e-23 * nu_obs_ghz * 1.0e9)
        back = 3.25e7 * back * nu_obs_ghz**-2 * d_l**2 * (1.0 + z) ** -3
        np.testing.assert_allclose(back, lprime, rtol=1e-12)
        np.testing.assert_allclose(float(data.errors[0]) / float(data.fluxes[0]), 0.1, rtol=1e-12)

    def test_k_km_s_pc2_needs_a_positive_distance(self):
        with pytest.raises(ValueError, match="luminosity_distance_mpc"):
            LineFluxData.from_k_km_s_pc2({"CO_1_0": (1e9, 1e8)}, 0.0, 0.0)

    def test_flux_near_1e_minus_18_survives_float32(self):
        with jax.enable_x64(False):
            data = LineFluxData.from_jy_km_s({"CO_1_0": (1.0, 0.1)}, 0.0)
            plain = LineFluxData.from_dict({"CO_1_0": (3.845e-18, 3.845e-19)})
            assert data.fluxes.dtype == plain.fluxes.dtype == jnp.float32
            assert bool(jnp.isfinite(data.fluxes[0])) and float(data.fluxes[0]) > 0.0
            np.testing.assert_allclose(float(data.fluxes[0]), 3.845e-18, rtol=1e-3)


# ── match tolerance: max(tolerance_aa, 1e-4 * wavelength) at both sites ──────

_CATALOG = np.array([4862.68, 6564.61, 1.576e6])
_SIGMA = np.array([0.01, 0.02, 0.03])


class _Backend:
    def published_line_wavelengths(self, *, cloudyfsps_only):
        return _CATALOG

    def published_line_model_sigma(self, *, cloudyfsps_only):
        return _SIGMA


def _sigma_frac(targets, **kwargs):
    stub = types.SimpleNamespace(
        _nebular_backend=_Backend(), spec=types.SimpleNamespace(cue_full_catalog=True)
    )
    return SEDModel.line_model_sigma_frac(stub, np.asarray(targets), **kwargs)


class TestSigmaSiteTolerance:
    def test_optical_target_six_angstrom_off_still_raises(self):
        with pytest.raises(ValueError, match=r"tolerance_aa=5\.0"):
            _sigma_frac([6564.61 + 6.0])

    def test_optical_target_inside_five_angstrom_matches(self):
        np.testing.assert_array_equal(_sigma_frac([6564.61 + 4.0]), [0.02])

    def test_158_micron_target_100_angstrom_off_matches(self):
        np.testing.assert_array_equal(_sigma_frac([1.576e6 + 100.0]), [0.03])

    def test_158_micron_target_400_angstrom_off_raises_with_the_applied_tolerance(self):
        with pytest.raises(ValueError, match=r"tolerance_aa=5\.0") as err:
            _sigma_frac([1.576e6 + 400.0])
        assert "tol=157.640 Aa" in str(err.value)

    def test_none_disables_the_check(self):
        np.testing.assert_array_equal(_sigma_frac([1.0e9], tolerance_aa=None), [0.03])


@pytest.fixture(scope="module")
def cue_model(synthetic_ssp_wide):
    recipe = dict(recipes.star_forming_photometry(), redshift=Fixed(0.1))
    recipe["igm"] = {"type": "inoue14"}
    recipe["dust_attenuation"] = {"type": "none"}
    recipe["dust_emission"] = {"type": "none"}
    model = SEDModel.build(ssp_data=synthetic_ssp_wide, observation=None, **recipe)
    params = model.spec.sample(jax.random.PRNGKey(24))
    return model, params, model.predict_state(params)


class TestPredictSiteTolerance:
    def _predict(self, cue_model, targets, **kwargs):
        model, params, state = cue_model
        return model.predict_line_fluxes(
            params, target_wavelengths=np.asarray(targets), state=state, **kwargs
        )

    def test_optical_target_six_angstrom_off_still_raises(self, cue_model):
        with pytest.raises(ValueError, match=r"tolerance_aa=5\.0"):
            self._predict(cue_model, [6564.61 + 6.0])

    def test_optical_target_inside_five_angstrom_matches(self, cue_model):
        assert bool(jnp.all(jnp.isfinite(self._predict(cue_model, [6564.61 + 4.0]))))

    def test_none_disables_the_check(self, cue_model):
        assert self._predict(cue_model, [6564.61 + 400.0], tolerance_aa=None).shape == (1,)

    def test_158_micron_window_is_relative(self, cue_model, monkeypatch):
        catalog = np.append(np.asarray(cue_model[2].derived["line_waves"]), 1.576e6)
        monkeypatch.setattr(
            "tengri.forward.properties._published_line_wavelengths_static",
            lambda model, backend: catalog,
        )
        assert self._predict(cue_model, [1.576e6 + 100.0]).shape == (1,)
        with pytest.raises(ValueError, match=r"tolerance_aa=5\.0") as err:
            self._predict(cue_model, [1.576e6 + 400.0])
        assert "tol=157.640 Aa" in str(err.value)

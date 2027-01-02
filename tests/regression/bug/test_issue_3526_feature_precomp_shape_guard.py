# SPDX-License-Identifier: BSD-3-Clause
"""#3526: FeaturePrecomp refuses a history whose ionizing shape departs from its stand-in.

The per-Q_H line table is built on one constant-SFR stand-in history. Reconstruction
multiplies nion(actual SFH) by that table, so it assumes the per-photon line
luminosity does not depend on the SFH. It does on the MIST C3K default: old
post-AGB populations harden the ionizing spectrum, and a quickly faded history's
[OIII] came out 3.2x too low, silently.

The guard is a build-time probe that needs no history: it measures the per-photon
lines for the stand-in and for an old-only population (ages > 1 Gyr) at the grid's
corners, and refuses when they differ by more than the tolerance. An explicit
``FeaturePrecomp`` raises :class:`NebularShapeDriftError`. The ``approx="auto"``
policy catches exactly that error, warns with the line and ratio, and falls back to
the exact line path (``WavePrecomp`` alone); photometry is not touched.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from tengri import FREE

pytestmark = [pytest.mark.regression_bug]

_N_T = 40
_T = np.linspace(0.0, 12.5, _N_T)


def _history(tau=2.0):
    sfr = (_T / tau) * np.exp(-_T / tau)
    sfr = sfr * (40.0 / sfr.max())
    cum = np.cumsum(sfr)
    cum /= cum[-1]
    return sfr, np.clip(-2.6 + 2.7 * cum, -2.1, 0.4)


@pytest.fixture(scope="module")
def phot_and_line_obs():
    import jax.numpy as jnp

    from tengri.observation import Observation
    from tengri.observation.line_list import LineList
    from tengri.observation.photometry_config import Photometry

    try:
        from tengri.observation.line_flux_data import LineFluxData
    except ImportError:  # pragma: no cover - layout drift
        from tengri.observation.data import LineFluxData

    wanted = ["Hbeta", "OIII_5007", "Halpha", "NII_6584"]
    cat = LineList.default_optical()
    waves = jnp.asarray([float(w) for n, w in zip(cat.names, cat.wavelengths) if n in wanted])
    names = tuple(n for n in cat.names if n in wanted)
    f = jnp.ones(len(names)) * 1e-16
    obs = Observation(
        photometry=Photometry.from_names(["sdss_g", "sdss_r", "sdss_i"]),
        line_fluxes=LineFluxData(names=names, fluxes=f, errors=f * 0.1, wavelengths=waves),
    )
    return obs, waves


def _build(ssp, obs, *, approx, sfh=None):
    """Cue pinned to composite: the shape-sensitive table these guards exist for.

    The per-age table reads the SFH per age and never refuses a tabulated history, so
    the composite pin keeps the refusal under test (see the per-age test in #1718).
    """
    from tengri import DEFAULT, SEDModel
    from tengri.parameters.priors import Fixed, Uniform

    kwargs = {"sfh": {"type": ["dpl", "field"], "all_params": FREE} if sfh is None else sfh}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return SEDModel.build(
            ssp,
            observation=obs,
            met={"type": "delta", "logzsol": Uniform(-2.0, 0.4)},
            neb={
                "type": "cue",
                "ionizing_combine": "composite",
                "all_params": Fixed(DEFAULT),
                "logU": Uniform(-4.0, -1.0),
                "logZ_gas": Uniform(-1.5, 0.3),
            },
            dust_attenuation={
                "law": "power_law",
                "type": "two_component",
                "all_params": Fixed(DEFAULT),
            },
            redshift=Fixed(0.1),
            approx=approx,
            **kwargs,
        )


def _tabulated_params(tau):
    import jax.numpy as jnp

    sfr, _ = _history(tau)
    return {
        "neb_logU": jnp.asarray(-2.5),
        "neb_logZ_gas": jnp.asarray(-0.2),
        "met_logzsol": jnp.asarray(-0.3),
        "sfh_t_gyr": jnp.asarray(_T),
        "sfh_sfr": jnp.asarray(sfr),
    }


# ── MIST C3K default: the guard refuses ─────────────────────────────


def test_explicit_feature_precomp_raises_on_the_mist_default(phot_and_line_obs):
    """Explicit FeaturePrecomp on a tabulated SFH, shape-sensitive grid: refused at build.

    The message must name the line, the measured ratio, the cause and the fix, so the
    refusal reads as a measurement and not as caution.
    """
    import tengri
    from tengri import FeaturePrecomp, WavePrecomp
    from tengri.components.nebular.nebular_grid_precompute import NebularShapeDriftError

    obs, _ = phot_and_line_obs
    with pytest.raises(NebularShapeDriftError) as exc:
        _build(
            tengri.load_ssp("mist_c3k_hr_chabrier_wNE"),
            obs,
            approx=(WavePrecomp(), FeaturePrecomp()),
            sfh={"type": "table"},
        )
    message = str(exc.value)
    assert "#3526" in message
    assert "constant-SFR stand-in" in message
    assert "use the exact Cue path" in message
    assert exc.value.departure > 0.05
    assert exc.value.ratio > 1.5
    assert exc.value.line


def test_the_refusal_is_a_value_error_so_existing_handlers_still_catch_it(phot_and_line_obs):
    """A subclass of ValueError: the #1718 refusal's contract, unchanged for callers."""
    from tengri.components.nebular.nebular_grid_precompute import NebularShapeDriftError

    assert issubclass(NebularShapeDriftError, ValueError)


# ── Padova: the same history builds, agrees within 1%, and does not warn ──


def test_padova_tabulated_history_is_refused_without_shape_warning(phot_and_line_obs):
    import tengri
    from tengri import FeaturePrecomp, WavePrecomp
    from tengri.components.nebular.nebular_grid_precompute import NebularShapeDriftError
    from tengri.config.exceptions import PrecomputeRefusal

    obs, _ = phot_and_line_obs
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        with pytest.raises(PrecomputeRefusal) as exc:
            _build(
                tengri.load_ssp("fsps_prsc_miles_chabrier"),
                obs,
                approx=(WavePrecomp(), FeaturePrecomp()),
                sfh={"type": "table"},
            )
    assert not isinstance(exc.value, NebularShapeDriftError)
    assert not [w for w in seen if "#3526" in str(w.message)]


# ── the default SFH is free: the twin probe refuses it on the MIST default ──


def test_the_default_free_sfh_is_refused_with_feature_precomp_on_the_mist_default(
    phot_and_line_obs,
):
    """The default SFH carries free parameters, so its history is probed on a twin.

    The probe was previously skipped for a parametric SFH and the default build passed
    silently. The twin probe closes that gap: on the MIST default the free default SFH
    refuses explicit FeaturePrecomp, as the tabulated history does.
    """
    import tengri
    from tengri import FeaturePrecomp, WavePrecomp
    from tengri.components.nebular.nebular_grid_precompute import NebularShapeDriftError

    obs, _ = phot_and_line_obs
    with pytest.raises(NebularShapeDriftError, match="#3526"):
        _build(
            tengri.load_ssp("mist_c3k_hr_chabrier_wNE"),
            obs,
            approx=(WavePrecomp(), FeaturePrecomp()),
        )


# ── approx="auto" through the fitter: fall back with a specific warning ──


def test_auto_policy_falls_back_to_the_exact_line_path_on_the_mist_default():
    """Auto keeps WavePrecomp, warns with the line, the ratio and #3526, and matches exact.

    The auto policy attaches the Cue table to a photometry-only fit (the 2026-11-06
    pair); a line-flux fit on Cue is already served exactly by ``_feature_precomp_can_pay``
    (#2377) and never reaches the shape probe. So this uses a photometry-only observation,
    the path a user gets by default. The fit must not raise.
    """
    import tengri
    from tengri import WavePrecomp
    from tengri.inference.fitter import Fitter
    from tengri.observation import Observation
    from tengri.observation.photometry_config import Photometry

    obs = Observation(photometry=Photometry.from_names(["sdss_g", "sdss_r", "sdss_i"]))
    ssp = tengri.load_ssp("mist_c3k_hr_chabrier_wNE")
    exact = _build(ssp, obs, approx=(WavePrecomp(),), sfh={"type": "table"})
    # Built with no approx=, the default a user gets: the auto policy then tries the
    # (WavePrecomp, FeaturePrecomp) pair on the photometry path (a model already carrying
    # WavePrecomp keeps its raw answer, see _photometry_grid_engages).
    auto_model = _build(ssp, obs, approx=None, sfh={"type": "table"})
    phot = np.ones(3) * 1e-16
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        fitter = Fitter(
            auto_model,
            data=phot,
            noise=phot * 0.1,
            data_type="photometry",
        )
    shape = [w for w in seen if "#3526" in str(w.message)]
    assert shape, "the auto fallback must warn specifically"
    text = str(shape[0].message)
    assert "Line " in text and "x the stand-in" in text, "name the line and the ratio"
    assert not fitter.model.approx.feature_precomp, "auto must not keep the table"

    waves = np.asarray([5006.8, 6562.8, 6583.5, 4861.3])
    p = _tabulated_params(0.5)
    a = np.asarray(exact.predict_line_fluxes(p, target_wavelengths=waves))
    b = np.asarray(fitter.model.predict_line_fluxes(p, target_wavelengths=waves))
    np.testing.assert_allclose(b, a, rtol=1e-6)


# ── parametric SFH: the probe runs on a tabulated twin (#3526, second half) ──


def _free_delayed():
    from tengri import FREE

    return {"type": "delayed", "all_params": FREE}


def test_free_delayed_sfh_with_explicit_feature_precomp_raises_on_the_mist_default(
    phot_and_line_obs,
):
    """A free SFH's history is unknown at build: its shape is probed on a tabulated twin.

    The twin shares the SSP, nebular and observation, so the MIST default's shape drift
    is refused for a parametric free SFH exactly as for a tabulated one.
    """
    import tengri
    from tengri import FeaturePrecomp, WavePrecomp
    from tengri.components.nebular.nebular_grid_precompute import NebularShapeDriftError

    obs, _ = phot_and_line_obs
    with pytest.raises(NebularShapeDriftError, match="#3526"):
        _build(
            tengri.load_ssp("mist_c3k_hr_chabrier_wNE"),
            obs,
            approx=(WavePrecomp(), FeaturePrecomp()),
            sfh=_free_delayed(),
        )


def test_free_delayed_sfh_auto_falls_back_with_the_warning_on_the_mist_default(
    phot_and_line_obs,
):
    """Auto keeps the exact line path for a free SFH on the MIST default, and says so."""
    import tengri
    from tengri.inference.fitter import Fitter
    from tengri.observation import Observation
    from tengri.observation.photometry_config import Photometry

    obs = Observation(photometry=Photometry.from_names(["sdss_g", "sdss_r", "sdss_i"]))
    ssp = tengri.load_ssp("mist_c3k_hr_chabrier_wNE")
    auto_model = _build(ssp, obs, approx=None, sfh=_free_delayed())
    phot = np.ones(3) * 1e-16
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        fitter = Fitter(auto_model, data=phot, noise=phot * 0.1, data_type="photometry")
    shape = [w for w in seen if "#3526" in str(w.message)]
    assert shape, "the auto fallback must warn specifically for a free SFH"
    assert "Line " in str(shape[0].message)
    assert not fitter.model.approx.feature_precomp


def test_fixed_constant_sfh_builds_with_feature_precomp_on_the_mist_default(phot_and_line_obs):
    """A fixed parametric SFH is built on its own history, so there is no drift to refuse."""
    import tengri
    from tengri import DEFAULT, FeaturePrecomp, WavePrecomp
    from tengri.parameters.priors import Fixed

    obs, _ = phot_and_line_obs
    _build(
        tengri.load_ssp("mist_c3k_hr_chabrier_wNE"),
        obs,
        approx=(WavePrecomp(), FeaturePrecomp()),
        sfh={"type": "const", "all_params": Fixed(DEFAULT)},
    )


def test_free_delayed_sfh_is_refused_without_shape_warning_on_padova(phot_and_line_obs):
    """An unrepresented free shape is refused even on Padova."""
    import tengri
    from tengri import FeaturePrecomp, WavePrecomp
    from tengri.components.nebular.nebular_grid_precompute import NebularShapeDriftError
    from tengri.config.exceptions import PrecomputeRefusal

    obs, _ = phot_and_line_obs
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        with pytest.raises(PrecomputeRefusal) as exc:
            _build(
                tengri.load_ssp("fsps_prsc_miles_chabrier"),
                obs,
                approx=(WavePrecomp(), FeaturePrecomp()),
                sfh=_free_delayed(),
            )
    assert not isinstance(exc.value, NebularShapeDriftError)
    assert not [w for w in seen if "#3526" in str(w.message)]


def test_fixed_shape_delayed_sfh_builds_and_agrees_with_exact_on_padova(phot_and_line_obs):
    """A fixed delayed shape retains the sub-1% Padova line-flux guarantee."""
    import jax

    import tengri
    from tengri import DEFAULT, FeaturePrecomp, WavePrecomp
    from tengri.parameters.priors import Fixed

    obs, waves = phot_and_line_obs
    ssp = tengri.load_ssp("fsps_prsc_miles_chabrier")
    sfh = {"type": "delayed", "all_params": Fixed(DEFAULT)}
    exact = _build(ssp, obs, approx=(WavePrecomp(),), sfh=sfh)
    lut = _build(ssp, obs, approx=(WavePrecomp(), FeaturePrecomp()), sfh=sfh)
    params = exact.spec.sample(jax.random.PRNGKey(0))
    a = np.asarray(exact.predict_line_fluxes(params, target_wavelengths=waves))
    b = np.asarray(lut.predict_line_fluxes(params, target_wavelengths=waves))
    assert np.isfinite(b).all()
    assert np.max(np.abs(b / a - 1)) < 0.01


def test_a_free_amplitude_only_sfh_builds_with_feature_precomp_on_the_mist_default(
    phot_and_line_obs,
):
    """A free log_total_mass with a fixed tau has a fixed shape, so it is not probed.

    Every parametric family renormalizes its SFR to 10**log_total_mass, and the per-Q_H
    lines divide Q_H out, so the amplitude cannot move them. Only a free shape parameter
    (tau, the SFH's own shape) needs the twin probe.
    """
    import tengri
    from tengri import DEFAULT, FeaturePrecomp, WavePrecomp
    from tengri.parameters.priors import Fixed, Uniform

    obs, _ = phot_and_line_obs
    _build(
        tengri.load_ssp("mist_c3k_hr_chabrier_wNE"),
        obs,
        approx=(WavePrecomp(), FeaturePrecomp()),
        sfh={
            "type": "delayed",
            "all_params": Fixed(DEFAULT),
            "log_total_mass": Uniform(9.0, 11.0),
            "tau_gyr": 1.0,
            "age_gyr": 5.0,
        },
    )


def test_per_age_cue_builds_its_table_on_a_tabulated_sfh(phot_and_line_obs):
    """Per-age Cue reads the SFH per age, so a tabulated history builds its table.

    One axis left (neb_logU): met and logZ_gas are fixed, so the build is small.
    """
    import tengri
    from tengri import DEFAULT, FeaturePrecomp, SEDModel, WavePrecomp
    from tengri.parameters.priors import Fixed, Uniform

    obs, _ = phot_and_line_obs
    model = SEDModel.build(
        tengri.load_ssp("fsps_prsc_miles_chabrier"),
        observation=obs,
        sfh={"type": "table"},
        met={"type": "delta", "logzsol": Fixed(-0.3)},
        neb={
            "type": "cue",
            "ionizing_combine": "per_age",
            "all_params": Fixed(DEFAULT),
            "logU": Uniform(-4.0, -1.0),
            "logZ_gas": Fixed(-0.2),
        },
        dust_attenuation={
            "law": "power_law",
            "type": "two_component",
            "all_params": Fixed(DEFAULT),
        },
        redshift=Fixed(0.1),
        approx=(WavePrecomp(), FeaturePrecomp()),
    )
    assert model.approx.feature_precomp

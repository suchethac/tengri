# SPDX-License-Identifier: BSD-3-Clause
"""#3526: the default Cue line table (per_age) follows the SFH; the composite table refuses.

The composite per-Q_H line table is built on one constant-SFR stand-in, so it assumes the
per-photon line luminosity does not depend on the SFH. On MIST C3K that fails (the post-AGB
populations of a quenched history harden the ionizing spectrum), and
``test_issue_3526_feature_precomp_shape_guard.py`` pins the loud refusal of that table.
Since #3573 the Cue default is ``ionizing_combine='per_age'``, whose table keeps each SSP
age's per-photon channels and reads the history's own weights, so the assumption is not made.

Measured 2026-12-21 on main 7ce8ed95d (MIST C3K hr, z = 0.1, tabulated delayed-tau SFHs,
``FeaturePrecomp`` over exact lines, ratio table / exact):

* [OIII] 5007: 0.9917 at tau = 0.5 Gyr, 0.9951 at tau = 2 and 6 Gyr;
* [NII] 6584: 0.9948, 0.9990, 0.9990; Hbeta and Halpha within 0.06 %.

The composite table, on the same history, is refused at build (3.16x on [OIII] before the guard).
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

pytestmark = [pytest.mark.regression_bug, pytest.mark.slow]

_T = np.linspace(0.0, 12.5, 40)
_BAR = 0.01


def _history(tau):
    sfr = (_T / tau) * np.exp(-_T / tau)
    return sfr * (40.0 / sfr.max())


@pytest.fixture(scope="module")
def obs_and_waves():
    import jax.numpy as jnp

    from tengri.observation import Observation
    from tengri.observation.line_flux_data import LineFluxData
    from tengri.observation.line_list import LineList
    from tengri.observation.photometry_config import Photometry

    wanted = ["Hbeta", "OIII_5007", "Halpha", "NII_6584"]
    cat = LineList.default_optical()
    waves = jnp.asarray([float(w) for n, w in zip(cat.names, cat.wavelengths) if n in wanted])
    names = tuple(n for n in cat.names if n in wanted)
    flux = jnp.ones(len(names)) * 1e-16
    obs = Observation(
        photometry=Photometry.from_names(["sdss_g", "sdss_r", "sdss_i"]),
        line_fluxes=LineFluxData(names=names, fluxes=flux, errors=flux * 0.1, wavelengths=waves),
    )
    return obs, waves, names


def _build(obs, approx, combine):
    import tengri
    from tengri import DEFAULT, SEDModel
    from tengri.parameters.priors import Fixed, Uniform

    neb = {
        "type": "cue",
        "ionizing_combine": "per_age",
        "all_params": Fixed(DEFAULT),
        "logU": Uniform(-4.0, -1.0),
        "logZ_gas": Uniform(-1.5, 0.3),
    }
    if combine is not None:
        neb["ionizing_combine"] = combine
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return SEDModel.build(
            tengri.load_ssp("mist_c3k_hr_chabrier_wNE"),
            observation=obs,
            sfh={"type": "table"},
            met={"type": "delta", "logzsol": Uniform(-2.0, 0.4)},
            neb=neb,
            dust_attenuation={
                "law": "power_law",
                "type": "two_component",
                "all_params": Fixed(DEFAULT),
            },
            redshift=Fixed(0.1),
            approx=approx,
        )


def test_the_default_line_table_follows_the_sfh_within_one_percent(obs_and_waves):
    """Default (per_age) FeaturePrecomp vs exact lines: four lines within 1 % at tau 0.5, 2, 6."""
    import jax.numpy as jnp

    from tengri import FeaturePrecomp, WavePrecomp

    obs, waves, names = obs_and_waves
    exact = _build(obs, (WavePrecomp(),), None)
    lut = _build(obs, (WavePrecomp(), FeaturePrecomp()), None)
    assert lut._nebular_backend.ionizing_combine == "per_age"
    for tau in (0.5, 2.0, 6.0):
        p = {
            "neb_logU": jnp.asarray(-2.5),
            "neb_logZ_gas": jnp.asarray(-0.2),
            "met_logzsol": jnp.asarray(-0.3),
            "sfh_t_gyr": jnp.asarray(_T),
            "sfh_sfr": jnp.asarray(_history(tau)),
        }
        a = np.asarray(exact.predict_line_fluxes(p, target_wavelengths=waves))
        b = np.asarray(lut.predict_line_fluxes(p, target_wavelengths=waves))
        err = np.abs(b / a - 1.0)
        assert float(err.max()) < _BAR, f"tau {tau}: {dict(zip(names, err.round(4)))}"
        assert float(np.abs(b).min()) > 0.0


def test_the_composite_table_is_still_refused_on_the_same_history(obs_and_waves):
    """The stand-in table stays refused: the per_age pass above is not a loosened guard."""
    from tengri import FeaturePrecomp, WavePrecomp
    from tengri.components.nebular.nebular_grid_precompute import NebularShapeDriftError

    obs, _, _ = obs_and_waves
    with pytest.raises(NebularShapeDriftError, match="#3526"):
        _build(obs, (WavePrecomp(), FeaturePrecomp()), "composite")

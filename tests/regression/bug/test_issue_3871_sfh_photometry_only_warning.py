#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
"""An SFH family that photometry alone cannot constrain warns once per build (#3871).

The shape of tsnorm, lnorm and continuity is weakly constrained by broadband photometry
alone: in the default-budget sweep the NUTS chains did not reach R-hat below 1.01 with
at most 1% divergences. The advisory needs a free shape parameter and photometry only
(not tested with a spectrum). The model still builds, so the advisory warns and never
refuses. Other families stay silent.
"""

from __future__ import annotations

import warnings

import jax.numpy as jnp
import numpy as np
import pytest

import tengri
from tengri import DEFAULT, FREE, SEDModel
from tengri.components.stellar.sps.dsps_wrapper import SSPData
from tengri.config.exceptions import SFHWeaklyConstrainedWarning
from tengri.observation import LineFluxData, LineRatioData
from tengri.observation.spectral_indices import STANDARD_INDICES, SpectralIndexData
from tengri.parameters import Fixed
from tengri.utils.physics_constants import LOG10_ZSUN

pytestmark = pytest.mark.regression_bug


@pytest.fixture(scope="module")
def ssp():
    """3 Z x 20 ages x 300 wavelengths, as in the explicit-prior contract."""
    n_met, n_age, n_wave = 3, 20, 300
    wave = jnp.linspace(3000.0, 10000.0, n_wave)
    ages = jnp.linspace(-1.0, 1.14, n_age)
    flux = (
        jnp.abs(jnp.sin(jnp.arange(n_met * n_age * n_wave, dtype=float))).reshape(
            n_met, n_age, n_wave
        )
        * 1e-3
        + 1e-3
    )
    return SSPData(
        ssp_wave=wave,
        ssp_flux=flux,
        ssp_lg_age_gyr=ages,
        ssp_lgmet=jnp.array([-1.5, -0.5, 0.0]) + LOG10_ZSUN,
    )


def _photometry():
    return tengri.Photometry.from_names(["sdss_g", "sdss_r"])


def _photometry_only():
    return tengri.Observation(photometry=_photometry())


def _spectrum(rest_lo=3500.0, rest_hi=9000.0, resolution=2000.0, z=0.05):
    wave_obs = jnp.asarray(np.linspace(rest_lo, rest_hi, 400) * (1.0 + z))
    return tengri.Spectroscopy(wave_obs=wave_obs, resolution=resolution)


def _shape_param(sfh_type):
    """The first shape parameter (not the mass) the registry declares for ``sfh_type``."""
    from tengri.components.stellar.sfh.registry import SFH_REGISTRY

    return next(
        p
        for p in SFH_REGISTRY[sfh_type].params
        if not p.endswith(
            ("log_total_mass", "peak_lbt_gyr")
        )  # the Gyr timing is a Fixed-only alias
    )


def _model(ssp, observation, sfh_type, *, free=()):
    """Build with every SFH parameter Fixed except the names in ``free`` (full names)."""
    sfh = {"type": sfh_type, "all_params": Fixed(DEFAULT), "log_total_mass": Fixed(10.0)}
    sfh.update({name: FREE for name in free})
    return SEDModel.build(
        ssp_data=ssp,
        observation=observation,
        sfh=sfh,
        met={"type": "delta", "logzsol": Fixed(-0.3)},
        redshift=Fixed(0.05),
        neb={"type": "ssp"},
    )


def _sfh_warnings(build):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        build()
    return [str(w.message) for w in caught if issubclass(w.category, SFHWeaklyConstrainedWarning)]


@pytest.mark.parametrize("sfh_type", ["tsnorm", "lnorm", "continuity"])
def test_free_shape_on_photometry_only_warns_once_and_names_the_family(ssp, sfh_type):
    msgs = _sfh_warnings(
        lambda: _model(ssp, _photometry_only(), sfh_type, free=[_shape_param(sfh_type)])
    )
    assert len(msgs) == 1, msgs
    assert "photometry" in msgs[0]
    assert sfh_type in msgs[0]
    assert "#3871" in msgs[0]
    assert "not tested with a spectrum" in msgs[0]


@pytest.mark.parametrize("sfh_type", ["tsnorm", "lnorm", "continuity"])
def test_fixed_shape_does_not_warn(ssp, sfh_type):
    msgs = _sfh_warnings(lambda: _model(ssp, _photometry_only(), sfh_type))
    assert msgs == []


@pytest.mark.parametrize("sfh_type", ["tsnorm", "lnorm", "continuity"])
def test_only_the_mass_free_does_not_warn(ssp, sfh_type):
    from tengri.components.stellar.sfh.registry import SFH_REGISTRY

    mass = next(p for p in SFH_REGISTRY[sfh_type].params if p.endswith("log_total_mass"))
    msgs = _sfh_warnings(lambda: _model(ssp, _photometry_only(), sfh_type, free=[mass]))
    assert msgs == []


@pytest.mark.parametrize("sfh_type", ["tsnorm", "lnorm", "continuity"])
def test_photometry_and_spectrum_does_not_warn(ssp, sfh_type):
    obs = tengri.Observation(photometry=_photometry(), spectroscopy=_spectrum())
    msgs = _sfh_warnings(lambda: _model(ssp, obs, sfh_type, free=[_shape_param(sfh_type)]))
    assert msgs == []


@pytest.mark.parametrize(
    "kind,extra",
    [
        pytest.param(
            "line_fluxes",
            LineFluxData(
                names=("Halpha", "Hbeta"),
                fluxes=jnp.array([1.0, 0.35]),
                errors=jnp.array([0.05, 0.02]),
                wavelengths=jnp.array([6564.61, 4862.72]),
            ),
            id="line_fluxes",
        ),
        pytest.param(
            "line_ratios",
            LineRatioData.from_dict({("Halpha", "Hbeta"): (2.86, 0.1)}),
            id="line_ratios",
        ),
        pytest.param(
            "spectral_indices",
            SpectralIndexData(
                index_defs=(STANDARD_INDICES["Dn4000"],),
                values=jnp.array([1.4]),
                errors=jnp.array([0.02]),
            ),
            id="spectral_indices",
        ),
    ],
)
def test_photometry_with_line_or_index_data_does_not_warn(ssp, kind, extra):
    """Photometry plus line fluxes, line ratios or spectral indices is not "photometry only",
    so the weakly constrained SFH advisory stays silent (#3871)."""
    obs = tengri.Observation(photometry=_photometry(), **{kind: extra})
    msgs = _sfh_warnings(lambda: _model(ssp, obs, "tsnorm", free=[_shape_param("tsnorm")]))
    assert msgs == []


@pytest.mark.parametrize("sfh_type", ["dpl", "delayed", "declining_exp"])
def test_other_families_do_not_warn(ssp, sfh_type):
    msgs = _sfh_warnings(
        lambda: _model(ssp, _photometry_only(), sfh_type, free=[_shape_param(sfh_type)])
    )
    assert msgs == []


def test_no_observation_does_not_warn(ssp):
    msgs = _sfh_warnings(lambda: _model(ssp, None, "tsnorm", free=[_shape_param("tsnorm")]))
    assert msgs == []

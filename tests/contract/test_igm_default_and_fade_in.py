# SPDX-License-Identifier: BSD-3-Clause
"""The Asada+2025 damping wing fades in below z = 6, and an IGM model must be named.

Asada et al. (2025, ApJL 983, L2) calibrate their column-density relation (Eq. 2) at
z >= 6 and switch it off below. tengri ramps the wing linearly over 5.8 < z < 6 instead.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri import DEFAULT, Fixed, Parameters, recipes
from tengri.components.igm.component import IGMSEDComponent
from tengri.components.igm.igm import (
    igm_absorption,
    igm_mean_model,
    igm_mean_transmission,
    igm_parametric_factor,
    igm_transmission,
    igm_transmission_asada25,
)
from tengri.config.exceptions import ParameterError
from tengri.parameters.groups import parse_groups
from tengri.protocols.component import ForwardState

pytestmark = pytest.mark.contract

LYA = 1215.67  # [Angstrom]
REST = np.array([1100.0, 1210.0, 1217.0, 1220.0, 1230.0, 1260.0, 1500.0])  # [Angstrom]


def _published_tau(wave_rest, z):
    """Asada+2025 Eq. 2 column density times the Miralda-Escude (1998) Eq. 1 cross-section."""
    c, a21 = 2.99792458e10, 6.265e8  # [cm/s], [1/s]
    n_hi = 10.0 ** (3.592 / (1.0 + np.exp(-1.841 * (z - 6.0))) + 18.001)
    lam = LYA * 1e-8
    nu, nu_a = c / (wave_rest * 1e-8), c / lam
    sigma = (
        (3.0 * lam**2 * a21 / (8.0 * np.pi))
        * (a21 * (nu / nu_a) ** 4)
        / (4.0 * np.pi**2 * (nu - nu_a) ** 2 + a21**2 * (nu / nu_a) ** 6 / 4.0)
    )
    return np.where(wave_rest > LYA, n_hi * sigma, 0.0)


@pytest.mark.parametrize("z", [0.0, 3.0, 5.0, 5.01, 5.5, 5.8])
def test_asada25_is_inoue14_up_to_the_start_of_the_ramp(z):
    wave = jnp.asarray(REST * (1.0 + z))
    np.testing.assert_array_equal(igm_transmission_asada25(wave, z), igm_transmission(wave, z))


@pytest.mark.parametrize(
    "z, weight", [(5.85, 0.25), (5.9, 0.5), (5.95, 0.75), (6.0, 1.0), (7.3, 1.0), (9.0, 1.0)]
)
def test_wing_has_the_published_depth_times_the_ramp(z, weight):
    wave = jnp.asarray(REST * (1.0 + z))
    ratio = np.asarray(igm_transmission_asada25(wave, z)) / np.asarray(igm_transmission(wave, z))
    red = REST > LYA
    np.testing.assert_allclose(
        -np.log(ratio[red]), weight * _published_tau(REST, z)[red], rtol=1e-3
    )
    np.testing.assert_array_equal(ratio[~red], 1.0)
    assert ratio[REST == 1220.0] < 1.0 - 1e-3


@pytest.mark.parametrize("z", [5.0, 5.8, 5.9, 6.0, 7.3])
def test_redshift_gradient_is_finite_and_nonzero(z):
    wave = jnp.asarray(REST * (1.0 + z))
    grad = jax.jacfwd(lambda x: igm_transmission_asada25(wave, x))(z)
    assert np.all(np.isfinite(grad))
    # Below the ramp nothing at a fixed observed wavelength depends on the source redshift.
    assert np.any(grad != 0.0) or z < 5.8


def test_supplied_column_density_acts_from_z5_without_the_ramp():
    """The logistic relation has one depth law on both sides of the published ramp."""
    knobs = {"cgm_z_mid": 7.0, "cgm_dz": 0.5, "cgm_log_nhi": 21.0}

    def tau(z):
        wave = jnp.asarray([1220.0 * (1.0 + z)])
        on = igm_transmission(wave, z, add_cgm=True, **knobs)
        return float(-np.log(on / igm_transmission(wave, z))[0])

    def logistic(z):
        return 1.0 / (1.0 + np.exp(-(z - 7.0) / 0.5))

    assert tau(5.0) == 0.0
    for z in (5.5, 5.9):
        assert tau(z) > 0.0
        np.testing.assert_allclose(tau(z) / tau(8.0), logistic(z) / logistic(8.0), rtol=1e-6)


_SFH = {"type": "dpl", "all_params": Fixed(DEFAULT)}
_WAVE = np.array([1100.0 * 8.0])


@pytest.mark.parametrize(
    "call",
    [
        lambda: parse_groups(sfh=_SFH, igm={"all_params": Fixed(DEFAULT)}, redshift=Fixed(7.0)),
        lambda: parse_groups(sfh=_SFH, igm={"patchy": True}, redshift=Fixed(7.0)),
        lambda: Parameters(redshift=Fixed(7.0), apply_igm=True, mean_sfh_type=["dpl", "field"]),
        lambda: igm_absorption(_WAVE, 7.0),
        lambda: igm_mean_transmission(_WAVE, 7.0),
        lambda: igm_parametric_factor(_WAVE, 7.0),
        lambda: IGMSEDComponent().apply(
            ForwardState(wave=_WAVE / 8.0, sed_observed=np.ones(1)),
            {"redshift": 7.0},
        ),
    ],
    ids=["group", "patchy_group", "flat", "absorption", "mean", "factor", "component"],
)
def test_an_unnamed_igm_model_raises_and_lists_the_models(call):
    with pytest.raises(ParameterError, match=r"asada25.*inoue14.*madau.*meiksin06"):
        call()


def test_leaving_igm_out_still_means_no_igm():
    assert not parse_groups(sfh=_SFH, redshift=Fixed(7.0)).apply_igm
    assert not Parameters(mean_sfh_type="dpl", redshift=Fixed(7.0)).apply_igm


def test_the_recipes_name_their_igm_model():
    for recipe in ("star_forming_photometry", "high_z", "photoz", "stochastic_sfh_jwst"):
        assert getattr(recipes, recipe)()["igm"]["type"] == "asada25"


@pytest.mark.parametrize("name", ["inoue", "inoue14"])
def test_a_named_inoue_model_keeps_inoue(name):
    spec = parse_groups(
        sfh={"type": "dpl", "all_params": Fixed(DEFAULT)},
        igm={"type": name, "all_params": Fixed(DEFAULT)},
        redshift=Fixed(7.0),
    )
    assert spec.igm_model == "inoue"


def test_patchy_sits_on_the_inoue_mean():
    spec = parse_groups(
        sfh={"type": "dpl", "all_params": Fixed(DEFAULT)},
        igm={"type": "inoue14", "patchy": True, "all_params": Fixed(DEFAULT)},
        redshift=Fixed(7.0),
    )
    assert spec.igm_patchy and spec.igm_model == "inoue"
    assert igm_mean_model(True, "asada25") == igm_mean_model(True, "inoue")

# SPDX-License-Identifier: BSD-3-Clause
"""A removed parameter name is refused at every entry, and the message names the new one.

Nothing translates an old name: the hint table is only read to write the message.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

import tengri
from tengri import Fixed, Observation, Parameters, Photometry, SEDModel, Uniform
from tengri.components.agn.blocks.registry import composable
from tengri.inference.posterior import Posterior
from tengri.parameters.groups import parse_groups
from tengri.parameters.translate import _RETIRED_PARAM_HINTS

pytestmark = pytest.mark.contract

REMOVED = {
    "sfh_alpha": "sfh_dpl_alpha",
    "sfh_beta": "sfh_dpl_beta",
    "sfh_tau_peak_gyr": "sfh_dpl_tau_gyr",
    "psd_sigma": "sfh_field_psd_sigma",
    "psd_tau_myr": "sfh_field_psd_tau_myr",
    "agn_polar_temperature": "agn_polar_T",
    "dust_tdust": "dust_T",
    "dust_fpah": "dust_f_pah",
    "agn_fracAGN": "agn_ir_frac",
    "agn_frac_agn": "agn_torus_frac",
    "agn_frac": "agn_lum_ratio",
}
PAIRS = sorted(REMOVED.items())

DUST = {"type": "two_component", "law": "calzetti", "tau_bc": 0.1, "tau_diff": 0.1}


def _groups(old):
    """The build groups with ``old`` written in the group that owned it."""
    if old.startswith("agn_"):
        return {"agn": {"type": "composable", old: 0.1}}
    if old.startswith("dust_"):
        return {"dust_attenuation": DUST, "dust_emission": {"type": "schreiber2018", old: 0.1}}
    return {"sfh": {"type": "dpl", old: 1.0}}


@pytest.fixture(scope="module")
def ssp():
    return tengri.load_ssp_data("data/ssp_prsc_miles_chabrier_wNE_logGasU-3.0_logGasZ0.0.h5")


@pytest.fixture(scope="module")
def model(ssp):
    obs = Observation(photometry=Photometry.from_names(["sdss_g", "sdss_r"]))
    return SEDModel.build(
        ssp_data=ssp,
        observation=obs,
        sfh={"type": "dpl", "alpha": Uniform(0.5, 3.0)},
        redshift=Fixed(0.1),
    )


def test_the_table_covers_every_removed_name():
    listed = {old for old, hint in _RETIRED_PARAM_HINTS.items() if hint.startswith("removed: ")}
    assert listed == set(REMOVED)


@pytest.mark.parametrize("old,new", PAIRS)
def test_the_replacement_is_registered_and_the_old_name_is_not(old, new):
    names = {row["name"] for row in tengri.list_parameters()}
    assert new in names
    assert old not in names


@pytest.mark.parametrize("old,new", PAIRS)
def test_build_groups_refuse(old, new):
    with pytest.raises(ValueError, match=f"'{new}'"):
        parse_groups(redshift=Fixed(0.1), **{"sfh": {"type": "dpl"}, **_groups(old)})


@pytest.mark.parametrize("old,new", PAIRS)
def test_parameters_refuse(old, new):
    with pytest.raises(ValueError, match=f"'{new}'"):
        Parameters(mean_sfh_type="dpl", **{old: 1.0})


@pytest.mark.parametrize("old,new", PAIRS)
def test_composable_refuses(old, new):
    wave = np.geomspace(1e3, 1e6, 8)
    composable(wave, agn_disc_block="multicolor")  # control: the recipe itself runs
    with pytest.raises(ValueError, match=f"'{new}'"):
        composable(wave, agn_disc_block="multicolor", **{old: 1.0})


@pytest.mark.parametrize("old,new", PAIRS)
def test_predict_refuses(model, old, new):
    with pytest.raises(ValueError, match=f"'{new}'"):
        model.predict({"sfh_dpl_alpha": 1.0, old: 1.0}).photometry()


@pytest.mark.parametrize("old,new", [("alpha", "sfh_dpl_alpha")])
@pytest.mark.parametrize("entry", ["from_dict", "from_json"])
def test_a_saved_model_file_refuses(model, ssp, entry, old, new):
    config = json.loads(model.to_json())
    assert old in config["sfh"]
    kwargs = {"ssp_data": ssp, "observation": model.observation}
    SEDModel.from_dict(config, **kwargs)  # control: the file loads as written
    stale = {**config, "sfh": {k: v for k, v in config["sfh"].items() if k != old}}
    stale["sfh"]["sfh_alpha"] = config["sfh"][old]
    with pytest.raises(ValueError, match=f"'{new}'"):
        if entry == "from_dict":
            SEDModel.from_dict(stale, **kwargs)
        else:
            SEDModel.from_json(json.dumps(stale), **kwargs)


def _save(path, name):
    Posterior(
        samples={name: np.ones(4)}, params={}, method="mcmc_nuts", wall_time_s=0.0, diagnostics={}
    ).save(path)


@pytest.mark.parametrize("old,new", PAIRS)
def test_posterior_load_refuses(tmp_path, old, new):
    path = tmp_path / "old.h5"
    _save(path, old)
    with pytest.raises(ValueError, match=f"{old}.*'{new}'"):
        Posterior.load(path)


def test_posterior_load_accepts_current_names(tmp_path):
    path = tmp_path / "new.h5"
    _save(path, "sfh_dpl_alpha")
    assert set(Posterior.load(path).samples) == {"sfh_dpl_alpha"}


@pytest.mark.parametrize("sfh_type", ["double_powerlaw", ["double_powerlaw", "field"]])
def test_the_removed_sfh_type_is_refused(sfh_type):
    with pytest.raises((KeyError, ValueError), match="'dpl'"):
        Parameters(mean_sfh_type=sfh_type)
    with pytest.raises(ValueError, match="dpl"):
        parse_groups(sfh={"type": sfh_type}, redshift=Fixed(0.1))


def test_the_field_sub_dict_keeps_its_short_keys():
    """``psd_sigma`` is the live short form inside ``field``, not the removed name."""
    spec = parse_groups(
        sfh={"type": "dpl", "field": {"psd_sigma": 0.3, "psd_tau_myr": 50.0}},
        redshift=Fixed(0.1),
    )
    fixed = spec.get_fixed_values()
    assert fixed["sfh_field_psd_sigma"] == pytest.approx(0.3)
    assert fixed["sfh_field_psd_tau_myr"] == pytest.approx(50.0)

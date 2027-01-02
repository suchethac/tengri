# SPDX-License-Identifier: BSD-3-Clause
"""Contract: the single-screen dust component republishes the reddened nebular
SED in ``state.derived["sed_nebular"]`` (#3438).

Two-component dust republishes the attenuated nebular continuum, so the
spectrum projection sends the attenuated lines to the instrument-only kernel.
The single-screen component left the key unattenuated, so the projection sent
the unreddened nebular lines through the instrument-only kernel instead of
attenuating them. The screen must move light between kernels, not create it:
the intrinsic SED equals the dust-attenuated SED.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import jax
import numpy as np
import pytest

from tengri import DEFAULT, Fixed, Observation, Photometry, SEDModel, Uniform, load_ssp_data

pytestmark = pytest.mark.contract

_BARE = "data/fsps_prsc_miles_chabrier.h5"
_DUST = {
    "type": "single_component",
    "law": "calzetti",
    "all_params": Fixed(DEFAULT),
    "tau_v": Uniform(0.0, 3.0),
}
_BANDS = ["hst_f606w", "hst_f814w"]


def _require():
    for f in (_BARE, "data/cue_weights.npz"):
        if not Path(f).is_file():
            pytest.skip(f"missing {f}")


def _model(ssp, *, dust, dust_emission=False):
    extra = (
        {"dust_emission": {"type": "dale2014", "all_params": Fixed(DEFAULT)}}
        if dust_emission
        else {}
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return SEDModel.build(
            ssp_data=ssp,
            observation=Observation(photometry=Photometry.from_names(_BANDS)),
            redshift=Fixed(1.0),
            sfh={
                "type": "dpl",
                "all_params": Fixed(DEFAULT),
                "age_frac": Uniform(0.00362663, 0.145065),
                "log_total_mass": Uniform(8, 12),
            },
            dust_attenuation=dust,
            **extra,
            neb={
                "type": "cue",
                "ionizing_combine": "per_age",
                "all_params": Fixed(DEFAULT),
                "neb_logU": Uniform(-3.5, -2.0),
            },
            approx=None,
            met={"type": "delta", "logzsol": Fixed(0.0)},
        )


@pytest.fixture(scope="module")
def ssp():
    _require()
    return load_ssp_data(_BARE)


@pytest.fixture(scope="module")
def model(ssp):
    return _model(ssp, dust=_DUST)


def test_single_screen_republishes_attenuated_nebular(model):
    """The published nebular SED is the unattenuated nebular times the screen (#3438).

    Light is moved between the stellar and nebular kernels, not created: the
    published stellar and nebular parts add up to ``sed_intrinsic``.
    """
    p = dict(model.spec.sample(jax.random.PRNGKey(0)))
    p["dust_tau_v"] = 1.0
    p["neb_logU"] = -2.5
    p0 = dict(p)
    p0["dust_tau_v"] = 0.0

    st = model.predict_state(p)
    st0 = model.predict_state(p0)

    np.testing.assert_allclose(
        np.asarray(st.derived["sed_nebular"]),
        np.asarray(st0.derived["sed_nebular"]) * np.asarray(st.derived["dust_attenuation_factor"]),
        rtol=1e-9,
    )
    assert np.max(np.asarray(st0.derived["sed_nebular"])) > 0
    np.testing.assert_allclose(
        np.asarray(st.sed_intrinsic),
        np.asarray(st.derived["sed_dust_attenuated"]) + np.asarray(st.derived["sed_nebular"]),
        rtol=1e-12,
    )

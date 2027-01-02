# SPDX-License-Identifier: BSD-3-Clause
"""The helpers that apply IGM absorption outside a model take its name from the caller."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from tengri import load_filter_set
from tengri.analysis.simulate import photometry_from_sfh, spectrum_from_sfh
from tengri.components.igm import igm_absorption
from tengri.components.stellar.sps.precompute import precompute_photometry_ztable
from tengri.config.exceptions import ParameterError
from tengri.utils.filter_convention import FilterConvention

pytestmark = pytest.mark.contract

_T = jnp.linspace(0.05, 0.7, 50)
_SFR = jnp.ones_like(_T)
_Z = 7.0
#: Observed wavelengths either side of Lyman-alpha at ``_Z`` [Angstrom].
_WAVE = jnp.linspace(1100.0, 1400.0, 300) * (1.0 + _Z)
#: A flat band just redward of Lyman-alpha at ``_Z`` [Angstrom].
_BAND = (9800.0, 9900.0)


def _photometry(ssp, **kwargs):
    return photometry_from_sfh(_T, _SFR, ssp, load_filter_set(["sdss_r"]), **kwargs)


def _spectrum(ssp, **kwargs):
    return spectrum_from_sfh(_T, _SFR, ssp, _WAVE, resample="point", **kwargs)


def _ztable(ssp, **kwargs):
    wave = jnp.linspace(*_BAND, 30)
    return precompute_photometry_ztable(
        ssp,
        [wave],
        [jnp.ones_like(wave)],
        z_grid=jnp.linspace(6.0, _Z, 3),
        apply_igm=True,
        convention=FilterConvention.BESSELL,
        **kwargs,
    )


@pytest.mark.parametrize(
    "call",
    [
        lambda ssp: _photometry(ssp, redshift=_Z),
        lambda ssp: _spectrum(ssp, redshift=_Z),
        _ztable,
    ],
    ids=["photometry_from_sfh", "spectrum_from_sfh", "precompute_photometry_ztable"],
)
def test_an_unnamed_igm_model_raises_and_lists_the_models(synthetic_ssp, call):
    with pytest.raises(ParameterError, match="asada25"):
        call(synthetic_ssp)


@pytest.mark.parametrize("call", [_photometry, _spectrum], ids=["photometry", "spectrum"])
def test_no_model_is_needed_at_redshift_zero(synthetic_ssp, call):
    call(synthetic_ssp, redshift=0.0)


def test_the_spectrum_uses_the_named_model(synthetic_ssp_wide):
    bare = np.asarray(_spectrum(synthetic_ssp_wide, redshift=_Z, apply_igm=False)["flux"])
    lit = bare > 0
    assert lit.any()
    ratio = {
        name: np.asarray(_spectrum(synthetic_ssp_wide, redshift=_Z, igm_model=name)["flux"])[lit]
        / bare[lit]
        for name in ("asada25", "inoue14")
    }
    for name, got in ratio.items():
        expected = np.asarray(igm_absorption(_WAVE, _Z, igm_model=name))[lit]
        np.testing.assert_allclose(got, expected, rtol=1e-10, atol=1e-300)
    assert np.abs(ratio["asada25"] - ratio["inoue14"]).max() > 0.1


def test_the_z_table_uses_the_named_model(synthetic_ssp):
    """A band just redward of Lyman-alpha, where only ``asada25`` has a damping wing."""
    lo, hi = _BAND
    # Pivot of a flat band; the table integrates it on 30 points, hence the 1e-3 below.
    pivot = jnp.array([np.sqrt(0.5 * (hi**2 - lo**2) / np.log(hi / lo))])
    at_z = {}
    for name in ("asada25", "inoue14"):
        table = _ztable(synthetic_ssp, igm_model=name)
        at_z[name] = float(table.igm_trans_table[-1, 0])
        expected = float(igm_absorption(pivot, _Z, igm_model=name)[0])
        assert at_z[name] == pytest.approx(expected, rel=1e-3)
    assert at_z["asada25"] < at_z["inoue14"] - 0.1

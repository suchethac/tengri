# SPDX-License-Identifier: BSD-3-Clause
"""Cue ``ionizing_combine``: how the counted stellar ages are grouped into Cue calls.

``composite`` (default) is one call on the summed ionizing spectrum. ``young_old`` splits
the counted ages at 1e7 yr (Prospector's add_cue), one call per group. ``per_age`` gives
every SSP age bin its own call, with the shape of that age's table row. All three are
served by the one ``CueBackend``; grouped line luminosities are summed over the calls.

Data-gated: needs ``data/fsps_prsc_miles_chabrier.h5`` and ``data/cue_weights.npz``.
"""

from __future__ import annotations

from functools import cache
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri import DEFAULT, Fixed
from tengri.components.nebular.cue import CueBackend
from tengri.config.exceptions import ConfigError
from tengri.parameters.groups import parse_groups
from tests._cue_lnu import cue_lnu_age_ion
from tests._old_lyc_ssp import FSPS_PRSC, ssp_with_old_lyc

_CUE_WEIGHTS = Path("data/cue_weights.npz")
_HBETA_AA = 4861.33
_YOUNG_OLD_YR = 1.0e7

pytestmark = pytest.mark.skipif(
    not (FSPS_PRSC.is_file() and _CUE_WEIGHTS.is_file()),
    reason="needs data/fsps_prsc_miles_chabrier.h5 and data/cue_weights.npz",
)


@cache
def _ssp():
    return ssp_with_old_lyc()


@cache
def _backend(mode):
    return CueBackend(str(_CUE_WEIGHTS), ssp_data=_ssp(), ionizing_combine=mode)


def _ages_yr():
    return 10.0 ** (np.asarray(_ssp().ssp_lg_age_gyr) + 9.0)


def _log_ages():
    return jnp.log10(jnp.asarray(_ages_yr()))


def _lines(mode, weights, log_z, neb_logU=None):
    w = jnp.asarray(weights)
    kwargs = {} if neb_logU is None else {"neb_logU": neb_logU}
    wav, lum = _backend(mode).predict_nebular_line_luminosities(
        ssp_weights=w,
        ssp_lnu_ion=cue_lnu_age_ion(_ssp(), w, log_z),
        ssp_log_ages_yr=_log_ages(),
        log_z=log_z,
        **kwargs,
    )
    return np.asarray(wav), np.asarray(lum)


def _bright(wav, lum_ref):
    """Mask of lines above 1% of H-beta in the reference luminosities."""
    hbeta = lum_ref[np.argmin(np.abs(wav - _HBETA_AA))]
    return lum_ref > 0.01 * hbeta


def _met_node(index):
    return float(np.asarray(_ssp().ssp_lgmet)[index])


@pytest.mark.parametrize("age_index", [0, 20])
def test_per_age_single_bin_matches_composite(age_index):
    log_z = _met_node(3)
    weights = np.zeros(_ages_yr().shape[0])
    weights[age_index] = 1.0e6
    wav, lum_c = _lines("composite", weights, log_z)
    _, lum_p = _lines("per_age", weights, log_z)
    bright = _bright(wav, lum_c)
    assert bright.sum() > 10
    np.testing.assert_allclose(lum_p[bright], lum_c[bright], rtol=1e-3)


def test_young_old_all_young_equals_composite():
    log_z = _met_node(3)
    ages = _ages_yr()
    weights = np.where(ages < _YOUNG_OLD_YR, 1.0e6, 0.0)
    wav, lum_c = _lines("composite", weights, log_z)
    _, lum_y = _lines("young_old", weights, log_z)
    bright = _bright(wav, lum_c)
    np.testing.assert_allclose(lum_y[bright], lum_c[bright], rtol=1e-6)


def test_per_age_constant_sfr_hbeta_matches_composite_within_1pct():
    log_z = _met_node(3)
    ages = _ages_yr()
    # Constant SFR: each bin's mass is its age width.
    weights = np.diff(np.concatenate([[0.0], ages]))
    wav, lum_c = _lines("composite", weights, log_z)
    _, lum_p = _lines("per_age", weights, log_z)
    i_hb = np.argmin(np.abs(wav - _HBETA_AA))
    assert abs(lum_p[i_hb] / lum_c[i_hb] - 1.0) < 0.01


@pytest.mark.parametrize("mode", ["composite", "young_old", "per_age"])
@pytest.mark.parametrize("case", ["old_only", "zeros_inside"])
def test_gradient_is_finite_for_every_mode(mode, case):
    ages = _ages_yr()
    weights = np.zeros_like(ages)
    if case == "old_only":
        # No age younger than 1e7 yr: the young_old young group is empty.
        weights[ages >= _YOUNG_OLD_YR] = 1.0e6
    else:
        weights[::3] = 1.0e6
        weights[1] = 2.0e5
    w = jnp.asarray(weights)

    def total(log_z, neb_logU):
        _, lum = _backend(mode).predict_nebular_line_luminosities(
            ssp_weights=w,
            ssp_lnu_ion=cue_lnu_age_ion(_ssp(), w, log_z),
            ssp_log_ages_yr=_log_ages(),
            log_z=log_z,
            neb_logU=neb_logU,
        )
        return jnp.sum(lum)

    grads = jax.grad(total, argnums=(0, 1))(jnp.asarray(_met_node(3)), jnp.asarray(-2.0))
    assert all(bool(jnp.isfinite(g)) for g in grads)


@pytest.mark.parametrize("mode", ["young_old", "per_age"])
def test_group_q_h_sums_to_composite_total(mode):
    log_z = _met_node(3)
    ages = _ages_yr()
    weights = np.zeros_like(ages)
    weights[::2] = 1.0e6
    w = jnp.asarray(weights)
    lnu = cue_lnu_age_ion(_ssp(), w, log_z)
    total = _backend("composite")._compute_weighted_cue_params(
        w, _log_ages(), log_z, ssp_lnu_ion=lnu
    )["gas_logqion"]
    groups = _backend(mode)._compute_weighted_cue_params(w, _log_ages(), log_z, ssp_lnu_ion=lnu)[
        "gas_logqion"
    ]
    assert groups.ndim == 1
    np.testing.assert_allclose(float(jnp.log10(jnp.sum(10.0**groups))), float(total), rtol=1e-9)


def test_default_is_per_age_and_composite_is_selectable():
    neb = {"type": "cue", "all_params": Fixed(DEFAULT)}
    spec = parse_groups(
        sfh={"type": "dpl", "all_params": Fixed(DEFAULT)}, neb=neb, redshift=Fixed(0.1)
    )
    assert spec.cue_ionizing_combine == "per_age"
    composite = parse_groups(
        sfh={"type": "dpl", "all_params": Fixed(DEFAULT)},
        neb={**neb, "ionizing_combine": "composite"},
        redshift=Fixed(0.1),
    )
    assert composite.cue_ionizing_combine == "composite"


@pytest.mark.parametrize("value", ["young", "Composite", None, 3])
def test_bad_ionizing_combine_is_refused(value):
    with pytest.raises(ConfigError, match="ionizing_combine"):
        parse_groups(
            sfh={"type": "dpl", "all_params": Fixed(DEFAULT)},
            neb={"type": "cue", "all_params": Fixed(DEFAULT), "ionizing_combine": value},
            redshift=Fixed(0.1),
        )


def test_only_cue_accepts_ionizing_combine():
    with pytest.raises(ConfigError, match="ionizing_combine"):
        parse_groups(
            sfh={"type": "dpl", "all_params": Fixed(DEFAULT)},
            neb={"type": "cloudy", "ionizing_combine": "per_age"},
            redshift=Fixed(0.1),
        )

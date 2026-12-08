# SPDX-License-Identifier: BSD-3-Clause
"""Cue ``keep_age_axis``: the build-only switch that keeps the per-age axis (#3573).

With the switch off, every output is byte-equal to the values at commit 76eff6afe, stored in
``tests/fixtures/cue_keep_age_axis_default.npz`` (captured from that commit's ``src``; its
``source_commit`` entry records the commit). With the switch on under ``per_age``, the kept
leading axis (one row per SSP age) summed at the end equals the default output, float64,
rtol 1e-12, for lines, the continuum, the nebular SED and band integrals of the SED.

Data-gated like ``test_cue_ionizing_combine.py``.
"""

from __future__ import annotations

from functools import cache
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from tengri.components.nebular._shared import (
    apply_lya_escape,
    interp_continuum_with_freefree_tail,
    render_nebular_lines,
)
from tengri.components.nebular.cue import CueBackend
from tengri.utils.sed_quantities import band_integral
from tests._cue_lnu import cue_population_kwargs
from tests._old_lyc_ssp import FSPS_PRSC, ssp_with_old_lyc

_CUE_WEIGHTS = Path("data/cue_weights.npz")
_FIXTURE = Path("tests/fixtures/cue_keep_age_axis_default.npz")
_LOG_Z = -1.85
_BANDS_AA = ((1000.0, 2000.0), (3000.0, 5000.0))
_QUANTITIES = (
    "lines_cf_wav",
    "lines_cf_lum",
    "lines_full_wav",
    "lines_full_lum",
    "cont_wav",
    "cont_lum",
    "split_cont",
    "split_line_wav",
    "split_line_lum",
    "sed",
)

pytestmark = pytest.mark.skipif(
    not (FSPS_PRSC.is_file() and _CUE_WEIGHTS.is_file() and _FIXTURE.is_file()),
    reason="needs data/fsps_prsc_miles_chabrier.h5, data/cue_weights.npz and the fixture",
)


@cache
def _ssp():
    return ssp_with_old_lyc()


@cache
def _fixture():
    with np.load(_FIXTURE) as f:
        return {k: f[k] for k in f.files}


@cache
def _backend(mode: str, keep: bool) -> CueBackend:
    be = CueBackend(str(_CUE_WEIGHTS), ssp_data=_ssp(), ionizing_combine=mode)
    be.keep_age_axis = keep
    return be


def _history(name: str, ages_yr: np.ndarray) -> np.ndarray:
    """Msun per age bin: a constant SFR, or one 1e6 Msun burst at 3 Myr."""
    if name == "const":
        return np.ones(len(ages_yr))
    burst = np.zeros(len(ages_yr))
    burst[np.argmin(np.abs(ages_yr - 3.0e6))] = 1.0e6
    return burst


def _outputs(mode: str, hist: str, keep: bool = False) -> dict[str, np.ndarray]:
    """Cue outputs for one population, keyed as the fixture keys them (minus the prefix)."""
    ssp = _ssp()
    ages_yr = 10.0 ** (np.asarray(ssp.ssp_lg_age_gyr) + 9.0)
    w = jnp.asarray(_history(hist, ages_yr))
    be = _backend(mode, keep)
    base = dict(
        ssp_weights=w,
        ssp_log_ages_yr=jnp.log10(jnp.asarray(ages_yr)),
        log_z=_LOG_Z,
        **cue_population_kwargs(ssp, w, _LOG_Z),
    )
    out = {}
    for cf, name in ((True, "cf"), (False, "full")):
        wav, lum = be.predict_nebular_line_luminosities(**base, cloudyfsps_only=cf)
        out[f"lines_{name}_wav"], out[f"lines_{name}_lum"] = np.asarray(wav), np.asarray(lum)
    cw, cl = be.predict_nebular_continuum(**base)
    out["cont_wav"], out["cont_lum"] = np.asarray(cw), np.asarray(cl)
    cont, sw, sl = be.predict_nebular_split(ssp_wave=ssp.ssp_wave, **base)
    out["split_cont"] = np.asarray(cont)
    out["split_line_wav"], out["split_line_lum"] = np.asarray(sw), np.asarray(sl)
    out["sed"] = np.asarray(be.predict_nebular_sed(ssp_wave=ssp.ssp_wave, **base))
    return out


@pytest.mark.parametrize("mode", ["per_age", "composite"])
@pytest.mark.parametrize("hist", ["const", "burst"])
def test_default_path_bit_identical_to_head(mode, hist):
    fx = _fixture()
    out = _outputs(mode, hist, keep=False)
    assert set(out) == set(_QUANTITIES)
    for q in _QUANTITIES:
        key = f"{mode}_{hist}_{q}"
        assert np.array_equal(out[q], fx[key]), key


@pytest.mark.parametrize("hist", ["const", "burst"])
def test_kept_age_axis_sums_to_default_per_age(hist):
    fx = _fixture()
    ssp = _ssp()
    kept = _outputs("per_age", hist, keep=True)
    ref = {q: fx[f"per_age_{hist}_{q}"] for q in _QUANTITIES}
    n_age = len(ssp.ssp_lg_age_gyr)
    for q in _QUANTITIES:
        if q.endswith("_wav"):
            assert np.array_equal(kept[q], ref[q]), q
            continue
        assert kept[q].dtype == np.float64, q
        assert kept[q].shape[0] == n_age, q
        np.testing.assert_allclose(kept[q].sum(axis=0), ref[q], rtol=1e-12, atol=0, err_msg=q)
    wave = np.asarray(ssp.ssp_wave)
    for lo, hi in _BANDS_AA:
        per_age = [float(band_integral(wave, row, lo, hi)[0]) for row in kept["sed"]]
        want = float(band_integral(wave, ref["sed"], lo, hi)[0])
        np.testing.assert_allclose(np.sum(per_age), want, rtol=1e-12, atol=0)


def test_leading_axis_passes_apply_lya_escape():
    wav = jnp.asarray([1000.0, 1215.67, 1500.0, 1600.0])
    lum = jnp.arange(1.0, 9.0).reshape(2, 4)
    got = apply_lya_escape(lum, wav, 0.3)
    want = jnp.stack([apply_lya_escape(row, wav, 0.3) for row in lum])
    np.testing.assert_array_equal(np.asarray(got), np.asarray(want))


def test_leading_axis_passes_render_nebular_lines():
    line_wav = jnp.asarray([1215.67, 1500.0, 1640.0])
    lum = jnp.asarray([[1.0, 2.0, 3.0], [0.5, 0.0, 4.0]])
    obs = jnp.linspace(1000.0, 2000.0, 300)
    for sigma_aa, sigma_kms in ((0.0, 200.0), (2.0, 0.0)):
        got = render_nebular_lines(line_wav, lum, obs, sigma_aa, sigma_kms)
        want = jnp.stack(
            [render_nebular_lines(line_wav, row, obs, sigma_aa, sigma_kms) for row in lum]
        )
        np.testing.assert_allclose(np.asarray(got), np.asarray(want), rtol=1e-12, atol=0)


def test_leading_axis_passes_freefree_continuum_interp():
    cont_wave = jnp.geomspace(100.0, 1e8, 200)
    lum = jnp.stack([jnp.exp(-cont_wave / 1e4), 2.0 * jnp.exp(-cont_wave / 3e3)])
    wave = jnp.geomspace(1e3, 1e9, 300)
    got = interp_continuum_with_freefree_tail(wave, cont_wave, lum)
    want = jnp.stack([interp_continuum_with_freefree_tail(wave, cont_wave, r) for r in lum])
    np.testing.assert_allclose(np.asarray(got), np.asarray(want), rtol=1e-12, atol=0)

# SPDX-License-Identifier: BSD-3-Clause
"""Cue ``keep_age_axis``: the build-only switch that keeps the per-age axis (#3573).

With the switch off, every output is byte-equal to the values at commit 76eff6afe, stored in
``tests/fixtures/cue_keep_age_axis_default.npz`` (captured from that commit's ``src``; its
``source_commit`` entry records the commit), except seven far-infrared line wavelengths
that #3998 moved to lab vacuum values (its ``update_3998`` entry; the luminosities did not
change). With the switch on under ``per_age``, the kept
leading axis (one row per SSP age) summed at the end equals the default output, float64,
rtol 1e-12, for lines, the continuum, the nebular SED and band integrals of the SED.

Data-gated like ``test_cue_ionizing_combine.py``.
"""

from __future__ import annotations

from functools import cache
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri import (
    DEFAULT,
    Fixed,
    Observation,
    Photometry,
    SEDModel,
    Uniform,
    WavePrecomp,
    load_ssp_data,
)
from tengri.components.nebular._shared import (
    apply_lya_escape,
    interp_continuum_with_freefree_tail,
    render_nebular_lines,
)
from tengri.components.nebular.component import NebularSEDComponent
from tengri.components.nebular.cue import CueBackend
from tengri.components.nebular.nebular_grid_dust_build import (
    _nebular_eb_channel,
    _nebular_filters,
    _nebular_subband_channels,
)
from tengri.components.nebular.nebular_grid_precompute import _log_nion_of_state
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
from tests._cpu import CUE_REFERENCE_CPU, cpu_model

pytestmark = [
    pytest.mark.contract,
    pytest.mark.skipif(
        not (FSPS_PRSC.is_file() and _CUE_WEIGHTS.is_file() and _FIXTURE.is_file()),
        reason="needs data/fsps_prsc_miles_chabrier.h5, data/cue_weights.npz and the fixture",
    ),
]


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
    """Byte-equal on the CPU that captured the fixture; 1e-12 on any other (#3632)."""
    fx = _fixture()
    out = _outputs(mode, hist, keep=False)
    assert set(out) == set(_QUANTITIES)
    for q in _QUANTITIES:
        key = f"{mode}_{hist}_{q}"
        if cpu_model() == CUE_REFERENCE_CPU:
            assert np.array_equal(out[q], fx[key]), key
        else:
            np.testing.assert_allclose(out[q], fx[key], rtol=1e-12, atol=0, err_msg=key)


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
    for sigma_kms in (0.0, 200.0):
        got = render_nebular_lines(line_wav, lum, obs, sigma_kms)
        want = jnp.stack([render_nebular_lines(line_wav, row, obs, sigma_kms) for row in lum])
        np.testing.assert_allclose(np.asarray(got), np.asarray(want), rtol=1e-12, atol=0)


def test_leading_axis_passes_freefree_continuum_interp():
    cont_wave = jnp.geomspace(100.0, 1e8, 200)
    lum = jnp.stack([jnp.exp(-cont_wave / 1e4), 2.0 * jnp.exp(-cont_wave / 3e3)])
    wave = jnp.geomspace(1e3, 1e9, 300)
    got = interp_continuum_with_freefree_tail(wave, cont_wave, lum)
    want = jnp.stack([interp_continuum_with_freefree_tail(wave, cont_wave, r) for r in lum])
    np.testing.assert_allclose(np.asarray(got), np.asarray(want), rtol=1e-12, atol=0)


_WHOLE_BANDS = ["galex_nuv", "des_g", "des_r", "des_i", "des_z", "wise_w1"]
_WHOLE_TWO = {
    "type": "two_component",
    "law": "calzetti",
    "all_params": Fixed(DEFAULT),
    "tau_bc": Uniform(0.0, 2.0),
    "tau_diff": Uniform(0.0, 2.0),
}


def _whole_model(keep: bool):
    """A dusty delayed-SFH Cue model at one resolved node, with the switch set or not."""
    ssp = load_ssp_data(str(FSPS_PRSC))
    m = SEDModel.build(
        ssp_data=ssp,
        observation=Observation(photometry=Photometry.from_names(_WHOLE_BANDS)),
        approx=WavePrecomp(n_subbands=5),
        redshift=Fixed(0.15),
        sfh={"type": "delayed_bq", "all_params": Fixed(DEFAULT), "log_total_mass": Uniform(8, 12)},
        met={"logzsol": Uniform(-1.0, 0.2)},
        dust_attenuation=_WHOLE_TWO,
        dust_emission={"type": "dale2014", "all_params": Fixed(DEFAULT)},
        neb={
            "type": "cue",
            "ionizing_combine": "per_age",
            "all_params": Fixed(DEFAULT),
            "neb_logU": Uniform(-3.5, -2.0),
            "neb_logZ_gas": Uniform(-1.0, 0.2),
        },
    )
    chain = m._build_component_chain()
    for comp in chain:
        if isinstance(comp, NebularSEDComponent):
            comp.backend.keep_age_axis = keep
    m._cached_component_chain = chain
    p = dict(m.spec.get_fixed_values())
    p.update(m.spec.sample(jax.random.PRNGKey(0)))
    p["neb_dig_frac"] = 0.0
    return m, p, m.predict_state(p, fixed_values={})


@pytest.mark.conservation
def test_kept_age_axis_whole_model_build_sums_to_default():
    """With the switch on, every build-side nebular value sums over ages to the default."""
    m0, p, st0 = _whole_model(False)
    m1, _, st1 = _whole_model(True)
    n_age = len(load_ssp_data(str(FSPS_PRSC)).ssp_lg_age_gyr)
    rtol = 1e-10

    lw = jnp.asarray(np.asarray(st0.derived["line_waves"])[::12])
    f0 = m0.predict_line_fluxes(
        p, target_wavelengths=lw, redden=False, state=st0, params_are_resolved=True
    )
    f1 = m1.predict_line_fluxes(
        p, target_wavelengths=lw, redden=False, state=st1, params_are_resolved=True
    )
    assert np.shape(f1) == (n_age, len(lw))
    np.testing.assert_allclose(np.asarray(f1).sum(axis=0), np.asarray(f0), rtol=rtol)

    for key in ("nebular_phot_lnu_precomp", "nebular_restband_lnu_precomp"):
        b0 = np.asarray(st0.derived[key])
        b1 = np.asarray(st1.derived[key])
        assert b1.shape == (n_age, *b0.shape), key
        np.testing.assert_allclose(b1.sum(axis=0), b0, rtol=rtol, err_msg=key)

    chain = m0._build_component_chain()
    eb_lut = m0._energy_balance_lut(chain)
    dust = next(c for c in chain if c.name in ("dust", "dust_attenuation"))
    nebc = next(c for c in chain if isinstance(c, NebularSEDComponent))
    filters = _nebular_filters(m0)
    convention = nebc._state.band_spec.convention
    z = float(p["redshift"])
    wave = np.asarray(st0.wave)
    neg = np.asarray([-max(float(_log_nion_of_state(st0)), -30.0)])
    eb_grids = (eb_lut.tau_bc_grid, eb_lut.tau_diff_grid)

    sed0 = np.asarray(st0.derived["sed_nebular"])[None]
    sed1 = np.asarray(st1.derived["sed_nebular"])[None]
    assert sed1.shape == (1, n_age, wave.size)
    phi0, lam0 = _nebular_subband_channels(sed0, wave, filters, z, 5, convention)
    phi1, lam1 = _nebular_subband_channels(sed1, wave, filters, z, 5, convention)
    np.testing.assert_allclose(phi1.sum(axis=1), phi0, rtol=rtol)
    np.testing.assert_allclose(lam1, lam0, rtol=rtol)

    eb0 = _nebular_eb_channel(sed0, neg, wave, dust, p, eb_grids)
    eb1 = _nebular_eb_channel(sed1, neg, wave, dust, p, eb_grids)
    assert eb1.shape == (1, n_age, *eb0.shape[1:])
    np.testing.assert_allclose(eb1.sum(axis=1), eb0, rtol=rtol, atol=0)

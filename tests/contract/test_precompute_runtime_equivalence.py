# SPDX-License-Identifier: BSD-3-Clause
"""WavePrecomp LUT <-> exact-path equivalence for radio, AGN disc and analytic dust-IR emission.

What is compared
----------------
Each case builds two SEDModels from the same ``SEDModel.build`` grammar on the real
wNE SSP (``data/ssp_prsc_miles_chabrier_wNE_logGasU-3.0_logGasZ0.0.h5``, which covers
91 A - 1e8 A): ``approx=None`` (exact wave-grid path) and ``approx=WavePrecomp()``
(LUT). Both predict photometry on one drawn parameter vector. Each case asserts that
the LUT engaged (``model.approx.wave_precomp``) and that the exact path did not.

Only bands where the component under test adds at least 5% over a reference build
without it are compared. A case with no such band fails: it would compare the stellar
SED with itself.

Measured worst differences on the real grid, per case, with tolerances, are in the
comments above each test.

Cases not compared
------------------
* ``pah_drude``: the building block is rejected as a sole dust emitter
  (``ParameterError``, energy balance); it has no compliant standalone build.
The X-ray, silva04 and cat3d_wind cases use ``agn_log_lbol=12.0`` (prior 6.42-12.42)
and compare the mid-IR or X-ray bands they dominate. The shock case uses
``shock_log_lhalpha=43.0`` under ``norm='lhalpha'`` (prior 30-46); at the top of the
``shock_frac`` prior (1.0) shock adds only 4% per band, below the guard.

History
-------
The previous version built two identical exact models (``precompute=`` was a no-op),
so every assertion compared the exact path with itself. The shock test in
``test_nebular_shock_kernel_wiring.py`` had the same defect.
"""

from __future__ import annotations

import chex
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests._data_skip import DATA_DIR as _REPO_DATA  # root computed once; see #1431

pytestmark = pytest.mark.contract


def _assert_equivalent(precomp, runtime, label, *, rtol=1e-3):
    """Compare two photometry vectors with a floor set by the runtime signal.

    Used by the grid-torus equivalence tests below. The runtime vector must not be
    identically zero, otherwise nothing is being compared; the absolute floor is
    ``1e-10`` of its largest element.
    """
    runtime = np.asarray(runtime)
    precomp = np.asarray(precomp)
    scale = float(np.max(np.abs(runtime)))

    assert scale > 0.0, (
        f"{label}: the runtime photometry is identically zero, so this "
        f"comparison cannot distinguish a working precompute path from a "
        f"broken one. The band is probably off the SSP grid."
    )
    chex.assert_trees_all_close(
        precomp, runtime, rtol=rtol, atol=1e-10 * scale, custom_message=label
    )


_REAL_SSP = _REPO_DATA / "ssp_prsc_miles_chabrier_wNE_logGasU-3.0_logGasZ0.0.h5"

#: A component must add at least this fraction over the reference build to be compared.
_DOMINANCE = 0.05


def _dust_att():
    """Two-component Calzetti attenuation shared by the radio and dust-IR cases."""
    from tengri import DEFAULT, Fixed

    return {
        "type": "two_component",
        "law": "calzetti",
        "all_params": Fixed(DEFAULT),
        "tau_diff": 0.5,
    }


@pytest.fixture(scope="module")
def real_ssp():
    """The real wNE SSP, loaded once per module; skipped if the file is absent."""
    from tengri.components.stellar.sps.dsps_wrapper import load_ssp_data

    if not _REAL_SSP.is_file():
        pytest.skip(f"real SSP grid not found: {_REAL_SSP}")
    return load_ssp_data(str(_REAL_SSP))


def _tophat_observation(centers, frac):
    """Top-hat filters centered on ``centers`` [A], each ``frac`` wide on each side."""

    from tengri import Observation, Photometry
    from tengri.observation.photometry import FilterCurve

    curves = []
    for c in centers:
        wv = jnp.linspace(c * (1.0 - frac), c * (1.0 + frac), 48)
        tr = jnp.sin(jnp.linspace(0.0, jnp.pi, 48)) * 0.6
        curves.append(FilterCurve(wave=wv, trans=tr, name=f"b{int(c)}"))
    return Observation(photometry=Photometry(filters=tuple(curves)))


def _assert_lut_matches_exact(ssp, observation, component_on, component_off, *, rtol, label):
    """Compare the LUT with the exact path on the bands the component dominates.

    ``component_on`` and ``component_off`` are ``SEDModel.build`` keyword groups.
    The reference build ``component_off`` gives the band-dominance denominator, as in
    ``test_dust_ir_emission_precompute_parity.py``.
    """
    from tengri import DEFAULT, Fixed, SEDModel, WavePrecomp

    common = dict(
        ssp_data=ssp,
        observation=observation,
        redshift=Fixed(0.1),
        sfh={"type": "dpl", "all_params": Fixed(DEFAULT)},
        neb={"type": "none"},
    )
    exact = SEDModel.build(approx=None, **{**common, **component_on})
    lut = SEDModel.build(approx=WavePrecomp(), **{**common, **component_on})
    reference = SEDModel.build(approx=None, **{**common, **component_off})

    assert lut.approx.wave_precomp, f"{label}: WavePrecomp did not engage"
    assert not exact.approx.wave_precomp, f"{label}: approx=None engaged the LUT"

    params = dict(exact.spec.sample(jax.random.PRNGKey(42)))
    phot_exact = np.asarray(exact.predict_photometry(params))
    phot_lut = np.asarray(lut.predict_photometry(params))
    phot_ref = np.asarray(reference.predict_photometry(params))

    share = np.abs(phot_exact - phot_ref) / np.maximum(np.abs(phot_ref), 1e-30)
    dominant = share >= _DOMINANCE
    assert dominant.any(), (
        f"{label}: the component adds at least 5% to no band (max {share.max():.2e}); "
        "the comparison would test the stellar SED alone"
    )
    rel = np.abs(phot_lut - phot_exact)[dominant] / np.maximum(np.abs(phot_exact)[dominant], 1e-30)
    assert rel.max() < rtol, (
        f"{label}: LUT vs exact max relative difference {rel.max():.3e} exceeds {rtol:.0e} "
        f"on the dominant bands (per band: {rel})"
    )


# ── Radio ─────────────────────────────────────────────────────────────────


def test_radio_bell2003_lut_matches_exact(real_ssp):
    """Radio synchrotron (bell2003 SFR channel): LUT matches exact on the radio bands.

    Bands 1e6, 1e7, 1e8 A. Measured on the real grid: max relative difference 2.0e-3
    on the two dominant bands (the 1e6 A band adds only 7e-5 and is excluded). Tolerance
    6e-3 = 3 x measured, rounded up.
    """
    obs = _tophat_observation([1e6, 1e7, 1e8], frac=0.18)
    on = dict(
        dust_attenuation=_dust_att(),
        radio={"agn": {"type": "powerlaw"}, "sf": {"type": "bell2003"}},
    )
    off = dict(
        dust_attenuation=_dust_att(), radio={"sf": {"type": "none"}, "agn": {"type": "none"}}
    )
    _assert_lut_matches_exact(real_ssp, obs, on, off, rtol=6e-3, label="radio bell2003")


# ── AGN disc ──────────────────────────────────────────────────────────────


def test_qsogen_disc_lut_matches_exact(real_ssp):
    """QSOgen AGN disc: LUT matches exact on UV-to-IR optical bands.

    Measured on the real grid: max relative difference 1.5e-14 over all five bands,
    each of which the disc dominates (>= 14%). Tolerance 5e-14 = 3 x measured, rounded up.
    """
    obs = _tophat_observation([3500.0, 4800.0, 6200.0, 7600.0, 9000.0], frac=0.18)
    on = dict(agn={"type": "composable", "disc": {"type": "qsogen"}})
    off = dict(agn={"type": "none"})
    _assert_lut_matches_exact(real_ssp, obs, on, off, rtol=5e-14, label="qsogen disc")


# ── X-ray, AGN torus and shock, at a raised luminosity ──────────────────────


def test_xray_simple_lut_matches_exact(real_ssp):
    """X-ray emission (simple) at ``agn_log_lbol=12.0``: LUT matches exact.

    The declared prior on ``agn_log_lbol`` is 6.42-12.42. Dominant bands are the 12.4 A
    and 1.24 A filters (share 7.3 and 1.1); the 124 A band adds 0.9% and is excluded.
    Measured worst relative difference 1.28e-14 since #3434 (in #3462; 2.7e-15 before, the
    stellar mass and age mix the X-ray scaling reads moved by ~1e-9); tolerance 4e-14 =
    3 x measured, rounded up. Float noise in the order of operations, not a path difference.
    """
    from tengri import Fixed

    obs = _tophat_observation([124.0, 12.4, 1.24], frac=0.18)
    disc = {"type": "composable", "disc": {"type": "qsogen"}, "agn_log_lbol": Fixed(12.0)}
    _assert_lut_matches_exact(
        real_ssp,
        obs,
        dict(agn=disc, xray={"type": "simple"}),
        dict(agn=disc),
        rtol=4e-14,
        label="xray simple",
    )


# Measured mid-IR (5, 10, 20 um) at agn_log_lbol=12.0, all three bands dominant.
_TORUS_TOLERANCE = {
    # silva04 measured 4.5e-8 -> 3x = 1.4e-7 -> 2e-7
    "silva04": 2e-7,
    # cat3d_wind measured 4.7e-8 -> 3x = 1.4e-7 -> 2e-7
    "cat3d_wind": 2e-7,
}
_TORUS_GRID = {"silva04": "silva04_torus_grid.h5", "cat3d_wind": "cat3d_wind_torus_grid.h5"}


@pytest.mark.parametrize(
    "torus",
    [
        pytest.param(
            name,
            marks=pytest.mark.skipif(
                not (_REPO_DATA / _TORUS_GRID[name]).exists(),
                reason=f"{_TORUS_GRID[name]} not present",
            ),
        )
        for name in sorted(_TORUS_TOLERANCE)
    ],
)
def test_torus_lut_matches_exact(real_ssp, torus):
    """Torus template at ``agn_log_lbol=12.0``: LUT matches exact on mid-IR bands.

    Bands at 5, 10 and 20 um, where the torus dominates the stellar continuum by more
    than an order of magnitude. Tolerance per torus is in ``_TORUS_TOLERANCE``.
    """
    from tengri import Fixed

    obs = _tophat_observation([5e4, 1e5, 2e5], frac=0.18)
    on = dict(agn={"type": "composable", "torus": {"type": torus}, "agn_log_lbol": Fixed(12.0)})
    off = dict(agn={"type": "none"})
    _assert_lut_matches_exact(
        real_ssp, obs, on, off, rtol=_TORUS_TOLERANCE[torus], label=f"{torus} torus"
    )


@pytest.mark.skipif(
    not (_REPO_DATA / "mappings_templates.h5").exists(),
    reason="data/mappings_templates.h5 not present",
)
def test_shock_lhalpha_lut_matches_exact(real_ssp):
    """MAPPINGS shock emission at absolute ``shock_log_lhalpha=43.0``: LUT matches exact.

    ``norm='lhalpha'`` with the declared prior 30-46 on ``shock_log_lhalpha``. Dominant on
    all five optical bands (share 0.7-11). ``shock_frac`` cannot reach the guard: at its
    prior maximum of 1.0 shock adds 4% per band.
    Measured worst relative difference 9.6e-15; tolerance 3e-14 = 3 x measured, rounded up.
    """
    from tengri import Fixed

    obs = _tophat_observation([3500.0, 4800.0, 6200.0, 7600.0, 9000.0], frac=0.18)
    on = dict(
        neb={"type": "ssp"},
        shock={
            "type": "mappings",
            "norm": "lhalpha",
            "log_lhalpha": Fixed(43.0),
            "velocity": Fixed(300.0),
            "log_density": Fixed(0.0),
            "b_over_sqrt_n": Fixed(1.0),
        },
    )
    off = dict(neb={"type": "ssp"}, shock={"type": "none"})
    _assert_lut_matches_exact(real_ssp, obs, on, off, rtol=3e-14, label="shock lhalpha")


# ── Analytic dust-IR emission ─────────────────────────────────────────────
#
# Far-IR bands (50, 100, 200 um). At 2-10 um the modified blackbody and graybody add
# about 2e-6 of the flux, so the band guard excludes every band there.


# Measured on the real grid, far-IR bands. Tolerance = 3 x measured worst case, rounded up
# to one significant figure.
_FIR_CENTERS = [5e5, 1e6, 2e6]  # 50, 100, 200 um

_DUST_IR_TOLERANCE = {
    # measured 6.2e-8 -> 3x = 1.8e-7 -> 2e-7
    "dale2014": 2e-7,
    # measured 2.0e-6 -> 3x = 6.0e-6 -> 6e-6
    "modified_blackbody": 6e-6,
    # measured 3.8e-6 -> 3x = 1.1e-5 -> 2e-5
    "casey2012": 2e-5,
    # measured 6.0e-6 -> 3x = 1.8e-5 -> 2e-5
    "graybody": 2e-5,
}


@pytest.mark.parametrize("emitter", sorted(_DUST_IR_TOLERANCE))
def test_dust_ir_emitter_lut_matches_exact(real_ssp, emitter):
    """Analytic dust-IR emitter on the far-IR bands: LUT matches exact.

    The energy balance ties ``L_ir`` to the absorbed luminosity, so the emitter is
    compared with the two-component attenuation it sits behind. Only the far-IR bands
    are compared: at 2-10 um this emitter adds too little to clear the 5% guard.
    """
    from tengri import DEFAULT, Fixed

    obs = _tophat_observation(_FIR_CENTERS, frac=0.18)
    on = dict(
        dust_attenuation=_dust_att(),
        dust_emission={"type": emitter, "all_params": Fixed(DEFAULT)},
    )
    off = dict(dust_attenuation=_dust_att(), dust_emission={"type": "none"})
    _assert_lut_matches_exact(
        real_ssp,
        obs,
        on,
        off,
        rtol=_DUST_IR_TOLERANCE[emitter],
        label=f"{emitter} dust-IR (far-IR bands)",
    )


# pah_drude is not compared. Built as the sole dust emitter it raises ParameterError:
# it carries the aromatic-feature forest with no thermal continuum and fails the
# energy-balance check. It has no compliant standalone build to test.

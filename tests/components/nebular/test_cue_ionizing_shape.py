# SPDX-License-Identifier: BSD-3-Clause
"""Contract: Cue's effective ionizing-spectrum shape is the Q_H-weighted, luminosity
additive combination of the young age bins — continuous, differentiable, and faithful
to the composite spectrum (#1018).

Cue is trained on *time-averaged* ionizing spectra, so the shape it receives must
represent the whole young population. The former ``i7 = ionspec_all[argmax(weighted_qh)]``
picked ONE age bin, which:

* made the forward **discontinuous** — the dominant bin flips as metallicity (or the
  SFH) varies, stepping [OIII] by ~33 % in 0.001 dex, and
* forced ``d(shape)/d(ssp_weights) == 0`` (``argmax`` has no gradient, and
  ``ionspec_all`` does not depend on the weights), silently starving HMC.

Note the correct rule is NOT an arithmetic mean of the 7 parameters: ``logLratio`` is a
log of a ratio of *integrated* segment luminosities, and luminosities add linearly, so a
plain mean is a geometric mean where an arithmetic one is required (it biases [OIII] by
~12 %, worse than the argmax). Segment luminosities add; slopes blend by per-segment
luminosity weight.

Data-gated (needs a bare-stellar SSP for Cue); skips in CI.
"""

from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri import DEFAULT, FREE, Fixed, Observation, Photometry, SEDModel, load_ssp_data
from tengri.observation.line_flux_data import LineFluxData

pytestmark = pytest.mark.contract

_BARE = "data/fsps_prsc_miles_chabrier.h5"
_LINES = ["Halpha", "Hbeta", "OIII_5007"]
# On the FSPS/MILES grid the old argmax flipped the dominant age bin (18 -> 0) here.
_FLIP_MET = -1.0955


def _model():
    import warnings

    if not Path(_BARE).is_file():
        pytest.skip(f"missing bare SSP {_BARE}")
    ssp = load_ssp_data(_BARE)
    ld = LineFluxData.from_dict({n: (1e-16, 1e-17) for n in _LINES})
    obs = Observation(photometry=Photometry.from_names(["des_g", "des_r"]), line_fluxes=ld)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = SEDModel.build(
            ssp_data=ssp,
            observation=obs,
            sfh={"type": "dpl", "all_params": FREE},
            # Free, not the Fixed(DEFAULT) that omitting `met=` gives (#2296):
            # every test below sweeps/overwrites met_logzsol in the sampled
            # params dict, which is a refused presence override of a Fixed
            # key regardless of whether the written value matches the pin.
            met={"type": "delta", "logzsol": FREE},
            dust_attenuation=None,
            neb={"type": "cue", "ionizing_combine": "per_age", "all_params": Fixed(DEFAULT)},
            redshift=Fixed(0.15),
        )
    return m, ld.wavelengths, ssp


def _o3_per_qh(m, lw, params):
    st = m.predict_state(params)
    q = jnp.sum(st.derived["nion"])
    return m.predict_line_fluxes(params, target_wavelengths=lw, state=st)[2] / q


def test_ionizing_shape_is_continuous_across_the_old_argmax_flip():
    """[OIII]/Q_H must not step where the dominant age bin used to flip.

    Regression for the ~33 % jump: a dense sweep (0.001 dex) straddling the flip
    must be smooth. Q_H and Hbeta were always continuous (a sum, and a
    shape-insensitive recombination line) — only the shape-sensitive [OIII] broke.
    """
    import warnings

    m, lw, _ = _model()
    base = dict(m.spec.sample(jax.random.PRNGKey(0)))
    mets = np.arange(_FLIP_MET - 0.010, _FLIP_MET + 0.0101, 0.001)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        vals = np.array(
            [
                float(_o3_per_qh(m, lw, {**base, "met_logzsol": jnp.asarray(float(x))}))
                for x in mets
            ]
        )
    steps = np.abs(vals[1:] / vals[:-1] - 1.0)
    assert steps.max() < 2e-2, (
        f"[OIII]/Q_H steps by {steps.max():.1%} across met={mets[int(steps.argmax())]:.4f} "
        "— the ionizing shape is discontinuous (argmax age-bin flip regressed)"
    )
    # and it must be monotone here, not merely small-stepped
    assert np.all(np.diff(vals) < 0) or np.all(np.diff(vals) > 0), "shape is non-monotone"


def test_ionizing_shape_gradient_wrt_sfh_is_nonzero_and_exact():
    """d([OIII]/Q_H)/d(SFH shape) must be nonzero and match finite differences.

    [OIII]/Q_H isolates the ionizing-spectrum shape (Q_H divides out). Under the old
    ``argmax`` the shape was piecewise-constant in the SFH, so this gradient was
    identically zero — HMC saw no SFH -> shape -> forbidden-line signal at all.
    """
    import warnings

    m, lw, _ = _model()
    base = dict(m.spec.sample(jax.random.PRNGKey(0)))
    base["met_logzsol"] = jnp.asarray(-1.20)  # away from any cell edge
    p_name = "sfh_dpl_tau_gyr"
    t0 = float(base[p_name])

    def shape_metric(tau):
        return _o3_per_qh(m, lw, {**base, p_name: tau})

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        g_ad = float(jax.grad(shape_metric)(jnp.asarray(t0)))
        # Five-point stencil at h = 1e-2 t0. The shape is a ratio of ~1e-68 values
        # with cancellation, so float64 rounding in the value is ~1e-14 relative: a
        # central difference at 1e-5 t0 is rounding-dominated (2% off), and the
        # truncation error at this step is ~1e-4 (measured, not a tolerance change).
        h = 1e-2 * t0
        f_m2, f_m1, f_p1, f_p2 = (
            float(shape_metric(jnp.asarray(t0 + k * h))) for k in (-2, -1, 1, 2)
        )
        g_fd = (-f_p2 + 8.0 * f_p1 - 8.0 * f_m1 + f_m2) / (12.0 * h)

    assert abs(g_ad) > 0.0, "d(shape)/d(SFH) is zero — argmax shape selection regressed"
    assert abs(g_ad / g_fd - 1.0) < 1e-3, f"gradient wrong: autodiff {g_ad:.6e} vs FD {g_fd:.6e}"


def test_effective_shape_matches_a_refit_of_the_composite_spectrum():
    """The backend's 7 params are the fit of the population's summed ionizing spectrum.

    A wiring test, not an independent check of the fit: ``fit_ionizing_spectrum`` and
    the backend run the same solver, so this pins that the backend sums the young bins
    of the stellar component's published ``lnu_age_ion`` and fits that sum (unclamped
    values compared). The fit itself is checked against an independent BFGS polish and
    for convergence in ``test_ionizing_fit.py``.
    """
    import warnings

    from tengri.components.nebular.ionizing_spectrum import (
        MAX_NEB_LOG_AGE,
        fit_ionizing_spectrum,
    )

    m, _lw, ssp = _model()
    be = m._nebular_backend
    met = -1.20
    p = dict(m.spec.sample(jax.random.PRNGKey(0)))
    p["met_logzsol"] = jnp.asarray(met)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        st = m.predict_state(p)
    log_ages = np.log10(np.asarray(st.derived["ssp_ages_yr"]))
    young = log_ages <= MAX_NEB_LOG_AGE
    cube = np.asarray(st.derived["lnu_age_ion"], dtype=np.float64)
    wave = np.asarray(ssp.ssp_wave, dtype=np.float64)[: cube.shape[-1]]

    # ground truth: the reference fit of the composite young ionizing spectrum
    truth = fit_ionizing_spectrum(wave, cube[young].sum(axis=0))
    t_raw = np.concatenate([truth["powerlaw_params"][:, 0], np.diff(truth["log_seglum"])])

    from tengri.components.nebular.cue import CueBackend

    comp = CueBackend("data/cue_weights.npz", ssp_data=ssp, ionizing_combine="composite")
    got = comp._cube_ionizing_params(
        jnp.asarray(young),
        st.derived["lnu_age_ion"],
        st.derived["log_nion"],
        jnp.asarray(log_ages),
        0.0,
    )
    names = [f"ionspec_index{i}" for i in range(1, 5)] + [
        f"ionspec_logLratio{i}" for i in range(1, 4)
    ]
    np.testing.assert_allclose(np.array([float(got[k]) for k in names]), t_raw, rtol=0, atol=1e-6)


def test_forward_pass_fits_the_stellar_components_published_spectrum(monkeypatch):
    """The model's Cue call takes its shape from the stellar ``lnu_age_ion``, not from weights.

    Engagement, asserted on the call: the composite fit runs during the forward pass
    and receives the stellar component's per-age ionizing spectrum, so a tabulated or
    evolving metallicity reaches the shape. A route that fell back to the weights
    (``ssp_lnu_ion=None``) would rebuild the spectrum at one metallicity.
    """
    import warnings

    from tengri.components.nebular.cue import CueBackend

    calls = []
    original = CueBackend._cube_ionizing_params

    def recording(self, counted_mask, ssp_lnu_ion, *args):
        calls.append(None if ssp_lnu_ion is None else tuple(ssp_lnu_ion.shape))
        return original(self, counted_mask, ssp_lnu_ion, *args)

    monkeypatch.setattr(CueBackend, "_cube_ionizing_params", recording)
    m, _lw, _ssp = _model()
    # Building the backend only tabulates the per-SSP shape and never fits the composite,
    # so the recording starts empty; only the forward pass is under test here.
    calls.clear()
    p = dict(m.spec.sample(jax.random.PRNGKey(1)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        st = m.predict_state(p)
    assert calls, "the forward pass never fitted the composite ionizing spectrum"
    assert all(c is not None for c in calls), f"a forward call fitted from weights: {calls}"
    assert calls[0] == tuple(np.asarray(st.derived["lnu_age_ion"]).shape)


@pytest.mark.gradient
def test_float32_gradient_from_lnu_age_ion_to_a_line_flux():
    """With x64 off, a line luminosity's gradient in the per-age spectrum is finite and nonzero.

    The path a fit differentiates: per-age ionizing spectrum -> composite -> four-segment
    fit -> clamp -> Cue -> H-alpha and [O III] luminosities.
    """
    import warnings

    from tengri.components.nebular.cue import CueBackend
    from tests._cue_lnu import cue_lnu_age_ion, cue_log_nion

    if not Path(_BARE).is_file():
        pytest.skip(f"missing bare SSP {_BARE}")
    ssp = load_ssp_data(_BARE)
    with jax.enable_x64(False), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        be = CueBackend("data/cue_weights.npz", ssp_data=ssp, ionizing_combine="composite")
        ages = jnp.asarray(be._ssp_log_age_yr, dtype=jnp.float32)
        weights = jnp.where(ages <= 7.5, 1.0, 1e-3).astype(jnp.float32)
        log_z = jnp.float32(-1.85)
        cube = jnp.asarray(cue_lnu_age_ion(ssp, weights, log_z), dtype=jnp.float32)

        def lines(c):
            lum = be.predict_nebular_line_luminosities(
                ssp_weights=weights,
                ssp_log_ages_yr=ages,
                log_z=log_z,
                ssp_lnu_ion=c,
                ssp_log_nion=cue_log_nion(ssp, c),
            )
            return jnp.log10(jnp.sum(jnp.asarray(lum)))

        value = lines(cube)
        grad = jax.grad(lines)(cube)
    assert np.isfinite(float(value))
    g = np.asarray(grad)
    assert np.all(np.isfinite(g)) and np.any(g != 0.0)

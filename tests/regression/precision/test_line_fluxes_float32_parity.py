# SPDX-License-Identifier: BSD-3-Clause
r"""Float32 parity for the two line-flux operators #1206 repairs (regression pins).

This module owns the Cue ``predict_line_fluxes`` float32 check: that the operator runs at
all in pure float32 (finite, non-zero, dtype-proven) and tracks float64 in norm
(``test_predict_line_fluxes_cue_float32_tracks_float64``). The feature-precomp line path
is pinned in ``test_float32_fitting_path_seams.py``
(``test_the_feature_precomp_line_path_survives_float32``). This module adds the
**accuracy** and **float64-regression** bar on each operator's flux and gradient, and
that float64 itself has not moved.

Two operators, matching the two channel families a line fit can select
(``loss_functions.py`` dispatches on ``model._has_line_catalog()``):

* **Cue** (a backend publishing a discrete line catalog) -> ``predict_line_fluxes``,
  the exact operator of ``test_the_discrete_line_catalog_operator_survives_float32``.
* **wNE baked-in** (lines baked into the SSP templates, no catalog) ->
  ``measure_line_fluxes(approx=True)``, the FeaturePrecomp window-LUT operator
  ``Fitter(approx="auto")`` resolves to and that
  ``test_the_feature_precomp_line_path_survives_float32`` exercises through a full
  fit. This module calls the operator directly rather than through ``Fitter``, so a
  failure here localizes to the operator itself.

**float64 reference values.** ``_CUE_F64_REF`` and ``_WNE_F64_REF`` are
``predict_line_fluxes`` / ``measure_line_fluxes(approx=True)`` on the exact models
below, computed on ``origin/main`` at commit ``18cf9fb9ec73e5b2010b278f21b7c473431ae800``
(2026-09-11, before the #1206 line-channel fix -- commits ``97a1e892a`` /
``d67a46cf5`` / ``f0fc015d8`` / ``e24d44a6d``, cherry-picked from
``float32-line-channel-fix`` onto this branch), with

.. code-block:: bash

    PYTHONPATH=src taskset -c 0-3 env JAX_PLATFORMS=cpu \
        .venv/bin/python /tmp/f1206_ab_probe.py /tmp/f1206_ab_main.npz

hardcoded to 12 significant digits. A cross-tree float64 A/B of 8 representative
line-channel arrays (this pair plus the discrete catalog, the fast nebular grid, the
exact wNE window path, and the dormant ``line_precompute`` table) between that
capture and this branch found **4 of 8 bit-identical** by ``np.array_equal`` and a
**maximum relative movement of 3.14e-14** on the rest -- both operators measured here
were among the moved four (``predict_line_fluxes`` 7.17e-15,
``measure_line_fluxes(approx=True)`` bit-identical), comfortably inside the
``rtol <= 1e-12`` no-behavioral-change bar (#1206) and consistent with commit
``97a1e892a``'s own published cross-tree A/B (71/116 bit-identical, <= 3.8e-14
elsewhere): a peak-normalized log-space regrouping is not bit-exact with the linear
form it replaces even in float64, only equal to within rounding.
"""

from __future__ import annotations

import gc

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri import DEFAULT, Fixed, SEDModel, Uniform
from tengri.observation import Observation, Photometry
from tengri.observation.line_measurement import default_line_defs

pytestmark = pytest.mark.regression_bug

_PHOT2 = ["sdss_g", "sdss_r"]
_LINE_WAVES = np.array([4862.68, 5008.24, 6564.61, 6585.28])
_LINE_NAMES = ("Hbeta", "OIII_5007", "Halpha", "NII_6584")
_SSP_WNE = "data/ssp_prsc_miles_chabrier_wNE_logGasU-3.0_logGasZ0.0.h5"

_DUST_FREE = {
    "type": "two_component",
    "law": "calzetti",
    "all_params": Fixed(DEFAULT),
    "tau_diff": Uniform(0.0, 1.5),
    "tau_bc": 0.0,
}

#: ``predict_line_fluxes`` on the Cue model, float64. Re-taken on this branch for
#: #2517, which adds the photon and massive-neutrino density terms to ``E(z)``: the
#: luminosity distance at z=0.1 (``_base``'s fixed redshift) shifts by a few parts in
#: 1e4, and both operators pinned here return observed-frame fluxes carrying the
#: ``(1+z)/(4 pi d_L^2)`` dimming factor (max relative movement 2.27e-4, matching the
#: luminosity-distance shift). 17 significant digits.
#:
#: Re-taken again (one-Lyman-edge L2 brief, 2026-10): ``fit_ionizing_spectrum``'s
#: ``gas_logqion`` integral (``components/nebular/ionizing_spectrum.py``) now
#: routes through ``tengri.components.lyc.edge_trapezoid(side="ionizing")``
#: instead of a hard ``wave <= HI_LIMIT`` mask + plain trapezoid, picking up the
#: #537 partial-bin Lyman correction it never had. This model's Cue backend
#: reads ``gas_logqion`` per (metallicity, age) bin from the resulting
#: ``logqion_table`` (the ``ssp_weights``/``ssp_log_ages_yr`` high-level path in
#: ``nebular/component.py``, active whenever ``StellarSEDComponent`` publishes
#: ``age_weights`` -- true here), not from the bit-identical
#: ``_integrate_nion_log10`` scalar fallback, so this reference moves even
#: though that other Q_H computation does not.
#:
#: Decomposition (isolated by monkeypatching ``CueBackend._logqion_table`` alone
#: on ``data/fsps_prsc_miles_chabrier.h5``, keeping ``_ionspec_table`` --
#: the 7 power-law SHAPE parameters -- untouched): patching only
#: ``_logqion_table`` back to the pre-fix formula reproduces the OLD reference
#: below to EXACT bit-identity (max relative diff 0.0), so 100% of the shift is
#: ``logqion_table`` (max abs diff 0.054 dex, mean 0.016 dex over valid
#: (metallicity, age) bins) and 0% is the shape parameters -- consistent with
#: the source diff, which touches only the ``Q_total``/``log_qion`` block and
#: leaves the (earlier, independent) segment power-law fit untouched. Old ->
#: new (max relative movement across the 4 lines 1.737e-2, i.e. the reason for
#: this re-take, not an unrelated regression):
#: [4.812464808957834e-16, 5.883964125382075e-16, 1.6985691572175287e-15,
#: 5.3145048745591e-16] -> [4.896033417598987e-16, 5.986139354661126e-16,
#: 1.7280648661285269e-15, 5.40679142534215e-16]. 17 significant digits.
#:
#: Re-taken for the vacuum-wavelength fix: Cue's air line catalog is now converted with
#: the IAU relation (Morton 2000 / Ciddor 1996) instead of Edlen (1953), which moves each
#: line ~0.01 A and so its sampled continuum/filter weight by 1e-8 relative (max 1.02e-8):
#: [4.896033417598987e-16, 5.986139354661126e-16, 1.7280648661285269e-15,
#: 5.40679142534215e-16] -> the values below.
#: Re-captured for the young-sliver integral (#2635): the [0, age0] sliver is
#: integrated from the SFH instead of held at SFR(age0); the ionizing stars sit in
#: that sliver, so line fluxes move by up to 2e-5 relative (continuum <= 2e-6).
#: Re-captured for all-ages LyC: Cue counts ionizing photons from every stellar
#: age by default, so the SSP bins older than 100 Myr in this SFH add their small
#: share of Q_H and the line fluxes move by up to 4.4e-7 relative. The previous
#: values are kept as ``_CUE_F64_REF_100MYR_CUT`` and are reproduced exactly with
#: ``neb={'lyc_max_age_yr': 1e8}``.
#: Re-pinned after the Cue float64 move (#3253): float64 Cue no longer rounds its weights
#: to float32, so every line moves by -8e-8 to -2.9e-7 relative (values before:
#: 4.895990747024662e-16, 5.986024961156531e-16, 1.7280498511462056e-15, 5.406742570472271e-16).
# Re-pinned after #3792 (PCHIP metallicity read of the Cue ionizing tables, owner-accepted).
# Re-captured on the merged tree (#3792 PCHIP metallicity read, #3573 per-age default),
# Mac jax 0.11.1, twice bit-identical.
_CUE_F64_REF = np.array(
    [
        4.905705933551089e-16,
        6.105135698646119e-16,
        1.7318360789040648e-15,
        5.454795404867996e-16,
    ]
)

#: The 100 Myr-cut reference: ``_CUE_F64_REF`` as captured before Cue counted every
#: stellar age. ``lyc_max_age_yr=1e8`` must reproduce it exactly. Re-pinned after the Cue
#: float64 move (#3253): -3e-7 to -5e-7 relative (values before: 4.895990718894339e-16,
#: 5.986027602596631e-16, 1.7280498380004032e-15, 5.406742978989404e-16).
# Re-captured on the merged tree (#3792 PCHIP metallicity read, #3573 per-age default),
# Mac jax 0.11.1, twice bit-identical.
_CUE_F64_REF_100MYR_CUT = np.array(
    [
        4.905704794902228e-16,
        6.105135698079278e-16,
        1.7318356707563099e-15,
        5.454794755001126e-16,
    ]
)

#: ``measure_line_fluxes(..., approx=True)`` on the wNE model, float64: the window-LUT
#: operator, with the dust screen applied across each window as the exact path applies
#: it (re-pinned for #2677; the earlier values took the screen at the window center and
#: moved [N II] 6584 by +13 %), and each window mean defined as the wavelength integral
#: ``∫F W dλ / ∫W dλ`` (trapezoid on the wavelength differences, 1 Å sigmoid edges).
#: Relative to the pixel-count mean (Hβ 2.769656969949378e-16, [O III] 5007
#: 4.085943225429073e-16, Hα 1.3469922014700263e-15, [N II] 6584 3.219346394066372e-18)
#: the values move by +7.2e-6, -3.2e-6, +1.1e-5 and -1.7e-3. The exact path
#: (``approx=False``) on the same model is pinned against a numpy implementation of the
#: integral definition in ``test_bug_2588_c94_beta_and_window_means.py``. 17 significant digits.
# Re-pinned for #2802: the line-flux windows are hard (exact over the band, as the
# spectral indices are since #2637) instead of 1 A sigmoid edges. Old -> new:
# Hbeta 2.7697e-16 -> 2.7542e-16 (-0.56 %), OIII 5007 4.0861e-16 -> 4.0760e-16
# (-0.25 %), Halpha 1.3472e-15 -> 1.3444e-15 (-0.21 %), NII 6584 2.834e-18 ->
# -3.364e-17 (a faint line at the continuum-subtraction noise level: the change is
# 3.6e-17 absolute, so its relative change is not meaningful and the sign flips).
# Re-captured on the merged tree (main @ 92fe5662e, #2694 young-sliver SFH integral,
# closes #2635, plus this PR's #2802 hard windows). Old (#2802 pin) -> new, relative:
# Hbeta 2.754158873744077e-16 -> 2.7541036805062576e-16 (-2.0e-5), OIII 5007
# 4.0759938866970014e-16 -> 4.075921813562496e-16 (-1.8e-5), Halpha
# 1.3443908408335518e-15 -> 1.3443733651475604e-15 (-1.3e-5), NII 6584
# -3.363701233348562e-17 -> -3.3636346467589785e-17 (-2.0e-5 of a sign-flipped
# noise-level line). The #2694 shift is the young-sliver integral; the #2802 shift
# from the pre-merge main pin (-0.56 % Hbeta) is recorded above. CUE pins unchanged.
# Re-pinned 2026-11-15 after #3434 (in #3462): no metallicity scatter at fixed Z
# moves this by +2.265% (Hbeta), +2.329% ([O III] 5007), +1.581% (Halpha), +2.623% ([N II]).
# Re-pinned 2026-11-16 for #3541 (native slopes): the undeclared metallicity read is now the
# Hermite of (values, native PCHIP slopes), which moves the float64 wNE fluxes by -1.57e-4
# (Hbeta), -6.1e-7 ([O III] 5007), -2.3e-7 (Halpha), -1.85e-4 ([N II]). Rel tol unchanged.
_WNE_F64_REF = np.array(
    [
        2.8160429190172966e-16,
        4.1708302653739363e-16,
        1.3656330410685278e-15,
        -3.451217922839727e-17,
    ]
)

#: Relative sigma for the synthetic chi-square target the gradient checks use: not a
#: mock (no noise draw), just an offset target so the chi-square has non-trivial
#: curvature at the evaluation point (a target equal to the prediction gives an
#: identically-zero gradient there by construction, which tests nothing).
_CHI2_OFFSET = 1.1
_CHI2_SIGMA_FRAC = 0.1


def _base(zspec):
    return dict(
        sfh={
            "type": "delayed",
            "all_params": Fixed(DEFAULT),
            "log_total_mass": Uniform(9.0, 11.0),
            "tau_gyr": 1.0,
            "age_gyr": 5.0,
        },
        redshift=zspec,
    )


def _truth(sed):
    """Standardized-origin truth dict, free parameters only.

    Both ``_cue_model`` and ``_wne_model`` build with ``approx=None`` (the
    exact path), so ``predict_line_fluxes`` / ``measure_line_fluxes`` reach
    ``predict_state``, which merges ``{**fixed_values, **params}`` itself --
    the fast nebular grid path's no-state ``_compute_log_nion`` fallback this
    docstring used to warn about only applies once ``enable_fast_nebular`` /
    ``FeaturePrecomp`` is engaged, which neither model here is. A dict that
    already carries a Fixed key (as ``resolve_fixed_params`` used to return)
    is refused on presence at these public surfaces (#2296); free-only is
    both correct and sufficient here.
    """
    return {
        n: float(sed.spec._distributions[n].unstandardize(jnp.asarray(0.0)))
        for n in sed.spec.free_params
    }


def _cue_model(ssp_bare, **neb_extra):
    return SEDModel.build(
        ssp_data=ssp_bare,
        observation=Observation(photometry=Photometry.from_names(_PHOT2)),
        approx=None,
        **_base(Fixed(0.1)),
        dust_attenuation=_DUST_FREE,
        neb={
            "type": "cue",
            "ionizing_combine": "per_age",
            **neb_extra,
            "all_params": Fixed(DEFAULT),
        },
    )


def _wne_model(ssp_wne):
    return SEDModel.build(
        ssp_data=ssp_wne,
        observation=Observation(photometry=Photometry.from_names(_PHOT2)),
        approx=None,
        **_base(Fixed(0.1)),
        dust_attenuation=_DUST_FREE,
        neb={"type": "none"},
    )


@pytest.fixture(scope="module")
def ssp_bare():
    from tengri.components.stellar.sps.dsps_wrapper import load_ssp_data

    return load_ssp_data("data/fsps_prsc_miles_chabrier.h5")


@pytest.fixture(scope="module")
def ssp_wne():
    from tengri.components.stellar.sps.dsps_wrapper import load_ssp_data

    return load_ssp_data(_SSP_WNE)


def _cue_chi2(log_mass, sed, truth, obs, sigma):
    p = dict(truth, sfh_delayed_log_total_mass=log_mass)
    pred = sed.predict_line_fluxes(p, target_wavelengths=jnp.asarray(_LINE_WAVES))
    return jnp.sum(((pred - obs) / sigma) ** 2)


def _wne_chi2(log_mass, sed, truth, line_defs, obs, sigma):
    p = dict(truth, sfh_delayed_log_total_mass=log_mass)
    pred = sed.measure_line_fluxes(p, line_defs, approx=True)
    return jnp.sum(((pred - obs) / sigma) ** 2)


def test_predict_line_fluxes_cue_float32_tracks_float64(ssp_bare):
    """The Cue ``predict_line_fluxes`` operator: float64 unchanged, float32 usable.

    ``test_the_discrete_line_catalog_operator_survives_float32`` establishes finite
    and non-zero at one seed; this pins float64 against the pre-fix origin/main
    capture and adds a numeric accuracy bar (rtol <= 3e-3), the same class of bound
    ``test_float32_fitting_path_seams.py`` uses elsewhere in this tree.

    Measured on this tree (re-taken alongside the ``_CUE_F64_REF`` re-take
    above; the physics change there shifts float64 and float32 together, so
    the ratio barely moves): componentwise relative error
    ``[2.93e-05 2.99e-05 1.66e-05 7.41e-08]``, worst case 2.99e-05, two orders
    of magnitude inside the 3e-3 bar.
    """
    jax.clear_caches()
    gc.collect()

    with jax.enable_x64(True):
        sed64 = _cue_model(ssp_bare)
        truth64 = _truth(sed64)
        f64 = sed64.predict_line_fluxes(truth64, target_wavelengths=jnp.asarray(_LINE_WAVES))
        dtype64 = f64.dtype
        f64 = np.asarray(f64, dtype=np.float64)

    np.testing.assert_allclose(
        f64,
        _CUE_F64_REF,
        rtol=1e-9,
        err_msg=(
            "float64 predict_line_fluxes (Cue) moved vs the origin/main reference "
            "captured before the #1206 line-channel fix"
        ),
    )
    with jax.enable_x64(True):
        sed_cut = _cue_model(ssp_bare, lyc_max_age_yr=1e8)
        f_cut = np.asarray(
            sed_cut.predict_line_fluxes(
                _truth(sed_cut), target_wavelengths=jnp.asarray(_LINE_WAVES)
            ),
            dtype=np.float64,
        )
    np.testing.assert_allclose(
        f_cut,
        _CUE_F64_REF_100MYR_CUT,
        rtol=1e-9,
        err_msg="lyc_max_age_yr=1e8 no longer reproduces the 100 Myr-cut Cue line fluxes",
    )

    with jax.enable_x64(False):
        sed32 = _cue_model(ssp_bare)
        truth32 = _truth(sed32)
        f32 = sed32.predict_line_fluxes(truth32, target_wavelengths=jnp.asarray(_LINE_WAVES))
        dtype32 = f32.dtype
        f32 = np.asarray(f32, dtype=np.float64)

    # #1840: tengri/__init__.py re-enables x64 on import, so the config flag lies;
    # the returned array's dtype is the only admissible proof of precision.
    assert dtype32 == jnp.float32 and dtype64 == jnp.float64, (
        f"precision not established from the returned arrays: f32 arm gave {dtype32}, "
        f"f64 arm gave {dtype64}"
    )
    assert np.all(np.isfinite(f32)), f"float32 predict_line_fluxes is non-finite: {f32}"
    assert np.all(f32 != 0.0), f"float32 predict_line_fluxes is identically zero: {f32}"
    rel = np.abs(f32 - f64) / np.abs(f64)
    assert np.all(rel <= 3e-3), (
        f"float32 predict_line_fluxes disagrees with float64 by up to {rel.max():.2e} "
        f"(f32={f32}, f64={f64})"
    )
    # The vector bar: the metric a sampler consumes. Componentwise alone can hide one
    # wrong direction inside a large norm; the norm alone can hide a small component.
    rel_norm = np.linalg.norm(f32 - f64) / np.linalg.norm(f64)
    assert rel_norm < 1e-4, (
        f"float32 predict_line_fluxes disagrees with float64 by {rel_norm:.2e} in norm "
        f"(f32={f32}, f64={f64})"
    )


def test_predict_line_fluxes_cue_grad_float32_tracks_float64(ssp_bare):
    """Gradient of the Cue line-channel chi-square: finite, float32 tracks float64.

    Measured on this tree: ``d(chi2)/d(log_total_mass)`` = -184.2068 (float64),
    -184.2024 (float32), relative error 2.40e-05.
    """
    jax.clear_caches()
    gc.collect()

    with jax.enable_x64(True):
        sed64 = _cue_model(ssp_bare)
        truth64 = _truth(sed64)
        f64 = np.asarray(
            sed64.predict_line_fluxes(truth64, target_wavelengths=jnp.asarray(_LINE_WAVES)),
            dtype=np.float64,
        )
        obs64 = jnp.asarray(f64 * _CHI2_OFFSET)
        sigma64 = jnp.asarray(_CHI2_SIGMA_FRAC * np.abs(f64))
        mass0 = float(truth64["sfh_delayed_log_total_mass"])
        g64 = float(jax.grad(_cue_chi2)(jnp.asarray(mass0), sed64, truth64, obs64, sigma64))

    with jax.enable_x64(False):
        sed32 = _cue_model(ssp_bare)
        truth32 = _truth(sed32)
        obs32 = jnp.asarray(obs64, dtype=jnp.float32)
        sigma32 = jnp.asarray(sigma64, dtype=jnp.float32)
        g32 = jax.grad(_cue_chi2)(
            jnp.asarray(mass0, dtype=jnp.float32), sed32, truth32, obs32, sigma32
        )
        dtype32 = g32.dtype
        g32 = float(g32)

    assert dtype32 == jnp.float32, f"gradient did not run in float32: {dtype32}"
    assert np.isfinite(g32), f"float32 chi-square gradient is non-finite: {g32}"
    assert g32 != 0.0, "float32 chi-square gradient is identically zero"
    rel = abs(g32 - g64) / max(abs(g64), 1e-300)
    assert rel <= 1e-2, (
        f"float32 chi-square gradient disagrees with float64 by {rel:.2e} (f32={g32}, f64={g64})"
    )


def test_measure_line_fluxes_approx_wne_float32_tracks_float64(ssp_wne):
    """The wNE ``measure_line_fluxes(approx=True)`` operator: float64 unchanged,
    float32 usable.

    ``test_the_feature_precomp_line_path_survives_float32`` establishes this through
    a full default (``approx="auto"``) ``Fitter`` gradient; this calls the operator
    directly so a failure localizes to it rather than to the fit machinery around it.

    Measured on this tree: componentwise relative error
    ``[8.09e-06 7.28e-06 9.89e-06 1.70e-03]``, worst case 1.70e-03 (the faint
    NII_6584 line, the smallest flux of the four), inside the 3e-3 bar.
    """
    jax.clear_caches()
    gc.collect()

    line_defs = default_line_defs(_LINE_WAVES, _LINE_NAMES)

    with jax.enable_x64(True):
        sed64 = _wne_model(ssp_wne)
        truth64 = _truth(sed64)
        f64 = sed64.measure_line_fluxes(truth64, line_defs, approx=True)
        dtype64 = f64.dtype
        f64 = np.asarray(f64, dtype=np.float64)

    np.testing.assert_allclose(
        f64,
        _WNE_F64_REF,
        rtol=1e-9,
        err_msg=(
            "float64 measure_line_fluxes(approx=True) (wNE) moved vs the pinned "
            "float64 reference of the wavelength-integral window mean"
        ),
    )

    with jax.enable_x64(False):
        sed32 = _wne_model(ssp_wne)
        truth32 = _truth(sed32)
        f32 = sed32.measure_line_fluxes(truth32, line_defs, approx=True)
        dtype32 = f32.dtype
        f32 = np.asarray(f32, dtype=np.float64)

    assert dtype32 == jnp.float32 and dtype64 == jnp.float64, (
        f"precision not established from the returned arrays: f32 arm gave {dtype32}, "
        f"f64 arm gave {dtype64}"
    )
    assert np.all(np.isfinite(f32)), (
        f"float32 measure_line_fluxes(approx=True) is non-finite: {f32}"
    )
    assert np.all(f32 != 0.0), (
        f"float32 measure_line_fluxes(approx=True) is identically zero: {f32}"
    )
    rel = np.abs(f32 - f64) / np.abs(f64)
    assert np.all(rel <= 3e-3), (
        f"float32 measure_line_fluxes(approx=True) disagrees with float64 by up to "
        f"{rel.max():.2e} (f32={f32}, f64={f64})"
    )


def test_measure_line_fluxes_approx_wne_grad_float32_tracks_float64(ssp_wne):
    """Gradient of the wNE FeaturePrecomp line-channel chi-square: finite, tracks.

    Measured on this tree: ``d(chi2)/d(log_total_mass)`` = -184.2068 (float64),
    -183.5021 (float32), relative error 3.83e-03, inside the 1e-2 bar and the
    largest of the four gradient checks in this module -- consistent with this
    being the operator whose overflow (``total_mass * L_sun`` in the window LUT,
    Defect 2) sits deepest in the chain the chi-square gradient differentiates
    through.
    """
    jax.clear_caches()
    gc.collect()

    line_defs = default_line_defs(_LINE_WAVES, _LINE_NAMES)

    with jax.enable_x64(True):
        sed64 = _wne_model(ssp_wne)
        truth64 = _truth(sed64)
        f64 = np.asarray(sed64.measure_line_fluxes(truth64, line_defs, approx=True))
        obs64 = jnp.asarray(f64 * _CHI2_OFFSET)
        sigma64 = jnp.asarray(_CHI2_SIGMA_FRAC * np.abs(f64))
        mass0 = float(truth64["sfh_delayed_log_total_mass"])
        g64 = float(
            jax.grad(_wne_chi2)(jnp.asarray(mass0), sed64, truth64, line_defs, obs64, sigma64)
        )

    with jax.enable_x64(False):
        sed32 = _wne_model(ssp_wne)
        truth32 = _truth(sed32)
        obs32 = jnp.asarray(obs64, dtype=jnp.float32)
        sigma32 = jnp.asarray(sigma64, dtype=jnp.float32)
        g32 = jax.grad(_wne_chi2)(
            jnp.asarray(mass0, dtype=jnp.float32), sed32, truth32, line_defs, obs32, sigma32
        )
        dtype32 = g32.dtype
        g32 = float(g32)

    assert dtype32 == jnp.float32, f"gradient did not run in float32: {dtype32}"
    assert np.isfinite(g32), f"float32 chi-square gradient is non-finite: {g32}"
    assert g32 != 0.0, "float32 chi-square gradient is identically zero"
    rel = abs(g32 - g64) / max(abs(g64), 1e-300)
    assert rel <= 1e-2, (
        f"float32 chi-square gradient disagrees with float64 by {rel:.2e} (f32={g32}, f64={g64})"
    )

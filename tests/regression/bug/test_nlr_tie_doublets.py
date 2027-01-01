# SPDX-License-Identifier: BSD-3-Clause
"""Tied NLR forbidden doublets: tracer-safe jit/vmap plus atomic ratios.

The [O III] 5007/4959 ratio (2.98) is from Storey & Zeippen (2000, MNRAS 312,
813). The [N II] 6584/6548 (2.94) and [O I] 6300/6363 (3.00) values are
shortcuts without a verified primary source (see nlr.py and REPORT.md).
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri.components.agn.nlr import compute_nlr_sed

WAVE = jnp.linspace(3000, 8000, 5000)
L_BOL = 45.0  # log10(erg/s)
CF = 0.1
EFF = 0.1
FWHM = 500.0


def _sed(tie_doublets):
    return compute_nlr_sed(
        WAVE,
        L_BOL,
        covering_fraction=CF,
        line_efficiency=EFF,
        fwhm_kms=FWHM,
        tie_doublets=tie_doublets,
    )


def _measure_ratio(sed_fn, wave_strong, wave_weak, fwhm_meas):
    """Trapezoid-integrated L_lambda line-flux ratio (strong / weak)."""

    def integrate_line(center):
        fwhm_aa = center * fwhm_meas / 3e5
        sigma_aa = fwhm_aa / 2.35482
        grid = jnp.linspace(center - 5 * sigma_aa, center + 5 * sigma_aa, 1000)
        flux_nu = np.asarray(sed_fn(grid, L_BOL, CF, EFF, fwhm_meas))
        w_aa = np.asarray(grid)
        # Integral L_nu d_nu = Integral (L_nu * c / lambda^2) d_lambda
        return np.trapezoid(flux_nu / w_aa**2, w_aa)

    return integrate_line(wave_strong) / integrate_line(wave_weak)


# Small FWHM so the doublet members do not blend.
FWHM_MEAS = 10.0


def _ratios(tie_doublets):
    def sed_fn(grid, lb, c, e, f):
        return compute_nlr_sed(
            grid,
            lb,
            covering_fraction=c,
            line_efficiency=e,
            fwhm_kms=f,
            tie_doublets=tie_doublets,
        )

    return {
        "oiii": _measure_ratio(sed_fn, 5008.24, 4960.30, FWHM_MEAS),
        "nii": _measure_ratio(sed_fn, 6585.28, 6549.86, FWHM_MEAS),
        "oi": _measure_ratio(sed_fn, 6302.05, 6365.6364, FWHM_MEAS),
    }


@pytest.mark.contract
def test_nlr_tie_doublets_default_is_a42():
    # tie_doublets=False is bit-identical to omitting the keyword.
    np.testing.assert_allclose(
        _sed(False),
        compute_nlr_sed(WAVE, L_BOL, covering_fraction=CF, line_efficiency=EFF, fwhm_kms=FWHM),
        atol=0,
        rtol=0,
    )

    # Default (empirical Richardson+2014 a42) doublet ratios: ratios of the
    # tabulated fluxes, given here to 5 significant figures.
    ratios = _ratios(False)
    np.testing.assert_allclose(ratios["oiii"], 2.9721, rtol=1e-4)
    np.testing.assert_allclose(ratios["nii"], 2.6962, rtol=1e-4)
    np.testing.assert_allclose(ratios["oi"], 3.6667, rtol=1e-4)


@pytest.mark.contract
def test_nlr_tie_doublets_tied_ratios():
    ratios = _ratios(True)
    # Theoretical ratios: [O III] 2.98 (Storey & Zeippen 2000), [N II] 2.94,
    # [O I] 3.00 (shortcuts, see nlr.py / REPORT.md).
    np.testing.assert_allclose(ratios["oiii"], 2.98, rtol=1e-3)
    np.testing.assert_allclose(ratios["nii"], 2.94, rtol=1e-3)
    np.testing.assert_allclose(ratios["oi"], 3.00, rtol=1e-3)


@pytest.mark.contract
def test_nlr_tie_doublets_traced_jit_matches_eager():
    # tie_doublets passed as a traced array (jnp.array(1.0)), not static.
    jit_sed = jax.jit(compute_nlr_sed)
    out_traced = jit_sed(
        WAVE,
        L_BOL,
        covering_fraction=CF,
        line_efficiency=EFF,
        fwhm_kms=FWHM,
        tie_doublets=jnp.array(1.0),
    )
    out_eager = _sed(True)
    np.testing.assert_allclose(np.asarray(out_traced), np.asarray(out_eager), rtol=1e-12, atol=0)


@pytest.mark.contract
def test_nlr_tie_doublets_vmap_gives_both_ratio_sets():
    ties = jnp.array([0.0, 1.0])
    outs = jax.vmap(
        lambda t: compute_nlr_sed(
            WAVE,
            L_BOL,
            covering_fraction=CF,
            line_efficiency=EFF,
            fwhm_kms=FWHM,
            tie_doublets=t,
        )
    )(ties)
    assert outs.shape == (2, WAVE.shape[0])
    # tie=0.0 yields the empirical (untied) set, tie=1.0 yields the tied set.
    np.testing.assert_allclose(np.asarray(outs[0]), np.asarray(_sed(False)), rtol=0, atol=0)
    np.testing.assert_allclose(np.asarray(outs[1]), np.asarray(_sed(True)), rtol=0, atol=0)

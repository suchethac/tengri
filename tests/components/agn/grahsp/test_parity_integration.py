# SPDX-License-Identifier: BSD-3-Clause
"""Integration tests for the GRAHSP parity implementation (Balmer continuum, MN12
template torus, Veron-Cetty FeII, Netzer disc).

Verifies the four upstream-faithful variants flow through the full
``model`` / ``component`` / ``registry`` chain — not just their isolated physics
functions — so they survive inference.
"""

from __future__ import annotations

import chex
import jax
import jax.numpy as jnp
import numpy as np
import pytest

pytestmark = pytest.mark.contract


WAVE_AA = jnp.logspace(2.0, 6.0, 400)  # 100 Å -> 1e6 Å


def _compute(**kw):
    from tengri.components.agn.grahsp.model import compute_grahsp_sed

    return np.asarray(compute_grahsp_sed(WAVE_AA, agn_log_lbol=45.0, **kw))


def test_all_variants_finite_and_nonzero():
    base = _compute()
    chex.assert_tree_all_finite(base)
    assert (base > 0).any()
    for label, kw in [
        ("balmer", dict(agn_grahsp_a_bc=1.0)),
        ("mn12_torus", dict(torus_model="mn12")),
        ("mn12_tor_temp_pos", dict(torus_model="mn12", agn_grahsp_tor_temp=0.5)),
        ("mn12_tor_temp_neg", dict(torus_model="mn12", agn_grahsp_tor_temp=-0.5)),
        ("veroncetty", dict(feii_template="veroncetty2004")),
        ("netzer_disc", dict(disc_model="netzer")),
        ("netzer_disc_hi", dict(disc_model="netzer", disc_m="9.0", disc_a="0.998")),
    ]:
        out = _compute(**kw)
        chex.assert_tree_all_finite(out)
        assert (out > 0).any(), f"{label} produced an all-zero SED"


def test_balmer_adds_flux_below_edge():
    """Turning on the Balmer continuum must add flux blueward of 3646 Å."""
    off = _compute(agn_grahsp_a_bc=0.0)
    on = _compute(agn_grahsp_a_bc=2.0)
    below = np.asarray(WAVE_AA) < 3646.0
    # Net flux below the Balmer edge increases (the BB+truncation is positive).
    assert on[below].sum() > off[below].sum()


def test_veroncetty_differs_from_bruhweiler():
    """The two FeII templates must produce measurably different SEDs."""
    bv = _compute(feii_template="bruhweiler2008", agn_grahsp_a_feii=10.0)
    vc = _compute(feii_template="veroncetty2004", agn_grahsp_a_feii=10.0)
    assert not np.allclose(bv, vc, rtol=1e-3)


def test_registry_forwards_new_params():
    """The registered ``grahsp`` entry point must forward the new kwargs."""
    import warnings

    from tengri.components.agn.unified import resolve_agn_model

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        fn = resolve_agn_model("grahsp")
    assert callable(fn)
    out_default = np.asarray(fn(WAVE_AA, agn_log_lbol=45.0))
    out_mn12 = np.asarray(fn(WAVE_AA, agn_log_lbol=45.0, torus_model="mn12"))
    out_disc = np.asarray(fn(WAVE_AA, agn_log_lbol=45.0, disc_model="netzer"))
    chex.assert_tree_all_finite(out_mn12)
    chex.assert_tree_all_finite(out_disc)
    # Variant selection actually changes the SED.
    assert not np.allclose(out_default, out_mn12)
    assert not np.allclose(out_default, out_disc)


def test_grad_flows_through_new_params():
    """Gradients w.r.t. the new continuous params are finite."""
    from tengri.components.agn.grahsp.model import compute_grahsp_sed

    g_bc = jax.grad(
        lambda a: jnp.sum(
            compute_grahsp_sed(WAVE_AA, agn_grahsp_log_l5100=44.0, agn_grahsp_a_bc=a)
        )
    )(0.5)
    g_tt = jax.grad(
        lambda t: jnp.sum(
            compute_grahsp_sed(
                WAVE_AA, agn_grahsp_log_l5100=44.0, torus_model="mn12", agn_grahsp_tor_temp=t
            )
        )
    )(0.3)
    assert np.isfinite(float(g_bc))
    assert np.any(float(g_bc) != 0.0), (
        "`float(g_bc)` is identically zero — finite is not enough, "
        "a value that has collapsed to zero is as unusable as a NaN one (#2100)"
    )
    assert np.isfinite(float(g_tt))
    assert np.any(float(g_tt) != 0.0), (
        "`float(g_tt)` is identically zero — finite is not enough, "
        "a value that has collapsed to zero is as unusable as a NaN one (#2100)"
    )


@pytest.mark.parametrize("torus_model", ["gaussian", "mn12"])
def test_strong_negative_si_never_drives_torus_negative(torus_model):
    """A strong silicate-absorption fit must not make the total torus L_lambda
    negative — upstream's ``mask_negative`` clip is preserved at the component."""
    from tengri.components.agn.grahsp.model import GRAHSPParams, evaluate_grahsp_agn
    from tengri.components.agn.grahsp.templates import load_grahsp_templates

    wave = jnp.logspace(3.0, 5.5, 600)  # 1000 Å - ~30 um
    params = GRAHSPParams(l5100=1e44, si=-4.0, fcov=0.9, torus_model=torus_model)
    sed = evaluate_grahsp_agn(wave, params, load_grahsp_templates())
    total_torus = np.asarray(sed.torus + sed.si)
    assert (total_torus >= -1e-6 * np.abs(total_torus).max()).all()


def test_ratio_tor_bbb_and_frac_agn_tor():
    """The new bolometric diagnostics behave sensibly."""
    from tengri.components.agn.grahsp.bolometric import frac_agn_tor, ratio_tor_bbb

    assert float(ratio_tor_bbb(2.0, 4.0)) == pytest.approx(0.5)
    assert float(ratio_tor_bbb(1.0, 0.0)) == 0.0  # guarded denominator
    assert float(frac_agn_tor(3.0, 1.0)) == pytest.approx(0.75)
    assert float(frac_agn_tor(0.0, 0.0)) == 0.0

# SPDX-License-Identifier: BSD-3-Clause
"""Issue #4082: the AGN radio jet must differentiate w.r.t. ``agn_log_lbol``.

The AGN component publishes ``L_agn_bol`` under ``lax.stop_gradient`` (it is
~1e46 erg/s and ``inf`` in float32) alongside a differentiable
``log_L_agn_bol``. Radio used to hand that log companion to the kernels only
in float32, so a float64 SKIRTOR (no 4400 A disc anchor) jet had an exactly
zero gradient; the fallback B-band bolometric correction is the only AGN
radio route in that configuration. This regression pins the float64 gradient
against a central finite difference and checks that switching to the log path
leaves the float64 SED unchanged to numerical precision.
"""

from __future__ import annotations

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri import DEFAULT, Fixed, SEDModel
from tengri.components.radio.radio import radio_total

pytestmark = pytest.mark.regression_bug

_LOG_LBOL = 11.5
_H = 1e-4
_RADIO_NU_HZ = 1.4e9
_C_AA = 2.99792458e18


def _model(ssp):
    """SKIRTOR preset (monolithic, no 4400 A anchor) plus the AGN radio jet."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return SEDModel.build(
            ssp_data=ssp,
            sfh={"type": "const", "all_params": Fixed(DEFAULT)},
            agn={
                "type": "skirtor",
                "agn_log_lbol": Fixed(_LOG_LBOL),
                "all_params": Fixed(DEFAULT),
            },
            radio={
                "sf": {"type": "none"},
                "agn": {"type": "powerlaw"},
                "all_params": Fixed(DEFAULT),
            },
            redshift=Fixed(0.05),
        )


def _radio_lnu(model, log_lbol):
    """Radio SED [erg/s/Hz] with ``agn_log_lbol`` threaded as a traced Fixed value."""
    fixed = dict(model.spec.get_fixed_values())
    fixed["agn_log_lbol"] = jnp.asarray(log_lbol)
    state = model.predict_state({}, fixed_values=fixed)
    return state.derived["sed_radio"]


def test_radio_jet_gradient_matches_fd_and_log_path_preserves_f64_sed(synthetic_ssp_wide):
    """d log10(L_radio)/d agn_log_lbol is finite, non-zero and FD-correct in float64."""
    model = _model(synthetic_ssp_wide)
    base = model.predict_state({})
    wave = jnp.asarray(base.wave)
    index = int(jnp.argmin(jnp.abs(wave - _C_AA / _RADIO_NU_HZ)))

    def target(log_lbol):
        return jnp.log10(_radio_lnu(model, log_lbol)[index])

    lbol = jnp.asarray(_LOG_LBOL)
    grad = jax.grad(target)(lbol)
    assert np.isfinite(float(grad)), f"d log10(L_radio)/d agn_log_lbol = {grad}"
    assert grad != 0.0, f"d log10(L_radio)/d agn_log_lbol = {grad}"
    fd = (target(lbol + _H) - target(lbol - _H)) / (2.0 * _H)
    assert grad == pytest.approx(float(fd), rel=1e-4)

    # Compare against the old linear-input path, evaluated by the same kernel with
    # no log companions: in float64 the two routes must agree to round-off.
    old = radio_total(
        wave,
        L_ir=0.0,
        L_agn_bol=base.derived["L_agn_bol"],
        sfr_mode="none",
        include_freefree=True,
        radio_loudness=jnp.asarray(model.spec.get_fixed_values()["radio_loudness"]),
        alpha_agn=jnp.asarray(model.spec.get_fixed_values()["radio_alpha_agn"]),
        l_bband=base.derived["L_4400_intrinsic"],
        log_nu_cut=jnp.asarray(model.spec.get_fixed_values()["radio_log_nu_cut"]),
        log_L_ir=None,
        log_L_agn_bol=None,
    )
    new = base.derived["sed_radio"]
    keep = np.asarray(new) > 0.0
    max_rel_diff = float(
        np.max(np.abs(np.asarray(new)[keep] - np.asarray(old)[keep]) / np.asarray(old)[keep])
    )
    print(f"max float64 relative difference (log path vs linear path): {max_rel_diff:.3e}")
    assert max_rel_diff <= 1e-12

# SPDX-License-Identifier: BSD-3-Clause
"""Contract: ``bell2003_split`` never double-counts the thermal radio term (ruling R19).

:func:`tengri.radio.radio_sfr_bell2003_split` already allocates 10% of the
Bell (2003) TOTAL L(1.4 GHz), calibrated on L_IR over 8-1000 um (Bell 2003,
Eq. 1; the component's default ``ir_window="tir"``), to a thermal component (Dale & Helou 2002;
Condon 1992 slope). Before this fix, the pipeline unconditionally added a
SECOND, independently-normalized :func:`tengri.radio.radio_freefree`
(Murphy+2011) term on top whenever ``radio={'sf': {'type':
'bell2003_split'}}`` reached the component, because ``include_freefree``
(``RadioSEDComponentConfig``, default ``True``) was never threaded from the
public build path and so always took its class default -- measured at
``ff/sf ~ 0.33-0.36`` (33-36% excess thermal radio flux) at
``L_ir = 1e44 erg/s``.

The fix lives in ``RadioSEDComponentConfig.__post_init__``
(``components/radio/component.py``): ``sfr_mode="bell2003_split"`` now
forces ``include_freefree=False`` unless the caller passes an explicit
``True``, which raises :class:`~tengri.config.exceptions.ConfigError` rather
than silently double-counting (explicit-over-silent, ADR-0011).
"""

from __future__ import annotations

import warnings

import jax
import numpy as np
import pytest

from tengri import DEFAULT, Fixed, SEDModel
from tengri.components.radio.component import RadioSEDComponentConfig
from tengri.config.exceptions import ConfigError
from tengri.observation import Photometry
from tengri.parameters.registry import registry
from tengri.radio import radio_sfr_bell2003_split
from tengri.utils.physics_constants import L_SUN

pytestmark = pytest.mark.contract

#: The radio block edge, ``radio._RADIO_WAVE_MIN_AA`` (100 um): the SED is zero shortward of
#: it, so any comparison must be restricted to the radio band or a false "extra term"
#: would show up as a mismatch in the range where BOTH sides are already zero.
_RADIO_WAVE_MIN_AA = 1.0e6

#: Declared default for radio_q_ir from the registry (Bell 2003: 2.64).
_Q_IR = registry().get("radio_q_ir").prior.value

#: Declared default for radio_alpha_sf from the registry (typical 0.8).
_ALPHA_SF = registry().get("radio_alpha_sf").prior.value


def _tir_luminosity(state) -> float:
    """L_IR over Bell (2003)'s 8-1000 um window [erg/s], integrated from the dust SED.

    Independent of the component: L_nu is linear in nu between grid nodes, the two
    window edges are interpolated, and the trapezoid rule runs over nu.
    """
    c_aa = 2.99792458e18
    wave = np.asarray(state.wave, dtype=float)
    sed = np.asarray(state.derived["sed_dust_ir"], dtype=float)
    nu = c_aa / wave[::-1]
    lnu = sed[::-1]
    nu_lo, nu_hi = c_aa / 1.0e7, c_aa / 8.0e4
    inside = (nu > nu_lo) & (nu < nu_hi)
    nu_w = np.concatenate([[nu_lo], nu[inside], [nu_hi]])
    lnu_w = np.interp(nu_w, nu, lnu)
    return float(np.sum(0.5 * (lnu_w[1:] + lnu_w[:-1]) * np.diff(nu_w)))


def _assert_window_is_tir(state, l_ir_tir: float) -> None:
    """The component read the TIR band, which holds ~94 % of this SED's dust power."""
    published = float(state.derived["radio_L_ir_input"]) * L_SUN
    assert published == pytest.approx(l_ir_tir, rel=1e-4)
    share = l_ir_tir / float(state.derived["L_ir"])
    assert 0.90 < share < 0.97, f"TIR/total dust power {share:.4f}"


def _build(ssp_data, sf_type: str):
    """A dusty, energy-balanced galaxy with a real (nonzero) L_ir, SF radio only."""
    obs = Photometry.from_names(["sdss_g", "sdss_r"])
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="BakedInBackend")
        return SEDModel.build(
            ssp_data=ssp_data,
            observation=obs,
            sfh={
                "type": "delayed",
                "sfh_delayed_log_total_mass": Fixed(10.0),
                "sfh_delayed_tau_gyr": Fixed(1.0),
                "sfh_delayed_age_gyr": Fixed(5.0),
            },
            dust_attenuation={
                "type": "single_component",
                "law": "calzetti",
                "tau_v": Fixed(0.5),
                "all_params": Fixed(DEFAULT),
            },
            dust_emission={"type": "dh02_ce01", "all_params": Fixed(DEFAULT)},
            radio={
                "sf": {"type": sf_type},
                "agn": {"type": "none"},
                "radio_q_ir": Fixed(_Q_IR),
                # bell2003_split reads only q_ir; naming alpha_sf there raises (#3750).
                **({} if sf_type == "bell2003_split" else {"radio_alpha_sf": Fixed(_ALPHA_SF)}),
                "all_params": Fixed(DEFAULT),
            },
            redshift=Fixed(0.0),
        )


def test_bell2003_split_component_equals_direct_function_no_extra_term(ssp_data_bc03):
    """End-to-end ``sed_radio`` == ``radio_sfr_bell2003_split(...)``, no free-free added.

    Mutant (see task report): remove the ``include_freefree`` exclusion in
    ``RadioSEDComponentConfig.__post_init__`` -- this assertion then fails
    because the component output picks up the extra ``radio_freefree`` term.
    """
    model = _build(ssp_data_bc03, "bell2003_split")
    params = model.spec.sample(jax.random.PRNGKey(0))
    state = model.predict_state(params)

    L_ir = _tir_luminosity(state)
    _assert_window_is_tir(state, L_ir)
    wave = np.asarray(state.wave)
    sed_radio = np.asarray(state.derived["sed_radio"])
    direct = np.asarray(radio_sfr_bell2003_split(wave, L_ir=L_ir, q_ir=_Q_IR))

    radio_mask = wave > _RADIO_WAVE_MIN_AA
    assert np.any(radio_mask), "no radio-band wavelength points in the model's grid"
    rel_diff = np.abs(sed_radio[radio_mask] / direct[radio_mask] - 1.0)
    assert np.max(rel_diff) < 1e-10, (
        f"bell2003_split component output diverges from the direct function by "
        f"{np.max(rel_diff):.3e} (expected < 1e-10) -- an extra term (e.g. "
        f"free-free) is present"
    )


def test_bell2003_still_adds_freefree(ssp_data_bc03):
    """The non-split ``bell2003`` mode adds free-free beside the Bell-total synchrotron (#2590)."""
    model = _build(ssp_data_bc03, "bell2003")
    params = model.spec.sample(jax.random.PRNGKey(0))
    state = model.predict_state(params)

    L_ir = _tir_luminosity(state)
    _assert_window_is_tir(state, L_ir)
    wave = np.asarray(state.wave)
    sed_radio = np.asarray(state.derived["sed_radio"])

    # Murphy+2011 Eqs. 4 and 11 (T_e = 1e4 K, alpha_ff = -0.1), Bell (2003) Eq. 1.
    nu = 2.99792458e18 / wave
    ff_only = (1.0 / 4.6e-28) * (nu / 1.0e9) ** -0.1 * 3.88e-44 * L_ir
    ff_ref = (1.0 / 4.6e-28) * 1.4**-0.1 * 3.88e-44 * L_ir
    sync = (L_ir / (3.75e12 * 10.0**_Q_IR) - ff_ref) * (nu / 1.4e9) ** (-_ALPHA_SF)

    radio_mask = wave > _RADIO_WAVE_MIN_AA
    assert np.any(radio_mask), "no radio-band wavelength points in the model's grid"
    assert np.sum(ff_only[radio_mask]) > 0.0, "bell2003 mode must still add a free-free term"
    np.testing.assert_allclose(
        sed_radio[radio_mask],
        (sync + ff_only)[radio_mask],
        rtol=1e-8,
        err_msg="bell2003 component output must equal (total - thermal) synchrotron + ff",
    )


def test_explicit_include_freefree_true_with_split_raises():
    """Explicit ``include_freefree=True`` + ``sfr_mode='bell2003_split'`` raises."""
    with pytest.raises(ConfigError, match="bell2003_split"):
        RadioSEDComponentConfig(sfr_mode="bell2003_split", include_freefree=True)

    # Explicit False is fine (redundant with the auto-resolution, not an error).
    cfg_false = RadioSEDComponentConfig(sfr_mode="bell2003_split", include_freefree=False)
    assert cfg_false.include_freefree is False

    # Unset (None, the default) resolves to False automatically -- the fix.
    cfg_auto = RadioSEDComponentConfig(sfr_mode="bell2003_split")
    assert cfg_auto.include_freefree is False

    # Other modes are unaffected: unset resolves to True, as before this fix.
    cfg_bell2003 = RadioSEDComponentConfig(sfr_mode="bell2003")
    assert cfg_bell2003.include_freefree is True

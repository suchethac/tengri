# SPDX-License-Identifier: BSD-3-Clause
"""Contract: the FSPS-parity ``lyc_in_energy_balance`` toggle changes L_absorbed (#961).

The canonical energy balance masks the Lyman continuum out of ``L_absorbed``
(#922: LyC photons ionize H, they don't heat dust). FSPS/Prospector re-emit
the *full* absorbed luminosity, which left tengri's far-IR ~10 % low at the
Prospector reproduction fiducial. ``dust={'lyc_in_energy_balance': True}`` opts in
to the FSPS convention; these tests pin that the toggle (a) reaches the
forward pass (not a silent no-op), (b) reproduces the manual masked/unmasked
integrals against a dust-free twin's intrinsic SED, (c) round-trips through
the build grammar, and (d) is baked identically into the WavePrecomp
energy-balance LUT.

CI-runnable on the synthetic wide SSP (no ``data/`` grids needed).
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri import DEFAULT, Fixed, Observation, Photometry, SEDModel, Uniform, WavePrecomp
from tengri.observation.photometry import FilterCurve
from tengri.utils.physics_constants import C_AA

pytestmark = pytest.mark.contract


def _build(ssp, include_lyc: bool, *, tau_diff: float = 1.0):
    dust = {
        "type": "two_component",
        "law_bc": "calzetti",
        "law_diff": "calzetti",
        "tau_bc": Fixed(0.0),
        "tau_diff": Fixed(tau_diff),
        "all_params": Fixed(DEFAULT),
    }
    if include_lyc:
        dust["lyc_in_energy_balance"] = True
    return SEDModel.build(
        ssp_data=ssp,
        met={"type": "delta", "logzsol": Fixed(0.0), "all_params": Fixed(DEFAULT)},
        sfh={
            "type": "delayed",
            "tau_gyr": Fixed(1.0),
            "age_gyr": Fixed(5.0),
            "log_total_mass": Fixed(10.0),
            "all_params": Fixed(DEFAULT),
        },
        dust_attenuation=dust,
        redshift=Fixed(0.0),
    )


def _manual_absorbed(sed_intrinsic, sed_attenuated, wave, *, mask_lyc: bool) -> float:
    """Independent step-model integral (numpy, not calling ``tengri.components.lyc``).

    The grid cell straddling the Lyman edge (``LYMAN_LIMIT_AA`` = 911.76 A,
    not the retired bare 912.0 literal) is held at the step model's
    rectangles rather than ramped linearly across, matching what
    ``bolometric_absorbed_log10`` now computes via ``edge_trapezoid``:

    - ``mask_lyc=True`` (``side="nonionizing"``): ordinary trapezoid over
      every panel entirely on the non-ionizing side, plus the bracket
      panel's non-ionizing rectangle (first non-ionizing node's value times
      the non-ionizing portion of that panel's width).
    - ``mask_lyc=False`` (``side="all"``): every panel is ordinary EXCEPT
      the bracket panel, which is the SUM of both rectangles (ionizing +
      non-ionizing) -- not the same as its ordinary trapezoid area unless
      the two bracketing values happen to be equal, since the step model
      never assumes the true function is linear across that one cell.
    """
    wave64 = np.asarray(wave, dtype=np.float64)
    y = np.asarray(sed_intrinsic, dtype=np.float64) - np.asarray(sed_attenuated, dtype=np.float64)
    nu64 = np.asarray(C_AA, dtype=np.float64) / wave64
    edge = 911.76
    nu_edge = float(np.asarray(C_AA, dtype=np.float64)) / edge

    w_lo, w_hi = wave64[:-1], wave64[1:]
    y_lo, y_hi = y[:-1], y[1:]
    nu_lo, nu_hi = nu64[:-1], nu64[1:]
    is_bracket = (w_lo < edge) & (w_hi >= edge)
    fully_nonionizing = w_lo >= edge

    ordinary = 0.5 * (y_lo + y_hi) * np.abs(nu_hi - nu_lo)
    bracket_nonionizing = y_hi * np.abs(nu_hi - nu_edge)
    bracket_ionizing = y_lo * np.abs(nu_edge - nu_lo)

    if mask_lyc:
        nonion_bracket = np.where(is_bracket, bracket_nonionizing, 0.0)
        panel = np.where(fully_nonionizing, ordinary, nonion_bracket)
    else:
        panel = np.where(is_bracket, bracket_ionizing + bracket_nonionizing, ordinary)
    return float(abs(np.sum(panel)))


class TestEnergyBalanceLycToggle:
    def test_toggle_reaches_forward_pass(self, synthetic_ssp_wide):
        """FSPS-parity L_absorbed must exceed the LyC-masked default."""
        s_masked = _build(synthetic_ssp_wide, False).predict_state({})
        s_full = _build(synthetic_ssp_wide, True).predict_state({})
        L_masked = float(jnp.asarray(s_masked.derived["L_absorbed"]))
        L_full = float(jnp.asarray(s_full.derived["L_absorbed"]))
        # The synthetic SSP is LyC-bright, so including the LyC must add energy.
        assert L_full > L_masked * 1.0001, (
            f"lyc_in_energy_balance is a no-op: L_absorbed {L_masked:.6e} -> {L_full:.6e}"
        )

    def test_matches_manual_integrals(self, synthetic_ssp_wide):
        """L_absorbed equals the masked/unmasked integral of intrinsic - attenuated.

        The final state's ``sed_intrinsic`` is the running (post-attenuation)
        SED, so the pre-dust intrinsic comes from a dust-free twin model with
        identical stellar parameters.
        """
        s_free = _build(synthetic_ssp_wide, False, tau_diff=0.0).predict_state({})
        s_masked = _build(synthetic_ssp_wide, False).predict_state({})
        s_full = _build(synthetic_ssp_wide, True).predict_state({})
        intrinsic = s_free.sed_intrinsic
        np.testing.assert_allclose(
            float(jnp.asarray(s_masked.derived["L_absorbed"])),
            _manual_absorbed(
                intrinsic, s_masked.derived["sed_dust_attenuated"], s_masked.wave, mask_lyc=True
            ),
            rtol=1e-6,
        )
        np.testing.assert_allclose(
            float(jnp.asarray(s_full.derived["L_absorbed"])),
            _manual_absorbed(
                intrinsic, s_full.derived["sed_dust_attenuated"], s_full.wave, mask_lyc=False
            ),
            rtol=1e-6,
        )

    def test_grammar_round_trip(self, synthetic_ssp_wide):
        m = _build(synthetic_ssp_wide, True)
        groups = m.spec.to_groups()
        assert groups["dust_attenuation"].get("lyc_in_energy_balance") is True
        m_default = _build(synthetic_ssp_wide, False)
        assert "lyc_in_energy_balance" not in m_default.spec.to_groups()["dust_attenuation"]


def _tophat(center: float, frac: float = 0.16, n: int = 40) -> FilterCurve:
    wave = jnp.linspace(center * (1.0 - frac), center * (1.0 + frac), n)
    trans = jnp.sin(jnp.linspace(0.0, jnp.pi, n)) * 0.6
    return FilterCurve(wave=wave, trans=trans, name=f"b{int(center)}")


def _build_emitting(ssp, include_lyc: bool, approx):
    dust = {
        "type": "two_component",
        "law_bc": "calzetti",
        "law_diff": "calzetti",
        "tau_bc": Uniform(0.0, 1.0),
        "tau_diff": Fixed(0.3),
        "all_params": Fixed(DEFAULT),
    }
    if include_lyc:
        dust["lyc_in_energy_balance"] = True
    centers = (3500.0, 6200.0, 1.0e6)
    obs = Observation(photometry=Photometry(filters=tuple(_tophat(c) for c in centers)))
    return SEDModel.build(
        ssp_data=ssp,
        observation=obs,
        approx=approx,
        met={"type": "delta", "logzsol": Fixed(0.0), "all_params": Fixed(DEFAULT)},
        sfh={
            "type": "delayed",
            "tau_gyr": Fixed(1.0),
            "age_gyr": Fixed(5.0),
            "log_total_mass": Fixed(10.0),
            "all_params": Fixed(DEFAULT),
        },
        dust_attenuation=dust,
        dust_emission={"type": "modified_blackbody", "all_params": Fixed(DEFAULT)},
        neb={"type": "none"},
        redshift=Fixed(0.05),
    )


def test_lut_bakes_the_same_convention(synthetic_ssp_wide):
    """The WavePrecomp energy-balance LUT must carry the toggle too (#961).

    If the runtime path included the LyC but the LUT kept the mask, the fast
    and exact paths would silently disagree on L_ir — the far-IR band exposes
    it. Track the exact path across the free tau_bc range.
    """
    ssp = synthetic_ssp_wide
    m_lut = _build_emitting(ssp, True, WavePrecomp())
    m_exact = _build_emitting(ssp, True, None)
    assert getattr(m_lut, "_energy_balance_lut_cache", None) is not None

    base = m_lut.spec.sample(jax.random.PRNGKey(0))
    for tau in (0.0, 0.5, 1.0):
        p = dict(base)
        p["dust_tau_bc"] = jnp.asarray(float(tau))
        a = np.asarray(m_lut.predict_photometry(p))
        b = np.asarray(m_exact.predict_photometry(p))
        np.testing.assert_allclose(a[-1], b[-1], rtol=5e-2)  # far-IR band carries L_ir

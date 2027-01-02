# SPDX-License-Identifier: BSD-3-Clause
"""``shock_frac`` is the shock's share of the total Hβ (#3975).

``shock={'norm': 'frac'}`` declares ``shock_frac`` as the fraction of the galaxy's
Hβ that the shock supplies. The photoionized Hβ it is a share of is the case-B
Hβ of the stellar ionizing photon rate (``log_nion``), so the anchor is the same
on every path (exact, WavePrecomp, nebular grid) and for every ``neb`` backend.
Before #3975 the anchor was ``frac * 1e-3 L_bol`` of the SED accumulated so far,
which ties the shock to the old stars' light and not to the photoionized lines.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri.utils.physics_constants import LOG10_CASE_B_HBETA_PER_IONIZING_PHOTON

pytestmark = pytest.mark.contract

HBETA = 4862.68  # vacuum [Å]
HALPHA = 6564.61  # vacuum [Å]


def _model(neb_type="cue", tau_gyr=1.0, approx=None):
    from tengri import DEFAULT, FREE, Fixed, Observation, Photometry, SEDModel, load_ssp

    ssp = load_ssp("fsps_prsc_miles_chabrier")
    return SEDModel.build(
        ssp_data=ssp,
        observation=Observation(photometry=Photometry.from_names(["sdss_g", "sdss_r", "sdss_i"])),
        sfh={
            "type": "delayed",
            "all_params": Fixed(DEFAULT),
            "tau_gyr": tau_gyr,
            "log_total_mass": 10.0,
        },
        neb={
            "type": neb_type,
            **({"ionizing_combine": "per_age"} if neb_type == "cue" else {}),
            "all_params": Fixed(DEFAULT),
        },
        shock={"type": "mappings", "frac": FREE, "all_params": Fixed(DEFAULT)},
        redshift=Fixed(0.1),
        approx=approx,
    )


def _hbeta_share(derived):
    """Shock Hβ over shock + case-B Hβ of the stellar log_nion."""
    lw = np.asarray(derived["line_waves"])
    i = int(np.argmin(np.abs(lw - HBETA)))
    log_shock = float(np.asarray(derived["log_shock_line_lums"])[i])
    log_case_b = float(derived["log_nion"]) + LOG10_CASE_B_HBETA_PER_IONIZING_PHOTON
    return 1.0 / (1.0 + 10.0 ** (log_case_b - log_shock))


@pytest.mark.regression_bug
@pytest.mark.parametrize("frac", [0.05, 0.3, 0.8])
@pytest.mark.parametrize("tau_gyr", [0.3, 5.0])
def test_shock_frac_is_the_hbeta_share(frac, tau_gyr):
    """The published shock Hβ is frac of (shock + case-B photoionized) Hβ, young or old SFH."""
    d = _model(tau_gyr=tau_gyr).predict_state({"shock_frac": jnp.float64(frac)}).derived
    np.testing.assert_allclose(_hbeta_share(d), frac, rtol=1e-9)


@pytest.mark.regression_bug
def test_share_against_the_backend_hbeta_at_zero_escape():
    """With no LyC escape, Cue's own Hβ is the case-B value to 2 % (measured 0.6-1.7 %
    over logU -3.5..-1.5 and logZ -1..0), so the share against the backend's Hβ is frac.
    At this model's defaults the share reads 0.3008 (0.27 % high, measured)."""
    d = _model().predict_state({"shock_frac": jnp.float64(0.3)}).derived
    lw = np.asarray(d["line_waves"])
    i = int(np.argmin(np.abs(lw - HBETA)))
    shock = 10.0 ** float(np.asarray(d["log_shock_line_lums"])[i])
    neb = 10.0 ** float(np.asarray(d["log_line_lums_nebular"])[i])
    np.testing.assert_allclose(shock / (shock + neb), 0.3, rtol=5e-3)


@pytest.mark.regression_bug
def test_anchor_does_not_follow_the_old_stars():
    """The anchor follows the ionizing photons, not L_bol: at fixed frac, a galaxy whose
    young stars fade (tau 0.3 -> 5 Gyr at fixed mass changes Q_H) changes its shock Hα by
    exactly the ratio of its Q_H, whatever the change in L_bol."""
    lha = {}
    qh = {}
    for tau in (0.3, 5.0):
        d = _model(tau_gyr=tau).predict_state({"shock_frac": jnp.float64(0.3)}).derived
        lw = np.asarray(d["line_waves"])
        i = int(np.argmin(np.abs(lw - HALPHA)))
        lha[tau] = float(np.asarray(d["log_shock_line_lums"])[i])
        qh[tau] = float(d["log_nion"])
    np.testing.assert_allclose(lha[5.0] - lha[0.3], qh[5.0] - qh[0.3], atol=1e-9)


@pytest.mark.regression_bug
def test_frac_mode_without_a_photoionized_backend():
    """neb none: no line catalog, but the shock SED still carries the case-B share.
    The Hα line in sed_shock equals frac/(1-frac) * case-B Hβ * (Hα/Hβ)_shock, read
    against the cue model's catalog at the same parameters (same shock ratios)."""
    C_AA = 2.99792458e18
    frac = 0.3
    d_none = _model(neb_type="none").predict_state({"shock_frac": jnp.float64(frac)})
    d_cue = _model().predict_state({"shock_frac": jnp.float64(frac)}).derived
    lw = np.asarray(d_cue["line_waves"])
    i = int(np.argmin(np.abs(lw - HALPHA)))
    catalog_lha = 10.0 ** float(np.asarray(d_cue["log_shock_line_lums"])[i])
    wave = np.asarray(d_none.wave)
    win = (wave > HALPHA - 8.0) & (wave < HALPHA + 8.0)
    integral = -np.trapezoid(np.asarray(d_none.derived["sed_shock"])[win], C_AA / wave[win])
    # Same stars, same Q_H: the two models share the anchor. Measured 0.12 % line sampling.
    np.testing.assert_allclose(integral, catalog_lha, rtol=5e-3)


@pytest.mark.gradient
def test_gradient_is_finite_and_positive_at_zero_frac():
    """d(photometry)/d frac is finite and positive at frac = 0, the prior's lower edge."""
    m = _model()
    g = jax.grad(lambda f: jnp.sum(m.predict_photometry({"shock_frac": f})) * 1e27)(
        jnp.float64(0.0)
    )
    assert np.isfinite(float(g)) and float(g) > 0.0, g


@pytest.mark.regression_bug
def test_float32_matches_float64():
    """Pure float32 carries the anchor in log10: no overflow, same share to float32 precision."""
    m = _model()
    p = {"shock_frac": 0.3}
    ref = np.asarray(m.predict_photometry({"shock_frac": jnp.float64(0.3)}))
    with jax.enable_x64(False):
        m32 = _model()
        got = np.asarray(m32.predict_photometry({"shock_frac": jnp.float32(p["shock_frac"])}))
    assert np.all(np.isfinite(got))
    np.testing.assert_allclose(got, ref, rtol=5e-3)


@pytest.mark.contract
def test_frac_prior_excludes_one():
    """frac -> 1 is an infinite shock (f/(1-f)); the declared prior and validator stop below 1."""
    from tengri.components.nebular._params import SHOCK_PARAMS

    decl = next(d for d in SHOCK_PARAMS if d.name == "shock_frac")
    assert decl.free_prior.hi < 1.0


@pytest.mark.gradient
def test_no_ionizing_photons_gives_no_shock_and_a_finite_gradient():
    """log_nion = -inf (a grid with no bins below 912 Å): zero shock, finite gradient."""
    from tengri.components.nebular.shock_model import ShockNebular

    comp = ShockNebular()
    wave = jnp.linspace(3000.0, 9000.0, 256)
    sed_in = jnp.full_like(wave, 1e28)

    def total(frac):
        p = {
            "frac": frac,
            "log_lhalpha": jnp.asarray(41.0),
            "velocity": jnp.asarray(300.0),
            "log_density": jnp.asarray(0.0),
            "b_over_sqrt_n": jnp.asarray(1.0),
        }
        _, pub = comp.predict(p, sed_in, wave, log_nion=jnp.asarray(-jnp.inf))
        return jnp.sum(pub["sed_shock"])

    assert float(total(jnp.float64(0.3))) == 0.0
    g = jax.grad(total)(jnp.float64(0.3))
    # grad-assert: finite-only — with no ionizing photons the shock is identically 0, so is d/dfrac
    assert np.isfinite(float(g)), g

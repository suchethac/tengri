# SPDX-License-Identifier: BSD-3-Clause
"""Composable shock nebular emission: grammar wiring + composition (#851).

Guards that the top-level ``shock={...}`` grammar group reaches the live
forward model and composes *additively* with any photoionized nebular backend
— the surface is not the silent no-op it was before #851, where
``Parameters(shock=True)`` registered ``shock_*`` params that ``predict()``
ignored entirely (only the legacy ``nonstell`` kernel — dead code removed in
#922 — composed shock).

Covers:

* **Physics equivalence** — the composable component's ``norm="frac"`` path
  reproduces the shock template at the ``frac`` anchor bit-for-bit.
* **Both knobs** — relative ``frac`` (scales the galaxy Hα) and absolute
  ``log_lhalpha`` (decoupled from the SFR).
* **Composition** — shock and photoionized emission are independent and
  additive: toggling shock leaves ``sed_nebular`` untouched and vice versa.
* **Grammar wiring** — ``shock={...}`` builds; ``type="none"`` disables; the
  normalization/abundance/component knobs enter the ``compile_signature`` so
  the kernel cache does not color-leak.
* **Path equivalence** — the grammar surface and the low-level
  ``Parameters(shock=True)`` escape hatch produce the same SED.

Uses the synthetic wide SSP + the hardcoded Allen+2008 shock fallback (active
when ``data/mappings_templates.h5`` is absent), so the structural + composition
tests run in default CI. Tests that need the *full* MAPPINGS grid are marked
separately.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import tengri
from tengri.components.nebular.shock import compute_shock_sed, shock_line_ratios
from tengri.components.nebular.shock_model import ShockNebular, ShockNebularConfig
from tengri.parameters.parameters import Parameters
from tengri.utils.physics_constants import C_AA, LOG10_CASE_B_HBETA_PER_IONIZING_PHOTON

pytestmark = [pytest.mark.contract, pytest.mark.regression_bug]


# ─────────────────────────────────────────────────────────────────────
# Component-level: physics equivalence + both knobs (no SSP needed)
# ─────────────────────────────────────────────────────────────────────


def test_frac_path_matches_shock_template_at_the_hbeta_share_anchor():
    """``norm="frac"`` scales the shock template so the shock is ``frac`` of the total Hβ.

    The reference assembles the anchor independently: the shock Hβ is
    ``frac / (1 - frac)`` times the case-B Hβ of ``Q_H`` (``4.778e-13 erg`` per
    ionizing photon), and the shock Hα is that times the MAPPINGS V Hα/Hβ at the
    shock's parameters.
    """
    wave = np.geomspace(1.0e3, 1.0e7, 4000)
    sed_in = np.geomspace(1.0e28, 1.0e20, 4000)
    log_nion = 53.2
    ratios = shock_line_ratios(
        350.0, shock_log_density=0.5, shock_b_over_sqrt_n=1.0, shock_abundance="solar"
    )
    hbeta_case_b = 10.0 ** (log_nion + LOG10_CASE_B_HBETA_PER_IONIZING_PHOTON)
    l_halpha = 0.7 / 0.3 * hbeta_case_b * float(ratios["HA_6563A"]) / float(ratios["Hb_4861A"])
    reference = np.asarray(
        compute_shock_sed(
            jnp.asarray(wave),
            350.0,
            l_halpha,
            shock_log_density=0.5,
            shock_b_over_sqrt_n=1.0,
            shock_abundance="solar",
            shock_component="combined",
        )
    )

    comp = ShockNebular()  # default norm="frac"
    p = {
        "frac": jnp.asarray(0.7),
        "log_lhalpha": jnp.asarray(41.0),
        "velocity": jnp.asarray(350.0),
        "log_density": jnp.asarray(0.5),
        "b_over_sqrt_n": jnp.asarray(1.0),
        # The legacy helper draws width-0 lines; the component reads the declared 100 km/s
        # unless it is told otherwise.
        "eline_sigma_kms": jnp.asarray(0.0),
    }
    sed_out, published = comp.predict(
        p, jnp.asarray(sed_in), jnp.asarray(wave), log_nion=jnp.asarray(log_nion)
    )
    mine = np.asarray(published["sed_shock"])

    # Same formula, assembled with 10** against the component's exp(x ln 10): round-off.
    np.testing.assert_allclose(mine, reference, rtol=1e-12, atol=0.0)
    assert np.allclose(np.asarray(sed_out), sed_in + mine)


_P = {
    "log_lhalpha": jnp.asarray(41.5),
    "velocity": jnp.asarray(300.0),
    "log_density": jnp.asarray(0.0),
    "b_over_sqrt_n": jnp.asarray(1.0),
}


def test_absolute_knob_is_independent_of_sed_in_and_q_h():
    """``norm="lhalpha"`` sets the Hα anchor absolutely, ignoring ``sed_in`` and ``log_nion``."""
    wave = jnp.asarray(np.geomspace(1.0e3, 1.0e7, 2000))
    comp = ShockNebular()
    comp.config = ShockNebularConfig(norm="lhalpha")
    p = {**_P, "frac": jnp.asarray(0.0)}
    _, pub_lo = comp.predict(p, jnp.full(wave.shape, 1.0e28), wave, log_nion=jnp.asarray(52.0))
    _, pub_hi = comp.predict(p, jnp.full(wave.shape, 1.0e30), wave, log_nion=jnp.asarray(55.0))
    assert np.allclose(np.asarray(pub_lo["sed_shock"]), np.asarray(pub_hi["sed_shock"]))
    assert bool(np.any(np.asarray(pub_lo["sed_shock"]) > 0))


def test_frac_knob_follows_q_h_not_the_galaxy_continuum():
    """``norm="frac"`` is linear in Q_H and blind to the accumulated SED (#3975)."""
    wave = jnp.asarray(np.geomspace(1.0e3, 1.0e7, 2000))
    comp = ShockNebular()  # norm="frac"
    p = {**_P, "frac": jnp.asarray(0.5)}

    def peak(sed_level, log_nion):
        _, pub = comp.predict(
            p, jnp.full(wave.shape, sed_level), wave, log_nion=jnp.asarray(log_nion)
        )
        return float(np.nanmax(np.asarray(pub["sed_shock"])))

    # 100x the ionizing photons -> 100x the shock; 100x the continuum -> no change.
    np.testing.assert_allclose(peak(1.0e28, 55.0) / peak(1.0e28, 53.0), 100.0, rtol=1e-9)
    np.testing.assert_allclose(peak(1.0e30, 53.0), peak(1.0e28, 53.0), rtol=1e-12)


# ─────────────────────────────────────────────────────────────────────
# Grammar wiring (synthetic SSP; no full grid needed)
# ─────────────────────────────────────────────────────────────────────


def _build(ssp, obs, shock=None, neb=None):
    return tengri.SEDModel.build(
        ssp_data=ssp,
        observation=obs,
        sfh={"type": "const", "all_params": tengri.Fixed(tengri.DEFAULT)},
        neb=neb if neb is not None else {"type": "none"},
        shock=shock,
        redshift=tengri.Fixed(0.1),
    )


def test_grammar_activates_shock(synthetic_ssp_wide, synthetic_tophat_obs):
    m = _build(
        synthetic_ssp_wide,
        synthetic_tophat_obs,
        shock={
            "type": "mappings",
            "norm": "frac",
            "all_params": tengri.Fixed(tengri.DEFAULT),
            "frac": tengri.Fixed(0.3),
        },
    )
    assert m.spec.shock is True
    assert m.spec.shock_norm == "frac"
    shock_params = {p for p in m.spec.all_params if p.startswith("shock_")}
    assert {"shock_frac", "shock_log_lhalpha", "shock_velocity"} <= shock_params


def test_grammar_explicit_priors_free_shock_params(synthetic_ssp_wide, synthetic_tophat_obs):
    m = _build(
        synthetic_ssp_wide,
        synthetic_tophat_obs,
        shock={
            "type": "mappings",
            "norm": "frac",
            "all_params": tengri.Fixed(tengri.DEFAULT),
            "frac": tengri.Uniform(0.0, 0.9),
            "velocity": tengri.Uniform(150.0, 800.0),
        },
    )
    free = {p for p in m.spec.free_params if p.startswith("shock_")}
    assert free == {"shock_frac", "shock_velocity"}


def test_grammar_type_none_disables(synthetic_ssp_wide, synthetic_tophat_obs):
    m = _build(synthetic_ssp_wide, synthetic_tophat_obs, shock={"type": "none"})
    assert m.spec.shock is False


def test_norm_enters_compile_signature(synthetic_ssp_wide, synthetic_tophat_obs):
    """The normalization mode changes the SED, so it must be part of the
    structural fingerprint — otherwise a ``frac`` model would silently reuse a
    cached ``lhalpha`` kernel (kernel-cache color-leak)."""
    m_frac = _build(
        synthetic_ssp_wide,
        synthetic_tophat_obs,
        shock={
            "type": "mappings",
            "norm": "frac",
            "all_params": tengri.Fixed(tengri.DEFAULT),
            "frac": tengri.Fixed(0.3),
        },
    )
    m_abs = _build(
        synthetic_ssp_wide,
        synthetic_tophat_obs,
        shock={
            "type": "mappings",
            "norm": "lhalpha",
            "all_params": tengri.Fixed(tengri.DEFAULT),
            "log_lhalpha": tengri.Fixed(41.0),
        },
    )
    assert m_frac.compile_signature() != m_abs.compile_signature()


def test_invalid_norm_raises(synthetic_ssp_wide, synthetic_tophat_obs):
    with pytest.raises(ValueError, match="shock norm"):
        _build(
            synthetic_ssp_wide,
            synthetic_tophat_obs,
            shock={
                "type": "mappings",
                "norm": "bogus",
                "all_params": tengri.Fixed(tengri.DEFAULT),
            },
        )


def test_shock_group_round_trips(synthetic_ssp_wide, synthetic_tophat_obs):
    """``to_groups()`` emits the shock group (type + norm + priors) and rebuilds
    to the same active shock config."""
    m = _build(
        synthetic_ssp_wide,
        synthetic_tophat_obs,
        shock={
            "type": "mappings",
            "norm": "lhalpha",
            "all_params": tengri.Fixed(tengri.DEFAULT),
            "log_lhalpha": tengri.Uniform(38.0, 44.0),
            "velocity": tengri.Fixed(350.0),
        },
    )
    groups = m.spec.to_groups()
    assert groups["shock"]["type"] == "mappings"
    assert groups["shock"]["norm"] == "lhalpha"

    rebuilt = tengri.SEDModel.build(
        ssp_data=synthetic_ssp_wide,
        observation=synthetic_tophat_obs,
        **{k: v for k, v in groups.items() if k != "redshift"},
        redshift=tengri.Fixed(0.1),
    )
    assert rebuilt.spec.shock is True
    assert rebuilt.spec.shock_norm == "lhalpha"
    assert "shock_log_lhalpha" in rebuilt.spec.free_params


# ─────────────────────────────────────────────────────────────────────
# Composition through the live forward model (synthetic SSP + shock fallback)
# ─────────────────────────────────────────────────────────────────────


def _rest(model, params):
    pred = model.predict(params)
    return np.asarray(pred.wave_rest), np.asarray(pred.rest_sed())


def test_shock_composes_in_component_chain(synthetic_ssp_wide, synthetic_tophat_obs):
    """The regression that #851 fixes: ``shock_frac`` is NOT a no-op in the
    live component-chain. Toggling it changes the `pred.rest_sed()` output."""
    m = _build(
        synthetic_ssp_wide,
        synthetic_tophat_obs,
        neb={"type": "none"},
        shock={
            "type": "mappings",
            "norm": "frac",
            "all_params": tengri.Fixed(tengri.DEFAULT),
            # FREE (#2296): the test's whole point is comparing two explicit
            # values (0.0 vs 0.8) of this one parameter at call time, which a
            # Fixed declaration now refuses regardless of which value is named.
            "frac": tengri.Uniform(0.0, 0.9),
            "velocity": tengri.Fixed(400.0),
        },
    )
    theta = dict(m.spec.sample(jax.random.PRNGKey(0)))
    _, sed_off = _rest(m, {**theta, "shock_frac": 0.0})
    _, sed_on = _rest(m, {**theta, "shock_frac": 0.8})
    assert not np.allclose(sed_off, sed_on)
    assert float(np.nanmax(np.abs(sed_on - sed_off))) > 0.0


def test_shock_and_photoionized_are_independent(synthetic_ssp_wide, synthetic_tophat_obs):
    """Composition: the shock contribution does not perturb the photoionized
    continuum, and both are present when composed."""
    m = _build(
        synthetic_ssp_wide,
        synthetic_tophat_obs,
        neb={"type": "ssp"},  # baked-in photoionized (no external grid needed)
        shock={
            "type": "mappings",
            "norm": "frac",
            "all_params": tengri.Fixed(tengri.DEFAULT),
            # FREE (#2296): compared at two explicit values below, so a Fixed
            # declaration would refuse the override that gives this test teeth.
            "frac": tengri.Uniform(0.0, 0.9),
            "velocity": tengri.Fixed(400.0),
        },
    )
    theta = dict(m.spec.sample(jax.random.PRNGKey(0)))
    st_off = m.predict_state({**theta, "shock_frac": 0.0})
    st_on = m.predict_state({**theta, "shock_frac": 0.8})
    neb_off_value = st_off.derived.get("sed_nebular")
    neb_on_value = st_on.derived.get("sed_nebular")
    neb_off = (
        np.zeros_like(np.asarray(st_off.wave))
        if neb_off_value is None
        else np.asarray(neb_off_value)
    )
    neb_on = np.asarray(neb_on_value) if neb_on_value is not None else np.zeros_like(st_on.wave)
    sh_off = np.asarray(st_off.derived.get("sed_shock"))
    sh_on = np.asarray(st_on.derived.get("sed_shock"))
    # Photoionized part is untouched by the shock toggle.
    assert np.allclose(neb_off, neb_on)
    # Shock is off at frac=0, on at frac=0.8.
    assert float(np.nanmax(np.abs(sh_off))) == 0.0
    assert float(np.nanmax(np.abs(sh_on))) > 0.0


def test_grammar_matches_low_level_shock_flag(synthetic_ssp_wide, synthetic_tophat_obs):
    """The ``shock={...}`` grammar surface and the low-level
    ``Parameters(shock=True)`` escape hatch produce the same SED."""
    m_grammar = _build(
        synthetic_ssp_wide,
        synthetic_tophat_obs,
        neb={"type": "none"},
        shock={
            "type": "mappings",
            "norm": "frac",
            "all_params": tengri.Fixed(tengri.DEFAULT),
            "frac": tengri.Fixed(0.6),
            "velocity": tengri.Fixed(350.0),
        },
    )
    spec = Parameters(
        mean_sfh_type="const",
        redshift=0.1,
        dust_model="off",
        shock=True,
        shock_model="mappings",
        shock_norm="frac",
        shock_frac=0.6,
        shock_velocity=350.0,
    )
    m_lowlevel = tengri.SEDModel(spec, synthetic_ssp_wide, observation=synthetic_tophat_obs)

    # The two specs disagree about which parameters are free: the grammar
    # build pins sfh/dust/met at their registry defaults
    # (``all_params: Fixed(DEFAULT)``), while the low-level flat ``Parameters``
    # escape hatch leaves them free (#2296 -- a single shared params dict can
    # no longer serve both, since a key legally omitted for one is refused if
    # present, and required if omitted for the other). Build each model's own
    # free-only sample, then fill in whatever the low-level spec needs beyond
    # that from the grammar model's Fixed defaults -- the same physical values
    # both models used before #2296 made this split necessary.
    theta = dict(m_grammar.spec.sample(jax.random.PRNGKey(1)))
    grammar_fixed = m_grammar.spec.get_fixed_values()
    theta_lowlevel = {
        **theta,
        **{k: v for k, v in grammar_fixed.items() if k in m_lowlevel.spec.free_params},
    }
    _, sed_g = _rest(m_grammar, theta)
    _, sed_l = _rest(m_lowlevel, theta_lowlevel)
    assert np.allclose(sed_g, sed_l, rtol=1e-10, atol=0.0)


def test_absolute_knob_composes_via_grammar(synthetic_ssp_wide, synthetic_tophat_obs):
    m = _build(
        synthetic_ssp_wide,
        synthetic_tophat_obs,
        neb={"type": "none"},
        shock={
            "type": "mappings",
            "norm": "lhalpha",
            "all_params": tengri.Fixed(tengri.DEFAULT),
            "log_lhalpha": tengri.Fixed(41.0),
            "velocity": tengri.Fixed(400.0),
        },
    )
    theta = dict(m.spec.sample(jax.random.PRNGKey(0)))
    st = m.predict_state(theta)
    shock = np.asarray(st.derived.get("sed_shock"))
    assert float(np.nanmax(np.abs(shock))) > 0.0
    # Total shock luminosity exceeds the single Hα anchor (multi-line spectrum).
    nu = C_AA / np.asarray(st.wave)
    L_shock = float(np.abs(np.trapezoid(shock, nu)))
    assert L_shock > 10.0**41.0


def test_exact_nebular_without_shock_publishes_no_sed_shock(
    synthetic_ssp_wide, synthetic_tophat_obs
):
    """Absence is the contract: no zero ``sed_shock`` without a shock component.

    Two-component dust keeps the model on the exact nebular path (the grid path
    does not run it), and that is where a zero placeholder used to be published.
    """
    dust = {
        "type": "two_component",
        "law": "calzetti",
        "all_params": tengri.Fixed(tengri.DEFAULT),
        "tau_diff": tengri.Fixed(0.0),
        "tau_bc": tengri.Fixed(0.0),
    }
    model = tengri.SEDModel.build(
        ssp_data=synthetic_ssp_wide,
        observation=synthetic_tophat_obs,
        sfh={"type": "const", "all_params": tengri.Fixed(tengri.DEFAULT)},
        neb={
            "type": "cue",
            "ionizing_combine": "per_age",
            "all_params": tengri.Fixed(tengri.DEFAULT),
        },
        dust_attenuation=dust,
        redshift=tengri.Fixed(0.1),
    )
    state = model.predict_state(dict(model.spec.sample(jax.random.PRNGKey(0))))
    assert state.derived.get("sed_shock") is None
    assert state.derived.get("sed_nebular") is not None

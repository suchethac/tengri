# SPDX-License-Identifier: BSD-3-Clause
r"""Under the ``agn_ir_frac`` tie the accretion power is the tie's, not ``agn_log_lbol``.

With ``agn_norm='cigale_joint'``, a library torus (SKIRTOR or Fritz) and ``agn_ir_frac > 0``,
the AGN dust power is CIGALE's ``agn_power = L_absorbed f/(1 - f)`` and the disc is tied to it
through the library's disc/dust ratio, so the accretion power of the model is

.. math::

    L_{\rm acc} = \left(\bar\eta\,P\,R_0 + L_H\right)
        \frac{P_{\rm dust}}{P_{\rm dust} + P_{\rm polar}},

with :math:`L_H` the corona of a disc that has one, the tied disc integrated over all
directions before any screen (for a disc without a corona, the sum of the emitted and
unemitted disc powers in linear units; CIGALE ``skirtor2016``
``agn.accretion_power``). ``AGENTS.md`` section 8 (AGN) rules that ``agn_log_lbol`` is the
angle-integrated accretion power and that the luminosity pieces sum to it. ``agn_log_lbol``
itself is not set by the tie and stays at its declared default (10, i.e. 43.583 dex erg/s), so
until this fix ``log_L_agn_bol`` and ``log_L_agn_direct_los`` returned that default for every
model, and every NLR, BLR and FeII block was illuminated by it: the lines stayed constant while
``agn_ir_frac`` moved the AGN by two decades, and the build-time guard (#2069, R55) accepted an
explicit ``agn_log_lbol`` beside ``agn_ir_frac`` as soon as a line block made it a lines-only
knob. Related: #2686 (the NLR is illuminated by the accretion power), #2662 item 2 (CIGALE's
``agn.accretion_power``), #3622 (the same keys under ``agn_lum_ratio``).

Reference values: pcigale 2025.0, ``skirtor2016`` (``disk_type=0``, ``delta=-0.36``,
``Mcl=0.97``, ``lambda_fracAGN="0/0"``, ``law=0``, ``temperature=100``, ``emissivity=1.6``),
``log10(agn.accretion_power / agn.total_dust_luminosity)``; the ratio does not depend on
``fracAGN`` (identical to 1e-6 at 0.3, 0.5 and 0.9). CI has no pcigale, so the numbers are
stored here.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri import DEFAULT, Fixed, SEDModel, Uniform
from tengri.components.agn.blocks._protocol import AGN_BLOCKS
from tengri.config.exceptions import ConfigError
from tengri.utils.physics_constants import C_AA, L_SUN
from tests._data_skip import requires_cue_weights, requires_grahsp

_LOG_L_SUN = float(np.log10(L_SUN))
_FD = Fixed(DEFAULT)
_NONE = {"type": "none", "all_params": _FD}

#: (tau, p, q, oa [deg], R, i [deg], polar E(B-V)) -> CIGALE log10(accretion_power /
#: total_dust_luminosity) [dex], pcigale 2025.0 (module docstring).
_CIGALE_ACCRETION_OVER_DUST = {
    (7.0, 0.5, 0.5, 40.0, 20.0, 70.0, 0.0): 0.649518,
    (7.0, 0.5, 0.5, 40.0, 20.0, 30.0, 0.0): 0.268718,
    (9.0, 0.5, 0.5, 40.0, 20.0, 60.0, 0.0): 0.620392,
    (7.0, 0.5, 1.0, 60.0, 30.0, 50.0, 0.0): 0.196599,
    (7.0, 0.5, 1.0, 60.0, 30.0, 50.0, 0.65): 0.031088,
}
#: Measured tengri - CIGALE over the five geometries: at most 1.33e-3 dex (the SKIRTOR
#: library quadrature, ``skirtor_disc_dust_ratio`` Notes).
_CIGALE_TOL_DEX = 3.0e-3
_TYPE1 = (7.0, 0.5, 0.5, 40.0, 20.0, 30.0, 0.0)

_NLR_ANALYTIC = {
    "type": "analytic",
    "all_params": _FD,
    "nlr_cf": Fixed(0.5),
    "nlr_line_efficiency": Fixed(0.1),
}
_LINE_BLOCKS = {
    "nlr_analytic": {"nlr": _NLR_ANALYTIC},
    "nlr_feltre": {"nlr": {"type": "feltre", "all_params": _FD, "nlr_cf": Fixed(0.5)}},
    "blr_analytic": {
        "blr": {
            "type": "analytic",
            "all_params": _FD,
            "blr_cf": Fixed(0.5),
            "blr_line_efficiency": Fixed(0.1),
        }
    },
    # The declared ``agn_fe2_strength`` is 0, which paints no FeII at all.
    "feii_boroson_green": {
        "feii": {"type": "boroson_green", "all_params": _FD, "fe2_strength": Fixed(1.0)}
    },
}


def _agn(frac, geometry=_TYPE1, *, norm="cigale_joint", torus="skirtor", disc=None, **extra):
    """A composable AGN with a SKIRTOR (or Fritz) torus and the CIGALE ``skirtor`` disc."""
    tau, p, q, oa, radius, incl, polar_ebv = geometry
    if torus == "skirtor":
        torus_group = {
            "type": "skirtor",
            "all_params": _FD,
            "tau_skirtor": Fixed(tau),
            "p_skirtor": Fixed(p),
            "q_skirtor": Fixed(q),
            "oa_skirtor": Fixed(oa),
            "radius_ratio": Fixed(radius),
            "cos_inc": Fixed(float(np.cos(np.radians(incl)))),
        }
    elif torus == "fritz":
        torus_group = {
            "type": "fritz",
            "all_params": _FD,
            "cos_inc": Fixed(float(np.cos(np.radians(incl)))),
        }
    else:
        torus_group = {"type": torus, "all_params": _FD}
    atten = (
        {
            "type": "polar_dust",
            "all_params": _FD,
            # CIGALE ``skirtor2016`` ``law=0`` is Bongiorno et al. 2012.
            "polar_law": "bongiorno",
            "polar_ebv": Fixed(polar_ebv),
            "polar_T": Fixed(100.0),
            "polar_beta": Fixed(1.6),
        }
        if polar_ebv > 0.0
        else _NONE
    )
    return {
        "norm": norm,
        "all_params": _FD,
        "ir_frac": frac if not isinstance(frac, float) else Fixed(frac),
        "disc": disc or {"type": "skirtor", "all_params": _FD, "cigale_disk_delta": Fixed(-0.36)},
        "torus": torus_group,
        "nlr": _NONE,
        "blr": _NONE,
        "atten": atten,
        **extra,
    }


def _build(ssp, agn):
    return SEDModel.build(
        ssp_data=ssp,
        sfh={
            "type": "declining_exp",
            "sfh_declining_exp_tau_gyr": Fixed(0.3),
            "sfh_declining_exp_age_gyr": Fixed(1.0),
            "log_total_mass": Fixed(10.0),
        },
        dust_attenuation={
            "type": "two_component",
            "law": "power_law",
            "tau_bc": Fixed(0.5),
            "tau_diff": Fixed(0.3),
            "all_params": _FD,
        },
        dust_emission={"type": "dale2014", "all_params": _FD},
        neb={"type": "none"},
        redshift=Fixed(1.0),
        agn=agn,
    )


_KEYS = (
    "log_L_agn_bol",
    "log_L_agn_direct_los",
    "log_L_agn_power",
    "log_L_agn_disc",
    "log_L_agn_disc_unemitted",
    "log_L_agn_lines",
)


_CACHE: dict = {}


@pytest.fixture(scope="module")
def outputs(ssp_data_wne):
    """Output AGN luminosities [dex re erg/s] and the ledger's accretion power, per build."""

    def run(frac, geometry=_TYPE1, lines="", norm="cigale_joint", torus="skirtor", window=None):
        key = (frac, geometry, lines, norm, torus, window)
        if key not in _CACHE:
            extra = dict(_LINE_BLOCKS[lines]) if lines else {}
            if window is not None:
                extra["ir_frac_window"] = window
            agn = _agn(frac, geometry, norm=norm, torus=torus, **extra)
            props = _build(ssp_data_wne, agn).predict({}).properties
            out = {k: float(np.asarray(props[k])) for k in _KEYS}
            out["accretion"] = float(
                np.log10(10.0 ** out["log_L_agn_disc"] + 10.0 ** out["log_L_agn_disc_unemitted"])
            )
            _CACHE[key] = out
        return _CACHE[key]

    return run


@pytest.mark.regression_bug
@pytest.mark.parametrize("torus", ["skirtor", "fritz"])
@pytest.mark.parametrize("frac", [0.3, 0.9])
def test_bolometric_output_is_the_tied_accretion_power(outputs, frac, torus):
    """``log_L_agn_bol`` is the ledger's tied disc power: disc + disc_unemitted, to 1e-9 dex.

    Before the fix the key was the declared default (43.583) at every ``agn_ir_frac``, 1-2.5
    dex below the sum. Both sides come from the runner's one tied accretion power, so this pins
    the plumbing (the output key and the ledger agree); the physics of that power rests on
    the stored CIGALE values (``test_accretion_over_dust_power_is_cigale_skirtor2016``).
    """
    pub = outputs(frac, torus=torus)
    assert pub["log_L_agn_bol"] == pytest.approx(pub["accretion"], abs=1e-9)


@pytest.mark.regression_bug
@pytest.mark.parametrize("geometry", sorted(_CIGALE_ACCRETION_OVER_DUST))
def test_accretion_over_dust_power_is_cigale_skirtor2016(outputs, geometry):
    """``log_L_agn_bol - log_L_agn_power`` is CIGALE's ``accretion_power / total_dust_luminosity``.

    Five SKIRTOR geometries, one of them with polar dust (E(B-V) = 0.65), to
    ``_CIGALE_TOL_DEX``; before the fix the difference was ``43.583 - log_L_agn_power``.
    """
    pub = outputs(0.9, geometry)
    ratio = pub["log_L_agn_bol"] - pub["log_L_agn_power"]
    assert ratio == pytest.approx(_CIGALE_ACCRETION_OVER_DUST[geometry], abs=_CIGALE_TOL_DEX)


@pytest.mark.regression_bug
def test_bolometric_output_follows_the_tied_power(outputs):
    """The accretion power moves with ``agn_ir_frac`` exactly as the dust power does.

    ``L_acc/P`` is a property of the geometry alone, so ``agn_ir_frac`` 0.3 -> 0.9 moves
    ``log_L_agn_bol`` by ``Delta log_L_agn_power`` (1.32 dex) to 1e-9 dex, and a 2-30 um
    ``ir_frac_window`` (CIGALE ``lambda_fracAGN="2/30"``) changes only the scale of ``P``.
    """
    low, high = outputs(0.3), outputs(0.9)
    windowed = outputs(0.9, window=(2.0, 30.0))
    assert high["log_L_agn_power"] - low["log_L_agn_power"] > 1.0
    for pub in (high, windowed):
        assert pub["log_L_agn_bol"] - pub["log_L_agn_power"] == pytest.approx(
            low["log_L_agn_bol"] - low["log_L_agn_power"], abs=1e-9
        )


@pytest.mark.regression_bug
@pytest.mark.parametrize("frac", [0.3, 0.9])
def test_direct_line_of_sight_luminosity_is_on_the_tied_disc(outputs, frac):
    """``log_L_agn_direct_los`` is the disc block's own spectrum at the tied accretion power.

    The key integrates the disc block's spectrum, which for the isotropic CIGALE ``skirtor``
    disc sits 8.6e-5 dex below its luminosity (the block's quadrature, measured with the tie
    off). Under the tie that offset from the accretion power is the same to 1e-9 dex; before
    the fix the key stayed at the declared default (43.583) at every ``agn_ir_frac``.
    """
    pub, untied = outputs(frac), outputs(0.0)
    assert pub["log_L_agn_direct_los"] - pub["accretion"] == pytest.approx(
        untied["log_L_agn_direct_los"] - untied["log_L_agn_bol"], abs=1e-9
    )


@pytest.mark.regression_bug
@pytest.mark.parametrize("torus", ["skirtor", "fritz"])
@pytest.mark.parametrize("frac", [0.0, 0.3])
def test_agn_lum_ratio_scales_the_bolometric_and_direct_outputs(ssp_data_wne, frac, torus):
    """``agn_lum_ratio`` 2 raises ``log_L_agn_bol`` and ``log_L_agn_direct_los`` by log10(2).

    The ratio scales every AGN channel (#3622), so both keys move together, with the tie on
    (``agn_ir_frac`` 0.3) and off (0). Before this change ``log_L_agn_direct_los`` ignored the
    ratio while ``log_L_agn_bol`` carried it.
    """

    def props(ratio):
        agn = _agn(frac, torus=torus, lum_ratio=Fixed(ratio))
        p = _build(ssp_data_wne, agn).predict({}).properties
        return {k: float(np.asarray(p[k])) for k in ("log_L_agn_bol", "log_L_agn_direct_los")}

    one, two = props(1.0), props(2.0)
    for key in ("log_L_agn_bol", "log_L_agn_direct_los"):
        assert two[key] - one[key] == pytest.approx(np.log10(2.0), abs=1e-9), key


@pytest.mark.regression_bug
@pytest.mark.parametrize("lines", sorted(_LINE_BLOCKS))
def test_line_luminosity_follows_the_tied_accretion_power(outputs, lines):
    """NLR, BLR and FeII lines scale as the tied accretion power: slope 1 in log.

    ``log_L_agn_lines - log L_acc`` is the same at ``agn_ir_frac`` 0.3 and 0.9 to 1e-6 dex
    (the blocks are linear in the luminosity they are handed). Before the fix the lines were
    constant (41.879 for ``feltre``) while the accretion power moved by 1.32 dex.
    """
    low, high = outputs(0.3, lines=lines), outputs(0.9, lines=lines)
    assert np.isfinite(low["log_L_agn_lines"])
    assert high["accretion"] - low["accretion"] > 1.0
    assert high["log_L_agn_lines"] - high["accretion"] == pytest.approx(
        low["log_L_agn_lines"] - low["accretion"], abs=1e-6
    )


@pytest.mark.regression_bug
@pytest.mark.parametrize("torus", ["skirtor", "fritz"])
@pytest.mark.parametrize("frac", [0.3, 0.9])
def test_analytic_nlr_is_efficiency_times_covering_times_accretion_power(outputs, frac, torus):
    """The analytic NLR radiates exactly ``efficiency x cf x L_acc`` under the tie, to 1e-9 dex.

    ``nlr_analytic_line_power``: the lines sum to efficiency x covering x the luminosity that
    illuminates them; the NLR is isotropic, so the ledger's sphere mean is that power.
    """
    pub = outputs(frac, lines="nlr_analytic", torus=torus)
    assert pub["log_L_agn_lines"] - pub["accretion"] == pytest.approx(
        np.log10(0.1 * 0.5), abs=1e-9
    )


@pytest.mark.limit
@pytest.mark.parametrize(
    ("norm", "frac", "torus"),
    [
        ("cigale_joint", 0.0, "skirtor"),
        ("independent", 0.0, "skirtor"),
        ("conserving", 0.3, "skirtor"),
        ("cigale_joint", 0.3, "silva04"),
    ],
    ids=["cigale_joint-ir_frac0", "independent", "conserving-ir_frac0.3", "untied-torus"],
)
def test_outside_the_tie_the_accretion_power_is_agn_log_lbol(outputs, norm, frac, torus):
    """Without the tie ``log_L_agn_bol`` is ``agn_log_lbol + log10 L_sun`` and the analytic NLR
    radiates ``efficiency x cf x 10**agn_log_lbol L_sun``, both to 1e-12 dex.

    The limit the tie reduces to: ``agn_ir_frac = 0``, the ``independent`` and ``conserving``
    policies, and a torus that carries no disc library.
    """
    lbol = 10.0 + _LOG_L_SUN  # the declared default agn_log_lbol, in dex re erg/s
    pub = outputs(frac, lines="nlr_analytic", norm=norm, torus=torus)
    assert pub["log_L_agn_bol"] == pytest.approx(lbol, abs=1e-12)
    assert pub["log_L_agn_lines"] == pytest.approx(lbol + np.log10(0.1 * 0.5), abs=1e-12)


@pytest.mark.regression_bug
@pytest.mark.parametrize("lines", ["", "nlr_feltre", "nlr_analytic"])
def test_explicit_agn_log_lbol_beside_the_tie_is_refused(lines, ssp_data_wne):
    """An explicit ``agn_log_lbol`` beside ``agn_ir_frac`` is refused with or without lines.

    With the lines on the tied power the value moves nothing, so the #2069/R55 probe measures a
    flat direction whatever line block is selected. Before the fix the ``feltre`` and
    ``analytic`` NLR made it a lines-only knob and the build was accepted silently.
    """
    extra = dict(_LINE_BLOCKS[lines]) if lines else {}
    agn = _agn(0.9, log_lbol=Fixed(12.0), **extra)
    with pytest.raises(ConfigError, match="computed over and discarded"):
        _build(ssp_data_wne, agn)


@pytest.mark.gradient
def test_line_luminosity_gradient_in_ir_frac(ssp_data_wne):
    r"""``d log10 L_lines / d f = 1/(ln 10 f (1 - f))`` for the analytic NLR under the tie.

    ``L_lines = eff cf L_acc`` and ``L_acc`` is proportional to ``P = L_absorbed f/(1 - f)``
    with ``L_absorbed`` independent of ``f``, so the reverse-mode gradient of the integrated
    line SED is finite, positive and equals the closed form to 1e-6. Before the fix it was 0.
    """
    model = _build(ssp_data_wne, _agn(Uniform(0.05, 0.95), nlr=_NLR_ANALYTIC))
    frac = 0.6

    def log_lines(f):
        state = model.predict_state({"agn_ir_frac": f})
        lnu = state.derived["sed_agn_lines"]
        nu = C_AA / state.wave
        return jnp.log10(-jnp.trapezoid(lnu, nu))

    grad = float(jax.grad(log_lines)(jnp.asarray(frac)))
    assert np.isfinite(grad), "a non-finite gradient would poison every sampler step"
    assert grad != 0.0, "a zero gradient is the bug: the lines did not follow agn_ir_frac"
    assert grad == pytest.approx(1.0 / (np.log(10.0) * frac * (1.0 - frac)), rel=1e-6)


#: The composable runner under the tie, called directly (no host: the torus fraction the
#: component would derive from ``L_absorbed`` is given). One line block is switched on per case.
_RUNNER_TIE = {
    "agn_disc_block": "skirtor",
    "agn_torus_block": "skirtor",
    "agn_norm": "cigale_joint",
    "agn_nlr_block": "none",
    "agn_blr_block": "none",
    "agn_feii_block": "none",
    "agn_attenuation_block": "none",
    "agn_ir_frac": 0.5,
    "agn_torus_frac": 0.3,
    "agn_cos_inc": 0.866,
}
#: The line blocks that need no template data, as runner keywords.
_RUNNER_LINES = {
    "nlr_analytic": {
        "agn_nlr_block": "analytic",
        "agn_nlr_cf": 0.5,
        "agn_nlr_line_efficiency": 0.1,
    },
    "blr_analytic": {
        "agn_blr_block": "analytic",
        "agn_blr_cf": 0.5,
        "agn_blr_line_efficiency": 0.1,
    },
    "feii_boroson_green": {"agn_feii_block": "boroson_green", "agn_fe2_strength": 1.0},
}
_RUNNER_WAVE = np.geomspace(5.0e2, 1.0e7, 3000)  # [Angstrom]


def _runner_tie_outputs(float32, *, torus="skirtor", lines="nlr_analytic", ir_frac=0.5):
    """Tie offset, integrated line power and direct LOS power [dex] of the runner.

    Float32 runs pure (``jax.enable_x64(False)``) under ``jax.jit`` with ``agn_log_lbol`` an
    input, where the runner evaluates its blocks at a reference luminosity; the line SED is
    integrated afterwards in float64 numpy (its integral, ~1e43 erg/s, overflows float32).
    """
    from tengri.components.agn.blocks.runner import (
        DIRECT_LOS_LOG_LUMINOSITY_KEY,
        TIE_LOG_LBOL_OFFSET_KEY,
        composable_agn_l_nu,
    )

    dtype = jnp.float32 if float32 else jnp.float64
    with jax.enable_x64(not float32):

        def run(wave, log_lbol):
            kwargs = {
                **_RUNNER_TIE,
                **_RUNNER_LINES[lines],
                "agn_torus_block": torus,
                "agn_ir_frac": ir_frac,
            }
            lnu, comps = composable_agn_l_nu(wave, log_lbol, return_components=True, **kwargs)
            return (
                lnu,
                comps[TIE_LOG_LBOL_OFFSET_KEY],
                comps["lines"],
                comps[DIRECT_LOS_LOG_LUMINOSITY_KEY],
            )

        fn = jax.jit(run) if float32 else run
        lnu, offset, lines, direct = fn(
            jnp.asarray(_RUNNER_WAVE, dtype=dtype), jnp.asarray(11.0, dtype=dtype)
        )
        assert lnu.dtype == dtype
        lnu = np.asarray(lnu, np.float64)
    nu = C_AA / _RUNNER_WAVE
    log_lines = float(np.log10(-np.trapezoid(np.asarray(lines, np.float64), nu)))
    return lnu, float(offset), log_lines, float(direct)


@pytest.mark.regression_bug
@pytest.mark.parametrize("ir_frac", [0.5, 0.0], ids=["tie", "untied"])
@pytest.mark.parametrize("lines", sorted(_RUNNER_LINES))
@pytest.mark.parametrize("torus", ["skirtor", "fritz"])
def test_tie_accretion_power_is_float32_safe_under_jit(torus, lines, ir_frac):
    """The tie's offset, the lines it illuminates and ``log_L_agn_direct_los`` hold in float32.

    Pure float32 under ``jax.jit`` agrees with float64 to 1e-4 dex (the float32 tolerance of
    ``test_bug_3104_agn_direct_los_float32``) and the SED is finite and within 1e-4 of its
    float64 peak, for both library tori and the NLR, BLR and FeII blocks that need no template
    data, with the tie on (``agn_ir_frac`` 0.5) and off (0, where the offset is exactly 0). The
    offset is a log ratio formed in log space, so it does not see the reference luminosity the
    float32 runner evaluates its blocks at.
    """
    kw = {"torus": torus, "lines": lines, "ir_frac": ir_frac}
    lnu64, off64, lines64, direct64 = _runner_tie_outputs(float32=False, **kw)
    lnu32, off32, lines32, direct32 = _runner_tie_outputs(float32=True, **kw)
    assert np.all(np.isfinite(lnu32))
    assert np.max(np.abs(lnu32 - lnu64)) / np.max(np.abs(lnu64)) <= 1e-4
    if ir_frac > 0.0:
        assert off64 != 0.0
    else:
        assert off64 == 0.0
        assert off32 == 0.0
    assert off32 == pytest.approx(off64, abs=1e-4)
    assert lines32 == pytest.approx(lines64, abs=1e-4)
    assert direct32 == pytest.approx(direct64, abs=1e-4)


def _synthesizer_grid_available(kind):
    from tengri.components.agn.blocks.nlr import _resolve_synthesizer_grid

    try:
        _resolve_synthesizer_grid(kind)
    except (FileNotFoundError, OSError):
        return False
    return True


#: Parameters a block needs to emit at all: both declared defaults are 0, which paints nothing.
_BLOCK_EXTRAS = {
    ("feii", "boroson_green"): {"fe2_strength": Fixed(1.0)},
    ("feii", "qsogen_balmer"): {"bcnorm": Fixed(0.3)},
}


def _line_block_cases():
    """Every registered NLR, BLR and FeII block, marked by the data it needs."""
    cases = []
    for kind in ("nlr", "blr", "feii"):
        for name in sorted(AGN_BLOCKS[kind]):
            if name == "none":
                continue
            marks = []
            if name.startswith("synthesizer"):
                marks.append(
                    pytest.mark.skipif(
                        not _synthesizer_grid_available(kind),
                        reason=f"Synthesizer AGN {kind.upper()} grid absent (data-gated)",
                    )
                )
            elif name.startswith("grahsp"):
                marks.append(requires_grahsp)
            elif name == "cue":
                marks.append(requires_cue_weights)
            cases.append(pytest.param(kind, name, marks=marks, id=f"{kind}-{name}"))
    return cases


@pytest.mark.regression_bug
@pytest.mark.parametrize("torus", ["skirtor", "fritz"])
@pytest.mark.parametrize(("kind", "name"), _line_block_cases())
def test_every_line_block_is_illuminated_by_the_tied_accretion_power(
    kind, name, torus, ssp_data_wne
):
    """Every registered line block under the tie radiates what it radiates untied at ``L_acc``.

    The registry sweep, for both library tori: with the tie on (``agn_ir_frac = 0.9``) the
    block's line luminosity equals that of the same recipe with the tie off
    (``agn_ir_frac = 0``) and ``agn_log_lbol`` set to the tied accretion power, to 1e-6 dex.
    That holds for blocks that are not linear in the luminosity too (``qsogen``'s Baldwin-like
    BLR): they are handed the luminosity itself.
    Before the fix every block saw the declared default (43.583) under the tie.
    """
    group = {"type": name, "all_params": _FD, **_BLOCK_EXTRAS.get((kind, name), {})}
    keys = ("log_L_agn_lines", "log_L_agn_disc", "log_L_agn_disc_unemitted")
    tied = _build(ssp_data_wne, _agn(0.9, torus=torus, **{kind: group})).predict({}).properties
    tied = {k: float(np.asarray(tied[k])) for k in keys}
    log_acc = float(
        np.log10(10.0 ** tied["log_L_agn_disc"] + 10.0 ** tied["log_L_agn_disc_unemitted"])
    )
    untied_agn = _agn(0.0, torus=torus, log_lbol=Fixed(log_acc - _LOG_L_SUN), **{kind: group})
    untied = _build(ssp_data_wne, untied_agn).predict({}).properties
    assert np.isfinite(tied["log_L_agn_lines"]), f"{kind}={name!r} paints no lines here"
    assert tied["log_L_agn_lines"] == pytest.approx(
        float(np.asarray(untied["log_L_agn_lines"])), abs=1e-6
    )


@pytest.mark.regression_bug
@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="kubota_done under the tie: the emitted disc is 0.035 dex above the tie's accretion "
    "power and its unemitted share clamps to -inf; its shape depends on the power the tie solves "
    "for (#3906, review item 5)",
)
def test_kubota_done_disc_closes_on_the_tied_accretion_power(ssp_data_wne):
    """Check the log of the linear disc power sum against ``log_L_agn_bol`` to 1e-6 dex.

    Holds for the corona-less discs above; for ``kubota_done`` the ledger's emitted disc alone
    exceeds the tied accretion power (measured 0.0347 dex at ``agn_ir_frac`` 0.3 and 0.9, the
    same on the unfixed base), so the identity is narrowed to corona-less discs until that gap
    is traced (the corona scale of the tie is the first place to look).
    """
    agn = _agn(0.9, disc={"type": "kubota_done", "all_params": _FD})
    props = _build(ssp_data_wne, agn).predict({}).properties
    pub = {k: float(np.asarray(props[k])) for k in _KEYS}
    acc = np.log10(10.0 ** pub["log_L_agn_disc"] + 10.0 ** pub["log_L_agn_disc_unemitted"])
    assert pub["log_L_agn_bol"] == pytest.approx(acc, abs=1e-6)


def _preset_model(ssp, *, ir_frac, log_lbol=None):
    """The deprecated ``skirtor`` preset with the radio AGN jet (no 4400 A anchor of its own)."""
    agn = {"type": "skirtor", "all_params": _FD, "ir_frac": ir_frac}
    if log_lbol is not None:
        agn["log_lbol"] = log_lbol
    model = SEDModel.build(
        ssp_data=ssp,
        sfh={
            "type": "declining_exp",
            "sfh_declining_exp_tau_gyr": Fixed(0.3),
            "sfh_declining_exp_age_gyr": Fixed(1.0),
            "log_total_mass": Fixed(10.0),
        },
        dust_attenuation={
            "type": "two_component",
            "law": "power_law",
            "tau_bc": Fixed(0.5),
            "tau_diff": Fixed(0.3),
            "all_params": _FD,
        },
        dust_emission={"type": "dale2014", "all_params": _FD},
        neb={"type": "none"},
        redshift=Fixed(1.0),
        agn=agn,
        radio={
            "sf": {"type": "none", "freefree": False},
            "agn": {"type": "powerlaw", "all_params": _FD},
            "all_params": _FD,
        },
    )
    return model


def _preset(ssp, *, ir_frac, log_lbol=None):
    model = _preset_model(
        ssp, ir_frac=Fixed(ir_frac), log_lbol=None if log_lbol is None else Fixed(log_lbol)
    )
    state = model.predict_state({})
    return float(np.asarray(state.derived["log_L_agn_bol"])), np.asarray(
        state.derived["sed_radio"]
    )


@pytest.mark.regression_bug
def test_deprecated_skirtor_preset_returns_the_tied_power_and_feeds_the_radio_jet(
    ssp_data_wne,
):
    """The ``skirtor`` preset (monolithic branch) returns ``L_acc`` and its radio jet follows.

    ``L_acc/P`` is fixed by the geometry and ``P`` is ``L_absorbed f/(1 - f)``, so
    ``agn_ir_frac`` 0.3 -> 0.9 moves ``log_L_agn_bol`` by ``log10(21)`` (1.3222 dex; it did not
    move before the fix). The preset has no 4400 A anchor, so the radio jet falls back to
    ``L_agn_bol``: under the tie it is the jet of the untied preset at that luminosity, to
    1e-9 of its peak.
    """
    bol_low, _ = _preset(ssp_data_wne, ir_frac=0.3)
    bol_high, radio_high = _preset(ssp_data_wne, ir_frac=0.9)
    assert bol_high - bol_low == pytest.approx(np.log10(21.0), abs=1e-8)
    _, radio_untied = _preset(ssp_data_wne, ir_frac=0.0, log_lbol=bol_high - _LOG_L_SUN)
    assert np.isfinite(radio_high).all() and np.max(radio_high) > 0.0
    assert np.max(np.abs(radio_high - radio_untied)) <= 1e-9 * np.max(np.abs(radio_untied))

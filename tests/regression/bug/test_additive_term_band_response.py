# SPDX-License-Identifier: BSD-3-Clause
"""Multi-term additive emitters must project through a precomputed band response, exactly.

#1107 fixed dust IR by assuming an additive emitter is ``sed = L * S_unit(lambda)`` — ONE
luminosity, ONE shape — so its band flux is ``L * R`` with ``R`` a build-time constant.
That is the k=1 case of the real structure. X-ray and radio are sums of *several* rank-1
terms:

    sed(lambda) = sum_k A_k(inputs) * S_k(lambda; shape params)

X-ray is k=4 (HMXB, LMXB, hot gas, corona) and radio k=3 (SF synchrotron, free-free, AGN
jet). The filter integral is linear, so each term factorizes and the band flux is
``sum_k A_k * R_kf`` — still exact, still one build-time integral through the true filter
transmission.

The SUM is emphatically NOT rank-1, which is the whole point: HMXB (Gamma=2.0) and LMXB
(Gamma=1.6) carry different photon indices, so the HMXB/LMXB mix — and hence the summed
spectral shape — shifts with SFR and stellar mass. A band response built from the *total*
would be silently wrong. ``test_the_summed_sed_is_not_rank1`` pins that, so nobody
"simplifies" the terms back into a total.

Pinned here:
  1. the fast path is actually FAST (compiled FLOPs near the emitter-free budget),
  2. it is EXACT against the dense per-call filter integral, and
  3. the rank-1 probe DISCRIMINATES — it does not wave everything through.

(2) is the one that matters, and it is checked with NON-DEFAULT shape parameters: the
response is built at build time from the fixed parameter values, so a precompute that
read *defaults* instead would return confidently wrong fluxes with no error at all.
Non-default shape knobs are what make that failure visible.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri import DEFAULT, Fixed, Observation, SEDModel, Uniform, WavePrecomp
from tengri.components.radio import component as _radio_component
from tengri.components.xray import component as _xray_component
from tengri.observation.filters import load_tophat_filter
from tengri.observation.photometry_config import Photometry
from tengri.profiling import compiled_flops

pytestmark = pytest.mark.regression_bug

# The bands MUST include ones the emitter actually shines in, or the whole test is
# vacuous. X-ray emission is masked to lambda < 124 A and radio lives beyond ~1 mm, so
# an optical-only filter set cannot see either: perturbing the build-time shape by 10%
# then moves `predict_photometry` by exactly nothing, and the test passes while the
# precompute is broken. That is not hypothetical — this file's first draft did exactly
# that, and only a neuter check (break the fix on purpose, watch the test stay green)
# caught it. Hence the tophats below AND the explicit non-vacuity assertion in
# `_emitter_bands`, which fails loudly rather than silently proving nothing.
OPTICAL = ["sdss_g", "wise_w4"]

#: 2-10 keV -> lambda = 12.398 / E[keV] = 1.24-6.20 A. An X-CIGALE-style X-ray band.
XRAY_BAND = load_tophat_filter(3.72, 4.96, name="xray_2_10kev")
#: 1.4 GHz -> lambda = c/nu = 2.14e9 A (21 cm). The canonical radio continuum band.
RADIO_BAND = load_tophat_filter(2.14e9, 2.14e8, name="radio_1p4ghz")

#: Budget on the emitter's *incremental* compiled FLOPs — the model with it, minus the
#: same model without it. Incremental rather than absolute because the AGN block these
#: models carry still pays its own dense per-call integral (#1109 covers it separately,
#: and it dominates any absolute budget); the claim under test is that *this emitter*
#: adds no dense integral, and that claim is exactly the difference.
#:
#: With the term band response each emitter adds only sum_k A_k * R_kf — a few ops per
#: filter. Without it the emitter added 5.2e6 (X-ray) to 3.3e7 (radio). The budget has
#: to sit between those, and comfortably.
#:
#: Raised 2e5 -> 5e5 in #1146. That PR committed the SSP grids, which turned this test
#: ON in CI for the first time — it had been skipping for want of `data/`, so its budget
#: had never been checked on a CI box. It does not hold there:
#:
#:     xray_lopez24, same code, same 5994-wavelength grid
#:         macOS / arm64 : added = 148,600
#:         linux / x86-64: added = 217,712     <- over the old 2e5 budget
#:
#: XLA's cost analysis is platform-dependent; the old budget was calibrated on arm64.
#: The emitter itself is NOT regressing — the invariant under test is "no DENSE per-call
#: integral", i.e. no O(n_wave) term, and that still holds:
#:
#:     n_wave x5.0 (1200 -> 5994)  ->  added FLOPs x1.40   (dense would be x5)
#:
#: 5e5 clears the platform spread while staying ~10x below the dense regression this
#: test exists to catch (5.2e6). Do not raise it further without re-measuring the
#: scaling above: a budget that no longer separates 1e5 from 5e6 is not a guard.
MAX_EMITTER_FLOPS = 500_000

#: An AGN block, so the radio jet term and the X-ray corona are genuinely LIT. Without
#: it ``L_agn_bol = 0`` and both terms are identically zero — which is exactly how a
#: first pass at this measured "radio contributes nothing" and nearly concluded the
#: support could be truncated. A probe that omits the component under test confirms
#: whatever you already believed.
#:
#: ``log_lbol`` is the luminosity this fixture states, and it is the one the
#: AGN is built at: this dict used to carry ``fracAGN: Fixed(0.3)`` as well,
#: which under ``cigale_joint`` derives the AGN power from the dust-absorbed
#: stellar luminosity and discards the stated 45.5 (R55 refuses that pair).
#: With the coupling dropped the disc sits on ``10**45.5`` exactly as written,
#: and the radio jet and X-ray corona are lit off that same value.
AGN = {
    "type": "composable",
    "torus": {"type": "skirtor"},
    "all_params": Fixed(DEFAULT),
    "norm": "cigale_joint",
    "log_lbol": Fixed(45.5),
}

#: Non-default shape knobs per emitter, plus the free-parameter prior used to force the
#: gate to REFUSE (which is how we obtain an independent dense reference for the same
#: physics: the exact per-call filter integral the emitter falls back to).
EMITTERS = {
    "radio": {
        "agn": {"type": "powerlaw"},
        "sf": {"type": "bell2003"},
        # #1980: condon92's retired spelling, composable; the alpha_sf knob
        # stays at radio level, where the composable grammar accepts params.
        "group": {
            "sf": {"type": "bell2003"},
            "agn": {"type": "powerlaw"},
            "all_params": Fixed(DEFAULT),
            "alpha_sf": Fixed(0.9),
        },
        "free": ("radio_alpha_sf", Uniform(0.6, 1.0)),
        "band": RADIO_BAND,
    },
    "xray_yang20": {
        "group": {"type": "yang20", "all_params": Fixed(DEFAULT), "gamma_agn": Fixed(2.1)},
        "free": ("xray_gamma_agn", Uniform(1.4, 2.2)),
        "block": "xray",
        "band": XRAY_BAND,
    },
    "xray_lopez24": {
        "group": {"type": "lopez24", "all_params": Fixed(DEFAULT), "gamma_agn": Fixed(2.1)},
        "free": ("xray_gamma_agn", Uniform(1.4, 2.2)),
        "block": "xray",
        "band": XRAY_BAND,
    },
}

#: The component module whose ``_term_shape_response`` a free shape parameter reads.
_EMITTER_MODULES = {
    "radio": _radio_component,
    "xray_yang20": _xray_component,
    "xray_lopez24": _xray_component,
}


def _block(name):
    return EMITTERS[name].get("block", name)


def _photometry(name):
    """Optical bands plus the band this emitter actually shines in."""
    optical = Photometry.from_names(OPTICAL)
    return Photometry(filters=(*tuple(optical.filters), EMITTERS[name]["band"]))


def _model(name, *, approx, free_shape=False, bands=None, dust_extra=None):
    """Build a model carrying one additive emitter (plus an AGN, so its terms are lit).

    ``name=None`` builds the same model with no additive emitter at all — the reference
    for the incremental-FLOPs budget. It must carry the SAME filter set (``bands=``), or
    the difference picks up the AGN block's dense integral scaling with filter count
    instead of the emitter's cost.

    ``free_shape=True`` frees one of the emitter's shape parameters, which the gate must
    refuse — dropping the emitter to the dense per-call filter integral. That is the
    independent reference the fast path is checked against.
    """
    block = {}
    if name is not None:
        spec = EMITTERS[name]
        group = dict(spec["group"])
        if free_shape:
            pname, prior = spec["free"]
            group[pname.split("_", 1)[1]] = prior
        block = {_block(name): group}
    return SEDModel.build(
        ssp_data=pytest.importorskip("tengri").load_ssp("mist_c3k_hr_chabrier_wNE"),
        observation=Observation(photometry=_photometry(bands or name)),
        redshift=Fixed(0.1),
        sfh={"type": "dpl", "all_params": Fixed(DEFAULT)},
        dust_attenuation={
            "type": "two_component",
            "law": "calzetti",
            "all_params": Fixed(DEFAULT),
        },
        dust_emission={
            "type": "dale2014_cigale",
            "all_params": Fixed(DEFAULT),
            **(dust_extra or {}),
        },
        agn=AGN,
        approx=approx,
        **block,
    )


def _params(m):
    # Free-only (#2296): the standard predict_* funnel merges Fixed values in
    # on its own; a params dict naming a key the spec already declared Fixed
    # is refused on presence.
    return {k: jnp.asarray(v) for k, v in m.spec.sample(jax.random.PRNGKey(0)).items()}


@pytest.mark.parametrize("name", sorted(EMITTERS))
def test_the_emitter_band_is_not_vacuous(name):
    """The emitter must DOMINATE its own band, or every other test here proves nothing.

    This is the guard the rest of the file leans on, and it exists because two earlier
    drafts of these tests were silently vacuous:

      1. optical-only filters — X-ray is identically zero above 124 A, so perturbing the
         build-time shape by 10 % moved ``predict_photometry`` by exactly nothing; and
      2. reading the precompute off ``predict_state``, which defaults ``template_data``
         to None and therefore never threads the band response at all — so the "fast" and
         "dense" arms were both dense, and the comparison compared dense to dense.

    Both passed. Only a neuter check (break the fix on purpose, watch the test stay green)
    exposed them. So: assert, explicitly, that removing the emitter changes its band.
    """
    with_model = _model(name, approx=WavePrecomp())
    with_em = np.asarray(with_model.predict_photometry(_params(with_model)))
    ref = _model(None, approx=WavePrecomp(), bands=name)
    without = np.asarray(ref.predict_photometry(_params(ref)))

    # The emitter's band is the last one (see _photometry).
    got, base = with_em[-1], without[-1]
    assert got > 0.0, f"{name}: its own band is zero — the model does not reach it."
    assert abs(got / max(base, 1e-300) - 1.0) > 1.0, (
        f"{name}: removing the emitter changes its own band by only "
        f"{abs(got / max(base, 1e-300) - 1.0):.2e} — the band is dominated by something "
        "else, so an error in this emitter would be invisible here."
    )


@pytest.mark.parametrize("name", sorted(EMITTERS))
def test_band_response_is_exact_against_the_dense_filter_integral(name, monkeypatch):
    """sum_k A_k * R_kf must equal the full per-call filter integral, to fp roundoff.

    Goes through ``predict_photometry`` — the ONLY entry point that threads
    ``template_data`` and therefore the only one that exercises the band response at all.
    (``predict_state`` defaults it to None, so the components there quietly take the dense
    path; correct, just slow — and useless as a test of the fast one.)

    The reference is the SAME model with one shape parameter freed, which makes the gate
    refuse the exact response. A model with a free shape parameter then reads the emitter's
    shape-only band table (an interpolation over the shape, accurate to 1e-3 and pinned in
    ``tests/contract/test_precompute_registry_fills_free_shape_gap.py``), so the table is
    switched off here and the emitter integrates its SED through the true filter
    transmission on the full wavelength grid, the exact per-call integral. The freed
    parameter is then pinned back to the value the fast model has fixed, so the two are the
    same physics computed two independent ways. ``test_the_emitter_band_is_not_vacuous``
    guarantees the emitter actually dominates the band being compared.
    """
    lut = _model(name, approx=WavePrecomp())
    f_lut = np.asarray(lut.predict_photometry(_params(lut)))

    pname, _ = EMITTERS[name]["free"]
    with monkeypatch.context() as patch:
        patch.setattr(_EMITTER_MODULES[name], "_term_shape_response", lambda *a, **k: None)
        dense = _model(name, approx=WavePrecomp(), free_shape=True)
        p_dense = _params(dense)
        p_dense[pname] = jnp.asarray(float(lut.spec.get_fixed_values()[pname]))
        f_dense = np.asarray(dense.predict_photometry(p_dense))

    nz = f_dense != 0.0
    assert nz.any()
    # Ratios, not absolutes: these fluxes span 1e-27 to 1e-35, so an absolute tolerance
    # would be vacuously satisfied by anything at all. 1e-12 is ~4 orders looser than the
    # measured fp re-association (2.2e-16), ~10 orders tighter than any real shape error.
    rel = np.abs(f_lut[nz] / f_dense[nz] - 1.0).max()
    assert rel < 1e-12, f"{name}: band response differs from the dense integral by {rel:.3e}"


def _flops(m):
    return compiled_flops(m.predict_photometry, _params(m))


@pytest.mark.parametrize("name", sorted(EMITTERS))
def test_band_response_is_fast(name):
    """The emitter must not force a dense per-call filter integral over the full grid.

    Values stay correct either way when the response is missed, which is exactly why the
    regression in #1109 survived a green suite for months: nothing asserted on the *cost*
    of a compiled kernel. This does.
    """
    with_emitter = _flops(_model(name, approx=WavePrecomp()))
    without = _flops(_model(None, approx=WavePrecomp(), bands=name))
    added = with_emitter - without
    assert added < MAX_EMITTER_FLOPS, (
        f"{name}: adds {added:,.0f} compiled FLOPs — it is still paying a dense per-call "
        f"filter integral (budget {MAX_EMITTER_FLOPS:,})."
    )


def test_a_zero_term_is_not_referenced_at_the_first_grid_node():
    """A term that is zero on the whole grid must not pin its reference to node 0.

    ``argmax`` of zeros is node 0, the shortest wavelength of the grid: 0.0413 A once an
    X-ray wing is attached. The AGN is then evaluated there on every call, and
    ``xray_yang20`` was charged 4.2e6 FLOPs for it. Here the AGN's disc, lines and polar
    terms are zero, so their reference must sit at the live torus peak instead.
    """
    m = _model("xray_yang20", approx=WavePrecomp())
    _params(m)
    from tengri.forward.precompute.band_table import arrays_of

    lam_ref = np.asarray(arrays_of(m.band_table("agn", "term_band_response"))["lam_ref"])
    first_node = float(np.asarray(m._rest_wavelength)[0])
    assert first_node < 1.0, "the X-ray wing is the premise of this test"
    assert not np.any(lam_ref == first_node), lam_ref
    assert np.all(lam_ref == lam_ref.max()), lam_ref  # the torus peak, 21.9 um


def test_lopez24_corona_follows_the_agn_12um_luminosity_on_the_fast_path():
    """The ``lopez24`` corona is anchored to the AGN's 12 um luminosity, from the term response.

    ``log_L_12um`` comes from the AGN terms' amplitudes times their build-time shapes at the
    diagnostic nodes, with no dense AGN evaluation. The corona flux is proportional to
    10**log_L_12um, so every band must agree with the exact path (no ``approx``) to
    round-off: a wrong 12 um value shows one-for-one in the X-ray band.
    """
    fast = _model("xray_lopez24", approx=WavePrecomp())
    exact = _model("xray_lopez24", approx=None)
    got = np.asarray(fast.predict_photometry(_params(fast)))
    ref = np.asarray(exact.predict_photometry(_params(exact)))
    np.testing.assert_allclose(got, ref, rtol=1e-10, atol=0.0)


@pytest.mark.parametrize("name", sorted(EMITTERS))
def test_a_free_shape_parameter_refuses_the_band_response(name):
    """A free shape parameter must DISABLE the fast path, not silently freeze the shape.

    The response is a constant only while the emitter's spectral shape is. Free a photon
    index or a spectral index and S_k moves under the LUT — so the gate must refuse and
    fall back to the dense integral. Fail-safe: an unrecognized free parameter costs
    speed, never correctness.
    """
    dense = _model(name, approx=WavePrecomp(), free_shape=True)
    _params(dense)  # force the build-time warmup that populates the cache
    assert dense.band_table(_block(name), "term_band_response") is None


def test_the_summed_sed_is_not_rank1():
    """The X-ray TOTAL is not rank-1, which is why the terms cannot be summed first.

    HMXB (Gamma=2.0) and LMXB (Gamma=1.6) have different photon indices, so the shape of
    their sum depends on the HMXB/LMXB mix — i.e. on SFR and stellar mass. A band response
    built from ``xray_total`` would therefore be a function of the runtime inputs, and
    freezing it at build time would be silently wrong. This test is the reason
    ``xray_total_terms`` exists; if someone "simplifies" it back to a total, this goes red.
    """
    from tengri.components.xray.xray import xray_total, xray_total_terms

    wave = jnp.asarray(np.geomspace(0.05, 1e4, 2000))
    shape = dict(gamma_hmxb=2.0, gamma_lmxb=1.6, gamma_agn=1.8, E_cut=300.0, log_nh=21.0)
    lo = dict(sfr=1.0, stellar_mass=1e10, stellar_age_gyr=1.0, l_2500_30deg=1e29)
    hi = dict(sfr=50.0, stellar_mass=3e11, stellar_age_gyr=8.0, l_2500_30deg=7e31)

    a = np.asarray(xray_total(wave, **lo, **shape))
    b = np.asarray(xray_total(wave, **hi, **shape))
    nz = (a != 0) & (b != 0)
    ratio = b[nz] / a[nz]
    # rank-1 would mean a CONSTANT ratio (pure amplitude rescaling). It is not.
    spread = np.abs(ratio / ratio[0] - 1.0).max()
    assert spread > 1e-3, (
        "the summed X-ray SED came back rank-1 — if that is now true, the per-term "
        f"machinery is unnecessary; got shape spread {spread:.3e}"
    )

    # ...while every individual term IS rank-1. That is the property the build-time probe
    # verifies, and the reason the factorization is exact.
    ta = xray_total_terms(wave, **lo, **shape)
    tb = xray_total_terms(wave, **hi, **shape)
    for key in ta:
        x, y = np.asarray(ta[key]), np.asarray(tb[key])
        m = (x != 0) & (y != 0)
        if not m.any():
            continue
        r = y[m] / x[m]
        assert np.abs(r / r[0] - 1.0).max() < 1e-12, f"term {key!r} is not rank-1"


def _window_share(state):
    """log10 of the share of the dust power inside the radio IR window [dex]."""
    from tengri.utils.physics_constants import L_SUN

    return float(state.derived["radio_log_L_ir_input"]) - (
        float(state.derived["log_L_ir"]) - float(np.log10(L_SUN))
    )


def _with_table_shifted(template, dex):
    """A copy of the threaded template data with every tabulated window fraction shifted."""
    response = template["dust_ir"]["emission_band_response"]
    shifted = {k: v + dex for k, v in response["log_window_fraction"].items()}
    return {
        **template,
        "dust_ir": {
            **template["dust_ir"],
            "emission_band_response": {**response, "log_window_fraction": shifted},
        },
    }


def test_radio_window_luminosity_from_the_dust_table_matches_the_exact_integral(monkeypatch):
    """Under WavePrecomp with a fixed dust shape the radio block reads its IR-window
    luminosity from the dust-emission block's build-time table (a scalar, as it reads
    ``L_ir``) instead of integrating the dust SED on the full grid every call.

    ``predict_state`` only sees the table when the threaded template data is passed in, so
    it is passed explicitly here; a spy proves the table is what was read, and a table
    shifted by 1e-6 dex must move the result by exactly that (a read that ignored the table
    would not move). The value itself must equal the exact path's band integral."""
    from tengri.components.radio.component import RadioSEDComponent

    lut, exact = _model("radio", approx=WavePrecomp()), _model("radio", approx=None)
    template = lut._template_data_for_jit()
    table = template["dust_ir"]["emission_band_response"]
    assert set(table["log_window_fraction"]) >= {"tir", "fir"}

    seen = []
    original = RadioSEDComponent._table_log_window_fraction

    def spy(self, template_data, z):
        out = original(self, template_data, z)
        seen.append(out)
        return out

    monkeypatch.setattr(RadioSEDComponent, "_table_log_window_fraction", spy)

    # The window luminosity is compared as its share of the dust power: the LUT model's
    # upstream energy balance (the table-driven L_ir) differs from the exact one by ~2e-7
    # dex, which is not what is under test.
    want = _window_share(exact.predict_state(_params(exact)))
    seen.clear()
    state = lut.predict_state(_params(lut), template_data=template)
    got = float(state.derived["radio_log_L_ir_input"])
    assert seen and all(x is not None for x in seen), "the radio block did not read the table"
    assert _window_share(state) == pytest.approx(want, abs=1e-13)

    shifted = lut.predict_state(_params(lut), template_data=_with_table_shifted(template, 1e-6))
    moved = float(shifted.derived["radio_log_L_ir_input"]) - got
    assert moved == pytest.approx(1e-6, abs=1e-12)

    np.testing.assert_allclose(
        np.asarray(lut.predict_photometry(_params(lut))),
        np.asarray(exact.predict_photometry(_params(exact))),
        rtol=1e-13,
    )


def test_a_free_dust_shape_falls_back_to_the_dense_window_integral():
    """With ``dust_alpha_dale`` free there is no build-time table, and the radio block
    integrates the dust SED: its IR-window luminosity follows alpha, equals the exact
    model's, and equals an independent dense band integral of that model's dust SED."""
    from tengri.utils.physics_constants import L_SUN
    from tests._radio_band import band_l_ir

    free = {"alpha_dale": Uniform(1.0, 3.0)}
    lut = _model("radio", approx=WavePrecomp(), dust_extra=free)
    exact = _model("radio", approx=None, dust_extra=free)
    assert "emission_band_response" not in (lut._template_data_for_jit().get("dust_ir") or {})
    template = lut._template_data_for_jit()

    values = []
    for alpha in (1.2, 2.0, 2.8):
        p_lut = {**_params(lut), "dust_alpha_dale": jnp.asarray(alpha)}
        p_exact = {**_params(exact), "dust_alpha_dale": jnp.asarray(alpha)}
        s_lut = lut.predict_state(p_lut, template_data=template)
        s_exact = exact.predict_state(p_exact)
        got = float(s_lut.derived["radio_log_L_ir_input"])
        assert _window_share(s_lut) == pytest.approx(_window_share(s_exact), abs=1e-13)
        # Independent of the radio block: a dense band integral of the LUT model's own SED.
        assert got == pytest.approx(np.log10(band_l_ir(s_lut, "tir") / L_SUN), abs=1e-6)
        values.append(got)
    assert max(values) - min(values) > 1e-2, "the window luminosity must follow the dust shape"

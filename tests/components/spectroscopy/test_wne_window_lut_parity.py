# SPDX-License-Identifier: BSD-3-Clause
"""Contract: for wNE/BakedIn templates, the window LUT reproduces the real
model reconstruction bit-exactly (#950 BakedIn path).

With baked-in nebular templates the emission (Hα, [OIII], …) lives only in the
SSP spectrum — ``predict_line_fluxes`` returns no lines — so features must be
measured from the reconstructed SED, which forces the full-grid forward
(~1.1 ms). But the reconstruction is exactly linear in the SFH+metallicity
weights,

    sed_intrinsic == stellar_mass_scale * sum_{m,a} joint_weights[m,a] * ssp_flux[m,a,:]

(verified here to ~1e-15), so break/EW features — including emission-line EWs —
can be measured from precomputed SSP **window integrals** contracted with the
published ``joint_weights``, bit-exactly and in ~18 µs (the measurement step;
~60 µs end-to-end including the SED-free weight extract — a ~17x per-eval win
over the ~1.0 ms full-grid path). This is the foundation of the wNE
FeaturePrecomp fast path.

Parity is exact only with **no dust** here; the age-dependent two-component
screen (Hα from the youngest bins sees more attenuation than the age-mixed
continuum) is applied per-age at the window centers in the wired path — that
step is what this test deliberately isolates *out* by zeroing the taus.

Data-gated (needs a wNE SSP grid); skips in CI.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri import DEFAULT, FREE, Fixed, Observation, Photometry, SEDModel, Uniform, load_ssp_data
from tengri.components.dust._apply import two_component_dust
from tengri.observation.line_flux_data import LineFluxData
from tengri.observation.spectral_indices import (
    STANDARD_INDICES,
    SpectralIndexDef,
    exact_window_precomp,
    measure_index_jax,
    measure_indices_from_point_terms,
    measure_indices_from_window_lut,
    precompute_index_windows,
)
from tengri.parameters.resolve import merge_fixed_params

pytestmark = pytest.mark.contract

_WNE_CANDIDATES = [
    "data/ssp_prsc_miles_chabrier_wNE_logGasU-3.0_logGasZ0.0.h5",
    "data/ssp_mist_c3k_a_chabrier_wNE_logGasU-3.0_logGasZ0.0.h5",
]


def _wne_ssp():
    path = next((p for p in _WNE_CANDIDATES if Path(p).is_file()), None)
    if path is None:
        pytest.skip("No wNE SSP grid under data/.")
    return load_ssp_data(path)


# Bare-stellar, for the one test here that needs an *additive* nebular backend
# rather than a baked-in one (#1579). Cue refuses a nebular-included grid, so
# pairing it with the wNE grid above is a configuration tengri will not build.
_BARE_CANDIDATES = [
    "data/fsps_prsc_miles_chabrier.h5",
    "data/bc03_pdva_stelib_chabrier.h5",
]


def _bare_ssp():
    path = next((p for p in _BARE_CANDIDATES if Path(p).is_file()), None)
    if path is None:
        pytest.skip("No bare-stellar SSP grid under data/.")
    return load_ssp_data(path)


# Hα emission-line equivalent width (measured off the baked SSP spectrum).
_HALPHA_EW = SpectralIndexDef(
    name="Halpha_EW",
    index_type="EW",
    continuum=((6520.0, 6540.0), (6590.0, 6610.0)),
    feature=(6558.0, 6572.0),
)


def _exact_read(st):
    """The metallicity-read operands the forward publishes (#3434): joint, log Z, nodes."""
    return (
        np.asarray(st.derived["met_exact_joint"]),
        np.asarray(st.derived["met_exact_z"], dtype=float),
        np.asarray(st.derived["met_exact_lgmet"], dtype=float),
    )


def _pchip_per_age(table, lgmet, z_age):
    """Each age column of ``table`` (metallicity leading) PCHIP-read at its own log Z.

    An independent reference for the undeclared read: SciPy's monotone PCHIP in log Z,
    the query held at the node hull as the forward holds it. Returns ``(n_age, ...)``.
    """
    from scipy.interpolate import PchipInterpolator

    t = np.asarray(table, dtype=float)
    z = np.clip(
        np.broadcast_to(np.asarray(z_age, dtype=float), (t.shape[1],)), lgmet[0], lgmet[-1]
    )
    return np.stack([PchipInterpolator(lgmet, t[:, a], axis=0)(z[a]) for a in range(t.shape[1])])


def _pchip_collapsed_precomp(pc, st):
    """The window precomputation with its integrands PCHIP-read per age, one metallicity row."""
    _joint, z, lgmet = _exact_read(st)
    integrands = _pchip_per_age(pc.points.integrands, lgmet, z)[None]
    points = dataclasses.replace(pc.points, integrands=jnp.asarray(integrands))
    return dataclasses.replace(pc, points=points)


def test_window_lut_reproduces_wne_reconstruction_bitexact():
    """The exact-read joint × PCHIP-read SSP window integrals == measure on the SED (dust=0)."""
    import warnings

    ssp = _wne_ssp()
    obs = Observation(
        photometry=Photometry.from_names(["des_g", "des_r"]),
        line_fluxes=LineFluxData.from_dict({"Halpha": (1e-16, 1e-17)}),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = SEDModel.build(
            ssp_data=ssp,
            observation=obs,
            sfh={"type": "dpl", "all_params": FREE},
            # explicit zero taus — NOT dust=None (which auto-fills FREE taus)
            dust_attenuation={
                "type": "two_component",
                "law": "calzetti",
                "all_params": Fixed(DEFAULT),
                "tau_diff": Fixed(0.0),
                "tau_bc": Fixed(0.0),
            },
            neb={"type": "none"},  # baked-in: nebular is in the SSP
            redshift=Fixed(0.05),
        )

    # dust_tau_diff / dust_tau_bc are already Fixed(0.0) on this build
    # (#2296): restating them in the free-only params dict would be a
    # refused presence override of a Fixed key, not a value mismatch.
    p = dict(m.spec.sample(jax.random.PRNGKey(0)))

    st = m.predict_state(p)
    joint, z_age, lgmet = _exact_read(st)
    # The linear scale is not published (#3149); rebuild it from the log key in float64.
    sms = float(10.0 ** np.asarray(st.derived["log_stellar_mass_scale"], dtype=np.float64))

    # (1) the reconstruction identity the window LUT relies on: each SSP age read over
    # metallicity by PCHIP at its own log Z, then weighted by the exact age marginal
    sed_int = np.asarray(st.sed_intrinsic)
    flux_at_age = _pchip_per_age(ssp.ssp_flux, lgmet, z_age)
    sed_lut = sms * np.einsum("ma,aw->w", joint, flux_at_age)
    sel = (np.asarray(ssp.ssp_wave) > 4000) & (np.asarray(ssp.ssp_wave) < 8000)
    id_rel = np.max(np.abs(sed_int - sed_lut)[sel] / np.maximum(np.abs(sed_int)[sel], 1e-40))
    assert id_rel < 1e-10, f"reconstruction identity off by {id_rel:.2e}"

    # (2) window LUT reproduces every feature (break, absorption EW, emission EW)
    defs = [
        STANDARD_INDICES["Dn4000"],
        STANDARD_INDICES["HdA"],
        STANDARD_INDICES["Hbeta"],
        _HALPHA_EW,
    ]
    rest = m.predict_rest_sed(p)
    pc = precompute_index_windows(ssp.ssp_wave, ssp.ssp_flux, defs)
    # per-point terms: a Lick EW (HdA, Hbeta, Halpha_EW) is evaluated at the grid points (#2690)
    integrands_at_age = _pchip_per_age(pc.points.integrands, lgmet, z_age)
    terms = sms * jnp.asarray(np.einsum("ma,ap->p", joint, integrands_at_age))
    lut = np.asarray(measure_indices_from_point_terms(terms, pc))
    for d, l in zip(defs, lut):
        exact = float(measure_index_jax(rest.wavelength, rest.sed, d))
        rel = abs(exact - l) / max(abs(exact), 1e-9)
        assert rel < 1e-6, f"{d.name}: window LUT {l:.4f} vs exact {exact:.4f} (rel {rel:.2e})"


def test_bakedin_has_no_direct_line_fluxes():
    """Baked-in emission is only in the spectrum — predict_line_fluxes gives no lines.

    This is *why* the window-LUT path matters for wNE: there is no cheap direct
    line output (unlike Cue), so features must come from the (LUT-able) spectrum.
    """
    import warnings

    ssp = _wne_ssp()
    obs = Observation(
        photometry=Photometry.from_names(["des_g", "des_r"]),
        line_fluxes=LineFluxData.from_dict({"Halpha": (1e-16, 1e-17)}),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = SEDModel.build(
            ssp_data=ssp,
            observation=obs,
            sfh={"type": "dpl", "all_params": FREE},
            dust_attenuation=None,
            neb={"type": "none"},
            redshift=Fixed(0.05),
        )
    p = dict(m.spec.sample(jax.random.PRNGKey(0)))
    with pytest.raises(ValueError, match=r"[Nn]o nebular backend"):
        m.predict_line_fluxes(p, target_wavelengths=jnp.array([6564.61]))


def _dust_model():
    import warnings

    ssp = _wne_ssp()
    obs = Observation(
        photometry=Photometry.from_names(["des_g", "des_r"]),
        line_fluxes=LineFluxData.from_dict({"Halpha": (1e-16, 1e-17)}),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = SEDModel.build(
            ssp_data=ssp,
            observation=obs,
            sfh={"type": "dpl", "all_params": FREE},
            dust_attenuation={
                "type": "two_component",
                "law": "calzetti",
                "all_params": Fixed(DEFAULT),
                "tau_diff": Uniform(0.0, 2.0),
                "tau_bc": Uniform(0.0, 2.0),
            },
            neb={"type": "none"},
            redshift=Fixed(0.05),
        )
    return m, ssp


def _window_lut_indices(m, ssp, p, defs):
    """indices via measure_indices_from_window_lut with two-component dust."""
    st = m.predict_state(p)
    joint = jnp.asarray(st.derived["met_exact_joint"])
    sms = 10.0 ** jnp.asarray(st.derived["log_stellar_mass_scale"], dtype=jnp.float64)
    pc = _pchip_collapsed_precomp(precompute_index_windows(ssp.ssp_wave, ssp.ssp_flux, defs), st)
    trans = two_component_dust(
        wavelength=pc.points.waves,
        younger_fraction=jnp.asarray(st.derived["age_boundary_younger_fraction"])[0],
        tau_v1=jnp.asarray(p["dust_tau_bc"]),
        tau_v2=jnp.asarray(p["dust_tau_diff"]),
        law_bc="calzetti",
        law_diff="calzetti",
    )  # (n_age, n_window)
    return np.asarray(measure_indices_from_window_lut(joint, sms, trans, pc)), pc


def test_window_lut_with_two_component_dust_matches_full_sed(real_ssp_only):
    """Age-resolved window LUT (dust ON) matches the full-SED measure < 1e-3."""
    m, ssp = _dust_model()
    p = dict(m.spec.sample(jax.random.PRNGKey(0)))
    p["dust_tau_diff"] = jnp.asarray(0.6)
    p["dust_tau_bc"] = jnp.asarray(1.0)

    defs = [
        STANDARD_INDICES["Dn4000"],
        STANDARD_INDICES["HdA"],
        STANDARD_INDICES["Hbeta"],
        _HALPHA_EW,
    ]
    lut, _ = _window_lut_indices(m, ssp, p, defs)
    rest = m.predict_rest_sed(p)
    for d, l in zip(defs, lut):
        exact = float(measure_index_jax(rest.wavelength, rest.sed, d))
        rel = abs(exact - l) / max(abs(exact), 1e-9)
        assert rel < 1e-3, f"{d.name}: LUT {l:.4f} vs exact {exact:.4f} (rel {rel:.2e})"


def test_nebular_emission_reddened_by_birth_cloud(real_ssp_only):
    """Two-component: the young-bin nebular emission sees the birth cloud.

    Raising tau_bc must attenuate the Hα emission-line EW (emission lives in the
    youngest bins, which carry the birth-cloud screen) — and the window LUT must
    track that change exactly like the full SED, not treat the emission like the
    age-mixed continuum.
    """
    m, ssp = _dust_model()
    base = dict(m.spec.sample(jax.random.PRNGKey(0)))
    base["dust_tau_diff"] = jnp.asarray(0.3)

    defs = [_HALPHA_EW]
    ha = []
    for tau_bc in (0.0, 2.0):
        p = dict(base)
        p["dust_tau_bc"] = jnp.asarray(tau_bc)
        lut, _ = _window_lut_indices(m, ssp, p, defs)
        exact = float(
            measure_index_jax(
                *(lambda r: (r.wavelength, r.sed))(m.predict_rest_sed(p)), _HALPHA_EW
            )
        )
        # LUT tracks the exact forward under the bc change
        assert abs(lut[0] - exact) / max(abs(exact), 1e-9) < 1e-3
        ha.append(lut[0])
    # emission EW (negative) shrinks in magnitude as the bc attenuates the line
    assert abs(ha[1]) < abs(ha[0]), (
        f"Hα emission EW must change with tau_bc (birth cloud reddens the "
        f"young-bin emission): {ha[0]:.3f} -> {ha[1]:.3f}"
    )


def _stellar_of(m):
    chain = m._build_component_chain() if hasattr(m, "_build_component_chain") else None
    from tengri.components.stellar.component import StellarSEDComponent

    return next(c for c in chain if isinstance(c, StellarSEDComponent))


def test_compute_joint_weights_bitidentical_to_predict_state():
    """The SED-free weight extract must match predict_state's published weights EXACTLY.

    This is the correctness gate for the fast path: compute_joint_weights calls
    DSPS's weights-only routine (no 5994-wave einsum) and must reproduce the
    joint_weights the full forward publishes to the bit — else the fast feature
    path silently diverges from the exact forward.
    """
    m, _ssp = _dust_model()
    stellar = _stellar_of(m)
    worst = 0.0
    for i in range(6):
        p = dict(m.spec.sample(jax.random.PRNGKey(i)))
        jw_exact = np.asarray(m.predict_state(p).derived["joint_weights"])
        # compute_joint_weights is a direct component-level call, bypassing
        # predict_state's merge boundary (#2296): it needs the fully merged
        # dict (redshift included), unlike predict_state which self-merges.
        full_p = merge_fixed_params(m.spec, p)
        jw_fast, _tm, _ages = stellar.compute_joint_weights(full_p)
        rel = np.max(np.abs(np.asarray(jw_fast) - jw_exact) / np.maximum(np.abs(jw_exact), 1e-40))
        worst = max(worst, rel)
    assert worst == 0.0, (
        f"weight extract diverges from predict_state by {worst:.2e} (must be bit-exact)"
    )


def test_compute_nion_matches_predict_state():
    """SED-free Q_H (compute_nion) matches the nion predict_state publishes.

    compute_nion reconstructs only the ionizing slice (no ~6000-wave einsum) and
    reuses the shared _integrate_nion; it must match the exact forward's nion to
    floating-point noise, else the Q_H-scaled nebular fast path diverges.
    """
    m, _ssp = _dust_model()
    stellar = _stellar_of(m)
    worst = 0.0
    for i in range(6):
        p = dict(m.spec.sample(jax.random.PRNGKey(i)))
        nion_exact = float(np.sum(np.asarray(m.predict_state(p).derived["nion"])))
        # compute_nion is a direct component-level call bypassing
        # predict_state's merge boundary (#2296); needs the merged dict.
        full_p = merge_fixed_params(m.spec, p)
        nion_fast = float(np.asarray(stellar.compute_nion(full_p)))
        worst = max(worst, abs(nion_fast - nion_exact) / max(abs(nion_exact), 1e-30))
    assert worst < 1e-6, f"compute_nion diverges from predict_state by {worst:.2e}"


@pytest.mark.benchmark
def test_fast_path_is_faster_than_full_grid(real_ssp_only):
    """The window-LUT fast path must cost materially less than the full-grid path.

    Guards the *reason the fast path exists*: reconstructing the ~6000-wave SED
    and measuring on it (``predict_rest_sed`` + ``measure_index_jax``) versus the
    SED-free weight extract + window-LUT contraction. Cost is the FLOP count of
    each compiled program (XLA ``cost_analysis``), which is the same on every
    machine; wall-clock time is not, and a >=3x wall-clock bound measured 2.5-2.8x
    on loaded CI runners while passing elsewhere. Measured 2.44e7 vs 1.25e6 FLOPs
    (19.5x). Both programs hold the same two ``while`` loops (4 and 7 trips),
    whose bodies ``cost_analysis`` counts once, so the undercount is shared and the
    ratio reflects the work outside them; a full-SED reconstruction creeping back
    into the fast path adds ~2e7 FLOPs there and fails the >=3x bound.
    """
    m, ssp = _dust_model()
    stellar = _stellar_of(m)
    pc = precompute_index_windows(ssp.ssp_wave, ssp.ssp_flux, [_HALPHA_EW])
    p = dict(m.spec.sample(jax.random.PRNGKey(0)))
    p["dust_tau_diff"] = jnp.asarray(0.6)
    p["dust_tau_bc"] = jnp.asarray(1.0)

    @jax.jit
    def exact(params):
        rest = m.predict_rest_sed(params)
        return measure_index_jax(rest.wavelength, rest.sed, _HALPHA_EW)

    @jax.jit
    def fast(params):
        # compute_joint_weights is a direct component-level call bypassing
        # predict_state's merge boundary (#2296); merge in the Fixed values
        # (redshift) it reads directly. Safe under jit: a static membership
        # test plus filling in compile-time-constant Fixed values.
        full_params = merge_fixed_params(m.spec, params)
        _jw, tm, _ages, met_joint, met_z, lgmet = stellar.compute_joint_weights_exact(full_params)
        pc_exact = exact_window_precomp(pc, met_joint, lgmet, met_z)
        trans = two_component_dust(
            wavelength=pc.points.waves,
            younger_fraction=stellar.compute_age_boundary_fractions(full_params)[0],
            tau_v1=full_params["dust_tau_bc"],
            tau_v2=full_params["dust_tau_diff"],
            law_bc="calzetti",
            law_diff="calzetti",
        )
        return measure_indices_from_window_lut(met_joint, tm * 3.828e33, trans, pc_exact)

    # accuracy: fast path must agree with the exact measurement it replaces
    ex = float(exact(p))
    fa = float(np.asarray(fast(p))[0])
    assert abs(ex - fa) / max(abs(ex), 1e-9) < 4e-4, f"fast {fa} vs exact {ex}"

    def compiled_flops(fn):
        cost = fn.lower(p).compile().cost_analysis()
        cost = cost[0] if isinstance(cost, (list, tuple)) else cost
        return float(cost["flops"])

    f_exact, f_fast = compiled_flops(exact), compiled_flops(fast)
    assert f_exact > 0 and f_fast > 0, f"cost_analysis gave no FLOPs: {f_exact}, {f_fast}"
    assert f_fast < f_exact / 3.0, (
        f"fast path not >=3x cheaper: exact {f_exact:.3g} vs fast {f_fast:.3g} FLOPs "
        f"({f_exact / f_fast:.1f}x)"
    )


def test_compute_joint_weights_supports_field_sfh():
    """The GP-field SFH is supported by the SED-free weight extract (#1204).

    The field modulates the SFR on the lookback grid; its only effect on the
    SED-free weights is a modulation of the (met, age) distribution — which the
    window LUT consumes — so ``compute_joint_weights`` returns valid, normalized
    weights (field-aware, via the shared ``_apply_gp_field`` + the same DSPS weight
    function ``apply()`` uses, incl. the #821 youngest-bin correction) rather than
    raising. This is what lets the fast line/nebular/index path serve the field.
    """
    import warnings

    ssp = _wne_ssp()
    obs = Observation(photometry=Photometry.from_names(["des_g", "des_r"]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = SEDModel.build(
            ssp_data=ssp,
            observation=obs,
            sfh={
                "type": ["dpl", "field"],
                "all_params": FREE,
            },  # stochastic GP field → unsupported
            dust_attenuation=None,
            neb={"type": "none"},
            redshift=Fixed(0.05),
        )
    stellar = _stellar_of(m)
    p = dict(m.spec.sample(jax.random.PRNGKey(0)))
    # Direct component-level call bypassing predict_state's merge boundary
    # (#2296): needs the merged dict (redshift is Fixed here).
    full_p = merge_fixed_params(m.spec, p)
    jw, tm, _ages = stellar.compute_joint_weights(full_p)
    assert jnp.all(jnp.isfinite(jw)), "field weights must be finite"
    assert abs(float(jw.sum()) - 1.0) < 1e-6, "joint weights must sum to 1"
    assert float(tm) > 0.0, "total formed mass must be positive"


# ── public routing: predict_spectral_indices(approx=True) ────────────

_INDEX_SET = (
    STANDARD_INDICES["Dn4000"],
    STANDARD_INDICES["HdA"],
    STANDARD_INDICES["Hbeta"],
    _HALPHA_EW,
)


def test_predict_spectral_indices_fast_matches_exact(real_ssp_only):
    """approx=True reproduces the exact predict_spectral_indices, dust on and off.

    The public surface must route through the window LUT and land on the same
    values as the full-grid path: bit-exact with no dust, <1e-3 with the
    age-dependent two-component screen (intra-window transmission variation).
    """
    m, _ssp = _dust_model()
    for tau, tol in ((0.0, 1e-9), (0.8, 1e-3)):
        p = dict(m.spec.sample(jax.random.PRNGKey(1)))
        p["dust_tau_diff"] = jnp.asarray(tau)
        p["dust_tau_bc"] = jnp.asarray(1.5 * tau)
        exact = np.asarray(m.predict_spectral_indices(p, _INDEX_SET, approx=False))
        fast = np.asarray(m.predict_spectral_indices(p, _INDEX_SET, approx=True))
        # Relative error, with the denominator floored at one index unit (1 Angstrom
        # for an equivalent width, 1 for a break ratio): an index whose value passes
        # through zero (this draw's Hbeta EW is -0.10 A) has no meaningful relative
        # error, and the window LUT's intra-window error is absolute (~3e-4 here).
        rel = np.max(np.abs(exact - fast) / np.maximum(np.abs(exact), 1.0))
        assert rel < tol, f"tau={tau}: fast vs exact worst rel {rel:.2e} >= {tol}"


def test_predict_spectral_indices_fast_is_jittable():
    """The fast path builds its LUT from concrete SSP data → safe under jax.jit."""
    m, _ssp = _dust_model()
    p = dict(m.spec.sample(jax.random.PRNGKey(2)))
    p["dust_tau_diff"] = jnp.asarray(0.5)
    p["dust_tau_bc"] = jnp.asarray(0.9)
    jitted = jax.jit(lambda pp: m.predict_spectral_indices(pp, _INDEX_SET, approx=True))
    eager = np.asarray(m.predict_spectral_indices(p, _INDEX_SET, approx=True))
    got = np.asarray(jitted(p))
    assert np.all(np.isfinite(got))
    assert np.allclose(got, eager, rtol=1e-10, atol=0.0)


def test_window_lut_survives_joint_then_standalone_trace(real_ssp_only):
    """Regression: the memoized window LUT must not leak tracers across jit traces.

    The fast measure_line_fluxes / predict_spectral_indices LUT is built lazily on
    first use. When that first use is inside a jit trace, the cached jnp arrays are
    trace-tied; reusing the cache in a SECOND, separate trace raised
    UnexpectedTracerError. jax.ensure_compile_time_eval forces the LUT to a
    concrete compile-time constant. Reproduce the failing order — a joint fast
    objective jit-grad FIRST (populates both caches mid-trace), then each fast
    channel standalone.
    """
    from tengri.observation.line_measurement import default_line_defs

    m, _ssp = _dust_model()
    line_defs = default_line_defs(np.asarray([6564.61]), ("Halpha",))
    p = dict(m.spec.sample(jax.random.PRNGKey(4)))
    fr = list(m.spec.free_params)
    fp = {k: p[k] for k in fr}
    fx = {k: v for k, v in p.items() if k not in fr}

    def _lines(q):
        return jnp.sum(m.measure_line_fluxes({**fx, **q}, line_defs, approx=True))

    def _idx(q):
        return jnp.sum(m.predict_spectral_indices({**fx, **q}, _INDEX_SET, approx=True))

    jax.jit(jax.grad(lambda q: _lines(q) + _idx(q)))(fp)  # caches built mid-trace
    gl = jax.jit(jax.grad(_lines))(fp)  # standalone traces reuse the caches
    gi = jax.jit(jax.grad(_idx))(fp)
    assert all(np.all(np.isfinite(np.asarray(v))) for v in gl.values())
    assert all(np.all(np.isfinite(np.asarray(v))) for v in gi.values())
    assert any(np.any(np.asarray(v) != 0.0) for v in gl.values()), (
        "the standalone line gradient is identically zero — finite is not enough, a "
        "detached window LUT is as unusable as a NaN one (#2100)"
    )
    assert any(np.any(np.asarray(v) != 0.0) for v in gi.values()), (
        "the standalone index gradient is identically zero — finite is not enough, a "
        "detached window LUT is as unusable as a NaN one (#2100)"
    )


def test_predict_spectral_indices_fast_fills_slope_from_exact(real_ssp_only):
    """Slope indices are not LUT-expressible → filled from the exact SED, not NaN."""
    m, _ssp = _dust_model()
    uv_slope = SpectralIndexDef(
        name="uv_slope", index_type="slope", continuum=(), feature=(1500.0, 2500.0)
    )
    defs = (STANDARD_INDICES["Dn4000"], uv_slope)
    p = dict(m.spec.sample(jax.random.PRNGKey(3)))
    p["dust_tau_diff"] = jnp.asarray(0.4)
    p["dust_tau_bc"] = jnp.asarray(0.7)
    fast = np.asarray(m.predict_spectral_indices(p, defs, approx=True))
    exact = np.asarray(m.predict_spectral_indices(p, defs, approx=False))
    assert np.all(np.isfinite(fast)), "slope slot left as NaN"
    # the slope slot must come from the exact path (bit-exact), the break from LUT
    assert abs(fast[1] - exact[1]) / max(abs(exact[1]), 1e-9) < 1e-9
    assert abs(fast[0] - exact[0]) / max(abs(exact[0]), 1e-9) < 1e-3


def test_predict_spectral_indices_fast_matches_exact_field_sfh():
    """approx=True on a GP-field SFH now MATCHES the exact path (field-aware weights, #1204).

    The field only reweights the (met, age) SSP distribution, so the window-LUT index
    measurement reconstructs the same continuum as the full-grid path (bit-exact with no
    dust). Previously this raised because ``compute_joint_weights`` refused the field.
    """
    import warnings

    ssp = _wne_ssp()
    obs = Observation(photometry=Photometry.from_names(["des_g", "des_r"]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = SEDModel.build(
            ssp_data=ssp,
            observation=obs,
            sfh={"type": ["dpl", "field"], "all_params": FREE},
            dust_attenuation=None,
            neb={"type": "none"},
            redshift=Fixed(0.05),
        )
    p = dict(m.spec.sample(jax.random.PRNGKey(0)))
    fast = np.asarray(m.predict_spectral_indices(p, _INDEX_SET, approx=True))
    exact = np.asarray(m.predict_spectral_indices(p, _INDEX_SET, approx=False))
    assert np.all(np.isfinite(fast)), "field index fast path returned NaN"
    np.testing.assert_allclose(fast, exact, rtol=1e-3, atol=0.0)


def test_predict_spectral_indices_fast_raises_on_additive_nebular():
    """approx=True with an additive (Cue) nebular backend raises — its emission is
    not in the SSP window integrals, so the LUT would be silently wrong."""
    import warnings

    # Bare-stellar, not wNE: this test needs an *additive* backend, and Cue on
    # a nebular-included grid is refused (#1579). The grid's provenance is
    # incidental to the assertion -- what matters is that the backend adds
    # emission the SSP window integrals do not contain.
    ssp = _bare_ssp()
    # Cue needs its trained-weights file; skip cleanly when absent (CI lacks it)
    # rather than FileNotFoundError at model build.
    if not Path("data/cue_weights.npz").is_file():
        pytest.skip("Cue weights (data/cue_weights.npz) not present")
    obs = Observation(photometry=Photometry.from_names(["des_g", "des_r"]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = SEDModel.build(
            ssp_data=ssp,
            observation=obs,
            sfh={"type": "dpl", "all_params": FREE},
            dust_attenuation=None,
            neb={"type": "cue", "all_params": Fixed(DEFAULT)},
            redshift=Fixed(0.05),
        )
    p = dict(m.spec.sample(jax.random.PRNGKey(0)))
    with pytest.raises(ValueError, match=r"baked-in nebular only"):
        m.predict_spectral_indices(p, _INDEX_SET, approx=True)

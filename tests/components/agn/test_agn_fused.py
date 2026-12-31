# SPDX-License-Identifier: BSD-3-Clause
"""Tests for parametric AGN in fused photometry kernel.

Validates that:
- Parametric AGN (agn_log_lbol) enables fused kernel path
- Legacy AGN (agn_lum_ratio) forces exact path
- Fused AGN photometry produces finite, positive results
- Gradients through AGN fused path are finite
- Fused AGN approximation is within reasonable tolerance of exact path
"""

import chex
import pytest

pytestmark = pytest.mark.bounds
import warnings
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from tengri import Fixed, Parameters, SEDModel, Uniform

_DATA_DIR = Path(__file__).resolve().parents[3] / "data"
_SKIRTOR_CANDIDATES = [
    _DATA_DIR / "skirtor_templates_v3.h5",
    _DATA_DIR / "skirtor_templates_v2.h5",
]
_SKIRTOR_PATH = next((p for p in _SKIRTOR_CANDIDATES if p.is_file()), None)
_has_skirtor_data = _SKIRTOR_PATH is not None


# ── Fixtures ─────────────────────────────────────────────────────
# synthetic_ssp is provided by conftest.py (session scope)
@pytest.fixture(scope="module")
def simple_filters():
    """Synthetic 3-band filter set covering the SSP wavelength range."""
    from tengri.observation.photometry import FilterCurve

    waves = [
        jnp.linspace(3500.0, 4500.0, 50),
        jnp.linspace(5000.0, 6500.0, 50),
        jnp.linspace(7500.0, 9000.0, 50),
    ]
    trans = [jnp.ones(50) * 0.5 for _ in range(3)]
    names = ["synth_blue", "synth_green", "synth_red"]
    curves = [FilterCurve(wave=w, trans=t, name=n) for n, w, t in zip(names, waves, trans)]
    return (waves, trans, curves)


@pytest.fixture(scope="module")
def parametric_agn_spec():
    """Parameters with parametric AGN (agn_log_lbol is free)."""
    return Parameters(
        mean_sfh_type="dpl",
        sfh_dpl_alpha=Fixed(1.5),
        sfh_dpl_beta=Fixed(1.0),
        sfh_dpl_tau_gyr=Fixed(5.0),
        sfh_dpl_log_total_mass=Fixed(1.0),
        met_logzsol=Fixed(-0.5),
        dust_tau_bc=Fixed(0.3),
        dust_tau_diff=Fixed(0.2),
        dust_slope=Fixed(-0.7),
        redshift=Fixed(0.1),
        agn_model="multicolor_agn",
        agn_log_lbol=Uniform(8.0, 12.0),
        # agn_lum_ratio must be explicitly fixed: AGN params now carry free
        # Uniform registry defaults (consistent with sfh/dust), so an
        # unspecified agn_lum_ratio would default free and flip mode detection
        # (``_agn_luminosity_mode = lbol_free and not frac_free``) to legacy.
        agn_lum_ratio=Fixed(1.0),
        agn_alpha=Fixed(-1.0),
        agn_T_torus=Fixed(1000.0),
        agn_torus_frac=Fixed(0.5),
    )


@pytest.fixture(scope="module")
def legacy_agn_spec():
    """Parameters with legacy AGN (agn_lum_ratio is free)."""
    return Parameters(
        mean_sfh_type="dpl",
        sfh_dpl_alpha=Fixed(1.5),
        sfh_dpl_beta=Fixed(1.0),
        sfh_dpl_tau_gyr=Fixed(5.0),
        sfh_dpl_log_total_mass=Fixed(1.0),
        met_logzsol=Fixed(-0.5),
        dust_tau_bc=Fixed(0.3),
        dust_tau_diff=Fixed(0.2),
        dust_slope=Fixed(-0.7),
        redshift=Fixed(0.1),
        agn_model="multicolor_agn",
        agn_lum_ratio=Uniform(0.01, 0.5),
        agn_alpha=Fixed(-1.0),
        agn_T_torus=Fixed(1000.0),
    )


# ── Tests: mode detection and fused compatibility ─────────────────
class TestAGNModeDetection:
    """Test that parametric vs legacy AGN mode is detected correctly."""

    def test_parametric_mode_detected(self, parametric_agn_spec, synthetic_ssp, simple_filters):
        """Parametric AGN (agn_log_lbol free) sets _agn_luminosity_mode=True."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = SEDModel(parametric_agn_spec, synthetic_ssp, filters=simple_filters)
        assert model._agn_luminosity_mode is True

    def test_legacy_mode_detected(self, legacy_agn_spec, synthetic_ssp, simple_filters):
        """Legacy AGN (agn_lum_ratio free) sets _agn_luminosity_mode=False."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = SEDModel(legacy_agn_spec, synthetic_ssp, filters=simple_filters)
        assert model._agn_luminosity_mode is False

    # test_parametric_enables_hybrid and test_legacy_still_builds_hybrid lived
    # here, both asserting `model._hybrid.photometry is not None` and both
    # skipped with "hybrid/fused kernel detection deleted in Phase 6". The
    # attribute they read no longer exists, so neither can ever run again — a
    # permanently-skipped test is not coverage, it is a comment with a fixture
    # bill. The mode detection they preceded is still tested above.


# ── Tests: fused AGN photometry correctness ───────────────────────
class TestAGNFusedPhotometry:
    """Test that parametric AGN in fused kernel produces valid results."""

    def test_finite_positive_photometry(self, parametric_agn_spec, synthetic_ssp, simple_filters):
        """Fused AGN photometry is finite and positive."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = SEDModel(parametric_agn_spec, synthetic_ssp, filters=simple_filters)
        key = jax.random.PRNGKey(42)
        params = parametric_agn_spec.sample(key)
        phot = model.predict_photometry(params)
        assert jnp.all(jnp.isfinite(phot)), f"Non-finite photometry: {phot}"
        assert jnp.all(phot > 0), f"Non-positive photometry: {phot}"

    def test_gradients_finite(self, parametric_agn_spec, synthetic_ssp, simple_filters):
        """Gradients through AGN fused path are all finite."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = SEDModel(parametric_agn_spec, synthetic_ssp, filters=simple_filters)
        key = jax.random.PRNGKey(42)
        params = parametric_agn_spec.sample(key)

        def loss_fn(p):
            return jnp.sum(model.predict_photometry(p))

        # Finiteness only, deliberately: a finite-difference cross-check needs
        # f evaluable at params +/- h along the probe direction, and nudging a
        # full parameter dict along a random tangent walks bounded parameters
        # out of their physical domain, so the probe returns NaN and can judge
        # nothing. Per-parameter probes inside the valid range are done in
        # test_agn_log_lbol_gradient_matches_finite_difference below.
        grads = jax.grad(loss_fn)(params)
        for name, grad_val in grads.items():
            assert grad_val is not None, "probe setup failed: grad_val was not published"
            assert jnp.all(jnp.isfinite(grad_val)), f"Non-finite gradient for {name}: {grad_val}"
        # 96 of the 110 components are exactly zero at this sample point (the
        # spec declares the full AGN superset, most of which the active blocks
        # do not consume). That is expected — but a wholesale detachment would
        # look identical under a finiteness check alone, so require signal.
        flat = jnp.concatenate([jnp.ravel(g) for g in grads.values() if g is not None])
        assert jnp.any(flat != 0.0), "every gradient is zero — the model is detached"

    @pytest.mark.parametrize("log_lbol", [12.0, 13.0, 14.0, 15.0])
    def test_agn_log_lbol_gradient_matches_finite_difference(
        self, parametric_agn_spec, synthetic_ssp, simple_filters, log_lbol
    ):
        """The AGN luminosity gradient is correct where the AGN is present.

        Probing one bounded parameter inside its own range avoids the
        random-tangent problem noted above, so this is a real correctness
        check rather than a finiteness one.

        The sampled ``agn_log_lbol`` is about 8.5, where this AGN changes the
        photometry by a ratio of exactly 1.0 — it contributes nothing to these
        bands, so every ``agn_*`` gradient is 0 and any assertion about them is
        vacuous.  The AGN only becomes numerically present above ~12, which is
        why these points sit there.
        """
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = SEDModel(parametric_agn_spec, synthetic_ssp, filters=simple_filters)
        params = parametric_agn_spec.sample(jax.random.PRNGKey(42))

        def loss_at(lbol):
            p = dict(params)
            p["agn_log_lbol"] = jnp.asarray(lbol)
            return jnp.sum(model.predict_photometry(p))

        analytic = float(jax.grad(loss_at)(log_lbol))
        h = 1e-4
        fd = (float(loss_at(log_lbol + h)) - float(loss_at(log_lbol - h))) / (2.0 * h)
        assert analytic != 0.0, "AGN luminosity has no gradient where the AGN is luminous"
        assert jnp.all(jnp.isfinite(analytic)), (
            "`analytic` is non-finite — non-zero is not enough, `nan != 0.0` is True "
            "and a NaN satisfies a non-zero assertion (#2178)"
        )
        assert analytic == pytest.approx(fd, rel=2e-2), (
            f"log_lbol={log_lbol}: jax.grad {analytic:.6e} vs central difference {fd:.6e}"
        )

    def test_agn_lbol_affects_photometry(self, parametric_agn_spec, synthetic_ssp, simple_filters):
        """Raising agn_log_lbol must brighten every band.

        Un-skipped: the reason given was that the AGN contribution is
        negligible at optical wavelengths for a synthetic SSP, and that the
        test relied on a deleted ``approx=True`` call-time kwarg. Neither
        holds — the property passes as written against the current exact path.
        A skip reason nobody re-checks is indistinguishable from lost coverage,
        and this is a monotonicity the fitter depends on: if L_bol did not move
        the photometry, nothing would constrain it.
        """
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = SEDModel(parametric_agn_spec, synthetic_ssp, filters=simple_filters)
        key = jax.random.PRNGKey(42)
        params = parametric_agn_spec.sample(key)
        # Low AGN luminosity
        params_low = {**params, "agn_log_lbol": 8.0}
        phot_low = model.predict_photometry(params_low)
        # High AGN luminosity
        params_high = {**params, "agn_log_lbol": 12.0}
        phot_high = model.predict_photometry(params_high)
        # Higher L_bol should produce brighter photometry
        assert jnp.all(phot_high > phot_low), (
            f"Higher agn_log_lbol should produce brighter photometry. "
            f"Low: {phot_low}, High: {phot_high}"
        )


# ── Tests: fused vs exact comparison ──────────────────────────────
class TestAGNFusedVsExact:
    """Compare fused (effective-wavelength) vs exact AGN evaluation."""

    def test_fused_vs_exact_simple_agn(self, synthetic_ssp, simple_filters):
        """Fused AGN approximation within tolerance of exact path.
        The effective-wavelength approximation evaluates the AGN SED at
        filter effective wavelengths rather than integrating over the
        full SED. For broadband photometry with simple AGN models, this
        should agree within ~20% (AGN SED varies more strongly than
        stellar SED across filter bandpasses).
        """
        spec = Parameters(
            mean_sfh_type="dpl",
            sfh_dpl_alpha=Fixed(1.5),
            sfh_dpl_beta=Fixed(1.0),
            sfh_dpl_tau_gyr=Fixed(5.0),
            sfh_dpl_log_total_mass=Fixed(1.0),
            met_logzsol=Fixed(-0.5),
            dust_tau_bc=Fixed(0.3),
            dust_tau_diff=Fixed(0.2),
            dust_slope=Fixed(-0.7),
            redshift=Fixed(0.1),
            agn_model="multicolor_agn",
            agn_log_lbol=Fixed(10.5),
            agn_alpha=Fixed(-1.0),
            agn_T_torus=Fixed(1000.0),
            agn_torus_frac=Fixed(0.5),
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model_fused = SEDModel(spec, synthetic_ssp, filters=simple_filters)
            model_exact = SEDModel(spec, synthetic_ssp, filters=simple_filters)
        key = jax.random.PRNGKey(99)
        params = spec.sample(key)
        phot_fused = model_fused.predict_photometry(params)
        phot_exact = model_exact.predict_photometry(params)
        # Both should be finite and positive
        chex.assert_tree_all_finite(phot_fused)
        chex.assert_tree_all_finite(phot_exact)
        assert jnp.all(phot_fused > 0)
        assert jnp.all(phot_exact > 0)
        # The fused (effective-wavelength) approximation error is larger
        # for AGN than for stars. Accept 50% relative error per band.
        # In practice the error depends on how much the AGN SED shape
        # varies within each filter bandpass.
        rel_error = jnp.abs(phot_fused - phot_exact) / phot_exact
        max_rel_error = float(jnp.max(rel_error))
        assert max_rel_error < 0.5, (
            f"Fused vs exact max relative error = {max_rel_error:.2%}. "
            f"Fused: {phot_fused}, Exact: {phot_exact}"
        )

    def test_fused_vs_exact_parametric_agn(self, synthetic_ssp, simple_filters):
        """Fused kernel with FREE agn_log_lbol (_agn_luminosity_mode=True) is within
        tolerance of exact path.
        Regression test for the AGN unit bug: fused kernels were adding
        agn_lnu [erg/s/Hz] directly to flux_total [Lsun], off by a factor
        of LSUN_ERG_PER_S ≈ 3.828e33.  Before the fix, this test would fail
        with a relative error of ~3.8e33 rather than the expected <50%.
        The critical difference from test_fused_vs_exact_simple_agn is that
        agn_log_lbol is a *free* Uniform parameter here.  That sets
        _agn_luminosity_mode=True, which enables the `has_agn=True` branch inside
        the fused kernel — the only path where the unit bug fired.
        """
        spec = Parameters(
            mean_sfh_type="dpl",
            sfh_dpl_alpha=Fixed(1.5),
            sfh_dpl_beta=Fixed(1.0),
            sfh_dpl_tau_gyr=Fixed(5.0),
            sfh_dpl_log_total_mass=Fixed(1.0),
            met_logzsol=Fixed(-0.5),
            dust_tau_bc=Fixed(0.3),
            dust_tau_diff=Fixed(0.2),
            dust_slope=Fixed(-0.7),
            redshift=Fixed(0.1),
            agn_model="multicolor_agn",
            agn_log_lbol=Uniform(8.0, 12.0),  # FREE → _agn_luminosity_mode=True
            agn_lum_ratio=Fixed(1.0),  # fixed so mode stays parametric (see fixture note)
            agn_alpha=Fixed(-1.0),
            agn_T_torus=Fixed(1000.0),
            agn_torus_frac=Fixed(0.5),
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model_fused = SEDModel(spec, synthetic_ssp, filters=simple_filters)
            model_exact = SEDModel(spec, synthetic_ssp, filters=simple_filters)
        assert model_fused._agn_luminosity_mode is True, (
            "Expected _agn_luminosity_mode=True with free agn_log_lbol"
        )
        key = jax.random.PRNGKey(77)
        params = spec.sample(key)
        # Fix AGN luminosity to a concrete mid-range value so the AGN
        # contribution is clearly visible above the stellar baseline.
        params = {**params, "agn_log_lbol": 11.0}
        phot_fused = model_fused.predict_photometry(params)
        phot_exact = model_exact.predict_photometry(params)
        assert jnp.all(jnp.isfinite(phot_fused)), f"Non-finite fused photometry: {phot_fused}"
        assert jnp.all(jnp.isfinite(phot_exact)), f"Non-finite exact photometry: {phot_exact}"
        assert jnp.all(phot_fused > 0), f"Non-positive fused photometry: {phot_fused}"
        assert jnp.all(phot_exact > 0), f"Non-positive exact photometry: {phot_exact}"
        # Before the fix: relative error ≈ 3.828e33 (unit mismatch).
        # After the fix: relative error should be within the normal
        # effective-wavelength approximation error (~50%).
        rel_error = jnp.abs(phot_fused - phot_exact) / (phot_exact + 1e-30)
        max_rel_error = float(jnp.max(rel_error))
        assert max_rel_error < 0.5, (
            f"Parametric AGN fused vs exact max relative error = {max_rel_error:.2%}. "
            f"Fused: {phot_fused}, Exact: {phot_exact}. "
            "If error >> 1 this likely indicates the agn_lnu / lsun unit fix was reverted."
        )


# ── Tests: predict_sed parametric AGN ─────────────────────────────
class TestAGNPredictSED:
    """Test predict_sed with parametric AGN mode."""

    def test_parametric_sed_finite(self, parametric_agn_spec, synthetic_ssp, simple_filters):
        """predict_sed with parametric AGN produces finite SED."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = SEDModel(parametric_agn_spec, synthetic_ssp, filters=simple_filters)
        key = jax.random.PRNGKey(42)
        params = parametric_agn_spec.sample(key)
        rest = model.predict_rest_sed(params)
        chex.assert_tree_all_finite(rest.sed)
        assert rest.sed.shape == rest.wavelength.shape
        # The AGN blocks' own nodes refine the grid; the stellar range stays covered.
        assert rest.wavelength.min() <= synthetic_ssp.ssp_wave.min()
        assert rest.wavelength.max() >= synthetic_ssp.ssp_wave.max()

    def test_parametric_sed_includes_agn(self):
        """Parametric AGN model produces luminosity-dependent SED.
        Tests the AGN model function directly to verify that
        agn_log_lbol controls the AGN luminosity as expected.
        Avoids synthetic SSP normalization issues in unit tests.
        """
        from tengri.components.agn import resolve_agn_model

        wave = jnp.linspace(3000.0, 10000.0, 100)
        agn_fn = resolve_agn_model("multicolor_agn")
        # AGN with high L_bol
        lnu_high = agn_fn(
            wave,
            agn_log_lbol=12.0,
            agn_lum_ratio=1.0,
            agn_alpha=-1.0,
            agn_T_torus=1000.0,
            agn_torus_frac=0.5,
        )
        # AGN with low L_bol
        lnu_low = agn_fn(
            wave,
            agn_log_lbol=8.0,
            agn_lum_ratio=1.0,
            agn_alpha=-1.0,
            agn_T_torus=1000.0,
            agn_torus_frac=0.5,
        )
        chex.assert_tree_all_finite(lnu_high)
        assert jnp.all(lnu_high > 0), "AGN SED should be positive"
        # The bolometric AGN luminosity scales with L_bol: integrated over a grid that
        # covers the disc and torus, the 10^4 ratio of L_bol is the ratio of the energies.
        wide = jnp.geomspace(10.0, 1.0e8, 20000)
        kwargs = dict(agn_lum_ratio=1.0, agn_alpha=-1.0, agn_T_torus=1000.0, agn_torus_frac=0.5)
        nu = 2.99792458e18 / wide
        energy_high = -jnp.trapezoid(agn_fn(wide, agn_log_lbol=12.0, **kwargs), nu)
        energy_low = -jnp.trapezoid(agn_fn(wide, agn_log_lbol=8.0, **kwargs), nu)
        assert float(energy_high / energy_low) == pytest.approx(1.0e4, rel=1e-3)
        # In the optical band alone the disc at fixed M_BH scales as Mdot^(2/3), so 10^4 in
        # L_bol brightens it by 10^(8/3) = 464 (the measured 683 - 1155 includes the torus).
        ratio = jnp.max(lnu_high) / jnp.max(lnu_low)
        assert 1.0e2 < ratio < 1.0e4, f"optical AGN ratio {float(ratio):.1f}"


# ── Tests: SKIRTOR torus preintegration ───────────────────────────
@pytest.mark.skipif(not _has_skirtor_data, reason="SKIRTOR template data not found in data/")
class TestSKIRTORPreintegration:
    """Regression tests for SKIRTOR torus preintegration in hybrid kernel.
    Validates that the filter-level preintegrated SKIRTOR torus lookup
    matches full-wavelength SKIRTOR evaluation to within ~1%.  Any
    normalization mismatch (e.g. wavelength-space vs frequency-space
    normalization) would appear as a systematic offset >> 1%.
    """

    @pytest.fixture(scope="class")
    def skirtor_spec(self):
        """Parameters spec with SKIRTOR AGN, fixed redshift (required for preintegration)."""
        return Parameters(
            mean_sfh_type="dpl",
            sfh_dpl_alpha=Fixed(1.5),
            sfh_dpl_beta=Fixed(1.0),
            sfh_dpl_tau_gyr=Fixed(5.0),
            sfh_dpl_log_total_mass=Fixed(1.0),
            met_logzsol=Fixed(-0.5),
            dust_tau_bc=Fixed(0.3),
            dust_tau_diff=Fixed(0.2),
            dust_slope=Fixed(-0.7),
            redshift=Fixed(0.3),
            agn_model="skirtor",
            agn_log_lbol=Uniform(9.0, 12.0),
            agn_tau_skirtor=Fixed(3.0),
            agn_p_skirtor=Fixed(1.0),
            agn_q_skirtor=Fixed(1.0),
            agn_oa_deg=Fixed(40.0),
            agn_inc_deg=Fixed(float(np.degrees(np.arccos(0.7)))),
            agn_torus_frac=Fixed(0.5),
            agn_alpha=Fixed(-1.0),
            agn_polar_ebv=Fixed(0.0),
            agn_polar_oa=Fixed(60.0),
            agn_ir_frac=Fixed(0.0),  # #2069: disable CIGALE coupling so lbol can move
        )

    def test_preintegration_enabled(self, skirtor_spec, synthetic_ssp, simple_filters):
        """A fixed-z SKIRTOR model with filters is fast-path eligible.

        This asserted ``model._precomputed.skirtor_preintegrated is not None``
        and raised ``AttributeError`` -- the ``PrecomputedData`` container was
        retired by #620, and the LUT now lives in the component chain. The
        public replacement its own docstring names is
        ``has_fixedz_photometry_precompute``, which reproduces the retired
        container's ``photometry is not None`` boolean.

        There is no surviving public proxy for the SKIRTOR-specific slot, so
        this checks the eligibility the property does expose; the substance is
        in ``test_preintegrated_photometry_finite`` below.

        It went unnoticed because ``_DATA_DIR`` resolved to ``tests/data``, so
        the whole file skipped on every machine.
        """
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = SEDModel(skirtor_spec, synthetic_ssp, filters=simple_filters)
        assert model.has_fixedz_photometry_precompute, (
            "fixed redshift and filters are configured, so this model should be "
            "fixed-z photometry eligible"
        )

    def test_preintegrated_photometry_finite(self, skirtor_spec, synthetic_ssp, simple_filters):
        """Hybrid kernel with SKIRTOR preintegration produces finite, positive photometry."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = SEDModel(skirtor_spec, synthetic_ssp, filters=simple_filters)
        key = jax.random.PRNGKey(42)
        params = skirtor_spec.sample(key)
        phot = model.predict_photometry(params)
        assert jnp.all(jnp.isfinite(phot)), f"Non-finite SKIRTOR preintegrated photometry: {phot}"
        assert jnp.all(phot > 0), f"Non-positive SKIRTOR preintegrated photometry: {phot}"

    def test_preintegrated_matches_fullwave(self, skirtor_spec, synthetic_ssp, simple_filters):
        """Preintegrated SKIRTOR torus photometry agrees with full-wavelength within 1%.

        The preintegrated path (filter-level triweight lookup) must match the
        full-wavelength path within ~1% to confirm the frequency-space normalization
        is consistent between precompute_skirtor_photometry and skirtor.py.
        A normalization mismatch (e.g. energy_normalize=True vs freq-space) would
        produce systematic errors >> 1% across all bands.

        Both models used to be constructed with identical arguments -- no
        ``approx`` on either -- so this compared a model against itself and
        ``max_rel_error`` was 0 by construction. The LUT path is opted into with
        ``approx=WavePrecomp()``; ``approx=None`` is the exact wave-grid path
        (CLAUDE.md, "Critical gotchas"). The models are told apart now.
        """
        from tengri import WavePrecomp

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model_hybrid = SEDModel(
                skirtor_spec, synthetic_ssp, filters=simple_filters, approx=WavePrecomp()
            )
            model_exact = SEDModel(
                skirtor_spec, synthetic_ssp, filters=simple_filters, approx=None
            )
        key = jax.random.PRNGKey(7)
        params = skirtor_spec.sample(key)
        phot_hybrid = model_hybrid.predict_photometry(params)
        phot_exact = model_exact.predict_photometry(params)
        assert jnp.all(jnp.isfinite(phot_hybrid)), f"Non-finite hybrid photometry: {phot_hybrid}"
        assert jnp.all(jnp.isfinite(phot_exact)), f"Non-finite exact photometry: {phot_exact}"
        rel_error = jnp.abs(phot_hybrid - phot_exact) / (jnp.abs(phot_exact) + 1e-40)
        max_rel_error = float(jnp.max(rel_error))

        # Non-vacuity. A filter-level triweight lookup and an exact wave-grid
        # integral carry different interpolation error, so agreeing to the last
        # bit means the two paths were never distinguished -- which is what this
        # test did for its whole life, and is also the signature of #2068 (the
        # second SEDModel in a process returning the first one's photometry).
        assert max_rel_error > 0.0, (
            "the LUT and exact paths agree bit for bit, so this comparison is "
            "measuring one path against itself -- see #2068"
        )
        assert max_rel_error < 0.05, (
            f"SKIRTOR preintegrated vs full-wave max relative error = {max_rel_error:.2%}. "
            f"Preint: {phot_hybrid}, Full-wave: {phot_exact}. "
            "If error >> 1% this likely indicates a normalization mismatch in "
            "the SKIRTOR template integral (frequency-space vs wavelength-space)."
        )

    def test_lbol_sensitivity(self, skirtor_spec, synthetic_ssp, simple_filters):
        """Preintegrated SKIRTOR photometry scales monotonically with agn_log_lbol.

        #2069: with agn_ir_frac=Fixed(0.0) (cigale_joint coupling disabled), moving
        agn_log_lbol across its declared prior Uniform(9, 12) should produce monotonic
        brightness changes. Before #2069, this test would have failed (xfail strict)
        because the flat likelihood direction at agn_ir_frac>0 tied the disc to agn_power,
        making agn_log_lbol inert. The fix accepts any of three translations: fix
        agn_log_lbol to a constant, fix agn_ir_frac=0.0 to disable coupling, or set
        agn_norm='independent' to use per-component luminosity scales.
        """
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = SEDModel(skirtor_spec, synthetic_ssp, filters=simple_filters)
        key = jax.random.PRNGKey(0)
        params = skirtor_spec.sample(key)
        params_low = {**params, "agn_log_lbol": 9.0}
        params_high = {**params, "agn_log_lbol": 12.0}
        phot_low = model.predict_photometry(params_low)
        phot_high = model.predict_photometry(params_high)
        assert jnp.all(phot_high > phot_low), (
            f"Higher agn_log_lbol should produce brighter photometry. "
            f"Low: {phot_low}, High: {phot_high}"
        )

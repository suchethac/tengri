# SPDX-License-Identifier: BSD-3-Clause
"""Tests for non-parametric SFH models (continuity + Dirichlet).

Tests cover:
- Continuity: flat SFH from zero ratios, rising/declining from positive/negative ratios,
  mass conservation, custom bin edges, prior logp, JIT/gradient compatibility.
- Dirichlet: roughly equal mass fractions from z=0.5, mass conservation, stick-breaking
  correctness, JIT compatibility.
- Registry integration: both models resolve via resolve_sfh().
"""

import chex
import jax
import jax.numpy as jnp
import pytest


def fd_grad(f, x: float, eps: float = 1e-4) -> float:
    """Central finite-difference gradient. O(eps^2) accurate."""
    return float((f(x + eps) - f(x - eps)) / (2.0 * eps))


from tengri.components.stellar.sfh.nonparametric import (
    DEFAULT_BIN_EDGES_GYR,
    _stick_breaking,
    continuity,
    continuity_prior_logp,
    dirichlet,
    make_agebins_from_zred,
)
from tengri.components.stellar.sfh.registry import SFH_REGISTRY, resolve_sfh
from tests._bounds import assert_non_negative

pytestmark = pytest.mark.bounds

# ── Helpers ───────────────────────────────────────────────────────

AGE_YR = jnp.linspace(1e7, 13.5e9, 200)


# ── Continuity SFH tests ──────────────────────────────────────────


class TestContinuitySFH:
    """Tests for the continuity prior SFH (Leja+2019)."""

    def test_flat_sfh_from_zero_ratios(self):
        """All ratios = 0 should give approximately constant SFR."""
        kwargs = {f"ratio_{i}": 0.0 for i in range(6)}
        sfr = continuity(AGE_YR, log_total_mass=10.0, **kwargs)

        # SFR should be roughly constant (within interpolation artifacts)
        chex.assert_equal_shape([sfr, AGE_YR])
        relative_spread = (jnp.max(sfr) - jnp.min(sfr)) / jnp.mean(sfr)
        assert relative_spread < 0.15, f"Flat SFH spread too large: {relative_spread:.3f}"

    def test_positive_ratio_rising_sfh(self):
        """Positive ratios mean younger bins have higher SFR."""
        kwargs = {f"ratio_{i}": 0.5 for i in range(6)}
        sfr = continuity(AGE_YR, log_total_mass=10.0, **kwargs)

        # SFR at young ages should be higher than at old ages
        young_sfr = jnp.mean(sfr[:20])
        old_sfr = jnp.mean(sfr[-20:])
        assert young_sfr > old_sfr, "Rising SFH: young SFR should exceed old SFR"

    def test_negative_ratio_declining_sfh(self):
        """Negative ratios mean younger bins have lower SFR (declining)."""
        kwargs = {f"ratio_{i}": -0.5 for i in range(6)}
        sfr = continuity(AGE_YR, log_total_mass=10.0, **kwargs)

        young_sfr = jnp.mean(sfr[:20])
        old_sfr = jnp.mean(sfr[-20:])
        assert old_sfr > young_sfr, "Declining SFH: old SFR should exceed young SFR"

    def test_non_negative(self):
        """SFR must always be non-negative."""
        kwargs = {f"ratio_{i}": -2.0 for i in range(6)}
        sfr = continuity(AGE_YR, log_total_mass=10.0, **kwargs)
        assert_non_negative(sfr, name="sfr")

    def test_jit_parity_vs_eager(self):
        """JIT output matches eager evaluation (JAX correctness)."""
        kwargs = {f"ratio_{i}": 0.0 for i in range(6)}
        sfr_eager = continuity(AGE_YR, log_total_mass=10.0, **kwargs)
        sfr_jit = jax.jit(continuity)(AGE_YR, log_total_mass=10.0, **kwargs)
        chex.assert_trees_all_close(sfr_eager, sfr_jit, rtol=1e-6)


class TestContinuityPrior:
    """Tests for the Student-t smoothness prior."""

    def test_flat_sfh_maximum_logp(self):
        """Zero ratios should give maximum (least penalized) prior logp."""
        logp_flat = continuity_prior_logp(jnp.zeros(6))
        logp_jumpy = continuity_prior_logp(jnp.ones(6))
        assert logp_flat > logp_jumpy

    def test_negative_for_jumpy(self):
        """Large jumps should produce strongly negative logp."""
        logp = continuity_prior_logp(jnp.array([2.0, -2.0, 1.5, -1.0, 0.5, -0.5]))
        assert logp < -10.0

    def test_symmetric(self):
        """Prior should be symmetric: logp(+r) == logp(-r)."""
        r = jnp.array([0.5, -0.3, 0.8, 0.1, -0.2, 0.4])
        logp_pos = continuity_prior_logp(r)
        logp_neg = continuity_prior_logp(-r)
        assert jnp.allclose(logp_pos, logp_neg, atol=1e-10)

    def test_custom_scale(self):
        """Wider scale should give higher logp for same ratios."""
        r = jnp.ones(6) * 0.5
        logp_narrow = continuity_prior_logp(r, scale=0.1)
        logp_wide = continuity_prior_logp(r, scale=1.0)
        assert logp_wide > logp_narrow


# ── Dirichlet SFH tests ───────────────────────────────────────────


class TestDirichletSFH:
    """Tests for the Dirichlet prior SFH (Leja+2017)."""

    def test_equal_z_gives_roughly_equal_fractions(self):
        """Latents chosen for equal SFR fractions give a flat SFH.

        ``dirichlet`` stick-breaks the *SFR* fractions (Leja+2017) after
        mapping each Uniform(0, 1) latent u_k through the Beta(1, 6-k)
        quantile v_k = 1 - (1 - u_k)**(1/(6-k)). Equal SFR fractions of 1/7
        need v_k = 1/(7-k), i.e. u_k = 1 - (1 - 1/(7-k))**(6-k). Equal SFR
        fractions mean a constant SFR, so the step function is flat.
        """
        equal_z = [1.0 - (1.0 - 1.0 / (7 - k)) ** (6 - k) for k in range(6)]
        kwargs = {f"z_frac_{i}": equal_z[i] for i in range(6)}
        sfr = dirichlet(AGE_YR, log_total_mass=10.0, **kwargs)

        chex.assert_equal_shape([sfr, AGE_YR])
        assert_non_negative(sfr, name="sfr")

        # Equal SFR fractions => the same SFR in every bin, whatever the widths.
        inside = float(DEFAULT_BIN_EDGES_GYR[-1]) * 1e9 >= AGE_YR
        sfr_in = sfr[inside]
        sfr_range = jnp.max(sfr_in) / jnp.maximum(jnp.min(sfr_in), 1e-30)
        assert sfr_range < 1.0 + 1e-6, f"SFH is not flat for equal-SFR-fraction z: {sfr_range:.6f}"

    def test_stick_breaking_all_positive(self):
        """All mass fractions must be positive."""
        z = jnp.array([0.1, 0.9, 0.5, 0.5, 0.1, 0.9])
        fracs = _stick_breaking(z)
        assert jnp.all(fracs > 0)

    def test_stick_breaking_first_element(self):
        """First fraction should equal z_0."""
        z = jnp.array([0.3, 0.5, 0.7, 0.2, 0.8, 0.4])
        fracs = _stick_breaking(z)
        assert jnp.allclose(fracs[0], 0.3, atol=1e-10)

    def test_stick_breaking_last_element(self):
        """Last fraction = product of (1 - z_j)."""
        z = jnp.array([0.3, 0.5, 0.7, 0.2, 0.8, 0.4])
        fracs = _stick_breaking(z)
        expected_last = jnp.prod(1.0 - z)
        assert jnp.allclose(fracs[-1], expected_last, atol=1e-10)

    def test_non_negative(self):
        """SFR must always be non-negative."""
        kwargs = {f"z_frac_{i}": 0.01 for i in range(6)}
        sfr = dirichlet(AGE_YR, log_total_mass=10.0, **kwargs)
        assert_non_negative(sfr, name="sfr")

    def test_jit_parity_vs_eager(self):
        """JIT output matches eager evaluation (JAX correctness)."""
        kwargs = {f"z_frac_{i}": 0.5 for i in range(6)}
        sfr_eager = dirichlet(AGE_YR, log_total_mass=10.0, **kwargs)
        sfr_jit = jax.jit(dirichlet)(AGE_YR, log_total_mass=10.0, **kwargs)
        chex.assert_trees_all_close(sfr_eager, sfr_jit, rtol=1e-6)


# ── Registry integration tests ────────────────────────────────────


class TestRegistryIntegration:
    """Tests that continuity and dirichlet are properly registered."""

    def test_continuity_in_registry(self):
        """Continuity model should be in the SFH registry."""
        assert "continuity" in SFH_REGISTRY

    def test_dirichlet_in_registry(self):
        """Dirichlet model should be in the SFH registry."""
        assert "dirichlet" in SFH_REGISTRY

    def test_resolve_continuity(self):
        """resolve_sfh('continuity') should return valid fn + params."""
        fn, params, _param_map, _settings = resolve_sfh("continuity")
        assert callable(fn)
        assert "sfh_cont_log_total_mass" in params
        assert "sfh_cont_ratio_0" in params
        assert "sfh_cont_ratio_5" in params
        assert len([k for k in params if k.startswith("sfh_cont_ratio_")]) == 6

    def test_resolve_dirichlet(self):
        """resolve_sfh('dirichlet') should return valid fn + params."""
        fn, params, _param_map, _settings = resolve_sfh("dirichlet")
        assert callable(fn)
        assert "sfh_dir_log_total_mass" in params
        assert "sfh_dir_z_0" in params
        assert "sfh_dir_z_5" in params
        assert len([k for k in params if k.startswith("sfh_dir_z_")]) == 6

    def test_continuity_composition_type(self):
        """Continuity should be additive composition type."""
        assert SFH_REGISTRY["continuity"].composition_type == "additive"

    def test_dirichlet_composition_type(self):
        """Dirichlet should be additive composition type."""
        assert SFH_REGISTRY["dirichlet"].composition_type == "additive"

    def test_continuity_with_field(self):
        """Continuity + field composition should resolve without error."""
        _fn, params, _param_map, _settings = resolve_sfh(["continuity", "field"])
        assert "sfh_cont_ratio_0" in params
        assert "sfh_field_psd_sigma" in params


class TestRegistryBinEdges:
    """Tests for resolve_sfh bin_edges_gyr argument."""

    def test_custom_edges_passed_through(self):
        from tengri.components.stellar.sfh.nonparametric import make_agebins_from_zred

        edges = make_agebins_from_zred(2.0, n_bins=7)
        fn, params, _, _ = resolve_sfh("continuity", bin_edges_gyr=edges)
        age_yr = jnp.linspace(1e6, 3.3e9, 100)
        kwargs = {v[0]: 0.0 for v in params.values() if v[0] != "log_total_mass"}
        sfr = fn(age_yr, log_total_mass=10.0, **kwargs)
        chex.assert_tree_all_finite(sfr)
        assert jnp.any(sfr > 0)

    def test_dirichlet_custom_edges(self):

        edges = make_agebins_from_zred(3.0, n_bins=7)
        fn, _, param_map, _ = resolve_sfh("dirichlet", bin_edges_gyr=edges)
        age_yr = jnp.linspace(1e6, 2.0e9, 100)
        # param_map: {public_name: (internal_name, scale, offset)}
        kwargs = {v[0]: 0.5 for v in param_map.values() if v[0] != "log_total_mass"}
        sfr = fn(age_yr, log_total_mass=10.0, **kwargs)
        chex.assert_tree_all_finite(sfr)

    def test_none_uses_default_edges(self):
        fn, params, _, _ = resolve_sfh("continuity", bin_edges_gyr=None)
        age_yr = jnp.linspace(1e6, 13.7e9, 100)
        kwargs = {v[0]: 0.0 for v in params.values() if v[0] != "log_total_mass"}
        sfr = fn(age_yr, log_total_mass=10.0, **kwargs)
        chex.assert_tree_all_finite(sfr)


# ``TestContinuityFlexSFH`` used to live here as well. It duplicated the class
# in tests/components/sfh/test_continuity_flex.py — same bodies, same literals —
# while omitting four of its tests (mass conservation, flat SFH from zero
# ratios, n_flex_ratios=0, custom anchor edges). continuity_flex is not a
# dense-basis model, so the canonical file is the only home; the one test that
# existed only here (test_prior_logp_zero_ratios) moved there with it.


# ── Singletons ────────────────────────────────────────────────────


def test_default_7_bins():
    """Default configuration uses 7 bins (8 edges)."""
    from tengri.components.stellar.sfh.nonparametric import DEFAULT_BIN_EDGES_GYR, DEFAULT_N_BINS

    assert DEFAULT_N_BINS == 7
    assert len(DEFAULT_BIN_EDGES_GYR) == 8


def test_resolved_fn_callable():
    """The composed function from resolve_sfh should be callable."""
    fn, _params, _param_map, _settings = resolve_sfh("continuity")

    # Build internal kwargs
    internal_kw = {
        "log_total_mass": 10.0,
    }
    for i in range(6):
        internal_kw[f"ratio_{i}"] = 0.0

    sfr = fn(AGE_YR, **internal_kw)
    chex.assert_equal_shape([sfr, AGE_YR])
    chex.assert_tree_all_finite(sfr)

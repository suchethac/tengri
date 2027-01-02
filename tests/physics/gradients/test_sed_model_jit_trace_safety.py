# SPDX-License-Identifier: BSD-3-Clause
"""Tests verifying SEDModel JIT trace safety for HDF5 grid loaders.

Caches @functools.cache decorators on HDF5 loaders can leak JAX tracers into
downstream code if first called inside a jax.jit trace. This module verifies
that:

1. Grid caches are warmed at SEDModel construction (outside JIT context)
2. Cached grids return concrete arrays, not JAX tracers
3. Multiple SEDModels can be built and JIT-traced without tracer leaks
"""

from __future__ import annotations

import chex
import jax
import jax.numpy as jnp
import numpy as np
import pytest

pytestmark = pytest.mark.gradient

from tests._data_skip import DATA_DIR as _DATA  # root computed once; see #1431

_MAPPINGS_H5 = _DATA / "mappings_templates.h5"
_CAT3D_H5 = _DATA / "cat3d_wind_torus_grid.h5"

# Skip markers for missing optional grids
_SKIP_NO_MAPPINGS = pytest.mark.skipif(
    not _MAPPINGS_H5.exists(),
    reason="data/mappings_templates.h5 not found",
)

_SKIP_NO_CAT3D = pytest.mark.skipif(
    not _CAT3D_H5.exists(),
    reason="data/cat3d_wind_torus_grid.h5 not found",
)


@pytest.fixture
def shock_spec_with_filters(synthetic_ssp):
    """Build a Parameters spec with shock enabled + observation."""
    from tengri import Fixed, Observation, Parameters, Photometry
    from tengri.observation.photometry import FilterCurve

    centers = np.array([1500.0, 3500.0, 5500.0, 8500.0, 12000.0])
    widths = np.array([300.0, 500.0, 700.0, 1000.0, 1500.0])
    waves: list[np.ndarray] = []
    trans: list[np.ndarray] = []
    for c, w in zip(centers, widths):
        wv = np.linspace(c - 3 * w, c + 3 * w, 32)
        tr = np.exp(-0.5 * ((wv - c) / w) ** 2)
        waves.append(wv)
        trans.append(tr)

    curves = tuple(
        FilterCurve(wave=w, trans=t, name=f"shock_band_{i}")
        for i, (w, t) in enumerate(zip(waves, trans))
    )
    observation = Observation(photometry=Photometry(filters=curves))

    spec = Parameters(
        mean_sfh_type="dpl",
        sfh_dpl_alpha=Fixed(1.5),
        sfh_dpl_beta=Fixed(2.0),
        sfh_dpl_tau_gyr=Fixed(5.0),
        sfh_dpl_log_total_mass=Fixed(0.0),
        met_logzsol=Fixed(-0.5),
        dust_tau_bc=Fixed(0.0),
        dust_tau_diff=Fixed(0.0),
        dust_slope=Fixed(-0.7),
        shock_frac=Fixed(0.1),
        shock_velocity=Fixed(300.0),
        shock_log_density=Fixed(0.0),
        shock_b_over_sqrt_n=Fixed(1.0),
        redshift=Fixed(0.1),
        shock=True,
        shock_model="mappings",
    )

    return spec, observation, synthetic_ssp


@pytest.fixture
def cat3d_spec_with_filters(synthetic_ssp):
    """Build a Parameters spec with CAT3D-Wind AGN enabled + observation."""
    from tengri import Fixed, Observation, Parameters, Photometry
    from tengri.observation.photometry import FilterCurve

    centers = np.array([1500.0, 3500.0, 5500.0, 8500.0, 12000.0])
    widths = np.array([300.0, 500.0, 700.0, 1000.0, 1500.0])
    waves: list[np.ndarray] = []
    trans: list[np.ndarray] = []
    for c, w in zip(centers, widths):
        wv = np.linspace(c - 3 * w, c + 3 * w, 32)
        tr = np.exp(-0.5 * ((wv - c) / w) ** 2)
        waves.append(wv)
        trans.append(tr)

    curves = tuple(
        FilterCurve(wave=w, trans=t, name=f"cat3d_band_{i}")
        for i, (w, t) in enumerate(zip(waves, trans))
    )
    observation = Observation(photometry=Photometry(filters=curves))

    spec = Parameters(
        mean_sfh_type="dpl",
        sfh_dpl_alpha=Fixed(1.5),
        sfh_dpl_beta=Fixed(2.0),
        sfh_dpl_tau_gyr=Fixed(5.0),
        sfh_dpl_log_total_mass=Fixed(0.0),
        met_logzsol=Fixed(-0.5),
        dust_tau_bc=Fixed(0.0),
        dust_tau_diff=Fixed(0.0),
        dust_slope=Fixed(-0.7),
        agn_model="cat3d_wind",
        agn_log_lbol=Fixed(10.42),
        agn_inc_deg=Fixed(60.0),
        agn_a_cat3d=Fixed(-2.0),
        agn_fwd_cat3d=Fixed(1.75),
        agn_torus_frac=Fixed(0.5),
        redshift=Fixed(0.1),
    )

    return spec, observation, synthetic_ssp


class TestShockGridCacheWarming:
    """Verify shock grid caches are warmed to concrete arrays."""

    @_SKIP_NO_MAPPINGS
    def test_mappings_grid_cache_returns_concrete_arrays(self):
        """After SEDModel init, _load_mappings_grids() should return jnp arrays, not tracers."""
        from tengri.components.nebular.shock import _load_mappings_grids

        # First call (cache cold)
        grids = _load_mappings_grids()

        # Verify it returns a dict with grid arrays
        assert grids is not None
        assert isinstance(grids, dict)
        assert "mappings5" in grids

        # Verify all arrays are concrete (not traced)
        for key, val in grids["mappings5"].items():
            if isinstance(val, jnp.ndarray):
                # Concrete arrays should be JAX tracer-free
                assert hasattr(val, "shape"), f"{key} is not a valid array"
                # Try to convert to numpy — should succeed if concrete
                try:
                    arr = np.asarray(val)
                    assert arr.dtype != object, f"{key} contains tracer objects"
                except Exception as e:
                    pytest.fail(f"Grid {key} is traced: {e}")


class TestCat3DGridCacheWarming:
    """Verify CAT3D-Wind grid caches are warmed to concrete arrays."""

    @_SKIP_NO_CAT3D
    def test_cat3d_grid_cache_returns_callable(self):
        """After _warm_grid_caches, _load_cat3d_default() should return callable."""
        from tengri.components.agn.cat3d_wind import _load_cat3d_default

        # First call (cache cold)
        fn = _load_cat3d_default()

        # Verify it returns a callable
        assert callable(fn), "_load_cat3d_default should return a callable"

        # Test the callable with dummy args (don't care about output, just no crash)
        try:
            wave = jnp.linspace(1000, 10000, 100)
            _output = fn(wave)
            chex.assert_shape(_output, (100,))
        except Exception as e:
            pytest.fail(f"CAT3D-Wind callable failed: {e}")


class TestRepeatedBuildsJITSafely:
    """Building a model repeatedly must not leave tracers in a grid cache.

    Both halves of this — shock and CAT3D-Wind — were separate classes holding
    the same test, and **neither had ever run**: the module's ``_DATA`` was
    ``parents[4]`` where the repo root is ``parents[3]``, so both skip guards
    were permanently true while the grids sat in ``data/``. See #1431.

    Once they ran, both failed, for a defect in the tests rather than the
    source. They wrote

        def jit_predict_phot(model, params):
            return model.predict_photometry(params)

        jit_fn = jax.jit(jit_predict_phot, static_argnames=[])
        sed1 = jit_fn(model1, params1)

    with an **empty** ``static_argnames``, so ``SEDModel`` was passed as a
    traced argument. It is deliberately not a pytree (NAMING_CONTRACT §4b), and
    JAX refuses it:

        TypeError: Error interpreting argument ... as an abstract array. The
        problematic value is of type <class 'tengri.forward.sed_model.SEDModel'>

    The model belongs in the closure, which is how ``predict_photometry`` is
    meant to be used. The intent — a fresh JIT per build, over several builds,
    so a cache warmed by an earlier model cannot leak into a later trace — is
    unchanged, and now actually exercised.
    """

    @pytest.mark.parametrize(
        "fixture_name",
        [
            pytest.param("shock_spec_with_filters", id="shock", marks=_SKIP_NO_MAPPINGS),
            pytest.param("cat3d_spec_with_filters", id="cat3d_wind", marks=_SKIP_NO_CAT3D),
        ],
    )
    def test_repeated_builds_jit_without_a_tracer_leak(self, request, fixture_name):
        """Three sequential builds, each JIT-traced fresh, all finite and non-empty."""
        from tengri import SEDModel

        spec, observation, ssp_data = request.getfixturevalue(fixture_name)

        for seed in (42, 123, 999):
            model = SEDModel(spec, ssp_data, observation=observation)
            params = spec.sample(jax.random.PRNGKey(seed))

            # The model is captured, not traced. A default argument binds it
            # per iteration rather than closing over the loop variable.
            jit_predict = jax.jit(lambda p, _model=model: _model.predict_photometry(p))
            phot = jit_predict(params)

            chex.assert_tree_all_finite(phot)
            assert np.any(np.asarray(phot) > 0.0), (
                f"seed={seed}: photometry is identically zero, so 'finite' says nothing"
            )

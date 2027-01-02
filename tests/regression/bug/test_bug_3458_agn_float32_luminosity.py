# SPDX-License-Identifier: BSD-3-Clause
"""Regression tests for float32-safe AGN bolometric luminosity scaling (#3458)."""

import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest

pytestmark = pytest.mark.regression_bug


def _synthetic_nenkova_grid(path):
    wavelength = np.geomspace(1e3, 1e7, 256)
    tau = np.array([5.0, 10.0])
    template = np.stack(
        [np.exp(-(((np.log10(wavelength) - center) / 0.7) ** 2)) for center in (4.5, 4.7)]
    )
    with h5py.File(path, "w") as handle:
        group = handle.create_group("nenkova")
        group["tau_axis"] = tau
        group["wavelength"] = wavelength
        group["template"] = template


def test_unified_agn_float64_values_are_unchanged():
    from tengri.components.agn.unified import unified_nlr_blr

    wavelength = jnp.linspace(1e3, 3e4, 64, dtype=jnp.float64)
    output = np.asarray(unified_nlr_blr(wavelength, agn_log_lbol=jnp.float64(11.5)))
    # Re-recorded for #4518: isco_radius is exact at the default spin of 0 (it was 1.7e-11 off).
    # Points move by up to 9.1e-12; the old function reproduces the previous values exactly.
    # Re-recorded for #4092: the Type-1 weight is exactly 0 or 1. The smooth step it replaces never
    # reached either, and its tail moved these points by up to 3.06e-7.
    np.testing.assert_allclose(
        output[[0, 16, 32, 48, 63]],
        [
            5.387469250659401e28,
            2.9509149864230077e28,
            4.4624751845453645e28,
            3.192185052284403e29,
            9.570828627123449e29,
        ],
        rtol=5e-15,
        atol=0.0,
    )


def test_unified_agn_float32_forward_and_gradient_are_finite():
    from tengri.components.agn.unified import unified_nlr_blr

    wavelength = jnp.linspace(1e3, 3e4, 64)
    with jax.enable_x64(False):
        output = unified_nlr_blr(wavelength, agn_log_lbol=jnp.float32(11.5))
        gradient = jax.grad(
            lambda log_lbol: jnp.sum(unified_nlr_blr(wavelength, agn_log_lbol=log_lbol))
        )(jnp.float32(11.5))
    assert jnp.all(jnp.isfinite(output))
    assert jnp.isfinite(gradient) and gradient != 0.0


def test_unified_agn_optional_xray_radio_float32_forward_and_gradient_are_finite():
    from tengri.components.agn.unified import unified_nlr_blr

    wavelength = jnp.geomspace(10.0, 1e8, 128)
    with jax.enable_x64(False):
        output = unified_nlr_blr(
            wavelength,
            agn_log_lbol=jnp.float32(11.5),
            include_xray=True,
            include_radio=True,
        )
        gradient = jax.grad(
            lambda log_lbol: jnp.sum(
                unified_nlr_blr(
                    wavelength,
                    agn_log_lbol=log_lbol,
                    include_xray=True,
                    include_radio=True,
                )
            )
        )(jnp.float32(11.5))
    assert jnp.all(jnp.isfinite(output))
    assert jnp.isfinite(gradient) and gradient != 0.0


def test_nenkova_grid_float64_values_are_unchanged(tmp_path):
    from tengri.components.agn.torus import create_nenkova_from_grid

    grid_path = tmp_path / "synthetic_nenkova.h5"
    _synthetic_nenkova_grid(grid_path)
    torus = create_nenkova_from_grid(str(grid_path))
    wavelength = jnp.linspace(1e3, 3e4, 64, dtype=jnp.float64)
    output = np.asarray(torus(wavelength, agn_log_lbol=jnp.float64(11.5), agn_tau=7.5))
    np.testing.assert_allclose(
        output[[0, 16, 32, 48, 63]],
        [
            9.4274597036644133e27,
            5.8368239809319590e29,
            1.0431517563208468e30,
            1.2856164657799060e30,
            1.3925303154836170e30,
        ],
        rtol=5e-15,
        atol=0.0,
    )


def test_nenkova_grid_float32_forward_and_gradient_are_finite(tmp_path):
    from tengri.components.agn.torus import create_nenkova_from_grid

    grid_path = tmp_path / "synthetic_nenkova.h5"
    _synthetic_nenkova_grid(grid_path)
    torus = create_nenkova_from_grid(str(grid_path))
    wavelength = jnp.linspace(1e3, 3e4, 64)
    with jax.enable_x64(False):
        output = torus(wavelength, agn_log_lbol=jnp.float32(11.5), agn_tau=7.5)
        gradient = jax.grad(
            lambda log_lbol: jnp.sum(torus(wavelength, agn_log_lbol=log_lbol, agn_tau=7.5))
        )(jnp.float32(11.5))
    assert jnp.all(jnp.isfinite(output))
    assert jnp.isfinite(gradient) and gradient != 0.0

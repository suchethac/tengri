# SPDX-License-Identifier: BSD-3-Clause
"""Draine+2021 PAH emission must survive float32 (issue #3759).

The template stores L_nu per H near 1e-39, below float32's smallest normal
(1.18e-38), so about 7 % of in-support grid points flushed to 0 and the
renormalized band fluxes moved by up to 1.3e-2 against float64.
"""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

pytestmark = pytest.mark.regression_bug

FIXTURE = Path(__file__).resolve().parents[2] / "fixtures" / "pahspec_smoke.h5"
BANDS_UM = (8.0, 24.0, 70.0, 160.0, 250.0, 500.0)


def _emission(x64: bool, lgU: float):
    pytest.importorskip("h5py")
    from tengri.components.dust.draine2021_pah_ir import (
        Draine2021PAHIRConfig,
        Draine2021PAHIRSEDComponent,
    )

    with jax.enable_x64(x64):
        comp = Draine2021PAHIRSEDComponent(
            config=Draine2021PAHIRConfig(
                starlight="mMMP",
                ionization="st",
                size_distribution="std",
                slab=False,
                template_path=str(FIXTURE),
            )
        )
        wave = jnp.asarray(np.geomspace(1.0e4, 1.0e7, 800))
        comp.data = comp.load(wave)
        sed, _ = comp.predict(
            {"lgU": jnp.asarray(lgU)}, jnp.zeros_like(wave), wave, L_ir=jnp.asarray(1.0e36)
        )
        return np.asarray(wave, dtype=np.float64), np.asarray(sed, dtype=np.float64)


@pytest.mark.parametrize("lgU", [0.0, 2.0, 5.0])
def test_float32_matches_float64(lgU):
    wave, ref = _emission(True, lgU)
    _, f32 = _emission(False, lgU)
    inside = ref > 0
    assert inside.sum() > 100
    assert (f32[inside] > 0).all(), f"{(f32[inside] == 0).sum()} in-support zeros in float32"
    for center in BANDS_UM:
        band = (wave > center * 1e4 / 1.2) & (wave < center * 1e4 * 1.2)
        a, b = ref[band].sum(), f32[band].sum()
        np.testing.assert_allclose(b, a, rtol=1e-4, err_msg=f"{center} um band")

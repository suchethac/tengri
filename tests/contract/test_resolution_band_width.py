# SPDX-License-Identifier: BSD-3-Clause
"""Gaussian LSF band width and fiber aperture guards (#3621)."""

import jax.numpy as jnp
import numpy as np
import pytest

from tengri.observation.banded import banded_matvec, gaussian_resolution_bands
from tengri.observation.fiber_spectroscopy import FiberSpectroscopyObservation
from tengri.observation.spectrum import apply_lsf
from tengri.protocols.component import ForwardState

pytestmark = pytest.mark.contract


def _log_grid(n: int, dlnlam: float, lam0: float = 5000.0) -> np.ndarray:
    """Log-uniform observed grid with constant d ln(lambda) = dlnlam."""
    return np.exp(np.log(lam0) + dlnlam * np.arange(n))


def test_truncated_band_too_narrow_for_sigma_raises() -> None:
    """R=1000 at d ln(lambda)=1e-4 needs sigma ~4.25 pix; n_diag=11 cannot carry it."""
    wave = _log_grid(400, 1e-4)
    with pytest.raises(ValueError, match="n_diag"):
        gaussian_resolution_bands(jnp.asarray(wave), 1000.0, n_diag=11)


def test_subpixel_lsf_still_matches_apply_lsf() -> None:
    """sigma_pix ~0.75 fits in n_diag=11, so the banded operator matches apply_lsf."""
    n = 400
    wave = np.geomspace(4000.0, 7000.0, n)
    resolution = 400.0
    rng = np.random.default_rng(3)
    spec = 1.0 + 0.1 * rng.standard_normal(n)
    bm = gaussian_resolution_bands(jnp.asarray(wave), resolution, n_diag=11)
    y_banded = banded_matvec(bm.offsets, bm.data, jnp.asarray(spec))
    y_fft = apply_lsf(jnp.asarray(spec), jnp.asarray(wave), resolution, sigma_lib_kms=0.0)
    interior = slice(50, n - 50)
    np.testing.assert_allclose(
        np.asarray(y_banded)[interior],
        np.asarray(y_fft)[interior],
        rtol=0.0,
        atol=2e-2 * float(np.max(spec)),
    )


class _StubObservation:
    """Observation returning a fixed spectrum, so only the aperture logic is tested."""

    name = "stub"

    def predict(self, state, params):
        return {"spec_fnu": jnp.ones(3)}


def test_fiber_without_spatial_model_raises() -> None:
    """A fiber spectrum with no SpatialModel would be fitted as total light; refuse it."""
    obs = FiberSpectroscopyObservation(observation=_StubObservation(), fiber_radius_arcsec=1.0)
    state = ForwardState(wave=jnp.zeros(1))
    with pytest.raises(ValueError, match="SpatialModel"):
        obs.predict(state, {"redshift": jnp.float64(0.05)})

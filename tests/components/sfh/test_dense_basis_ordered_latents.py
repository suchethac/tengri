# SPDX-License-Identifier: BSD-3-Clause
"""Ordered latent mapping for the dense_basis SFH timing quantiles (#3871).

The three free timing quantiles are now Uniform(0,1) latents mapped inside the
model by ``ordered_tx_from_latents`` to ordered cosmic-time fractions with a
minimum gap, replacing the old prior of three independent Uniform(0.05, 0.95)
quantiles that the function sorted (label-switching modes).

Tests cover ordering/gap/bounds, the float32/float64 round trip, the prior
predictive vs the old sorted-uniform prior, gradients/Jacobian, and the
registry parameter names.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri.components.stellar.sfh.dense_basis import (
    TX_HI,
    TX_LO,
    TX_MIN_GAP,
    dense_basis_latent,
    latents_from_ordered_tx,
    ordered_tx_from_latents,
)
from tengri.components.stellar.sfh.registry import resolve_sfh
from tengri.parameters.priors import Uniform

pytestmark = pytest.mark.contract

_N_DRAW = 20
_N_PRIOR = 200_000


class TestOrderedTxFromLatents:
    def test_ordering_gap_and_bounds(self):
        """Strictly increasing, minimum gap, within [TX_LO, TX_HI]."""
        rng = np.random.default_rng(0)
        z = rng.uniform(0.0, 1.0, size=(_N_DRAW, 3))
        tx = np.asarray(ordered_tx_from_latents(jnp.asarray(z)))
        assert tx.shape == (_N_DRAW, 3)
        gaps = np.diff(tx, axis=1)
        assert np.all(tx[:, 0] >= TX_LO)
        assert np.all(tx[:, -1] <= TX_HI)
        assert np.all(gaps >= TX_MIN_GAP - 1e-12)
        assert np.all(gaps > 0.0)

    def test_round_trip_float64(self):
        """latents_from_ordered_tx inverts ordered_tx_from_latents (float64)."""
        rng = np.random.default_rng(1)
        z = rng.uniform(0.0, 1.0, size=(100, 3))
        with jax.enable_x64(True):  # repo test config enables x64 globally
            tx = ordered_tx_from_latents(jnp.asarray(z, dtype=jnp.float64))
            z_back = latents_from_ordered_tx(tx)
        np.testing.assert_allclose(np.asarray(z_back), np.asarray(z), atol=1e-10, rtol=1e-12)

    def test_round_trip_float32(self):
        """Same function on float32 inputs inverts to float32 precision."""
        rng = np.random.default_rng(1)
        z = rng.uniform(0.0, 1.0, size=(100, 3))
        z32 = jnp.asarray(z, dtype=jnp.float32)
        z_back = latents_from_ordered_tx(ordered_tx_from_latents(z32))
        np.testing.assert_allclose(np.asarray(z_back), np.asarray(z), atol=1e-4, rtol=1e-4)

    def test_prior_predictive_matches_old_ordered_prior(self):
        """Ordered latents match the order statistics of the old Uniform prior."""
        rng = np.random.default_rng(2)
        z = rng.uniform(0.0, 1.0, size=(_N_PRIOR, 3))
        tx = np.asarray(ordered_tx_from_latents(jnp.asarray(z)))
        old = np.sort(rng.uniform(TX_LO, TX_HI, size=(_N_PRIOR, 3)), axis=1)
        for k in range(3):
            new_q = np.quantile(tx[:, k], [0.05, 0.5, 0.95])
            old_q = np.quantile(old[:, k], [0.05, 0.5, 0.95])
            assert abs(float(new_q[1]) - float(old_q[1])) <= 0.02, k
            assert abs(float(new_q[0]) - float(old_q[0])) <= 0.03, k
            assert abs(float(new_q[2]) - float(old_q[2])) <= 0.03, k

    def test_gradient_and_jacobian(self):
        """Finite gradients; lower-triangular Jacobian strictly positive."""
        z = jnp.array([0.2, 0.5, 0.8])
        weights = jnp.array([1.0, 2.0, 3.0])
        g = jax.grad(lambda zz: jnp.sum(ordered_tx_from_latents(zz) ** 2 * weights))(z)
        assert jnp.all(jnp.isfinite(g)), "a non-finite gradient of the ordered map"
        assert jnp.any(g != 0.0), "an identically zero gradient: the latents would not move tx"

        J = jnp.asarray(jax.jacfwd(ordered_tx_from_latents)(z))
        assert jnp.all(jnp.isfinite(J))
        for k in range(3):
            for j in range(k + 1):
                assert float(J[k, j]) > 0.0, (k, j)
            for j in range(k + 1, 3):
                assert float(J[k, j]) == 0.0, (k, j)

        # Same function, float32 inputs.
        z32 = jnp.array([0.2, 0.5, 0.8], dtype=jnp.float32)
        g32 = jax.grad(
            lambda zz: jnp.sum(ordered_tx_from_latents(zz) ** 2 * weights.astype(jnp.float32))
        )(z32)
        J32 = jnp.asarray(jax.jacfwd(ordered_tx_from_latents)(z32))
        assert jnp.all(jnp.isfinite(g32)), "a non-finite float32 gradient of the ordered map"
        assert jnp.any(g32 != 0.0), "an identically zero float32 gradient"
        assert jnp.all(jnp.isfinite(J32))
        for k in range(3):
            for j in range(k + 1):
                assert float(J32[k, j]) > 0.0, (k, j)


class TestLatentsFromOrderedTxDocstringDomain:
    def test_needs_ordered_tx_with_gap(self):
        """The inverse does not sort: an unordered triple maps outside [0, 1]."""
        unordered = jnp.array([0.9, 0.5, 0.2])
        z = latents_from_ordered_tx(unordered)
        assert z.shape == (3,)
        assert bool(jnp.any((z < 0.0) | (z > 1.0))), "an unordered triple must not look valid"
        # The same times, ordered, are a valid triple: ordering is what the caller must enforce.
        z_sorted = latents_from_ordered_tx(jnp.sort(unordered))
        assert bool(jnp.all((z_sorted >= 0.0) & (z_sorted <= 1.0)))


class TestRegistry:
    @pytest.mark.contract
    def test_parameter_names_through_registry(self):
        """sfh_db_tx_z_* replace sfh_db_tx_frac_* in the public spec."""
        _fn, params, pmap, _settings = resolve_sfh("dense_basis")
        for i in range(3):
            assert f"sfh_db_tx_z_{i}" in params
            assert f"sfh_db_tx_frac_{i}" not in params
            assert pmap[f"sfh_db_tx_z_{i}"] == (f"tx_z_{i}", 1.0, 0.0)
            d = params[f"sfh_db_tx_z_{i}"]
            assert isinstance(d.default, Uniform)
            assert float(d.default.lo) == 0.0 and float(d.default.hi) == 1.0
            assert float(d.default.default) == 0.5

    def test_old_name_raises(self):
        """passing tx_frac_0 to dense_basis_latent raises ValueError (no alias)."""
        age = jnp.linspace(1e6, 1e10, 20)
        with pytest.raises(ValueError, match="tx_frac"):
            dense_basis_latent(
                age,
                log_total_mass=10.0,
                tx_frac_0=0.3,
                tx_z_1=0.5,
                tx_z_2=0.8,
                age_universe_yr=1e10,
            )


@pytest.fixture(scope="module")
def _synthetic_ssp():
    """3 Z x 20 ages x 300 wavelengths (a small synthetic grid, as other SFH contracts use)."""
    from tengri.components.stellar.sps.dsps_wrapper import SSPData
    from tengri.utils.physics_constants import LOG10_ZSUN

    n_met, n_age, n_wave = 3, 20, 300
    flux = (
        jnp.abs(jnp.sin(jnp.arange(n_met * n_age * n_wave, dtype=float))).reshape(
            n_met, n_age, n_wave
        )
        * 1e-3
        + 1e-3
    )
    return SSPData(
        ssp_wave=jnp.linspace(3000.0, 10000.0, n_wave),
        ssp_flux=flux,
        ssp_lg_age_gyr=jnp.linspace(-1.0, 1.14, n_age),
        ssp_lgmet=jnp.array([-1.5, -0.5, 0.0]) + LOG10_ZSUN,
    )


@pytest.mark.parametrize("old_key", ["tx_frac_0", "sfh_db_tx_frac_1"])
def test_old_public_names_raise_with_the_migration_line(_synthetic_ssp, old_key):
    """Breaking rename (#3871): the old spelling raises and says what replaced it."""
    import tengri
    from tengri import SEDModel
    from tengri.parameters import Fixed

    obs = tengri.Observation(photometry=tengri.Photometry.from_names(["sdss_g", "sdss_r"]))
    with pytest.raises(ValueError, match=r"retired \(#3871\).*tx_z_.*latents_from_ordered_tx"):
        SEDModel.build(
            ssp_data=_synthetic_ssp,
            observation=obs,
            sfh={"type": "dense_basis", old_key: Uniform(0.1, 0.5)},
            met={"type": "delta", "logzsol": Fixed(-0.3)},
            redshift=Fixed(0.05),
            neb={"type": "ssp"},
        )

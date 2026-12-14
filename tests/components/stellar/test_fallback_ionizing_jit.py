# SPDX-License-Identifier: BSD-3-Clause
"""Test that the StellarSEDComponent fallback ionizing branch works under JIT
with traced ssp_data and does not raise ConcretizationTypeError.
"""

import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri.components.stellar import StellarSEDComponent, StellarSEDComponentConfig
from tengri.components.stellar.sps.dsps_wrapper import SSPData
from tengri.forward.orchestrator import ForwardState

_HI_LIMIT_AA = 911.76


def _load_small_ssp():
    """Load a small SSP dataset for testing."""
    from tengri import load_ssp_data

    # Use the small BC03 SSP for fast testing
    return load_ssp_data("data/ssp_prsc_bc03_chabrier.h5")


@pytest.mark.gradient
def test_fallback_ionizing_branch_under_jit_with_traced_ssp_data():
    """The fallback ionizing branch must not call int() on a traced array.

    When self._state is None (no precompute state) and ssp_data is passed
    as a JIT input, the wave array becomes a tracer. The fallback branch
    computes `_n_ion_fb = int(jnp.sum(wave < 2*_HI_LIMIT_AA))` which
    raises ConcretizationTypeError if wave is a tracer.
    """
    ssp = _load_small_ssp()
    wave = np.asarray(ssp.ssp_wave)
    n_ion_expected = int(np.count_nonzero(wave < 2.0 * _HI_LIMIT_AA))
    assert n_ion_expected > 0, "Test SSP must have ionizing bins"

    # Build a minimal component with NO precompute state
    config = StellarSEDComponentConfig(
        sfh_model="tsnorm",
        metallicity_model="delta",
        age_kernel="cic",
    )
    comp = StellarSEDComponent(config=config, ssp_data=ssp)

    # Create initial state
    state = ForwardState(wave=jnp.asarray(ssp.ssp_wave))

    # Parameters for a simple tsnorm SFH
    params = {
        "sfh_tsnorm_log_total_mass": jnp.array(10.0),
        "sfh_tsnorm_log_age_gyr": jnp.array(0.0),  # 1 Gyr
        "met_logzsol": jnp.array(0.0),
        "redshift": jnp.array(0.0),
    }

    # First, test eager (non-JIT) call to get reference
    state_eager = comp.apply(state, params)
    lnu_age_ion_eager = state_eager.derived.get("lnu_age_ion")
    ssp_wave_ion_eager = state_eager.derived.get("ssp_wave_ion")

    assert lnu_age_ion_eager is not None, "lnu_age_ion should be published"
    assert ssp_wave_ion_eager is not None, "ssp_wave_ion should be published"
    assert lnu_age_ion_eager.shape == (
        state_eager.derived["ssp_ages_yr"].shape[0],
        n_ion_expected,
    ), f"Expected shape (n_age, {n_ion_expected}), got {lnu_age_ion_eager.shape}"
    assert ssp_wave_ion_eager.shape == (n_ion_expected,)

    # Now test under JIT with ssp_data passed as traced argument
    # This should NOT raise ConcretizationTypeError
    @jax.jit
    def apply_jit(ssp_data_arg):
        return comp.apply(state, params, ssp_data=ssp_data_arg)

    state_jit = apply_jit(ssp)
    lnu_age_ion_jit = state_jit.derived.get("lnu_age_ion")
    ssp_wave_ion_jit = state_jit.derived.get("ssp_wave_ion")

    assert lnu_age_ion_jit is not None, "lnu_age_ion should be published under JIT"
    assert ssp_wave_ion_jit is not None, "ssp_wave_ion should be published under JIT"
    assert lnu_age_ion_jit.shape == lnu_age_ion_eager.shape
    assert ssp_wave_ion_jit.shape == ssp_wave_ion_eager.shape

    # Values should match (eager vs JIT)
    np.testing.assert_allclose(
        np.asarray(lnu_age_ion_jit), np.asarray(lnu_age_ion_eager), rtol=1e-6
    )
    np.testing.assert_allclose(
        np.asarray(ssp_wave_ion_jit), np.asarray(ssp_wave_ion_eager), rtol=1e-6
    )

    # Also test gradient through the ionizing output
    def scalar_output(ssp_data_arg):
        st = comp.apply(state, params, ssp_data=ssp_data_arg)
        lnu_ion = st.derived["lnu_age_ion"]
        # Sum over ages and wavelengths to get a scalar
        return jnp.sum(lnu_ion)

    grad_fn = jax.grad(scalar_output)
    grad = grad_fn(ssp)
    assert grad is not None, "Gradient should be computable"
    # The gradient should be a pytree matching the SSPData structure
    # (at minimum the ssp_flux should have a gradient)
    assert hasattr(grad, "ssp_flux"), "Gradient should contain ssp_flux"
    assert np.all(np.isfinite(np.asarray(grad.ssp_flux))), (
        "a non-finite gradient means the traced ionizing slice broke differentiation"
    )
    assert np.any(np.asarray(grad.ssp_flux) != 0), "Gradient should be nonzero"


def _tsnorm_params():
    return {
        "sfh_tsnorm_log_total_mass": jnp.array(10.0),
        "sfh_tsnorm_log_age_gyr": jnp.array(0.0),
        "met_logzsol": jnp.array(0.0),
        "redshift": jnp.array(0.0),
    }


@pytest.mark.contract
def test_call_time_ssp_with_truncated_wave_grid_is_refused(synthetic_ssp_wide):
    """A call-time SSP on a different wavelength grid must not reuse the build-time ionizing count.

    With no precompute state the static ionizing-bin count comes from the grid the component
    was built with. A call-time ``ssp_data`` whose wavelength grid is shorter would then slice
    its flux with a count that no longer matches its grid, so ``apply`` refuses it loudly.
    """
    ssp = synthetic_ssp_wide
    n_build = int(ssp.ssp_wave.shape[0])
    comp = StellarSEDComponent(
        config=StellarSEDComponentConfig(
            sfh_model="tsnorm", metallicity_model="delta", age_kernel="cic"
        ),
        ssp_data=ssp,
    )
    state = ForwardState(wave=jnp.asarray(ssp.ssp_wave))
    truncated = SSPData(
        ssp_wave=ssp.ssp_wave[:-100],
        ssp_flux=ssp.ssp_flux[:, :, :-100],
        ssp_lg_age_gyr=ssp.ssp_lg_age_gyr,
        ssp_lgmet=ssp.ssp_lgmet,
    )
    expected = (
        f"ssp_data passed at call time has {n_build - 100} wavelength points but the "
        f"component was built with {n_build}; pass the same SSP grid"
    )
    with pytest.raises(ValueError, match=re.escape(expected)):
        comp.apply(state, _tsnorm_params(), ssp_data=truncated)


@pytest.mark.contract
def test_call_time_ssp_on_the_build_grid_is_accepted(synthetic_ssp_wide):
    """The same grid passed at call time runs and publishes the ionizing slice."""
    ssp = synthetic_ssp_wide
    comp = StellarSEDComponent(
        config=StellarSEDComponentConfig(
            sfh_model="tsnorm", metallicity_model="delta", age_kernel="cic"
        ),
        ssp_data=ssp,
    )
    state = ForwardState(wave=jnp.asarray(ssp.ssp_wave))
    out = comp.apply(state, _tsnorm_params(), ssp_data=ssp)
    assert out.derived["ssp_wave_ion"].shape[0] > 0

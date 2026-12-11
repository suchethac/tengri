# SPDX-License-Identifier: BSD-3-Clause
r"""Control for ``forward_dtype``: the comparison used by the tests can see a precision change.

``forward_dtype`` is real: its output-dtype, compile-signature and gradient contract is
tested in ``test_float32_laplace_and_forward_dtype.py``. This control shows that
comparing the same model's photometry across precisions does detect pure float32
(``jax.enable_x64(False)``), so "float32 equals float64" cannot be a consequence of a
model that cannot resolve a precision difference.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri import DEFAULT, Fixed, Observation, Photometry, SEDModel, Uniform

pytestmark = pytest.mark.regression_bug

#: Parameters held identical across every build below; only precision varies.
_TRUTH = {"sfh_delayed_log_total_mass": 10.0, "dust_tau_diff": 0.5}


@pytest.fixture(scope="module")
def obs():
    return Observation(photometry=Photometry.from_names(["sdss_g", "sdss_r", "wise_w1"]))


def _build(ssp, obs, forward_dtype):
    return SEDModel.build(
        ssp_data=ssp,
        observation=obs,
        sfh={
            "type": "delayed",
            "all_params": Fixed(DEFAULT),
            "log_total_mass": Uniform(9.0, 11.0),
            "tau_gyr": 1.0,
            "age_gyr": 5.0,
        },
        dust_attenuation={
            "type": "two_component",
            "law": "calzetti",
            "all_params": Fixed(DEFAULT),
            "tau_diff": Uniform(0.0, 1.5),
            "tau_bc": 0.0,
        },
        redshift=Fixed(0.1),
        forward_dtype=forward_dtype,
    )


def _photometry(ssp, obs, *, x64, forward_dtype, dtype):
    """Photometry [erg/s/cm^2/Hz] as float64, for comparison across precisions."""
    with jax.enable_x64(x64):
        model = _build(ssp, obs, forward_dtype)
        params = {k: jnp.asarray(v, dtype=dtype) for k, v in _TRUTH.items()}
        return np.asarray(model.predict_photometry(params), dtype=np.float64)


def test_pure_float32_changes_the_computation(ssp_bare, obs):
    """Control: the comparison below CAN see a precision change.

    Pure float32 — a ``jax.enable_x64(False)`` context, the mechanism that actually
    works — must move the photometry off the float64 answer, and by an amount
    consistent with float32 (order 1e-7..1e-5 relative, not 1e-16 and not 1e-1).

    Without this, the strict xfail that follows would be uninterpretable.
    """
    ref = _photometry(ssp_bare, obs, x64=True, forward_dtype="float64", dtype=jnp.float64)
    pure = _photometry(ssp_bare, obs, x64=False, forward_dtype="float64", dtype=jnp.float32)

    rel = np.max(np.abs(pure - ref) / np.abs(ref))
    assert not np.array_equal(pure, ref), (
        "pure float32 produced bit-identical photometry to float64, so this "
        "comparison cannot detect a precision change and proves nothing about "
        "forward_dtype below"
    )
    assert 1e-9 < rel < 1e-3, (
        f"pure float32 differs from float64 by {rel:.3e}, which is not the size of a "
        "float32 rounding difference — the control model is not exercising float32 "
        "arithmetic the way this file assumes"
    )

"""Scratch probe for #3107 failure 1 (not committed): which native_bolometric_nu call moves.

Records every call made by skirtor_model during the failing case (disk_type=2, polar_ebv=0.2),
then for each call compares the old chord and the new closed form (zero-endpoint segments
only), and a dense reference for the same zero segments: the integral of the resampled lnu
(resample_template of the call's own lnu), which is what a direct caller emits.
"""

import sys

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

import tengri.components.agn._template_grid as tg  # noqa: E402
import tengri.components.agn.skirtor_model as sm  # noqa: E402
from tengri.utils.grid_interp import resample_template  # noqa: E402
from tengri.utils.physics_constants import C_AA  # noqa: E402

NEW = tg.native_bolometric_nu
CALLS = []


def recording(lnu, wave, *, floor=1e-100):
    out = NEW(lnu, wave, floor=floor)
    if isinstance(lnu, jax.core.Tracer) or isinstance(wave, jax.core.Tracer):
        return out
    CALLS.append((np.asarray(lnu, dtype=float).copy(), np.asarray(wave, dtype=float).copy(), float(out)))
    return out


def old_value(lnu, wave):
    from tengri.utils.grid_interp import loglog_integral

    w = jnp.asarray(wave)
    return float(jnp.abs(loglog_integral(w, jnp.asarray(lnu) * (C_AA / w**2))))


def dense_zero_segments(lnu, wave, n=4001):
    """Dense integral of resample_template(lnu) * c/lambda^2 over each zero-endpoint segment."""
    out = []
    for i in range(len(wave) - 1):
        if lnu[i] > 0 and lnu[i + 1] > 0:
            continue
        lam = np.geomspace(wave[i], wave[i + 1], n)
        f = np.asarray(resample_template(jnp.asarray(lam), jnp.asarray(wave), jnp.asarray(lnu)))
        out.append(np.trapezoid(f * C_AA / lam**2, lam))
    return np.array(out)


if __name__ == "__main__":
    from tests.physics import test_agn_template_grid_independence as T

    sm.native_bolometric_nu = recording
    tg.native_bolometric_nu = recording
    comp, params = T._skirtor_with_disk_type(2, {"delta": 0.3, "polar_ebv": 0.2, "cos_inc": 0.3})
    T._publisher(comp, params, "log_L_agn_polar_dust_los")(T._PUB_COARSE)
    print(f"recorded calls: {len(CALLS)}")
    moved_total = 0.0
    for k, (lnu, wave, new) in enumerate(CALLS):
        zero = (lnu[:-1] <= 0) | (lnu[1:] <= 0)
        if not zero.any():
            continue
        old = old_value(lnu, wave)
        move = (new - old) / old if old else 0.0
        moved_total += abs(move)
        x0, x1 = wave[:-1], wave[1:]
        y = lnu * C_AA / wave**2
        chord = 0.5 * (y[:-1] + y[1:]) * (x1 - x0)
        exact = np.asarray(
            tg._linear_in_log_segment(np, x0, x1, lnu[:-1], lnu[1:])
        )
        dz = dense_zero_segments(lnu, wave)
        print(
            f"call {k:2d}: n={lnu.size} zero_segs={int(zero.sum())} old={old:.6e} "
            f"new={new:.6e} rel_move={move:+.3e} | zero segs: chord={chord[zero].sum():.6e} "
            f"closed={exact[zero].sum():.6e} dense={dz.sum():.6e} "
            f"|chord-dense|={abs(chord[zero].sum() - dz.sum()):.3e} "
            f"|closed-dense|={abs(exact[zero].sum() - dz.sum()):.3e}"
        )
    print("sum |rel move| over zero-segment calls:", f"{moved_total:.3e}")

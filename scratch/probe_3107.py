"""Probe for #3107 (scratch, never committed).

Per-segment native integral (native_bolometric_nu_np) vs a dense trapezoid of what
resample_template actually returns, for the nenkova template rows.
"""

import sys

import jax

jax.config.update("jax_enable_x64", True)
import h5py  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from tengri.components.agn._template_grid import (  # noqa: E402
    native_bolometric_nu,
    native_bolometric_nu_np,
)
from tengri.utils.grid_interp import resample_template  # noqa: E402
from tengri.utils.physics_constants import C_AA  # noqa: E402

WORKTREE = "/Users/suchethacooray/Projects/tengri/.claude/worktrees/agent-a872d9334a3dac977"
GRID = "/Users/suchethacooray/Projects/tengri/data/nenkova08_torus_grid.h5"


def load():
    with h5py.File(GRID, "r") as f:
        return f["nenkova/tau_axis"][:], f["nenkova/wavelength"][:], f["nenkova/template"][:]


def seg_native(row, wave):
    """Per-segment integral as native_bolometric_nu_np assigns it (floor 0)."""
    return np.array(
        [
            native_bolometric_nu_np(row[i : i + 2], wave[i : i + 2], floor=0.0)
            for i in range(len(wave) - 1)
        ]
    )


def seg_dense(row, wave, n=20001):
    """Per-segment dense trapezoid of resample_template * c/lambda^2 in lambda."""
    out = np.zeros(len(wave) - 1)
    for i in range(len(wave) - 1):
        lam = np.geomspace(wave[i], wave[i + 1], n)
        f = np.asarray(resample_template(jnp.asarray(lam), jnp.asarray(wave), jnp.asarray(row)))
        out[i] = np.trapezoid(f * C_AA / lam**2, lam)
    return out


def excess_at(row, wave):
    """native total, dense total and native/dense - 1 over the node support."""
    native = float(native_bolometric_nu(jnp.asarray(row), jnp.asarray(wave), floor=0.0))
    dense = float(seg_dense(row, wave).sum())
    return native, dense, native / dense - 1.0


if __name__ == "__main__":
    tau, wave, tpl = load()
    print("tau_axis", tau)
    sys.path.insert(0, f"{WORKTREE}/tests/contract")
    import test_agn_composable_ledger_closes as ledger  # noqa: E402

    print("ledger _torus_normalization('nenkova', 0.4) =", ledger._torus_normalization("nenkova", 0.4))
    for t_target in (5.0, 30.0, 150.0):
        i = int(np.argmin(np.abs(tau - t_target)))
        row = tpl[i]
        nat, den, ex = excess_at(row, wave)
        print(f"tau={tau[i]:g} native={nat:.6e} dense={den:.6e} excess={ex:+.4e}")
        if t_target == 30.0:
            sn, sd = seg_native(row, wave), seg_dense(row, wave)
            zero = (row[:-1] <= 0) | (row[1:] <= 0)
            print("seg  zero_endpoint  native  dense  native-dense")
            for k in range(len(sn)):
                if zero[k] or abs(sn[k] - sd[k]) > 1e-9 * np.abs(sd).max():
                    print(f"{k:3d} {str(bool(zero[k])):>5} {sn[k]:.6e} {sd[k]:.6e} {sn[k] - sd[k]:+.4e}")
            pos = ~zero
            print("max |native-dense| over positive-endpoint segments:",
                  np.max(np.abs(sn[pos] - sd[pos])) if pos.any() else 0.0)

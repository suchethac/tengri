"""Sweep for #3107 (scratch, never committed).

For every torus template grid that reaches native_bolometric_nu, two call styles:
  T: native(F), emitted SED = resample(F)                  (torus.py style)
  G: native(F * wave^2 / C), emitted SED = resample(F) * wave^2 / C   (fritz, skirtor style)
Per row: zero-endpoint segment count, the dense reference (what the emitted SED integrates
to, zero segments integrated densely with resample_template, positive segments taken from
the current native, which matches a dense integral to ~1e-11), the current native, and the
proposed native (zero segments replaced by the exact integral of resample's linear-in-flux
branch). Reports max over rows.
"""

import sys
import time

import jax

jax.config.update("jax_enable_x64", True)
import h5py  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from tengri.components.agn._template_grid import native_bolometric_nu_np  # noqa: E402
from tengri.utils.grid_interp import resample_template  # noqa: E402
from tengri.utils.physics_constants import C_AA as C  # noqa: E402

DATA = "/Users/suchethacooray/Projects/tengri/data/"
N_DENSE = 2001

GRIDS = [
    ("nenkova08", "nenkova08_torus_grid.h5", "nenkova/template", "nenkova/wavelength"),
    ("nenkova_agnfitter", "nenkova_agnfitter_torus_grid.h5", "nenkova_agnfitter/template", "nenkova_agnfitter/wavelength"),
    ("nenkova_agnfitter_2p", "nenkova_agnfitter_2p_torus_grid.h5", "nenkova_agnfitter_2p/template", "nenkova_agnfitter_2p/wavelength"),
    ("nenkova_agnfitter_3p", "nenkova_agnfitter_3p_torus_grid.h5", "nenkova_agnfitter_3p/template", "nenkova_agnfitter_3p/wavelength"),
    ("silva04", "silva04_torus_grid.h5", "silva04/template", "silva04/wavelength"),
    ("cat3d_wind", "cat3d_wind_torus_grid.h5", "cat3d_wind/template", "cat3d_wind/wavelength"),
    ("cat3d_wind_lowfwd", "cat3d_wind_lowfwd_torus_grid.h5", "cat3d_wind_lowfwd/template", "cat3d_wind_lowfwd/wavelength"),
    ("skirtor_mean1p", "skirtor_mean1p_torus_grid.h5", "skirtor_mean1p/template", "skirtor_mean1p/wavelength"),
    ("skirtor_mean2p", "skirtor_mean2p_torus_grid.h5", "skirtor_mean2p/template", "skirtor_mean2p/wavelength"),
    ("skirtor_mean3p", "skirtor_mean3p_torus_grid.h5", "skirtor_mean3p/template", "skirtor_mean3p/wavelength"),
    ("fritz_disk", "fritz2006_torus_grid.h5", "fritz2006/disk", "fritz2006/wavelength_aa"),
    ("fritz_dust", "fritz2006_torus_grid.h5", "fritz2006/dust", "fritz2006/wavelength_aa"),
    ("skirtor_v3_disk", "skirtor_templates_v3.h5", "spectra/disk_emission", "wavelength"),
    ("skirtor_v3_dust", "skirtor_templates_v3.h5", "spectra/dust_emission", "wavelength"),
    ("skirtor_v3_torus", "skirtor_templates_v3.h5", "spectra/torus_emission", "wavelength"),
    ("skirtor_v2_torus", "skirtor_templates_v2.h5", "spectra/torus_emission", "wavelength"),
]


def exact_zero_segment(x0, x1, f0, f1, weight):
    """Integral of weight(lambda) * F(lambda) dlambda, F linear in ln(lambda) on the segment.

    weight = C / lambda^2 for style T; weight = 1 for style G (the emitted power is int F dlambda).
    Written with M = (1/a) int_0^a s e^{-s} ds and P = int of weight over the segment's e^{-L}
    kernel; evaluated for weight C/lambda^2 only.
    """
    a = np.log(x1 / x0)
    A = -np.expm1(-a)
    E = np.exp(-a)
    M = A / a - E
    if weight == "T":
        return (C / x0) * (f0 * A + (f1 - f0) * M)
    raise ValueError(weight)


def dense_zero_segments(arr, wave, style):
    """Dense trapezoid of resample_template for each zero-endpoint segment, per style."""
    x0, x1 = wave[:-1], wave[1:]
    zero = (arr[:-1] <= 0.0) | (arr[1:] <= 0.0)
    idx = np.nonzero(zero)[0]
    if idx.size == 0:
        return idx, np.zeros(0)
    t = np.linspace(0.0, 1.0, N_DENSE)
    lam = np.exp(np.log(x0[idx])[:, None] + t[None, :] * np.log(x1[idx] / x0[idx])[:, None])
    f = np.asarray(
        resample_template(jnp.asarray(lam.ravel()), jnp.asarray(wave), jnp.asarray(arr))
    ).reshape(lam.shape)
    integrand = f * C / lam**2 if style == "T" else f
    return idx, np.trapezoid(integrand, lam, axis=1)


def row_stats(template, wave, style):
    """(n_zero, zero_dense_sum, dense_total, cur, prop, frac_zero_power) for one template row.

    arr is what the caller passes to native_bolometric_nu; the emitted SED always resamples
    the template itself.
    """
    arr = template if style == "T" else template * wave**2 / C
    cur = native_bolometric_nu_np(arr, wave, floor=0.0)
    x0, x1 = wave[:-1], wave[1:]
    f0, f1 = arr[:-1], arr[1:]
    zero = (f0 <= 0.0) | (f1 <= 0.0)
    if not zero.any():
        return 0, 0.0, cur, cur, cur, 0.0
    if style == "T":
        y = arr * C / wave**2
        y0, y1 = y[:-1], y[1:]
        chord = 0.5 * (y0 + y1) * (x1 - x0)
        exact = exact_zero_segment(x0, x1, f0, f1, "T")
    else:
        # style G: native sees G = F * wave^2 / C; its integrand is G * C / wave^2 = F, chord in wave
        y = arr * C / wave**2
        y0, y1 = y[:-1], y[1:]
        chord = 0.5 * (y0 + y1) * (x1 - x0)
        exact = exact_zero_segment(x0, x1, f0, f1, "T")
    idx, dense_seg = dense_zero_segments(template, wave, style)
    dense_zero = float(np.sum(dense_seg))
    positive_part = cur - float(np.sum(chord[zero]))
    dense_total = positive_part + dense_zero
    prop = positive_part + float(np.sum(exact[zero]))
    frac = dense_zero / dense_total if dense_total > 0 else 0.0
    return int(zero.sum()), dense_zero, dense_total, cur, prop, frac


def sweep(label, path, dpath, wpath):
    with h5py.File(DATA + path, "r") as f:
        tpl = np.asarray(f[dpath][...], dtype=np.float64)
        wave = np.asarray(f[wpath][...], dtype=np.float64)
    rows = tpl.reshape(-1, tpl.shape[-1])
    out = {}
    t0 = time.time()
    for style in ("T", "G"):
        worst = dict(max_zero=0, frac=0.0, before=0.0, after=0.0, move=0.0, n_rows=rows.shape[0])
        zero_rows = 0
        for row in rows:
            nz, dz, dtot, cur, prop, frac = row_stats(row, wave, style)
            if nz == 0 or dtot <= 0 or cur <= 0:
                continue
            zero_rows += 1
            worst["max_zero"] = max(worst["max_zero"], nz)
            worst["frac"] = max(worst["frac"], frac)
            worst["before"] = max(worst["before"], abs(dtot / cur - 1.0))
            worst["after"] = max(worst["after"], abs(dtot / prop - 1.0))
            worst["move"] = max(worst["move"], abs(prop / cur - 1.0))
        worst["zero_rows"] = zero_rows
        out[style] = worst
    print(f"{label}: rows={rows.shape[0]} wave_n={wave.size} ({time.time() - t0:.0f}s)")
    for style, w in out.items():
        print(
            f"  style {style}: rows_with_zero={w['zero_rows']} max_zero_segs_per_row={w['max_zero']} "
            f"max_frac_power_zero_segs={w['frac']:.3e} max|dense/native-1| before={w['before']:.3e} "
            f"after={w['after']:.3e} max|move|={w['move']:.3e}",
            flush=True,
        )


if __name__ == "__main__":
    only = sys.argv[1:]
    for label, path, dpath, wpath in GRIDS:
        if only and label not in only:
            continue
        sweep(label, path, dpath, wpath)

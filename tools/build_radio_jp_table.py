"""
Build the Jaffe-Perola (JP) synchrotron-aging table.

Accurate build (replaces the coarse 20-point rectangle rule):

- F(y) = y * int_y^inf K_{5/3}(z) dz is tabulated on a fine logarithmic
  grid (>= 2000 nodes). For y >= 1e-4 it is evaluated with
  scipy.integrate.quad (verified reliable there); below 1e-4 the
  small-z expansion K_{5/3}(z) ~ 2^(2/3) Gamma(5/3) z^(-5/3) is used,
  which is accurate to better than 4e-4 at 1e-4 and rapidly improving
  toward smaller y. The table is a CubicSpline in (log y, log F).
- The aged integral uses scipy.integrate.quad adaptive over theta in
  [0, pi/2]. The inner u integral is transformed to y = x/(u^2 sin t),
  which removes the sharp u -> 0 concentration at small x and gives a
  smooth integrand that vanishes at its lower limit.
- The unaged integral uses its verified closed form.
- Grid: log10 x in [-6, 2] step 0.05 (161 nodes), alpha_inj in
  [0.5, 1.2] step 0.05 (15 nodes).
- Progress is written to a file every row so a background build can be polled.
- Provenance (method, grid, scipy/numpy versions; no absolute paths) is
  stored in the npz.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.interpolate import CubicSpline
from scipy.special import beta, gamma, kv

#: int_1^inf K_{5/3}(z) dz, computed once accurately.
_INT_K_1_INF, _ = quad(
    lambda z: kv(5.0 / 3.0, z), 1.0, np.inf, epsabs=1e-12, epsrel=1e-12, limit=200
)

#: Small-z coefficient: K_{5/3}(z) ~ 2^(2/3) Gamma(5/3) z^(-5/3).
_SMALL_Z_COEFF = 2.0 ** (2.0 / 3.0) * gamma(5.0 / 3.0)

#: Below this y, F uses the analytic small-y expansion (quad is unreliable).
_F_ANALYTIC_MAX_Y = 1e-4


def int_K_tail(y):
    """int_y^inf K_{5/3}(z) dz, accurate for all y > 0."""
    if y < _F_ANALYTIC_MAX_Y:
        # Analytic small-y expansion (reliable where quad is not).
        return _SMALL_Z_COEFF * 1.5 * (y ** (-2.0 / 3.0) - 1.0) + _INT_K_1_INF
    val, _ = quad(
        lambda z: kv(5.0 / 3.0, z),
        y,
        np.inf,
        epsabs=1e-10,
        epsrel=1e-10,
        limit=200,
    )
    return val


def precompute_F_evaluator(y_min=1e-8, y_max=1e6, N=4000):
    """Return F(y) = y * int_y^inf K_{5/3}(z) dz as a spline in log y.

    F is tabulated on a log-spaced grid with N >= 2000 nodes. The spline is
    verified against direct quad at 20 points to 1e-6 relative error.
    """
    y_grid = np.logspace(np.log10(y_min), np.log10(y_max), N)
    F_grid = np.zeros(N)

    print("  Computing F(y) grid ...")
    for i in range(N):
        y = y_grid[i]
        F_grid[i] = y * int_K_tail(y) if y > 0 else 0.0

    # Verify the spline against direct quad at 20 points to 1e-6.
    log_y = np.log(y_grid)
    log_F = np.log(np.clip(F_grid, 1e-300, None))
    spline = CubicSpline(log_y, log_F)

    # Verification points lie in the quad-computed region (y >= 1e-3) so the
    # spline is checked against direct quad (the reference) to 1e-6.
    check_y = np.logspace(np.log10(1e-3), np.log10(1e4), 20)
    max_rel_err = 0.0
    for y in check_y:
        F_direct = y * int_K_tail(y)
        if F_direct > 0:
            F_spline = float(np.exp(spline(np.log(y))))
            max_rel_err = max(max_rel_err, abs(F_spline / F_direct - 1.0))
    print(f"  F spline verification: max rel err = {max_rel_err:.3e} over 20 points")
    if max_rel_err > 1e-6:
        raise RuntimeError(f"F spline verification failed: max rel err {max_rel_err:.3e}")

    def F(y):
        """Accurate F(y) = y * int_y^inf K_{5/3}(z) dz."""
        if y <= 0:
            return 0.0
        if y < y_grid[0]:
            return y * int_K_tail(y)
        if y > y_grid[-1]:
            # F decays exponentially for large y.
            return 0.0
        return float(np.exp(spline(np.log(y))))

    return F, y_grid, F_grid


def unaged_closed(x, alpha):
    """Closed-form unaged integral (verified against direct quad to ~1e-5)."""
    delta = 2.0 * alpha + 1.0
    mu = (delta - 3.0) / 2.0
    int_F_y_mu = (
        (2.0 ** (mu + 1.0) / (mu + 2.0))
        * gamma(mu / 2.0 + 7.0 / 3.0)
        * gamma(mu / 2.0 + 2.0 / 3.0)
    )
    int_s = beta((delta + 5.0) / 4.0, 0.5) / 2.0
    return 0.5 * (x ** ((1.0 - delta) / 2.0)) * int_F_y_mu * int_s


def compute_factor(x, alpha, F):
    """Compute aged/unaged JP factor with adaptive quad over theta and u.

    The inner u integral uses y = x/(u^2 sin t) as the integration variable,
    which removes the sharp u -> 0 concentration at small x.
    """
    delta = 2.0 * alpha + 1.0

    def inner_y_integrand(y, s):
        if y <= 0.0:
            return 0.0
        root = np.sqrt(x / (y * s))
        if root >= 1.0:
            return 0.0
        return F(y) * (y ** ((delta - 3.0) / 2.0)) * ((1.0 - root) ** (delta - 2.0))

    def aged_t_integrand(t):
        s = np.sin(t)
        if s <= 0.0:
            return 0.0
        y_low = x / s
        y_res, _ = quad(
            lambda y: inner_y_integrand(y, s),
            y_low,
            np.inf,
            epsabs=1e-8,
            epsrel=1e-8,
            limit=200,
        )
        return 0.5 * (x / s) ** ((1.0 - delta) / 2.0) * (s**2) * y_res

    aged, _ = quad(aged_t_integrand, 0.0, np.pi / 2.0, epsabs=1e-8, epsrel=1e-8, limit=200)

    unaged = unaged_closed(x, alpha)
    if unaged <= 0:
        return 1.0
    return aged / unaged


def main():
    start_time = time.time()

    # Grid: log10 x in [-6, 2] step 0.05 (161 nodes), alpha_inj [0.5, 1.2]
    # step 0.05 (15 nodes).
    step = 0.05
    log10x = np.arange(-6.0, 2.0 + 0.5 * step, step)
    alpha_inj_grid = np.arange(0.5, 1.2 + 0.5 * step, step)
    n_x = len(log10x)
    n_alpha = len(alpha_inj_grid)

    print(f"Building JP table: {n_x} x {n_alpha} = {n_x * n_alpha} evals")
    print(f"log10x: {log10x[0]:.2f} to {log10x[-1]:.2f} step {step}")
    print(f"alpha_inj: {alpha_inj_grid[0]:.2f} to {alpha_inj_grid[-1]:.2f} step {step}")

    # Accurate F(y)
    F, y_grid, _F_grid = precompute_F_evaluator(y_min=1e-8, y_max=1e6, N=4000)
    print(f"F grid: {y_grid[0]:.2e} to {y_grid[-1]:.2e}, {len(y_grid)} nodes")

    # Progress file: one line per completed row (polled by nohup runs).
    progress_file = Path("jp_table_build_progress.txt")
    progress_file.write_text("row log10x alpha factor elapsed\n")

    factors = np.zeros((n_x, n_alpha))

    for i, lx in enumerate(log10x):
        x = 10.0**lx
        for j, alpha in enumerate(alpha_inj_grid):
            factors[i, j] = compute_factor(x, alpha, F)
            elapsed = time.time() - start_time
            with progress_file.open("a") as fh:
                fh.write(f"{i} {lx:.4f} {alpha:.4f} {factors[i, j]:.10e} {elapsed:.1f}\n")
        if (i + 1) % 10 == 0 or (i + 1) == n_x:
            elapsed = time.time() - start_time
            print(f"  Progress: {i + 1}/{n_x} rows ({elapsed:.1f}s)")

    # Save data
    data_dir = Path("src") / "tengri" / "data" / "radio_aging"
    data_dir.mkdir(parents=True, exist_ok=True)

    import scipy

    provenance = (
        "JP table; aged=int_0^{pi/2} sin^2 t int_0^1 F(x/(u^2 sin t)) u^-d "
        "(1-u)^(d-2) du dt with inner u integral via y=x/(u^2 sin t) and "
        "scipy.integrate.quad over theta [0,pi/2] and y (adaptive); "
        "F(y)=y int_y^inf K_5/3(z) dz via CubicSpline in (log y, log F) on "
        "4000-node log grid (quad for y>=1e-4, small-z expansion below), "
        "verified to 1e-6 at 20 points; unaged closed form; grid log10x "
        "[-6,2] step 0.05 (161 nodes), alpha_inj [0.5,1.2] step 0.05 "
        "(15 nodes); scipy " + scipy.__version__ + ", numpy " + np.__version__
    )

    np.savez(
        data_dir / "jp_factor.npz",
        log10x=log10x.astype(np.float64),
        alpha_inj=alpha_inj_grid.astype(np.float64),
        # Do not clamp factors at 1e-15: at high x the true factor falls far
        # below that (down to ~1e-46 at x=100) and the floor would dominate
        # the relative error. All factors are strictly positive on the grid,
        # so log10 is finite; the maximum guards against a quad underflow to 0.
        log10_factor=np.log10(np.maximum(factors, 1e-300)).astype(np.float64),
        provenance=provenance,
    )

    runtime = time.time() - start_time
    print(f"\nTable saved to {data_dir / 'jp_factor.npz'}")
    print(f"Runtime: {runtime:.2f} seconds")
    print(f"log10x range: {log10x[0]:.2f} to {log10x[-1]:.2f}")
    print(f"alpha_inj range: {alpha_inj_grid[0]:.4f} to {alpha_inj_grid[-1]:.4f}")
    print(f"log10_factor: min={np.log10(factors).min():.4f}, max={np.log10(factors).max():.4f}")


if __name__ == "__main__":
    main()

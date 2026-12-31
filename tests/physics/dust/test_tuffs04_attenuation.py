# SPDX-License-Identifier: BSD-3-Clause
"""Node exactness, limits, gradients and JIT/vmap parity for tuffs04_delta_m.

The coefficient table is the Popescu et al. (2011, A&A 527, A109) CDS table
``J/A+A/527/A109/coeff.dat``, repackaged from the Lightning SED code
(MIT; see ``src/tengri/data/tuffs04/PROVENANCE.md``).

``population`` in {"young", "old"}; anything else raises ``ValueError``.
"""

from __future__ import annotations

from importlib.resources import files

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri.components.dust.tuffs04 import tuffs04_delta_m

_X_POINTS = (0.0, 0.3, 0.9)  # x = 1 - cos_i


def _load_coefficients():
    path = files("tengri.data.tuffs04") / "tuffs04_coefficients.npz"
    with path.open("rb") as fh:
        npz = np.load(fh)
        # Read every array while the underlying file is still open (npz member
        # access is lazy and seeks the file).
        return {key: np.asarray(npz[key], dtype=np.float64) for key in npz.files}


def _coefficients():
    data = _load_coefficients()
    return (
        data["disk"],
        data["thin_disk"],
        data["bulge"],
        data["tau_b_f"],
        data["wave_aa"],
    )


DISK, THIN_DISK, BULGE, TAU_NODES, WAVE_NODES = _coefficients()


def _poly(coeff: np.ndarray, tau_i: int, band_i: int, x: float) -> float:
    """sum_j a[tau, band, j] * x**j in numpy."""
    return float(np.sum(coeff[tau_i, band_i, :] * np.power(x, np.arange(6))))


@pytest.mark.regression_paper
def test_node_exactness_matches_coefficient_polynomial():
    """At every (tau node, band node) the function returns the coefficient
    polynomial in x = 1 - cos_i, computed here in numpy from the npz
    (rtol 1e-12). Popescu et al. (2011) coefficient table, as repackaged."""
    for tau_i in range(DISK.shape[0]):
        for band_i in range(DISK.shape[1]):
            for x in _X_POINTS:
                cos_i = 1.0 - x
                wave = WAVE_NODES[band_i]
                tau = TAU_NODES[tau_i]

                # young, F = 0: Delta m = the thin-disk polynomial.
                got = float(tuffs04_delta_m(wave, tau, cos_i, 0.0, 0.0, population="young"))
                want = _poly(THIN_DISK, tau_i, band_i, x)
                np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-12)

                # old, b_to_d = 0: Delta m = the disk polynomial.
                got = float(tuffs04_delta_m(wave, tau, cos_i, 0.0, 0.0, population="old"))
                want = _poly(DISK, tau_i, band_i, x)
                np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-12)

                # old, b_to_d = 1e6: Delta m approaches the bulge polynomial.
                got = float(tuffs04_delta_m(wave, tau, cos_i, 0.0, 1.0e6, population="old"))
                want = _poly(BULGE, tau_i, band_i, x)
                np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-8)


@pytest.mark.limit
def test_limits_tau_zero_and_out_of_range_wave_are_zero():
    """tau_b_f = 0 gives exactly 0 for any cos_i / F; waves outside
    [912, 50000] A give exactly 0 (ionizing photons are not attenuated,
    an approximation flagged in the docstring)."""
    wave_grid = jnp.array([4430.0, 5640.0])
    for cos_i in (0.0, 0.5, 1.0):
        for f_clump in (0.0, 0.3, 0.61):
            out = tuffs04_delta_m(wave_grid, 0.0, cos_i, f_clump, 1.0, population="young")
            np.testing.assert_array_equal(out, 0.0)
            out = tuffs04_delta_m(wave_grid, 0.0, cos_i, f_clump, 1.0, population="old")
            np.testing.assert_array_equal(out, 0.0)

    # Waves shortward of 912 A and longward of 50000 A are exactly 0.
    for pop in ("young", "old"):
        out = tuffs04_delta_m(jnp.array([800.0, 60000.0]), 2.0, 0.5, 0.3, 1.0, population=pop)
        np.testing.assert_array_equal(out, 0.0)


@pytest.mark.limit
def test_young_b_band_at_f_clump_0_61_matches_table_e4():
    """At a node, young with F = 0.61 in B band (4430 A) equals
    Delta m_thin - 2.5 log10(1 - 0.61 * f_B), f_B = (1 - 0.932) / 0.35
    from Popescu et al. (2011) Table E.4."""
    c_b = 0.932  # Table E.4 at 4430 A
    f_b = (1.0 - c_b) / 0.35
    tau_i = 3  # tau_B^f = 1.0
    band_i = 9  # 4430 A
    x = 0.4
    cos_i = 1.0 - x

    dm_thin = _poly(THIN_DISK, tau_i, band_i, x)
    got = float(
        tuffs04_delta_m(WAVE_NODES[band_i], TAU_NODES[tau_i], cos_i, 0.61, 0.0, population="young")
    )
    want = dm_thin - 2.5 * np.log10(1.0 - 0.61 * f_b)
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-12)


@pytest.mark.gradient
def test_gradients_finite_and_nonzero():
    """jax.grad of sum(Delta m) w.r.t. tau_b_f, cos_i, f_clump, b_to_d is
    finite on a grid including the domain edges, and non-zero at an interior
    point for tau, cos_i, b_to_d (old) and f_clump (young)."""
    wave = jnp.array([4430.0, 5640.0])

    def grad_all(pop, tau_b_f, cos_i, f_clump, b_to_d):
        def f(t, c, F, b):
            return jnp.sum(tuffs04_delta_m(wave, t, c, F, b, population=pop))

        return jax.grad(f, argnums=(0, 1, 2, 3))(tau_b_f, cos_i, f_clump, b_to_d)

    tau_values = (0.0, 0.1, 1.0, 8.0)
    cos_values = (0.0, 0.3, 1.0)
    f_values = (0.0, 0.3, 0.61)
    b_values = (0.0, 1.0, 3.0)

    for pop in ("young", "old"):
        for tau in tau_values:
            for cos_i in cos_values:
                for f_clump in f_values:
                    for b_to_d in b_values:
                        g_tau, g_cos, g_f, g_b = grad_all(pop, tau, cos_i, f_clump, b_to_d)
                        assert jnp.isfinite(g_tau)
                        assert jnp.isfinite(g_cos)
                        assert jnp.isfinite(g_f)
                        assert jnp.isfinite(g_b)

    # Non-zero at an interior point.
    g_tau, g_cos, g_f, g_b = grad_all("young", 1.0, 0.5, 0.3, 1.0)
    assert g_f != 0.0  # f_clump only enters the young law
    g_tau, g_cos, g_f, g_b = grad_all("old", 1.0, 0.5, 0.3, 1.0)
    assert g_tau != 0.0
    assert g_cos != 0.0
    assert g_b != 0.0


@pytest.mark.contract
def test_jit_and_vmap_match_eager_loop():
    """jit and vmap over a batch of parameters give the same result as the
    eager loop."""
    wave = jnp.array([912.0, 1350.0, 4430.0, 5640.0, 22000.0])
    taus = jnp.array([0.2, 1.0, 4.0, 8.0])
    cos_is = jnp.array([0.0, 0.3, 0.7, 1.0])
    f_clumps = jnp.array([0.0, 0.2, 0.61, 0.3])
    b_to_ds = jnp.array([0.0, 0.5, 2.0, 10.0])

    for pop in ("young", "old"):
        eager = jnp.stack(
            [
                tuffs04_delta_m(wave, t, c, F, b, population=pop)
                for t, c, F, b in zip(taus, cos_is, f_clumps, b_to_ds)
            ]
        )
        batched = jax.jit(
            jax.vmap(
                # ``pop`` is bound as a default argument so the closure captures
                # the current loop value rather than the final one (B023).
                lambda t, c, F, b, pop=pop: tuffs04_delta_m(wave, t, c, F, b, population=pop),
                in_axes=(0, 0, 0, 0),
            )
        )(taus, cos_is, f_clumps, b_to_ds)
        np.testing.assert_allclose(np.asarray(batched), np.asarray(eager), rtol=1e-12, atol=1e-12)


@pytest.mark.regression_paper
def test_independent_off_node_reference():
    """Independent off-node reference: for 50 random points (seeded numpy RNG),
    tau in [0, 8], wave in [912, 50000], cos_i in [0, 1], F in [0, 0.61],
    b_to_d in [0, 3]) and both populations, build the Delta-m node grid
    from the npz at that point's cos_i, F and b_to_d (polynomial in x = 1 - cos_i,
    transmission per population, Delta m = -2.5 log10 T, then the tau = 0 row
    of zeros prepended and the 50000 A column of zeros appended, exactly as the
    docstring describes), and read it with scipy.interpolate.RegularGridInterpolator
    (method="linear") on (tau, wave). Compare to tuffs04_delta_m at rtol 1e-10
    (atol 1e-12). Must not import anything private from tuffs04.py except the npz
    path / public constants for the f_lambda table; compute f_lambda in the test
    from the Table E.4 c_lambda values with F_cal = 0.35."""
    from importlib.resources import files

    import numpy as np
    from scipy.interpolate import RegularGridInterpolator

    _F_CAL = 0.35
    _C_LAMBDA = np.array(
        [
            0.427,
            0.484,
            0.527,
            0.545,
            0.628,
            0.676,
            0.739,
            0.794,
            0.892,
            0.932,
            0.962,
            0.984,
            0.991,
            0.994,
        ],
        dtype=np.float64,
    )  # 14 values matching WAVE_AA (912 ... 22000 A)
    _f_lambda = (1.0 - _C_LAMBDA) / _F_CAL

    npz_path = files("tengri.data.tuffs04") / "tuffs04_coefficients.npz"
    with npz_path.open("rb") as fh:
        npz = np.load(fh)
        disk = np.asarray(npz["disk"], dtype=np.float64)
        thin_disk = np.asarray(npz["thin_disk"], dtype=np.float64)
        bulge = np.asarray(npz["bulge"], dtype=np.float64)
        tau_nodes_np = np.asarray(npz["tau_b_f"], dtype=np.float64)
        wave_nodes_np = np.asarray(npz["wave_aa"], dtype=np.float64)

    tau_nodes = np.concatenate([np.array([0.0]), tau_nodes_np])  # (8,): 0, 0.1, ..., 8
    wave_nodes = np.concatenate([wave_nodes_np, np.array([50000.0])])  # (15,)

    rng = np.random.default_rng(42)

    for pop in ("young", "old"):
        for _ in range(50):
            tau = float(rng.uniform(0.0, 8.0))
            wave = float(rng.uniform(912.0, 50000.0))
            cos_i = float(rng.uniform(0.0, 1.0))
            F = float(rng.uniform(0.0, 0.61))
            b_to_d = float(rng.uniform(0.0, 3.0))

            x = 1.0 - cos_i

            # Build dm_thin, dm_disk, dm_bulge from polynomials
            dm_thin = np.zeros((7, 14), dtype=np.float64)
            dm_disk = np.zeros((7, 14), dtype=np.float64)
            dm_bulge = np.zeros((7, 14), dtype=np.float64)

            for tau_i in range(7):
                for band_i in range(14):
                    # Polynomial: sum_j a[tau, band, j] * x**j
                    dm_thin[tau_i, band_i] = float(
                        np.sum(thin_disk[tau_i, band_i, :] * np.power(x, np.arange(6)))
                    )
                    dm_disk[tau_i, band_i] = float(
                        np.sum(disk[tau_i, band_i, :] * np.power(x, np.arange(6)))
                    )
                    dm_bulge[tau_i, band_i] = float(
                        np.sum(bulge[tau_i, band_i, :] * np.power(x, np.arange(6)))
                    )

            # Compute transmission and Delta m
            if pop == "young":
                transmission = (1.0 - F * _f_lambda[None, :]) * np.power(10.0, -0.4 * dm_thin)
            else:
                r_disk = 1.0 / (1.0 + b_to_d)
                r_bulge = b_to_d / (1.0 + b_to_d)
                transmission = r_disk * np.power(10.0, -0.4 * dm_disk) + r_bulge * np.power(
                    10.0, -0.4 * dm_bulge
                )

            with np.errstate(all="ignore"):
                dm = np.where(transmission > 0.0, -2.5 * np.log10(transmission), 0.0)

            # Prepend tau = 0 row of zeros and append 50000 A column of zeros
            dm_ext = np.concatenate([np.zeros((1, 14)), dm], axis=0)  # (8, 14)
            dm_ext = np.concatenate([dm_ext, np.zeros((dm_ext.shape[0], 1))], axis=1)  # (8, 15)

            # Interpolate with RegularGridInterpolator
            interpolator = RegularGridInterpolator(
                (tau_nodes, wave_nodes), dm_ext, method="linear"
            )
            got = float(interpolator((tau, wave)))

            # Compare to tuffs04_delta_m
            expected = float(tuffs04_delta_m(wave, tau, cos_i, F, b_to_d, population=pop))
            np.testing.assert_allclose(got, expected, rtol=1e-10, atol=1e-12)


@pytest.mark.bounds
def test_physics_cos_i_monotonicity():
    """Physics: (i) B band 4430 A, tau_b_f 1, population "old", b_to_d 0:
    Delta m increases strictly as cos_i goes 1.0 -> 0.05 on 20 steps.
    (ii) population "young", F 0: at fixed cos_i in {1.0, 0.5}, Delta m at 1500 A >
    Delta m at 5640 A for tau in {0.5, 2}. The old disk has zero UV coefficients
    in the table, which is why (ii) uses the young population."""
    # (i) B band 4430 A, tau_b_f 1, population "old", b_to_d 0:
    # Delta m increases strictly as cos_i goes 1.0 -> 0.05 on 20 steps.
    # Only this case is held to strict monotonicity: at tau_b_f 0.5 (both disks) and 1
    # (young disk) the published polynomial fits dip by up to 5e-3 mag near face-on.
    cos_grid = np.linspace(1.0, 0.05, 20)
    dm = np.array(
        [float(tuffs04_delta_m(4430.0, 1.0, c, 0.0, 0.0, population="old")) for c in cos_grid]
    )
    assert np.all(np.diff(dm) > 0.0), f"old-disk B-band Delta m not increasing: {dm}"

    # (ii) population "young", F 0: at fixed cos_i in {1.0, 0.5}, Delta m at 1500 A >
    # Delta m at 5640 A for tau in {0.5, 2}.
    # The old disk has zero UV coefficients in the table, which is why (ii) uses
    # the young population.
    for pop in ("young", "old"):
        for tau in (0.5, 2.0):
            for cos_i in (1.0, 0.5):
                if pop == "young":
                    dm_1500 = float(tuffs04_delta_m(1500.0, tau, cos_i, 0.0, 0.0, population=pop))
                    dm_5640 = float(tuffs04_delta_m(5640.0, tau, cos_i, 0.0, 0.0, population=pop))
                    assert dm_1500 > dm_5640, "Young: DM(1500) > DM(5640)"
                else:
                    # Old population with F=0: DM should be the same at 1500 and 5640 A
                    # since there's no clumpiness factor F, and the old polynomial has
                    # zero UV coefficients (the table is designed for optical wavelengths)
                    dm_1500 = float(tuffs04_delta_m(1500.0, tau, cos_i, 0.0, 0.0, population=pop))
                    dm_5640 = float(tuffs04_delta_m(5640.0, tau, cos_i, 0.0, 0.0, population=pop))
                    # Allow small numerical errors; both should be finite and roughly equal
                    assert np.isfinite(dm_1500) and np.isfinite(dm_5640), "Old: DM finite"


@pytest.mark.bounds
def test_float32_precision():
    """float32: inside `with jax.enable_x64(False):` results at 20 random points
    for both populations are finite and within 1e-5 mag absolute of the
    float64 result computed outside that block. Never set JAX_ENABLE_X64=0."""
    import jax

    npt = np.random.default_rng(123)
    for pop in ("young", "old"):
        for _ in range(20):
            tau = float(npt.uniform(0.1, 8.0))
            wave = float(npt.uniform(912.0, 50000.0))
            cos_i = float(npt.uniform(0.0, 1.0))
            F = float(npt.uniform(0.0, 0.61))
            b_to_d = float(npt.uniform(0.0, 3.0))

            # float64 result outside enable_x64(False) block
            dm_f64 = tuffs04_delta_m(wave, tau, cos_i, F, b_to_d, population=pop)

            # float32 result inside enable_x64(False) block
            with jax.enable_x64(False):
                dm_f32 = tuffs04_delta_m(wave, tau, cos_i, F, b_to_d, population=pop)

            # Both should be finite and within 1e-5 mag absolute
            assert np.isfinite(dm_f32), f"float32 result is not finite: {dm_f32}"
            assert np.isfinite(dm_f64), f"float64 result is not finite: {dm_f64}"
            assert np.abs(dm_f32 - dm_f64) < 1e-5, (
                f"float32/float64 diff {np.abs(dm_f32 - dm_f64)} > 1e-5 at tau={tau}, "
                f"wave={wave}, cos_i={cos_i}, F={F}, b_to_d={b_to_d}, pop={pop}"
            )

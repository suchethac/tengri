# SPDX-License-Identifier: BSD-3-Clause
"""The H2 level table ``data/h2_levels.h5`` and the solver that builds it (#3999)."""

import importlib.util
import pathlib

import h5py
import numpy as np
import pytest
from scipy.interpolate import CubicSpline

from tengri._data_setup import data_path

_SCRIPT = pathlib.Path(__file__).resolve().parents[3] / "scripts" / "build_h2_level_table.py"


@pytest.fixture(scope="module")
def build():
    spec = importlib.util.spec_from_file_location("build_h2_level_table", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def table():
    with h5py.File(data_path("h2_levels.h5")) as f:
        out = {name: f[name][()].astype(float) for name in f if isinstance(f[name], h5py.Dataset)}
        for group in ("k_H2", "log_b"):
            out[group] = {name: f[group][name][()].astype(float) for name in f[group]}
        out["He_per_H2"] = float(f.attrs["He_per_H2"])
        out["default_rates"] = f.attrs["default_rates"]
    return out


RATE_SETS = ("wan2018", "flower_roueff1998")

#: b_J for J = 2 to 9, H2 colliders only, from the grid of Neufeld 2026
#: (arXiv:2607.03816, doi:10.5281/zenodo.20663618), keyed by (log T, log n_H2).
_NEUFELD = {
    (2.5, 4): [1.01, 0.975, 0.729, 0.233, 0.0366, 0.00271, 0.000136, np.nan],
    (2.5, 6): [1.0, 1.0, 0.996, 0.969, 0.837, 0.516, 0.206, 0.0513],
    (2.7, 5): [1.0, 1.0, 0.987, 0.898, 0.611, 0.248, 0.0639, 0.00956],
    (3.0, 4): [1.06, 1.06, 1.01, 0.834, 0.468, 0.164, 0.0345, 0.00493],
    (3.0, 5): [1.01, 1.01, 1.01, 0.988, 0.904, 0.7, 0.397, 0.158],
    (3.0, 6): [1.0, 1.0, 1.0, 1.0, 0.99, 0.96, 0.878, 0.714],
    (3.3, 4): [1.15, 1.15, 1.13, 1.07, 0.9, 0.595, 0.288, 0.0976],
    (3.3, 5): [1.04, 1.04, 1.04, 1.03, 1.01, 0.959, 0.836, 0.631],
}


@pytest.mark.regression_paper
def test_level_data(table):
    """Weights carry the ortho spin factor 3; S(0), S(1), S(3) wavelengths and A.

    A values: Wolniewicz et al. 1998. Wavelengths: the measured transitions, not differences
    of the rounded level energies, which are 20 km/s off at S(0).
    """
    j = np.arange(16)
    np.testing.assert_array_equal(table["g"], (2 * j + 1) * np.where(j % 2, 3, 1))
    np.testing.assert_allclose(table["wave_um"][[2, 3, 5]], [28.2188, 17.0348, 9.6649], rtol=1e-5)
    np.testing.assert_allclose(table["A"][[2, 3, 5]], [2.942e-11, 4.760e-10, 9.833e-9], rtol=1e-6)


@pytest.mark.contract
def test_both_rate_sets_are_there_and_wan_is_the_default(table):
    """The owner's choice on #3999: both H2-H2 rate sets, Wan et al. 2018 by default."""
    assert table["default_rates"] == "wan2018"
    assert set(table["log_b"]) == set(table["k_H2"]) == set(RATE_SETS)


@pytest.mark.regression_paper
@pytest.mark.parametrize(
    "rates, up, para, ortho",
    [
        ("wan2018", 4, 3.4147e-12, 3.8277e-12),
        ("wan2018", 9, 1.1123e-13, 1.4321e-13),
        ("flower_roueff1998", 4, 4.7e-12, 5.7e-12),
        ("flower_roueff1998", 9, 4.6e-13, 5.7e-13),
    ],
)
def test_rates_match_the_source_tables(table, rates, up, para, ortho):
    """J -> J-2 at 1000 K for para and ortho H2 colliders [cm^3/s], combined 1:3.

    Wan et al. 2018 and Flower & Roueff 1998, 1999, as tabulated in the input files.
    """
    i = np.flatnonzero(np.isclose(table["log_T"], 3.0))[0]
    k = table["k_H2"][rates][i, up, up - 2]
    np.testing.assert_allclose(k, 0.25 * para + 0.75 * ortho, rtol=1e-4)


@pytest.mark.limit
@pytest.mark.parametrize("rates", RATE_SETS)
def test_lte_at_high_density(build, table, rates):
    """b_J -> 1 at high density, and 1 - b_J falls as 1/n_H2 on the way."""
    dev = np.abs(
        10
        ** build.solve_log_b(
            10 ** table["log_T"], np.array([1e15, 1e16, 1e19]), table["k_H2"][rates], table
        )
        - 1
    )
    assert dev[:, 2].max() < 1e-6
    far = dev[:, 0] > 1e-9
    assert far.any()
    np.testing.assert_allclose(dev[:, 0][far], 10.0 * dev[:, 1][far], rtol=1e-3)


@pytest.mark.bounds
@pytest.mark.parametrize("rates", RATE_SETS)
def test_solution_balances_every_level(build, table, rates):
    """Gain equals loss for each level: the net flow is zero against the gross flow."""
    t, n = 10 ** table["log_T"][[0, 10, 20, 32]], np.array([1e2, 1e5, 1e8])
    k = table["k_H2"][rates][[0, 10, 20, 32]]
    pop = 10 ** build.solve_log_b(t, n, k, table)
    boltzmann = table["g"] * np.exp(-table["E_K"] / t[:, None])
    for parity in (0, 1):
        js = np.arange(parity, 16, 2)
        x = pop[..., js] * boltzmann[:, None, js]
        down = k[:, js[:, None], js][:, None] * n[:, None, None]
        ratio = boltzmann[:, js, None] / boltzmann[:, None, js]
        up = np.swapaxes(down * ratio[:, None], -1, -2)
        rate = down + up
        rate[..., np.arange(1, js.size), np.arange(js.size - 1)] += table["A"][js[1:]]
        gain = np.einsum("...i,...ij->...j", x, rate)
        loss = x * rate.sum(-1)
        np.testing.assert_allclose(gain, loss, rtol=1e-10)


@pytest.mark.regression_paper
@pytest.mark.parametrize("log_t, log_n", sorted(_NEUFELD))
def test_agrees_with_neufeld_2026(build, table, log_t, log_n):
    """b_J of Neufeld 2026 (arXiv:2607.03816) to 0.02 absolute; measured: 0.017 at most.

    The points are shared nodes of both grids. Both use the Flower & Roueff rates, so
    this checks the solver and the rate interpolation, not the rates.
    """
    i = np.flatnonzero(np.isclose(table["log_T"], log_t))
    b = 10 ** build.solve_log_b(
        10 ** table["log_T"][i],
        np.array([10.0**log_n]),
        table["k_H2"]["flower_roueff1998"][i],
        table,
    )
    ref = np.array(_NEUFELD[log_t, log_n])
    use = np.isfinite(ref)
    np.testing.assert_allclose(b[0, 0, 2:10][use], ref[use], atol=0.02, rtol=0)


@pytest.mark.contract
@pytest.mark.parametrize("rates", RATE_SETS)
def test_table_is_the_solver_output(build, table, rates):
    """The stored ``log_b`` follows from the stored rates and the He/H2 of the script."""
    assert table["He_per_H2"] == build.HE_PER_H2
    k = table["k_H2"][rates] + table["He_per_H2"] * table["k_He"]
    log_b = build.solve_log_b(10 ** table["log_T"], 10 ** table["log_n_H2"], k, table)
    np.testing.assert_allclose(table["log_b"][rates], log_b, atol=1e-5, rtol=0)


@pytest.mark.bounds
@pytest.mark.parametrize("rates", RATE_SETS)
def test_grid_is_fine_enough(build, table, rates):
    """Bilinear interpolation of log b at cell centers is good to 1% for J <= 9."""
    log_t = 0.5 * (table["log_T"][1:] + table["log_T"][:-1])
    log_n = 0.5 * (table["log_n_H2"][1:] + table["log_n_H2"][:-1])
    k = table["k_H2"][rates] + table["He_per_H2"] * table["k_He"]
    log_k = np.log(np.where(k > 0, k, 1.0))
    k_mid = np.where(k[0] > 0, np.exp(CubicSpline(table["log_T"], log_k)(log_t)), 0.0)
    exact = build.solve_log_b(10**log_t, 10**log_n, k_mid, table)
    lb = table["log_b"][rates]
    center = 0.25 * (lb[1:, 1:] + lb[1:, :-1] + lb[:-1, 1:] + lb[:-1, :-1])
    use = exact[..., :10] > -2
    assert np.abs(10 ** (center - exact)[..., :10][use] - 1).max() < 0.01

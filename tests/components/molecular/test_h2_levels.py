# SPDX-License-Identifier: BSD-3-Clause
"""Non-LTE H2 level populations and the level data behind them (#3999)."""

from importlib.resources import files

import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri.components.molecular.h2_levels import (
    H2_RATE_SETS,
    h2_departure_coefficients,
    load_h2_levels,
)
from tengri.config.exceptions import ConfigError, ParameterError
from tests._jit_parity import assert_jit_matches_eager

LADDERS = np.array([np.arange(0, 16, 2), np.arange(1, 16, 2)])
TEMPERATURE = np.array([100.0, 316.0, 1000.0, 3900.0])


def by_level(ladders):
    """(2, n_t, 8) para and ortho ladders to (n_t, 16) in order of J."""
    out = np.empty((ladders.shape[1], 16))
    out[:, LADDERS[0]], out[:, LADDERS[1]] = np.asarray(ladders)
    return out


def h2_only(levels):
    return levels._replace(k_he=0.0 * levels.k_he)


@pytest.fixture(scope="module")
def data():
    with h5py.File(files("tengri.data.h2_levels") / "h2_levels.h5") as f:
        out = {}
        f.visititems(
            lambda name, d: (
                out.update({name: d[()].astype(float)}) if isinstance(d, h5py.Dataset) else None
            )
        )
    return out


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
def test_level_data(data):
    """Weights carry the ortho spin factor 3; S(0), S(1), S(3) wavelengths and A.

    A values: Wolniewicz et al. 1998. Wavelengths: the measured transitions, not differences
    of the rounded level energies, which are 20 km/s off at S(0).
    """
    j = np.arange(16)
    np.testing.assert_array_equal(data["g"], (2 * j + 1) * np.where(j % 2, 3, 1))
    np.testing.assert_allclose(data["wave_um"][[2, 3, 5]], [28.2188, 17.0348, 9.6649], rtol=1e-5)
    np.testing.assert_allclose(data["A"][[2, 3, 5]], [2.942e-11, 4.760e-10, 9.833e-9], rtol=1e-6)


@pytest.mark.regression_paper
@pytest.mark.parametrize(
    "table, up, value",
    [
        ("k_H2/wan2018", 4, 0.25 * 3.4147e-12 + 0.75 * 3.8277e-12),
        ("k_H2/wan2018", 9, 0.25 * 1.1123e-13 + 0.75 * 1.4321e-13),
        ("k_H2/flower_roueff1998", 4, 0.25 * 4.7e-12 + 0.75 * 5.7e-12),
        ("k_H2/flower_roueff1998", 9, 0.25 * 4.6e-13 + 0.75 * 5.7e-13),
        ("k_H", 4, 4.001e-12),
        ("k_H", 9, 5.385e-12),
    ],
)
def test_rates_match_the_source_tables(data, table, up, value):
    """J -> J-2 at 1000 K [cm^3/s]; para and ortho H2 colliders are combined 1:3.

    Wan et al. 2018, Flower & Roueff 1998, 1999 and Lique 2015, as tabulated.
    """
    i = np.flatnonzero(np.isclose(data["log_T"], 3.0))[0]
    np.testing.assert_allclose(data[table][i, up, up - 2], value, rtol=1e-4)


@pytest.mark.contract
def test_wan_is_the_default_rate_set():
    """The owner's choice on #3999: both H2-H2 rate sets, Wan et al. 2018 by default."""
    assert H2_RATE_SETS == ("wan2018", "flower_roueff1998")
    default, wan, flower = (
        np.asarray(load_h2_levels([1000.0], *args).k_h2) for args in ((), *zip(H2_RATE_SETS))
    )
    np.testing.assert_array_equal(default, wan)
    assert np.abs(flower / np.where(wan > 0, wan, 1.0)).max() > 2.0


@pytest.mark.contract
def test_bad_input_is_refused():
    with pytest.raises(ParameterError, match="wan2018, flower_roueff1998"):
        load_h2_levels([1000.0], "lee2008")
    for temperature in (90.0, 4100.0):
        with pytest.raises(ConfigError, match="100 to 3981 K"):
            load_h2_levels([500.0, temperature])


@pytest.mark.contract
@pytest.mark.parametrize("temperature", [-100.0, 0.0, float("nan"), float("inf")])
def test_non_physical_temperature_is_refused(temperature):
    """A temperature that is not finite and positive raises, instead of NaN level data."""
    with pytest.raises(ConfigError, match="finite and positive"):
        load_h2_levels([500.0, temperature])


def _level_file_copy(tmp_path, monkeypatch, edit):
    """Point the loader at a copy of the level file after ``edit(h5_file)``."""
    import shutil

    from tengri.components.molecular import h2_levels as module

    source = files("tengri.data.h2_levels") / "h2_levels.h5"
    target = tmp_path / "h2_levels.h5"
    shutil.copyfile(str(source), target)
    with h5py.File(target, "r+") as f:
        edit(f)
    monkeypatch.setattr(module, "files", lambda package: tmp_path)


@pytest.mark.contract
@pytest.mark.parametrize("bad", [float("nan"), -1e-12])
def test_a_non_finite_or_negative_rate_is_refused(tmp_path, monkeypatch, bad):
    def edit(f):
        k = f["k_H"][()]
        k[3, 5, 3] = bad  # J = 5 -> 3 at grid node 3
        f["k_H"][...] = k

    _level_file_copy(tmp_path, monkeypatch, edit)
    with pytest.raises(ConfigError, match="k_H"):
        load_h2_levels([500.0])


@pytest.mark.contract
def test_a_rate_zero_at_any_grid_node_is_closed_at_every_temperature(tmp_path, monkeypatch):
    """A transition missing from one grid node is not splined through zero."""
    shipped = load_h2_levels([500.0, 1500.0])
    k_h = np.asarray(shipped.k_h)
    ladder, upper, lower = 1, 2, 1  # ortho ladder: J = 5 is level 2, J = 3 is level 1
    assert np.all(k_h[ladder, :, upper, lower] > 0.0)

    def edit(f):
        k = f["k_H"][()]
        k[len(k) // 2, 5, 3] = 0.0  # zero at a middle node only, not at node 0
        f["k_H"][...] = k

    _level_file_copy(tmp_path, monkeypatch, edit)
    edited = load_h2_levels([500.0, 1500.0])
    assert np.all(np.asarray(edited.k_h)[ladder, :, upper, lower] == 0.0)


@pytest.mark.limit
@pytest.mark.parametrize("rates", H2_RATE_SETS)
def test_lte_at_high_density(rates):
    """b_J -> 1 at high density, and 1 - b_J falls as 1/n_H2 on the way."""
    levels = load_h2_levels(TEMPERATURE, rates)
    low, high, limit = (
        np.abs(np.asarray(h2_departure_coefficients(n, 0.0, levels)) - 1)
        for n in (1e15, 1e16, 1e19)
    )
    assert limit.max() < 1e-6
    far = low > 1e-9
    assert far.any()
    np.testing.assert_allclose(low[far], 10.0 * high[far], rtol=1e-3)


@pytest.mark.limit
def test_only_the_hydrogen_density_matters_in_atomic_gas():
    """With H2 a trace species, b_J depends on n(H) and not on n(H2)."""
    levels = load_h2_levels(TEMPERATURE)
    a, b = (np.asarray(h2_departure_coefficients(1e4 / h, h, levels)) for h in (1e8, 1e9))
    np.testing.assert_allclose(a, b, rtol=1e-5)


@pytest.mark.bounds
@pytest.mark.parametrize("rates", H2_RATE_SETS)
@pytest.mark.parametrize("h_to_h2", [0.0, 0.1, 10.0])
def test_solution_balances_every_level(data, rates, h_to_h2):
    """Gain equals loss for each level, with the rate matrix built here from the file."""
    levels = load_h2_levels(10 ** data["log_T"][::8], rates)
    t = 10 ** data["log_T"][::8]
    k = data[f"k_H2/{rates}"] + 0.1 * (2 + h_to_h2) * data["k_He"] + h_to_h2 * data["k_H"]
    boltzmann = data["g"] * np.exp(-data["E_K"] / t[:, None])
    for n_h2 in (1e2, 1e5, 1e8):
        x = by_level(h2_departure_coefficients(n_h2, h_to_h2, levels)) * boltzmann
        down = n_h2 * k[::8]
        rate = down + np.swapaxes(down, 1, 2) * boltzmann[:, None, :] / boltzmann[:, :, None]
        rate[:, np.arange(2, 16), np.arange(14)] += data["A"][2:]
        np.testing.assert_allclose(
            np.einsum("ti,tij->tj", x, rate), x * rate.sum(-1), rtol=1e-6, atol=0
        )


@pytest.mark.regression_paper
@pytest.mark.parametrize("log_t, log_n", sorted(_NEUFELD))
def test_agrees_with_neufeld_2026(log_t, log_n):
    """b_J of Neufeld 2026 (arXiv:2607.03816) to 0.02 absolute; measured: 0.017 at most.

    Both use the Flower & Roueff rates, so this checks the solver and the rate
    interpolation, not the rates.
    """
    levels = h2_only(load_h2_levels([10.0**log_t], "flower_roueff1998"))
    b = by_level(h2_departure_coefficients(10.0**log_n, 0.0, levels))[0, 2:10]
    ref = np.array(_NEUFELD[log_t, log_n])
    use = np.isfinite(ref)
    np.testing.assert_allclose(b[use], ref[use], atol=0.02, rtol=0)


@pytest.mark.contract
def test_float32_matches_float64():
    levels = load_h2_levels(TEMPERATURE)
    b64 = np.asarray(h2_departure_coefficients(1e4, 0.1, levels))
    with jax.enable_x64(False):
        single = jax.tree.map(lambda x: jnp.asarray(np.asarray(x), jnp.float32), levels)
        b32 = h2_departure_coefficients(jnp.float32(1e4), jnp.float32(0.1), single)
        assert b32.dtype == jnp.float32
    np.testing.assert_allclose(np.asarray(b32, float), b64, rtol=5e-6)


@pytest.mark.gradient
def test_gradients_under_jit():
    """d ln b / d (log n_H2, log H/H2) against central differences."""
    levels = load_h2_levels(TEMPERATURE)

    def ln_b(x):
        return jnp.log(h2_departure_coefficients(10.0 ** x[0], 10.0 ** x[1], levels))

    x = jnp.array([4.5, -1.1])
    grad = assert_jit_matches_eager(jax.jacrev(ln_b), x)
    for i in range(2):
        step = 1e-5 * jnp.eye(2)[i]
        numeric = (ln_b(x + step) - ln_b(x - step)) / 2e-5
        np.testing.assert_allclose(grad[..., i], numeric, atol=1e-7, rtol=1e-6)

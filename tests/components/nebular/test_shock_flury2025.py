# SPDX-License-Identifier: BSD-3-Clause
"""Flury et al. (2025) MAPPINGS V shock grid as a second shock library (#3993).

The grid is complete over (Z/Zsun, v, log n, log10 B): 8 x 9 x 6 x 4 nodes and 218
lines for each of the shock, precursor and combined components. The kernel reads it
with node-exact PCHIP on all four axes; ``shock_model="flury2025"`` selects it.
"""

from __future__ import annotations

import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri.components.nebular import shock as shock_module
from tengri.components.nebular._params import SHOCK_LOGZ_GAS_HULL
from tengri.components.nebular.shock import (
    _load_flury2025_shock_grid,
    _shock_grid,
    _shock_line_arrays,
    compute_shock_sed,
    load_shock_template_grid,
    population_envelope,
    shock_line_ratios,
)
from tengri.components.nebular.shock_model import ShockNebular, ShockNebularConfig
from tengri.protocols.component import ForwardState
from tests._data_skip import FLURY2025_SHOCK_GRID, requires_flury2025_shock

pytestmark = [pytest.mark.contract, requires_flury2025_shock]

_COMPONENTS = ("shock", "precursor", "combined")
_POINT = {  # off every node of the grid
    "shock_logZ_gas": -0.4,
    "shock_velocity": 230.0,
    "shock_log_density": 2.5,
    "shock_b_over_sqrt_n": 0.3,
}
_NODE = {  # interior node: Z/Zsun = 0.5, 150 km/s, log n = 2, B = 1 uG
    "shock_logZ_gas": float(np.log10(0.5)),
    "shock_velocity": 150.0,
    "shock_log_density": 2.0,
    "shock_b_over_sqrt_n": 1.0,
}
_STEP = {
    "shock_logZ_gas": 1e-5,
    "shock_velocity": 1e-3,
    "shock_log_density": 1e-5,
    "shock_b_over_sqrt_n": 1e-5,
}


def _ratios(component="combined", **kwargs):
    point = {**_POINT, **kwargs}
    return shock_line_ratios(shock_model="flury2025", shock_component=component, **point)


def _vector(component="combined", **kwargs):
    return jnp.stack(list(_ratios(component, **kwargs).values()))


@pytest.fixture(scope="module")
def h5():
    with h5py.File(FLURY2025_SHOCK_GRID, "r") as f:
        yield {k: f[k][()] for k in f}


@pytest.fixture(scope="module")
def grid():
    return _shock_grid("flury2025")


# ── The loaded grid ───────────────────────────────────────────────


def test_loaded_grid_has_the_mappings_keys_and_linear_b_axis(grid, h5):
    """``b_axis`` is absolute B in uG, as for MAPPINGS V; both models share one dict shape."""
    mappings = _shock_grid("mappings")
    applicable = set(mappings) - {"abundance_names"} - {k for k in mappings if k.endswith("_mask")}
    assert applicable <= set(grid)
    np.testing.assert_allclose(np.asarray(grid["b_axis"]), [1e-4, 1e-1, 1.0, 10.0], rtol=1e-6)
    np.testing.assert_allclose(
        np.asarray(grid["logZ_axis"]), np.log10(h5["z_zsun_axis"]), rtol=0, atol=1e-6
    )
    assert len(grid["line_names"]) == len(grid["line_wavelengths_aa"]) == 218
    assert "HA_6563A" in grid["line_names"]
    assert "Hb_4861A" in grid["line_names"]
    assert "H1r_6563A" not in grid["line_names"]


def test_line_wavelengths_follow_the_label_convention(grid):
    """Optical labels are vacuum Angstrom at load; [O III] 88 um takes the generated value.

    The label 88.36 um is rounded; the generated vacuum value sits inside its 100 A quantum.
    """
    from tengri.components.nebular._flury_infrared_wavelengths import FLURY_INFRARED_VACUUM_AA

    waves = dict(zip(grid["line_names"], np.asarray(grid["line_wavelengths_aa"]), strict=True))
    assert waves["O3_5007A"] == pytest.approx(5008.24, abs=0.02)
    assert waves["HA_6563A"] == pytest.approx(6564.61, abs=0.02)
    assert waves["O3_8836um"] == pytest.approx(FLURY_INFRARED_VACUUM_AA["O3_8836um"], abs=0.1)
    assert abs(waves["O3_8836um"] - 883600.0) < 100.0


def test_infrared_labels_take_the_generated_vacuum_wavelengths(grid):
    """Every um line carries the generated vacuum value, the rest the rounded label."""
    from tengri.components.nebular._flury_infrared_wavelengths import (
        FLURY_INFRARED_UNRESOLVED,
        FLURY_INFRARED_VACUUM_AA,
    )

    waves = dict(zip(grid["line_names"], np.asarray(grid["line_wavelengths_aa"]), strict=True))
    um = [n for n in grid["line_names"] if n.endswith("um")]
    assert len(um) == len(FLURY_INFRARED_VACUUM_AA) + len(FLURY_INFRARED_UNRESOLVED)
    for name in um:
        if name in FLURY_INFRARED_VACUUM_AA:
            assert waves[name] == pytest.approx(FLURY_INFRARED_VACUUM_AA[name], abs=0.01)
        else:
            assert name in FLURY_INFRARED_UNRESOLVED
            assert waves[name] == float(name.split("_")[-1][:-2]) * 100.0


def test_paschen_alpha_is_the_rydberg_wavelength(grid):
    """Pa-alpha (4 -> 3) sits at the hydrogen Rydberg value to 0.01 A."""
    from scipy.constants import Rydberg, m_e, m_p

    r_h = Rydberg / (1.0 + m_e / m_p)
    expected = 1.0 / (r_h * (1.0 / 9.0 - 1.0 / 16.0)) * 1.0e10
    waves = dict(zip(grid["line_names"], np.asarray(grid["line_wavelengths_aa"]), strict=True))
    assert waves["H1r_0187um"] == pytest.approx(expected, abs=0.01)


def test_missing_file_names_the_build_script(monkeypatch, tmp_path):
    """A missing grid raises ``FileNotFoundError`` that names the build script."""
    monkeypatch.setattr("tengri._data_setup.find_data", lambda name: None)
    monkeypatch.chdir(tmp_path)
    _load_flury2025_shock_grid.cache_clear()
    try:
        with pytest.raises(FileNotFoundError, match="build_flury2025_shock_grids"):
            _load_flury2025_shock_grid()
    finally:
        monkeypatch.undo()
        _load_flury2025_shock_grid.cache_clear()


# ── Nodes reproduce the file ──────────────────────────────────────


@pytest.mark.parametrize("component", _COMPONENTS)
def test_every_node_reproduces_the_h5_cube(component, grid, h5):
    """All 1728 nodes of each component return the stored ratios of the h5 file."""
    cube = h5[f"{component}_ratios"]
    zz, nn, vv, bb = np.meshgrid(
        np.asarray(grid["logZ_axis"]),
        np.asarray(grid["log_density_cm3"]),
        np.asarray(grid["velocities_kms"]),
        np.asarray(grid["b_axis"]),
        indexing="ij",
    )

    def read(z, n, v, b):
        return jnp.stack(
            list(
                shock_line_ratios(
                    v,
                    shock_log_density=n,
                    shock_b_over_sqrt_n=b,
                    shock_component=component,
                    shock_model="flury2025",
                    shock_logZ_gas=z,
                ).values()
            )
        )

    got = jax.jit(jax.vmap(read))(*(a.ravel() for a in (zz, nn, vv, bb)))
    np.testing.assert_allclose(
        np.asarray(got), cube.reshape(-1, cube.shape[-1]), rtol=1e-5, atol=1e-9
    )


# Literal values read from the Zenodo CSV files: logHB and three lines at two nodes.
# Node 1: Z/Zsun = 1, log n = 2, v = 300 km/s, log10 B = 0. Node 2: 0.05, 5, 50, -4.
_CSV = {
    ("shock", (5, 2, 5, 2)): (-2.08936, 2.95915, 1.13309, 0.001225),
    ("precursor", (5, 2, 5, 2)): (-2.68208, 3.10907, 14.2371, 2.79196),
    ("combined", (5, 2, 5, 2)): (-1.990566, 2.989653, 3.799274, 0.569037),
    ("shock", (0, 5, 0, 0)): (-0.896302, 3.85544, 0.0, 0.0),
    ("precursor", (0, 5, 0, 0)): (-4.30863, 4.46679, 0.0, 0.0),
    ("combined", (0, 5, 0, 0)): (-0.896134, 3.855676, 0.0, 0.0),
}


@pytest.mark.parametrize(("component", "index"), list(_CSV))
def test_h5_matches_literal_csv_values(component, index, grid, h5):
    """The built file carries the CSV numbers: logHB, H alpha, [O III] 5007, [O III] 88 um."""
    log_hb, h_alpha, o3_5007, o3_88um = _CSV[component, index]
    names = list(grid["line_names"])
    row = h5[f"{component}_ratios"][index]
    assert h5[f"{component}_hbeta_log_flux"][index] == pytest.approx(log_hb, rel=1e-6)
    assert row[names.index("HA_6563A")] == pytest.approx(h_alpha, rel=1e-6)
    assert row[names.index("O3_5007A")] == pytest.approx(o3_5007, rel=1e-6)
    assert row[names.index("O3_8836um")] == pytest.approx(o3_88um, rel=1e-6)


def test_combined_is_the_hbeta_weighted_sum_of_shock_and_precursor(h5):
    """combined x Hb_combined = shock x Hb_shock + precursor x Hb_precursor, to the CSV digits."""
    weight = {c: 10.0 ** h5[f"{c}_hbeta_log_flux"].astype(float)[..., None] for c in _COMPONENTS}
    ratios = {c: h5[f"{c}_ratios"].astype(float) for c in _COMPONENTS}
    combined = ratios["combined"] * weight["combined"]
    summed = ratios["shock"] * weight["shock"] + ratios["precursor"] * weight["precursor"]
    live = combined > 1e-3 * combined.max(axis=-1, keepdims=True)
    assert live.sum() > 10_000
    np.testing.assert_allclose(summed[live], combined[live], rtol=1e-4)


# ── Interpolation ─────────────────────────────────────────────────


@pytest.mark.parametrize("axis", list(_STEP))
def test_interpolation_is_continuous_across_a_node(axis):
    """One step either side of an interior node moves the line ratios by O(step), not a jump."""
    node = _vector(**_NODE)
    below = _vector(**{**_NODE, axis: _NODE[axis] - _STEP[axis]})
    above = _vector(**{**_NODE, axis: _NODE[axis] + _STEP[axis]})
    scale = float(jnp.max(jnp.abs(node)))
    assert scale > 1.0
    assert float(jnp.max(jnp.abs(above - node))) < 1e-3 * scale
    assert float(jnp.max(jnp.abs(below - node))) < 1e-3 * scale
    # a lookup that ignored the axis would pass the bounds above, so it must also move
    assert float(jnp.max(jnp.abs(above - below))) > 0.0


@pytest.mark.parametrize("b", [0.03, 0.3])
def test_field_is_interpolated_in_log10_b(b, grid, h5):
    """Between B nodes, with the other axes on nodes, the read is a PCHIP in log10 B."""
    from scipy.interpolate import PchipInterpolator

    i_z, i_n, i_v = 5, 2, 5
    cube = h5["combined_ratios"][i_z, i_n, i_v].astype(float)  # (n_B, n_lines)
    expected = PchipInterpolator(np.log10(np.asarray(grid["b_axis"])), cube, axis=0)(np.log10(b))
    got = _vector(
        shock_logZ_gas=float(grid["logZ_axis"][i_z]),
        shock_velocity=float(grid["velocities_kms"][i_v]),
        shock_log_density=float(grid["log_density_cm3"][i_n]),
        shock_b_over_sqrt_n=b,
    )
    np.testing.assert_allclose(np.asarray(got), expected, rtol=1e-5, atol=1e-8)


def test_jit_equals_eager():
    """The jitted kernel returns the eager values."""
    names = list(_ratios())

    def fn(z, v, n, b):
        return jnp.stack(
            list(
                shock_line_ratios(
                    v,
                    shock_log_density=n,
                    shock_b_over_sqrt_n=b,
                    shock_model="flury2025",
                    shock_logZ_gas=z,
                ).values()
            )
        )

    args = (-0.4, 230.0, 2.5, 0.3)
    eager = fn(*args)
    jitted = jax.jit(fn)(*args)
    assert len(names) == eager.shape[0] == 218
    np.testing.assert_allclose(np.asarray(jitted), np.asarray(eager), rtol=1e-12)


@pytest.mark.gradient
@pytest.mark.parametrize("axis", list(_STEP))
def test_gradient_is_finite_nonzero_and_matches_finite_difference(axis):
    """d(ratio)/d(axis) agrees with a central difference on v, log n, B and logZ.

    The B derivative is taken in log10 B, the interpolation coordinate.
    """

    def f(x, line="O3_5007A"):
        point = dict(_POINT)
        point[axis] = 10.0**x if axis == "shock_b_over_sqrt_n" else x
        return _ratios(**point)[line]

    x0 = float(np.log10(_POINT[axis])) if axis == "shock_b_over_sqrt_n" else _POINT[axis]
    h = {"shock_velocity": 1e-3}.get(axis, 1e-5)
    for line in ("O3_5007A", "HA_6563A"):
        g = float(jax.grad(lambda x, line=line: f(x, line))(x0))
        fd = float((f(x0 + h, line) - f(x0 - h, line)) / (2.0 * h))
        assert np.isfinite(g)
        assert abs(g) > 0.0
        assert g == pytest.approx(fd, rel=1e-4)


def test_float32_is_finite_and_close_to_float64():
    """In pure float32 the ratios are finite, non-zero and within 1e-4 of float64."""
    ref = np.asarray(_vector())
    _load_flury2025_shock_grid.cache_clear()
    try:
        with jax.enable_x64(False):
            got = _vector()
            assert got.dtype == jnp.float32
            wave = jnp.linspace(3000.0, 9000.0, 4000, dtype=jnp.float32)
            sed = compute_shock_sed(
                wave,
                230.0,
                1.0,
                shock_log_density=2.5,
                shock_b_over_sqrt_n=0.3,
                shock_model="flury2025",
                shock_logZ_gas=-0.4,
                line_sigma_kms=100.0,
            )
            grad = jax.grad(lambda z: _ratios(shock_logZ_gas=z)["O3_5007A"])(jnp.float32(-0.4))
            sed, got, grad = np.asarray(sed), np.asarray(got), float(grad)
    finally:
        _load_flury2025_shock_grid.cache_clear()
    assert np.all(np.isfinite(got))
    assert np.all(np.isfinite(sed))
    assert np.max(sed) > 0.0
    assert np.isfinite(grad)
    assert abs(grad) > 0.0
    np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-6)


# ── Anchor, bounds, and the difference from MAPPINGS V ────────────


def test_halpha_is_the_anchor_and_hbeta_follows_from_the_ratio(grid):
    """The Halpha luminosity is the input; Hbeta is that over (Halpha/Hbeta)."""
    ratios = _ratios()
    names = list(grid["line_names"])
    _, lums = _shock_line_arrays(
        230.0,
        1.0e41,
        shock_log_density=2.5,
        shock_b_over_sqrt_n=0.3,
        shock_model="flury2025",
        shock_logZ_gas=-0.4,
    )
    assert float(lums[names.index("HA_6563A")]) == pytest.approx(1.0e41, rel=1e-12)
    assert float(ratios["Hb_4861A"]) == pytest.approx(1.0, rel=1e-6)
    assert float(lums[names.index("Hb_4861A")]) == pytest.approx(
        1.0e41 / float(ratios["HA_6563A"]), rel=1e-12
    )
    assert float(ratios["HA_6563A"]) == pytest.approx(2.9, abs=0.5)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"shock_velocity": 49.0}, "shock_velocity"),
        ({"shock_velocity": 1001.0}, "shock_velocity"),
        ({"shock_log_density": -0.1}, "shock_log_density"),
        ({"shock_log_density": 5.1}, "shock_log_density"),
        ({"shock_b_over_sqrt_n": 9e-5}, "shock_b_over_sqrt_n"),
        ({"shock_b_over_sqrt_n": 11.0}, "shock_b_over_sqrt_n"),
        ({"shock_logZ_gas": SHOCK_LOGZ_GAS_HULL[0] - 0.01}, "shock_logZ_gas"),
        ({"shock_logZ_gas": SHOCK_LOGZ_GAS_HULL[1] + 0.01}, "shock_logZ_gas"),
        ({"component": "nope"}, "shock_component"),
    ],
)
@pytest.mark.bounds
def test_out_of_range_raises(kwargs, match):
    """A value outside the grid hull raises ``ValueError`` that names the parameter."""
    with pytest.raises(ValueError, match=match):
        _ratios(**kwargs)


@pytest.mark.bounds
def test_unknown_model_raises_and_names_both():
    """An unknown ``shock_model`` raises and lists the valid choices."""
    with pytest.raises(ValueError, match=r"mappings.*flury2025"):
        shock_line_ratios(300.0, shock_model="flury2026")


@pytest.mark.bounds
def test_hull_ends_are_accepted():
    """The hull ends themselves are inside the grid."""
    for z in SHOCK_LOGZ_GAS_HULL:
        assert np.all(np.isfinite(np.asarray(_vector(shock_logZ_gas=z))))
    assert np.all(np.isfinite(np.asarray(_vector(shock_velocity=50.0, shock_b_over_sqrt_n=1e-4))))


def test_ratios_differ_from_mappings_at_the_same_parameters():
    """The two libraries are different tables: same parameters, different line ratios."""
    point = {"shock_log_density": 1.0, "shock_b_over_sqrt_n": 1.0}
    flury = shock_line_ratios(300.0, shock_model="flury2025", shock_logZ_gas=0.0, **point)
    mappings = shock_line_ratios(300.0, shock_abundance="solar", **point)
    assert len(flury) == 218
    assert len(mappings) == 24
    shared = ["O3_5007A", "NII_6583A", "SII_6716A", "OII_3726A", "HA_6563A"]
    shared = [n for n in shared if n in flury and n in mappings]
    assert "HA_6563A" in shared
    rel = [
        abs(float(flury[n]) / float(mappings[n]) - 1.0) for n in shared if float(mappings[n]) > 0
    ]
    assert max(rel) > 0.01


def test_mappings_ignores_the_metallicity_argument():
    """``shock_logZ_gas`` is read by ``flury2025`` only: MAPPINGS V results do not move."""
    a = shock_line_ratios(300.0, shock_log_density=1.0, shock_b_over_sqrt_n=1.0)
    b = shock_line_ratios(
        300.0, shock_log_density=1.0, shock_b_over_sqrt_n=1.0, shock_logZ_gas=-1.0
    )
    assert all(float(a[k]) == float(b[k]) for k in a)


def test_population_envelope_and_template_grid_use_the_flury_hull(grid, h5):
    """The envelope is the full (density, B) hull and the cubes are Flury's, not MAPPINGS V's."""
    assert population_envelope("solar", shock_model="flury2025") == (0.0, 5.0, 1e-4, 10.0)
    templates = load_shock_template_grid(shock_model="flury2025")
    assert templates.combined_ratios.shape == (8, 6, 9, 4, 218)
    np.testing.assert_array_equal(np.asarray(templates.shock_ratios), h5["shock_ratios"])
    default = load_shock_template_grid()
    assert default.combined_ratios.shape != templates.combined_ratios.shape


def test_threaded_templates_give_the_same_ratios(grid):
    """Passing the cubes as an argument reads the same values as the module cache."""
    templates = load_shock_template_grid(shock_model="flury2025")
    threaded = _ratios(templates=templates)
    for name, value in _ratios().items():
        assert float(threaded[name]) == float(value)


# ── Catalog lines ─────────────────────────────────────────────────


def _flury_component():
    component = ShockNebular()
    component.config = ShockNebularConfig(norm="lhalpha", model="flury2025", component="combined")
    return component


def _catalog_state(waves, log_lums):
    from tengri.protocols.derived_state import DerivedState

    wave = jnp.linspace(3000.0, 9000.0, 50)
    derived = DerivedState(
        log_nion=jnp.asarray(53.0),
        line_waves=jnp.asarray(waves),
        log_line_lums=jnp.asarray(log_lums),
    )
    return ForwardState(wave=wave, sed_intrinsic=jnp.zeros_like(wave), derived=derived)


def test_catalog_sums_shock_lines_that_share_a_catalog_line(grid):
    """H I 3889 and He I 3889 (same vacuum wavelength) add into one catalog line.

    The previous mutual-nearest rule kept one of the two and dropped the other, so the
    flux the catalog carried was less than the shock emitted.
    """
    names = list(grid["line_names"])
    waves = np.asarray(grid["line_wavelengths_aa"], dtype=float)
    pair = [names.index("H1r_3889A"), names.index("He1r_3889A")]
    assert abs(waves[pair[0]] - waves[pair[1]]) < 1.0
    component = _flury_component()
    params = {
        "shock_velocity": 230.0,
        "shock_log_density": 2.5,
        "shock_b_over_sqrt_n": 0.3,
        "shock_logZ_gas": -0.4,
        "shock_log_lhalpha": 41.0,
        "shock_frac": 0.0,
    }
    state = _catalog_state([waves[pair[0]], 5008.24], [30.0, 30.0])
    out = component._add_catalog_lines(state, state, params, None)
    p = component.slice_params(params)
    line_waves, log_lums = component._log_line_lums(p, state.sed_intrinsic, 53.0, None)
    log_lums = np.asarray(log_lums)
    emitted = 10.0 ** (log_lums[pair] - 40.0)
    assert np.all(emitted > 0.0)
    shock_part = np.asarray(out.derived["log_shock_line_lums"])
    assert 10.0 ** (shock_part[0] - 40.0) == pytest.approx(emitted.sum(), rel=1e-6)
    assert shock_part[0] > log_lums[pair].max() + 0.01
    assert np.asarray(line_waves).shape == (218,)
    # a pair line on its own is passed through exactly, and the sum is conserved overall
    o3 = names.index("O3_5007A")
    assert shock_part[1] == pytest.approx(log_lums[o3], abs=1e-12)
    assert np.isfinite(np.asarray(out.derived["log_line_lums"])).all()


def test_infrared_lines_match_the_widened_catalog_window(grid):
    """Infrared lines 1.5 A off the catalog still land: the window is 30 km/s of the wavelength.

    1.5 A is past the 1 A floor, so a fixed-tolerance match drops both lines; the
    relative window (1.88 A at Pa-alpha, 12.8 A at [Ne II] 12.81 um) keeps them.
    """
    from scipy.constants import Rydberg, m_e, m_p

    r_h = Rydberg / (1.0 + m_e / m_p)
    pa_alpha = 1.0 / (r_h * (1.0 / 9.0 - 1.0 / 16.0)) * 1.0e10
    names = list(grid["line_names"])
    waves = np.asarray(grid["line_wavelengths_aa"], dtype=float)
    i_ne = names.index("Ne2_1281um")
    i_pa = names.index("H1r_0187um")
    assert abs(waves[i_ne] - 128135.36) < 0.1
    assert abs(waves[i_pa] - pa_alpha) < 0.01
    component = _flury_component()
    params = {
        "shock_velocity": 230.0,
        "shock_log_density": 2.5,
        "shock_b_over_sqrt_n": 0.3,
        "shock_logZ_gas": -0.4,
        "shock_log_lhalpha": 41.0,
        "shock_frac": 0.0,
    }
    state = _catalog_state([waves[i_ne] + 1.5, waves[i_pa] + 1.5], [30.0, 30.0])
    out = component._add_catalog_lines(state, state, params, None)
    shock_part = np.asarray(out.derived["log_shock_line_lums"])
    assert np.all(np.isfinite(shock_part))


def test_catalog_sum_has_finite_nonzero_gradient(grid):
    """The summed catalog line is differentiable in the shock luminosity."""
    waves = np.asarray(grid["line_wavelengths_aa"], dtype=float)
    names = list(grid["line_names"])
    component = _flury_component()
    state = _catalog_state([waves[names.index("H1r_3889A")]], [30.0])

    def total(log_lha):
        params = {
            "shock_velocity": 230.0,
            "shock_log_density": 2.5,
            "shock_b_over_sqrt_n": 0.3,
            "shock_logZ_gas": -0.4,
            "shock_log_lhalpha": log_lha,
            "shock_frac": 0.0,
        }
        out = component._add_catalog_lines(state, state, params, None)
        return out.derived["log_line_lums"][0]

    g = float(jax.grad(total)(41.0))
    assert np.isfinite(g)
    assert abs(g) > 0.0
    assert g == pytest.approx(1.0, rel=1e-6)


def test_module_exposes_one_grid_loader():
    """``_shock_grid`` is the one selector: the Flury loader is cached and unknown names raise."""
    assert _shock_grid("flury2025") is _load_flury2025_shock_grid()
    assert shock_module._shock_grid("mappings", "allen2008") is None

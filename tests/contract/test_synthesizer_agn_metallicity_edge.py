# SPDX-License-Identifier: BSD-3-Clause
"""The Synthesizer AGN lookups hold the metallicity at the grid edge, and builds warn (#4307).

The Synthesizer AGN test grids cover log Z = [-3, -2] while the declared default is
solar (-1.8477). Line strengths from outside the Cloudy grid are not extrapolated.
The other axes (ionization, density, black hole mass, Eddington ratio) are declared from
the same file, so a value outside them warns too (#4469), and is held the same way
(#4759, ``tests/regression/bug/test_bug_4759_synthesizer_held_at_grid_edge.py``).
The backend and its grid are synthetic, so nothing here needs the downloaded files.
"""

from __future__ import annotations

import inspect
import warnings

import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri import DEFAULT, FREE, Fixed
from tengri.components.grid_support import grid_support
from tengri.components.nebular import agn_nebular as an
from tengri.parameters import parse_groups
from tests._synthesizer_grid import AXES, AXIS_EXTENT_LOG10, write_synthesizer_agn_grids

pytestmark = pytest.mark.contract

_MET = (-3.0, -2.0)
_AXES = {
    "mass": (7.0, 9.0),
    "edd": (-2.0, 0.0),
    "cos": (0.1, 0.9),
    "met": _MET,
    "ionU": (-4.0, -1.0),
    "nH": (2.0, 4.0),
}
_POINT = {
    "log_bh_mass": 8.3,
    "log_eddington": -0.7,
    "cosine_inclination": 0.4,
    "log_ionU": -2.2,
    "log_nH": 3.1,
}


@pytest.fixture(scope="module")
def backend():
    rng = np.random.default_rng(4307)
    shape = (2,) * 6

    class _Grid:
        log_line_per_qh = jnp.asarray(rng.uniform(-3.0, -0.5, size=(*shape, 3)))
        line_wavelengths_aa = np.array([4862.7, 5008.2, 6564.6])
        log_qh_specific = jnp.asarray(rng.uniform(52.0, 54.0, size=shape))
        spectra_wavelengths_aa = np.linspace(900.0, 9000.0, 11)
        nebular_per_lbol = jnp.asarray(rng.uniform(0.1, 1.0, size=(*shape, 11)))

    out = an.SynthesizerNLRBackend.__new__(an.SynthesizerNLRBackend)
    out.grid = _Grid()
    for name, nodes in _AXES.items():
        setattr(out, f"_{name}_sorted", jnp.asarray(nodes))
        setattr(out, f"_{name}_descending", False)
    return out


def _lines(backend, met):
    return backend.predict_agn_nlr_lines(**_POINT, log_metallicity=met, log_qh=0.0)[1]


def _qh(backend, met):
    return backend.interp_log_qh_specific(**_POINT, log_metallicity=met)


def _spectrum(backend, met):
    # The spectrum lookup pins the inclination at the grid's isotropic node.
    point = {k: v for k, v in _POINT.items() if k != "cosine_inclination"}
    wave = jnp.linspace(1000.0, 8000.0, 15)
    return backend.predict_agn_nebular_spectrum(wave, 45.0, **point, log_metallicity=met)


_LOOKUPS = pytest.mark.parametrize("lookup", [_lines, _qh, _spectrum])


@_LOOKUPS
@pytest.mark.parametrize("met, edge", [(-1.8477, -2.0), (-1.2, -2.0), (-3.3, -3.0)])
def test_metallicity_outside_the_grid_is_held_at_the_edge(backend, lookup, met, edge):
    held = np.asarray(jax.jit(lambda z: lookup(backend, z))(met))
    np.testing.assert_allclose(held, np.asarray(lookup(backend, edge)), rtol=1e-13, atol=0.0)
    grad = float(jax.grad(lambda z: jnp.sum(lookup(backend, z)))(met))
    assert grad == 0.0


@_LOOKUPS
def test_metallicity_inside_the_grid_moves_the_lookup(backend, lookup):
    grad = float(jax.grad(lambda z: jnp.sum(lookup(backend, z)))(-2.4))
    assert np.isfinite(grad) and grad != 0.0


@pytest.fixture
def grid_dir(tmp_path, monkeypatch):
    write_synthesizer_agn_grids(tmp_path)
    monkeypatch.setenv("TENGRI_SYNTHESIZER_AGN_GRID_DIR", str(tmp_path))
    return tmp_path


def _spec(region, block, **logz):
    """``(spec, metallicity warnings)`` for one Synthesizer line block."""
    agn = {
        "type": "composable",
        "all_params": Fixed(DEFAULT),
        "disc": {"type": "multicolor", "all_params": Fixed(DEFAULT)},
        region: {"type": block, **logz, "all_params": Fixed(DEFAULT)},
    }
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        spec = parse_groups(
            sfh={"type": "delayed", "all_params": Fixed(DEFAULT)}, agn=agn, redshift=0.1
        )
    return spec, [str(w.message) for w in caught if f"agn_{region}_logZ" in str(w.message)]


@pytest.mark.parametrize("region", ["nlr", "blr"])
@pytest.mark.parametrize("block", ["synthesizer", "synthesizer_spectra"])
def test_a_metallicity_outside_the_grid_warns_and_builds(grid_dir, region, block):
    for logz in ({}, {f"{region}_logZ": Fixed(-1.5)}):
        _, messages = _spec(region, block, **logz)
        assert messages
        assert all("[-3, -2]" in m for m in messages)


@pytest.mark.parametrize("region", ["nlr", "blr"])
def test_a_metallicity_inside_the_grid_is_silent(grid_dir, region):
    assert _spec(region, "synthesizer", **{f"{region}_logZ": Fixed(-2.5)})[1] == []


def test_a_free_metallicity_is_narrowed_to_the_grid(grid_dir):
    spec, messages = _spec("nlr", "synthesizer", nlr_logZ=FREE)
    assert spec.get_distribution("agn_nlr_logZ").bounds == pytest.approx(_MET)
    assert messages == []


@pytest.mark.parametrize("name", ["predict_agn_nlr_lines", "interp_log_qh_specific"])
def test_the_default_metallicity_is_solar_in_absolute_units(name):
    """The grid axis is absolute log10(Z), where 0.0 means Z = 1 and not solar."""
    default = (
        inspect.signature(getattr(an.SynthesizerNLRBackend, name))
        .parameters["log_metallicity"]
        .default
    )
    assert default == pytest.approx(np.log10(0.0142), abs=1e-3)


# --------------------------------------------------------------------------
# The other axes of the same grids.
# --------------------------------------------------------------------------

_REGIONS = pytest.mark.parametrize("region", ["nlr", "blr"])
_BLOCKS = pytest.mark.parametrize("block", ["synthesizer", "synthesizer_spectra"])


def _build(region, block, line=None, disc=None, **agn):
    """``(spec, grid warnings)``; the metallicity sits on the grid unless ``line`` moves it."""
    group = {
        "type": "composable",
        "all_params": Fixed(DEFAULT),
        "disc": {"type": "powerlaw", "all_params": Fixed(DEFAULT), **(disc or {})},
        region: {
            "type": block,
            f"{region}_logZ": Fixed(-2.5),
            f"{region}_logU": Fixed(-1.5),
            **(line or {}),
            "all_params": Fixed(DEFAULT),
        },
        **agn,
    }
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        spec = parse_groups(
            sfh={"type": "delayed", "all_params": Fixed(DEFAULT)}, agn=group, redshift=0.1
        )
    return spec, [str(w.message) for w in caught if "grid covers" in str(w.message)]


@_REGIONS
@_BLOCKS
def test_every_axis_but_the_inclination_is_declared(grid_dir, region, block):
    """The declared extents are the file's, so a new or renamed axis cannot be missed.

    ``synthesizer`` reads the density at a constant, so only ``synthesizer_spectra``
    declares it.
    """
    with h5py.File(grid_dir / f"test_grid_agn-{region}.hdf5") as f:
        assert set(f["axes"]) == set(AXES)
    param = {
        "metallicities": f"agn_{region}_logZ",
        "ionisation_parameter": f"agn_{region}_logU",
        "hydrogen_density": f"agn_{region}_logn",
        "mass": "agn_log_mbh",
        "accretion_rate_eddington": "agn_log_ledd",
    }
    read = set(AXES) - {"cosine_inclination"}
    if block == "synthesizer":
        read -= {"hydrogen_density"}
    support = grid_support(f"agn.{region}", block)
    assert set(support) == {param[axis] for axis in read}
    for axis in read:
        assert support[param[axis]] == pytest.approx(AXIS_EXTENT_LOG10[axis], abs=1e-12)


@_REGIONS
@_BLOCKS
def test_a_free_ionization_parameter_takes_the_grid_range(grid_dir, region, block):
    spec, messages = _build(region, block, line={f"{region}_logU": FREE})
    assert spec.get_distribution(f"agn_{region}_logU").bounds == pytest.approx((-2.0, -1.0))
    assert not any(f"agn_{region}_logU reaches" in m for m in messages)


@_REGIONS
def test_a_free_density_stays_within_the_declared_limits(grid_dir, region):
    """The registry allows log n_H up to 4 (NLR) and 12 (BLR); the grid covers 4 to 10."""
    spec, messages = _build(region, "synthesizer_spectra", line={f"{region}_logn": FREE})
    bounds = spec.get_distribution(f"agn_{region}_logn").bounds
    warned = any(f"agn_{region}_logn reaches [2, 4]" in m and "[4, 10]" in m for m in messages)
    assert (bounds, warned) == (((2.0, 4.0), True) if region == "nlr" else ((4.0, 10.0), False))


@_REGIONS
@_BLOCKS
@pytest.mark.parametrize(
    ("key", "extent"), [("log_mbh", "[8, 9]"), ("log_ledd", "[-1, 0]")], ids=["mass", "ratio"]
)
def test_a_free_disc_parameter_keeps_its_prior_and_warns(grid_dir, region, block, key, extent):
    """The disc still responds past the line grid, so the grid does not cut its prior."""
    spec, messages = _build(region, block, disc={key: FREE})
    declared = {"log_mbh": (6.0, 10.0), "log_ledd": (-2.0, 0.5)}[key]
    assert spec.get_distribution(f"agn_{key}").bounds == declared
    assert any(f"agn_{key} reaches" in m and extent in m for m in messages)


@_REGIONS
def test_a_deriving_disc_is_checked_at_the_ratio_it_derives(grid_dir, region):
    """``multicolor`` sets the Eddington ratio from luminosity and mass (#3750).

    With log M = 8.5 the ratio is about -2.0 at log L = 11 and -0.5 at 12.5; the unused
    declared default (-1) is on the grid in both.
    """

    def messages(log_lbol):
        disc = {"type": "multicolor", "log_mbh": Fixed(8.5)}
        return _build(region, "synthesizer", disc=disc, log_lbol=Fixed(log_lbol))[1]

    (message,) = messages(11.0)
    assert "agn_log_ledd reaches [-2.0" in message and "[-1, 0]" in message
    assert "agn_log_lbol and agn_log_mbh" in message
    assert messages(12.5) == []

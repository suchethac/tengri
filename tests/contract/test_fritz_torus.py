# SPDX-License-Identifier: BSD-3-Clause
"""Conformance tests for Fritz et al. (2006) torus model.

Tests the fritz_torus_block, grid loading, interpolation, normalization,
and gradient safety.

Markers (see tests/TESTING.md)
------
- ``@pytest.mark.contract`` — firmware contracts (grid loads, output shapes/signs)
- ``@pytest.mark.gradient`` — gradient correctness
- ``@pytest.mark.contract`` — JIT-compiles-correctly smoke tests
"""

from __future__ import annotations

import functools
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri import DEFAULT, Fixed
from tests._bounds import assert_non_negative
from tests._grad_parity import assert_grad_matches_fd
from tests._jit_parity import assert_jit_matches_eager

# ────────────────────────────────────────────────────────────────────────────


@pytest.fixture
def fritz_grid_path() -> Path:
    """Locate the Fritz2006 grid file, or skip if missing."""
    base = Path(__file__).resolve().parents[2]
    grid_path = base / "data" / "fritz2006_torus_grid.h5"
    if not grid_path.is_file():
        pytest.skip(
            f"Fritz2006 grid not found at {grid_path}. Run: python scripts/build_fritz2006_grid.py"
        )
    return grid_path


@pytest.fixture
def wavelength_aa() -> jnp.ndarray:
    """Standard wavelength grid [Angstrom]."""
    return jnp.logspace(2, 5, 256)  # 100 Å to 100 µm


# ────────────────────────────────────────────────────────────────────────────
# Grid loading and structure


@pytest.mark.contract
def test_fritz_grid_loads(fritz_grid_path: Path) -> None:
    """Grid file loads without error."""
    import h5py

    with h5py.File(fritz_grid_path, "r") as f:
        assert "fritz2006" in f
        g = f["fritz2006"]
        assert "wavelength_aa" in g
        assert "dust" in g
        assert "disk" in g
        # Check axes
        assert "r_ratio_axis" in g
        assert "tau_axis" in g
        assert "beta_axis" in g
        assert "gamma_axis" in g
        assert "opening_angle_axis" in g
        assert "psy_axis" in g


@pytest.mark.contract
def test_fritz_grid_shape(fritz_grid_path: Path) -> None:
    """Grid has expected shape."""
    import h5py

    with h5py.File(fritz_grid_path, "r") as f:
        g = f["fritz2006"]
        axes_shapes = {
            "r_ratio_axis": (5,),
            "tau_axis": (8,),
            "beta_axis": (5,),
            "gamma_axis": (4,),
            "opening_angle_axis": (3,),
            "psy_axis": (10,),
        }
        for axis, expected_shape in axes_shapes.items():
            assert g[axis].shape == expected_shape, (
                f"{axis} has shape {g[axis].shape}, expected {expected_shape}"
            )

        # Check grid shape (all axes + wavelength)
        dust_shape = g["dust"].shape
        assert dust_shape == (5, 8, 5, 4, 3, 10, 178), (
            f"dust shape {dust_shape}, expected (5,8,5,4,3,10,178)"
        )


@pytest.mark.contract
def test_fritz_create_from_grid(fritz_grid_path: Path) -> None:
    """create_fritz_from_grid returns a callable."""
    fritz_fn = _fritz_engine(str(fritz_grid_path))
    assert callable(fritz_fn)


@pytest.mark.contract
def test_fritz_sed_basic(fritz_grid_path: Path, wavelength_aa: jnp.ndarray) -> None:
    """fritz_sed returns finite positive output."""
    fritz_fn = _fritz_engine(str(fritz_grid_path))
    L_nu = fritz_fn(
        wavelength_aa,
        agn_log_lbol=10.42,
        agn_torus_frac=0.5,
        agn_fritz_r_ratio=60.0,
        agn_fritz_tau=1.0,
        agn_fritz_beta=-0.5,
        agn_fritz_gamma=4.0,
        agn_fritz_oa=60.0,
        agn_fritz_psy=0.001,
    )

    assert L_nu.shape == wavelength_aa.shape
    assert jnp.all(jnp.isfinite(L_nu)), "Output contains NaN or Inf"
    assert_non_negative(L_nu, name="L_nu", msg="Output contains negative luminosities")


# ────────────────────────────────────────────────────────────────────────────
# Normalization and energy conservation


@pytest.mark.contract
def test_fritz_torus_frac_normalization(fritz_grid_path: Path, wavelength_aa: jnp.ndarray) -> None:
    """The angle-integrated torus power ≈ agn_torus_frac × L_bol."""
    import h5py

    from tengri.components.agn._phys import wavelength_to_nu

    fritz_fn = _fritz_engine(str(fritz_grid_path))

    # The template carries power out to the far infrared, past the standard 100 um
    # grid, and the normalization is the template's whole power: integrate over a
    # grid that covers the template's native range.
    with h5py.File(fritz_grid_path, "r") as f:
        wave_native = f["fritz2006/wavelength_aa"][:]
    wavelength_aa = jnp.geomspace(float(wave_native[0]), float(wave_native[-1]), 4096)

    # Test parameters
    log_lbol = 44.5
    torus_frac = 0.6
    L_bol_lsun = 10.0**log_lbol
    L_bol_erg_s = L_bol_lsun * 3.839e33  # L_sun in erg/s

    nu = wavelength_to_nu(wavelength_aa)
    idx_sort = jnp.argsort(nu)

    def _power(mu):
        # Integrate over frequency (L_nu has units erg/s/Hz) along the sightline ``mu``.
        L_nu = fritz_fn(
            wavelength_aa,
            agn_log_lbol=log_lbol,
            agn_torus_frac=torus_frac,
            agn_fritz_r_ratio=60.0,
            agn_fritz_tau=1.0,
            agn_fritz_beta=-0.5,
            agn_fritz_gamma=4.0,
            agn_fritz_oa=60.0,
            agn_fritz_psy=float(np.degrees(np.arcsin(mu))),
        )
        return float(jnp.trapezoid(L_nu[idx_sort], nu[idx_sort]))

    # The torus keeps the library's anisotropy (#2851): agn_torus_frac x L_bol is the
    # angle-integrated power, the mean over mu = cos i of the sightline powers.
    mus = np.linspace(0.0, 1.0, 101)
    integral_nu = np.trapezoid([_power(m) for m in mus], mus)

    expected_lum = torus_frac * L_bol_erg_s
    # Allow ~5% tolerance due to grid interpolation and wavelength discretization
    rel_error = abs(integral_nu - expected_lum) / expected_lum
    assert float(rel_error) < 0.05, f"Normalization error {float(rel_error):.2%}; expected <5%"


# ────────────────────────────────────────────────────────────────────────────
# Parameter variation


# ── the six grid axes, measured ───────────────────────────────────
#
# This replaces three ~35-line near-duplicates (tau, psy, opening angle) that
# each asserted only ``max_diff > 0`` -- a threshold one ULP of difference
# satisfies -- and covered three of the six axes. Two problems came with them:
#
#   * each of them passed ``agn_log_lbol=44.0``. That field is log10(L_bol/L_sun)
#     (NAMING_CONTRACT / CLAUDE.md), so 44.0 asks for 1e44 L_sun = 3.8e77 erg/s,
#     about 33 dex above any AGN, and the SED came back at 5e64 erg/s/Hz. The
#     model is exactly linear in luminosity -- +1 dex multiplies the sum by
#     10.000000 -- so no shape conclusion changed, but every number printed by a
#     failure was meaningless, and at that scale a float32 path would overflow.
#     The value that reads as "1e44 erg/s" is 10.4; these use 11.0.
#     ``test_fritz_sed_basic`` and ``test_fritz_torus_frac_normalization``
#     still pass 44.0 and 44.5 and are left alone: both convert through
#     ``L_sun`` themselves, so they are self-consistent at whatever luminosity
#     they name, and the model is exactly linear in it.
#
#   * the opening-angle test compared oa=60 against oa=140 on a grid that spans
#     [20, 60]. Beyond the last node the model extrapolates to ~80 and is
#     clamped flat past that (oa = 80, 100, 140 and 1000 all return the same
#     SED), so the test was measuring extrapolation, not the opening angle.
#
#: axis -> (grid low, grid high, off-node evaluation point, max relative
#: L_nu change across the full axis). The last entry is the library's own
#: value: the change between the raw tables at the two end nodes, converted
#: to L_nu, each scaled to unit power over the template's native grid, and
#: derived by ``test_fritz_axis_pin_is_the_library_value``. (Until the model
#: stopped normalizing over the caller's grid these were scaled to unit power
#: over the 100 A-100 um test grid, which cuts the far-infrared tail and gave
#: 0.736, 0.319, 0.301, 1.266, 0.630, 1.071 in axis order below.) Endpoints are the real grid
#: bounds read from the HDF5 axes. The evaluation point is the midpoint of the
#: widest interior cell, which is off-node by construction -- a derivative
#: referenced against a central difference must not sit on a node.
_FRITZ_AXES = {
    "agn_fritz_tau": (0.1, 10.0, 8.0, 0.748),
    "agn_fritz_psy": (0.001, 89.99, 5.0505, 0.222),
    "agn_fritz_oa": (20.0, 60.0, 30.0, 0.186),
    "agn_fritz_beta": (-1.0, 0.0, -0.875, 0.826),
    "agn_fritz_gamma": (0.0, 6.0, 1.0, 0.559),
    "agn_fritz_r_ratio": (10.0, 150.0, 125.0, 0.576),
}

#: Fixed point in the other five dimensions. Physical luminosity, mid-grid
#: everywhere else.
_FRITZ_BASE = dict(
    agn_log_lbol=11.0,
    agn_torus_frac=0.5,
    agn_fritz_r_ratio=60.0,
    agn_fritz_tau=1.0,
    agn_fritz_beta=-0.5,
    agn_fritz_gamma=4.0,
    agn_fritz_oa=60.0,
    agn_fritz_psy=30.1,
)


@functools.lru_cache(maxsize=2)
def _fritz_engine(path: str):
    from tengri.components.agn.fritz import create_fritz_from_grid

    return create_fritz_from_grid(path)


def _fritz_sed(path: str, wave: jnp.ndarray, **overrides):
    return _fritz_engine(path)(wave, **{**_FRITZ_BASE, **overrides})


@pytest.mark.contract
@pytest.mark.parametrize("axis", sorted(_FRITZ_AXES))
def test_fritz_axis_moves_the_sed(
    axis: str, fritz_grid_path: Path, wavelength_aa: jnp.ndarray
) -> None:
    """Each grid axis measurably reshapes the SED across its own grid range."""
    lo, hi, _, expected = _FRITZ_AXES[axis]
    path = str(fritz_grid_path)

    sed_lo = _fritz_sed(path, wavelength_aa, **{axis: lo})
    sed_hi = _fritz_sed(path, wavelength_aa, **{axis: hi})
    rel = float(jnp.max(jnp.abs(sed_lo - sed_hi)) / jnp.max(jnp.abs(sed_lo)))

    assert rel > 0.5 * expected, (
        f"{axis} moves the SED by only {rel:.3e} across [{lo}, {hi}]; measured "
        f"2026-08-16 it moves it by {expected:.3f}. Anything near zero means "
        f"the axis stopped reaching the templates."
    )


@pytest.mark.contract
@pytest.mark.parametrize("axis", sorted(_FRITZ_AXES))
def test_fritz_axis_pin_is_the_library_value(
    axis: str, fritz_grid_path: Path, wavelength_aa: jnp.ndarray
) -> None:
    """Each ``_FRITZ_AXES`` pin is the library's own change across its axis.

    Reads the two raw ``dust`` tables at the end nodes of ``axis`` (the other
    five parameters at ``_FRITZ_BASE``, all on nodes), converts each from
    L_lambda to L_nu (``lambda^2 / c``), scales both to unit power over the
    template's native grid (what the model does) and takes the ratio
    ``test_fritz_axis_moves_the_sed`` uses.
    """
    import h5py

    from tengri.utils.physics_constants import C_AA

    names = ("r_ratio", "tau", "beta", "gamma", "opening_angle", "psy")
    base = (
        _FRITZ_BASE["agn_fritz_r_ratio"],
        _FRITZ_BASE["agn_fritz_tau"],
        _FRITZ_BASE["agn_fritz_beta"],
        _FRITZ_BASE["agn_fritz_gamma"],
        _FRITZ_BASE["agn_fritz_oa"],
        _FRITZ_BASE["agn_fritz_psy"],
    )
    lo, hi, _, pin = _FRITZ_AXES[axis]
    wave = np.asarray(wavelength_aa)
    with h5py.File(fritz_grid_path, "r") as f:
        g = f["fritz2006"]
        wave_in = np.asarray(g["wavelength_aa"][:])
        grid_axes = [np.asarray(g[f"{n}_axis"][:]) for n in names]
        which = names.index(axis.removeprefix("agn_fritz_").replace("oa", "opening_angle"))

        def table(value):
            point = list(base)
            point[which] = value
            idx = tuple(int(np.argmin(np.abs(ax - v))) for ax, v in zip(grid_axes, point))
            for ax, v, i in zip(grid_axes, point, idx):
                assert ax[i] == pytest.approx(v), f"{axis}: {v} is not a node"
            return np.asarray(g["dust"][idx], dtype=float)

        raw_lo, raw_hi = table(lo), table(hi)

    def lnu(template):
        # power law between nodes where both are positive, linear otherwise
        lx, lq = np.log(wave_in), np.log(wave)
        k = np.clip(np.searchsorted(lx, lq) - 1, 0, lx.size - 2)
        t = (lq - lx[k]) / (lx[k + 1] - lx[k])
        y0, y1 = template[k], template[k + 1]
        pos = (y0 > 0) & (y1 > 0)
        a0, a1 = np.log(np.where(pos, y0, 1.0)), np.log(np.where(pos, y1, 1.0))
        l_lam = np.where(pos, np.exp(a0 + t * (a1 - a0)), y0 + t * (y1 - y0))
        out = l_lam * wave**2 / C_AA
        # unit power over the template's own native grid (L_nu dnu = L_lambda dlambda,
        # a power law between nodes), as the model normalizes: the test grid enters
        # only as where the SED is read off
        return out / _native_power(template, wave_in)

    def _native_power(template, wave_in):
        x0, x1, y0, y1 = wave_in[:-1], wave_in[1:], template[:-1], template[1:]
        pos = (y0 > 0) & (y1 > 0)
        y0s, y1s = np.where(pos, y0, 1.0), np.where(pos, y1, 1.0)
        a = np.log(x1 / x0)
        u = a + np.log(y1s) - np.log(y0s)
        ratio = np.where(np.abs(u) < 1e-7, 1.0 + 0.5 * u, np.expm1(u) / np.where(u == 0, 1.0, u))
        power = x0 * y0s * a * ratio
        trap = 0.5 * (y0 + y1) * (x1 - x0)
        return float(np.sum(np.where(pos, power, trap)))

    sed_lo, sed_hi = lnu(raw_lo), lnu(raw_hi)
    rel = float(np.max(np.abs(sed_lo - sed_hi)) / np.max(np.abs(sed_lo)))
    assert rel == pytest.approx(pin, abs=1e-3)


# ────────────────────────────────────────────────────────────────────────────
# Gradient safety


@pytest.mark.gradient
@pytest.mark.parametrize("axis", sorted(_FRITZ_AXES))
def test_fritz_axis_is_differentiable(
    axis: str, fritz_grid_path: Path, wavelength_aa: jnp.ndarray
) -> None:
    """Each axis carries a non-zero gradient that matches a finite difference.

    This replaces two tests (tau and psy) that asserted only ``isfinite`` on
    ``jax.grad``. Zero is finite, and on this model that is not hypothetical:
    ``agn_fritz_tau`` has an identically zero derivative over two thirds of its
    range (see the ratchet below). The old tau test happened to differentiate
    at tau = 1.0, one of the few places the axis is alive, and could not have
    failed anywhere else.
    """
    _, _, x, _ = _FRITZ_AXES[axis]
    path = str(fritz_grid_path)

    def total(value):
        return jnp.sum(_fritz_sed(path, wavelength_aa, **{axis: value}))

    value = float(total(x))
    # atol=0.0: these sums are ~1e31 erg/s/Hz, so the helper's old fixed
    # absolute floor was meaningless here in the other direction too.
    grad = float(assert_grad_matches_fd(total, x, rtol=1e-3, atol=0.0))

    assert grad != 0.0, f"{axis} has an exactly zero gradient at {x}"
    sensitivity = abs(x * grad / value) if value else 0.0
    assert sensitivity > 1e-3, (
        f"{axis} is effectively flat at {x}: d ln(sum L_nu) / d ln {axis} = "
        f"{sensitivity:.3e}. A fit cannot move this parameter."
    )


@pytest.mark.gradient
@pytest.mark.contract
def test_fritz_tau_is_interpolated_like_every_other_axis(
    fritz_grid_path: Path, wavelength_aa: jnp.ndarray
) -> None:
    """Verify smooth interpolation across the non-uniform tau axis.

    The tau axis [0.1, 0.3, 0.6, 1.0, 2.0, 3.0, 6.0, 10.0] is non-uniform.
    A 40-point uniform sweep should return 40 distinct SEDs with zero-gradient
    fraction at 0%, confirming that the triweight kernel is computing weights
    in index space (not physical space). This fixes #1851.
    """
    path = str(fritz_grid_path)
    lo, hi, _, _ = _FRITZ_AXES["agn_fritz_tau"]

    def total(value):
        return jnp.sum(_fritz_sed(path, wavelength_aa, agn_fritz_tau=value))

    grad_fn = jax.jit(jax.grad(total))
    xs = np.linspace(lo, hi, 40)
    values = np.array([float(total(float(x))) for x in xs])
    grads = np.array([float(grad_fn(float(x))) for x in xs])

    zero_fraction = float(np.mean(grads == 0.0))
    assert zero_fraction == 0.0, (
        f"{zero_fraction:.1%} of a uniform tau sweep has an exactly zero "
        f"gradient; the axis is a lookup, not an interpolation."
    )
    assert len(np.unique(values)) == len(xs), (
        f"a {len(xs)}-point tau sweep returns only {len(np.unique(values))} "
        f"distinct SEDs; the axis snaps to its {8} grid nodes."
    )


@pytest.mark.contract
def test_fritz_refuses_the_opening_angle_beyond_the_grid(
    fritz_grid_path: Path, wavelength_aa: jnp.ndarray
) -> None:
    """A half-angle outside the grid [20, 60] deg raises instead of returning the edge template.

    The interpolator extrapolates to about 80 and returns a bit-identical SED for every value
    above that, so a caller who set the full opening angle (100 or 140 deg) of another
    convention got the clamped edge without a word.
    """
    path = str(fritz_grid_path)

    def total(oa):
        return float(jnp.sum(_fritz_sed(path, wavelength_aa, agn_fritz_oa=oa)))

    for bad in (80.0, 100.0, 140.0, 1000.0):
        with pytest.raises(ValueError, match="agn_fritz_oa"):
            total(bad)
    assert np.isfinite(total(60.0)) and np.isfinite(total(20.0))


# ────────────────────────────────────────────────────────────────────────────
# JIT smoke tests


@pytest.mark.contract
def test_fritz_jit_compiles(fritz_grid_path: Path, wavelength_aa: jnp.ndarray) -> None:
    """fritz_sed is JIT-compatible."""
    fritz_fn = _fritz_engine(str(fritz_grid_path))

    L_nu = assert_jit_matches_eager(
        fritz_fn,
        wavelength_aa,
        agn_log_lbol=44.0,
        agn_torus_frac=0.5,
        agn_fritz_r_ratio=60.0,
        agn_fritz_tau=1.0,
        agn_fritz_beta=-0.5,
        agn_fritz_gamma=4.0,
        agn_fritz_oa=60.0,
        agn_fritz_psy=0.001,
    )

    assert L_nu.shape == wavelength_aa.shape
    assert jnp.all(jnp.isfinite(L_nu))


# ────────────────────────────────────────────────────────────────────────────
# Block integration


@pytest.mark.contract
def test_fritz_torus_block_registered() -> None:
    """fritz torus block is registered and accessible."""
    import tengri.components.agn.blocks.torus  # noqa: F401  populate registry
    from tengri.components.agn.blocks._protocol import AGN_BLOCKS

    # The registry is populated at import time via @register_agn_block decorators
    assert "torus" in AGN_BLOCKS
    assert "fritz" in AGN_BLOCKS["torus"], (
        f"fritz not in torus blocks: {list(AGN_BLOCKS['torus'].keys())}"
    )


@pytest.mark.contract
def test_fritz_torus_block_callable(fritz_grid_path: Path, wavelength_aa: jnp.ndarray) -> None:
    """fritz_torus_block is callable and produces correct output shape."""
    from tengri.components.agn.blocks.torus import fritz_torus_block

    L_lambda = fritz_torus_block(
        wavelength_aa,
        agn_log_lbol=44.0,
        l5100_disc=None,  # ignored
        agn_fritz_r_ratio=60.0,
        agn_fritz_tau=1.0,
        agn_fritz_beta=-0.5,
        agn_fritz_gamma=4.0,
        agn_fritz_oa=60.0,
        agn_fritz_psy=0.001,
        agn_torus_frac=0.5,
    )

    assert L_lambda.shape == wavelength_aa.shape
    assert jnp.all(jnp.isfinite(L_lambda))
    assert_non_negative(L_lambda, name="L_lambda")


# ────────────────────────────────────────────────────────────────────────────
# Model building integration


@pytest.mark.contract
def test_fritz_in_seds_model_build(
    fritz_grid_path: Path, synthetic_ssp_wide, synthetic_tophat_obs
) -> None:
    """Fritz torus is reachable through ``SEDModel.build``; the built model predicts
    finite, positive photometry, and the torus changes it in the infrared bands.
    Uses the synthetic SSP fixture so this runs on CI without the gitignored
    real SSP grids (#613)."""
    from tengri import SEDModel
    from tengri.observation import Observation, Photometry
    from tengri.observation.photometry import FilterCurve

    # Three infrared top-hats (2, 5 and 10 um); the optical fixture cannot see the torus.
    def _tophat(center, frac=0.16, n=40):
        wave = jnp.linspace(center * (1.0 - frac), center * (1.0 + frac), n)
        trans = jnp.sin(jnp.linspace(0.0, jnp.pi, n)) * 0.6
        return FilterCurve(wave=wave, trans=trans, name=f"ir{int(center)}")

    obs_ir = Observation(photometry=Photometry(filters=tuple(_tophat(c) for c in (2e4, 5e4, 1e5))))

    # A disc must be active for the composable runner's normalization chain to
    # be physically meaningful; the Fritz torus itself self-normalizes off
    # agn_log_lbol × agn_torus_frac.
    # SFH and metallicity are pinned so the two builds differ only in the torus. A 1 Msun
    # galaxy keeps the stars out of the IR bands, so the AGN sets the photometry there.
    def _build(torus_type):
        return SEDModel.build(
            ssp_data=synthetic_ssp_wide,
            observation=obs_ir,
            sfh={"type": "dpl", "all_params": Fixed(DEFAULT), "log_total_mass": 0.0},
            met={"type": "delta", "all_params": Fixed(DEFAULT)},
            agn={
                "type": "composable",
                "disc": {"type": "skirtor"},
                "torus": {"type": torus_type},
                "agn_log_lbol": Fixed(12.0),
                "all_params": Fixed(DEFAULT),
            },
            redshift=Fixed(0.1),
        )

    model = _build("fritz")
    assert model is not None
    assert "fritz" in str(model.spec.to_groups()["agn"])

    phot = np.asarray(model.predict_photometry({}))
    assert phot.shape == (3,)
    assert np.all(np.isfinite(phot)), f"non-finite photometry: {phot}"
    assert np.all(phot > 0.0), f"non-positive photometry: {phot}"

    # The same build without the torus: the torus must move at least one IR band.
    bare = np.asarray(_build("none").predict_photometry({}))
    rel = np.abs(phot - bare) / bare
    assert np.max(rel) > 1e-3, f"torus leaves every IR band unchanged: rel={rel}"

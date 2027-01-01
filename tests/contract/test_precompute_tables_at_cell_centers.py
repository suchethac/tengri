# SPDX-License-Identifier: BSD-3-Clause
"""Every registered precompute adapter is accurate at the cell centers of its axes.

A table interpolates between its nodes, and its error is largest midway between them. For each
registered adapter this file compares the adapter's own output at the cell centers (the midpoint
of adjacent nodes on every axis, as a full tensor product) with the exact value it stands in for.
Photometric totals are never compared: a faint emitter hides in the stellar light. An adapter
that is in neither ``CHECKS`` nor ``EXACT_ON_ITS_AXES`` fails the registry test.
"""

from __future__ import annotations

import tempfile
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri.components._term_shape_table import lookup_term_shape
from tengri.components.radio._params import PARAMS as RADIO_PARAMS
from tengri.components.xray._params import PARAMS as XRAY_PARAMS
from tengri.forward.precompute.registry import registered_components
from tengri.observation.filters import load_tophat_filter
from tengri.observation.photometry import pad_filters
from tengri.protocols.component import declared_default
from tengri.utils.filter_convention import FilterConvention

pytestmark = pytest.mark.contract

#: Allowed ``|got / want - 1|`` at the cell centers, per adapter name. Nothing overrides it yet.
DEFAULT_TOLERANCE = 1e-3
TOLERANCE: dict[str, float] = {}

#: A channel takes part only where its exact value is at least this fraction of the brightest
#: channel at its point. Errors in fainter channels are not checked.
LIVE_FRACTION = 1e-3

_BESSELL = FilterConvention.BESSELL
_REDSHIFT = 0.0
#: Rest-frame wavelength grid [Angstrom] of the term shapes, from X-ray to 1 m radio.
_WAVE = np.geomspace(1.0, 1.0e10, 4000)
#: The bands the X-ray and radio emitters shine in (2-10 keV; 1-2 keV; 1.4 GHz; 30 GHz).
_XRAY_BANDS = (
    load_tophat_filter(3.72, 4.96, name="xray_2_10kev"),
    load_tophat_filter(9.3, 6.2, name="xray_1_2kev"),
)
_RADIO_BANDS = (
    load_tophat_filter(2.14e9, 2.14e8, name="radio_1p4ghz"),
    load_tophat_filter(1.0e8, 1.0e7, name="radio_30ghz"),
)
#: Dust bands in micron: the far-infrared bands the thermal models dominate, and the 8 micron
#: mid-infrared band for the dale2014 library.
_DUST_BANDS_UM = ((60.0, 90.0), (250.0, 500.0), (750.0, 950.0))
_DALE_BANDS_UM = ((8.0, 12.0), (60.0, 90.0), (250.0, 500.0))
#: Rest-frame grid [Angstrom] of the exact dust closures, 0.01 micron to 10 m.
_WIDE_AA = np.geomspace(1e2, 1e11, 72000)

_RADIO_T_E = declared_default(RADIO_PARAMS, "radio_T_e")
_NU_CUT = declared_default(RADIO_PARAMS, "radio_log_nu_cut")
_E_CUT = declared_default(XRAY_PARAMS, "xray_E_cut")
_LOG_NH = declared_default(XRAY_PARAMS, "xray_log_nh")


class Comparison(NamedTuple):
    """One adapter's output and the exact value, both ``(n_centers, n_channels)``.

    ``points`` labels each row with its axis values, for the failure message.
    """

    got: np.ndarray
    want: np.ndarray
    points: list[str]


def _declared_bounds(params, name: str) -> tuple[float, float]:
    """Bounds of the prior that freeing ``name`` gives, so the whole reachable axis is checked."""
    (decl,) = [d for d in params if d.name == name]
    return decl.free_prior.bounds


def _spec(free: dict[str, tuple[float, float]], fixed: dict[str, float]):
    """The part of a model spec the term-shape adapters read: free bounds and fixed values.

    The adapters read nothing else.
    """
    return SimpleNamespace(
        free_params=tuple(free),
        get_fixed_values=lambda: dict(fixed),
        get_distribution=lambda name: SimpleNamespace(bounds=free[name]),
    )


def _padded(bands):
    """Padded filter curves, as the term-shape adapters take them."""
    fw, ft, _ = pad_filters(
        [np.asarray(b.wave, dtype=np.float64) for b in bands],
        [np.asarray(b.trans, dtype=np.float64) for b in bands],
    )
    return fw, ft


def _tensor_centers(names, nodes):
    """Cell centers of the node arrays as a full tensor product, with one label per point."""
    values = []
    for axis in nodes:
        axis = np.asarray(axis, dtype=np.float64)
        values.append(0.5 * (axis[1:] + axis[:-1]))
    mesh = np.stack(np.meshgrid(*values, indexing="ij"), axis=-1).reshape(-1, len(names))
    labels = [", ".join(f"{n}={v:.4g}" for n, v in zip(names, row)) for row in mesh]
    return mesh, labels


def _band_flux(table, shape_fn, axis, point) -> np.ndarray:
    """Band flux of one unit term at one axis value, the way the component multiplies it.

    The table holds the band flux divided by the term's value at its own reference wavelength
    ``lam_ref``. The component multiplies the table read by the term at that wavelength, so this
    multiplies the same two factors. The reference is read from each table, because the exact
    table may choose a different one.
    """
    lam_ref = float(table["lam_ref"])
    idx = int(np.argmin(np.abs(_WAVE - lam_ref)))
    shape = np.asarray(shape_fn((point,)), dtype=np.float64)
    ratio = np.asarray(lookup_term_shape(table, {axis: point}), dtype=np.float64)
    return ratio * shape[idx]


class _Build(NamedTuple):
    """The arguments of one ``build_term_shape_table`` call made by an adapter."""

    shape_fn: Callable
    axes: dict
    convention: FilterConvention


def _term_shape(module, key, *, term, spec, bands, axis, coarse=False) -> Comparison:
    """Compare one term table of a radio or X-ray adapter with the exact table at its centers.

    The adapter's ``term_shape_table`` runs unchanged. The builder it calls is captured, so the
    exact table is the same builder with the axis at the cell centers, read at its own nodes.
    With ``coarse``, the table is rebuilt on the two end nodes of the axis alone.
    """
    from tengri.components import _term_shape_table as tst

    fw, ft = _padded(bands)
    real = tst.build_term_shape_table
    calls: list[_Build] = []

    def spy(shape_fn, axes, wave, fw_, ft_, redshift, *, convention):
        calls.append(_Build(shape_fn, dict(axes), convention))
        return real(shape_fn, axes, wave, fw_, ft_, redshift, convention=convention)

    with mock.patch.object(tst, "build_term_shape_table", spy):
        table = module.term_shape_table(
            wave=_WAVE,
            filter_waves_padded=fw,
            filter_trans_padded=ft,
            redshift=_REDSHIFT,
            parameters=spec,
            model=key,
            term=term,
            convention=_BESSELL,
        )
    assert table is not None, f"the {key} adapter declined its term table for {term!r}"
    (build,) = calls
    nodes = np.asarray(build.axes[axis], dtype=np.float64)
    centers = 0.5 * (nodes[1:] + nodes[:-1])
    exact = real(build.shape_fn, {axis: centers}, _WAVE, fw, ft, _REDSHIFT, convention=_BESSELL)
    got_table = table
    if coarse:
        ends = {axis: np.array([nodes[0], nodes[-1]])}
        got_table = real(build.shape_fn, ends, _WAVE, fw, ft, _REDSHIFT, convention=_BESSELL)
    got = np.stack([_band_flux(got_table, build.shape_fn, axis, c) for c in centers])
    want = np.stack([_band_flux(exact, build.shape_fn, axis, c) for c in centers])
    return Comparison(got, want, [f"{axis}={c:.4g}" for c in centers])


def _stack(*parts: Comparison) -> Comparison:
    """Rows of several comparisons over the same channels, one after another."""
    return Comparison(
        np.vstack([p.got for p in parts]),
        np.vstack([p.want for p in parts]),
        [label for p in parts for label in p.points],
    )


def _radio(key: str, axis: str, bounds: tuple[float, float], fixed=None) -> Comparison:
    from tengri.components.radio import radio_precompute as module

    return _term_shape(
        module,
        key,
        term=None,
        spec=_spec({axis: bounds}, fixed or {}),
        bands=_RADIO_BANDS,
        axis=axis,
    )


def _xray(key: str, term: str, axis: str, bounds, *, coarse=False) -> Comparison:
    from tengri.components.xray import xray_precompute as module

    fixed = {"xray_E_cut": _E_CUT, "xray_log_nh": _LOG_NH} if term == "agn" else {}
    return _term_shape(
        module,
        key,
        term=term,
        spec=_spec({axis: bounds}, fixed),
        bands=_XRAY_BANDS,
        axis=axis,
        coarse=coarse,
    )


def _tophat_um(lo_um: float, hi_um: float) -> tuple[np.ndarray, np.ndarray]:
    """Top-hat filter between two wavelengths in micron, observed frame, in Angstrom."""
    inner = np.geomspace(lo_um * 1e4, hi_um * 1e4, 400)
    wave = np.concatenate([[inner[0] * (1 - 1e-6)], inner, [inner[-1] * (1 + 1e-6)]])
    trans = np.concatenate([[0.0], np.ones_like(inner), [0.0]])
    return wave, trans


def _closure_bands(spectrum_fn, row, filters) -> np.ndarray:
    """Exact band averages of one dust closure, integrated on the rest-frame grid."""
    s = np.asarray(spectrum_fn(row), dtype=np.float64)
    return np.array(
        [
            np.trapezoid(np.interp(fw, _WIDE_AA, s) * ft / fw, fw) / np.trapezoid(ft / fw, fw)
            for fw, ft in filters
        ]
    )


def _dust_analytic(model: str) -> Comparison:
    """The analytic dust table at the centers of its default grid against the closure."""
    from tengri.components.dust import dust_analytic_precompute as adapter
    from tengri.components.dust.emission import DUST_EMISSION_MODELS

    filters = [_tophat_um(lo, hi) for lo, hi in _DUST_BANDS_UM]
    res = adapter.precompute(
        [f[0] for f in filters],
        [f[1] for f in filters],
        0.0,
        None,
        model=model,
        convention=_BESSELL,
    )
    lookup = adapter.build_lookup(res, model=model)
    names = adapter.AXIS_PARAMS[model]
    mesh, labels = _tensor_centers(names, res["axes"])
    got = np.asarray(
        jax.jit(jax.vmap(lambda row: jnp.ravel(lookup(1.0, *row))))(jnp.asarray(mesh)),
        dtype=np.float64,
    )
    closure = DUST_EMISSION_MODELS[model]
    spectrum_fn = jax.jit(
        lambda row: closure(jnp.asarray(_WIDE_AA), 1.0, redshift=0.0, **dict(zip(names, row)))
    )
    want = np.stack([_closure_bands(spectrum_fn, jnp.asarray(row), filters) for row in mesh])
    return Comparison(got, want, labels)


def _dale2014() -> Comparison:
    """The dale2014 free-shape table at the centers of the library's alpha grid.

    The exact value is the closure at each center, normalized and integrated by the same
    routine that builds the table's nodes.
    """
    from tengri.components.dust import dust_emission_precompute as adapter

    filters = [_tophat_um(lo, hi) for lo, hi in _DALE_BANDS_UM]
    fw = [f[0] for f in filters]
    ft = [f[1] for f in filters]
    res = adapter.precompute(fw, ft, _REDSHIFT, None, model="dale2014", convention=_BESSELL)
    table = adapter.table_arrays(res, "dale2014")
    name = adapter.AXIS_PARAMS["dale2014"][0]
    _, labels = _tensor_centers((name,), (table["axes"][name],))
    nodes = np.asarray(table["axes"][name], dtype=np.float64)
    centers = 0.5 * (nodes[1:] + nodes[:-1])
    got = np.stack(
        [
            np.asarray(adapter.lookup_from_table(table, "dale2014", 1.0, a), dtype=np.float64)
            for a in centers
        ]
    )
    native = np.asarray(adapter._shape_templates("dale2014")["wavelength_aa"], dtype=np.float64)
    wave = np.logspace(np.log10(native[0]), np.log10(native[-1]), adapter._SHAPE_EVAL_POINTS)
    exact = adapter.preintegrate_grid(
        templates=adapter._dale2014_node_spectra(centers, wave),
        wave_rest=wave,
        filter_waves=[np.asarray(f, dtype=np.float64) for f in fw],
        filter_trans=[np.asarray(f, dtype=np.float64) for f in ft],
        redshift=_REDSHIFT,
        dl_cm=1.0,
        axes=(centers,),
        energy_normalize=False,
        convention=_BESSELL,
    )
    return Comparison(got, np.asarray(exact.phot, dtype=np.float64), labels)


_CLOUDY_FILTERS = ["sdss_g", "sdss_r", "galex_fuv", "2mass_ks"]


def _cloudy_model(source, approx):
    """A delayed-SFH CLOUDY model on the synthetic grid, with the given precompute approx."""
    from tengri import DEFAULT, Fixed, Observation, Photometry, SEDModel, Uniform

    neb = {
        "type": "cloudy",
        "grid": source["grid"],
        "neb_logU": Uniform(-4.0, -1.0),
        "neb_logZ_gas": Uniform(-1.3, 0.2),
        "all_params": Fixed(DEFAULT),
    }
    return SEDModel.build(
        ssp_data=source["ssp"],
        observation=Observation(photometry=Photometry.from_names(_CLOUDY_FILTERS)),
        sfh={"type": "delayed", "all_params": Fixed(DEFAULT)},
        dust_attenuation={"type": "none"},
        neb=neb,
        redshift=Fixed(0.1),
        approx=approx,
    )


def _cloudy_lines() -> Comparison:
    """The CLOUDY line feature table at the centers of its axes, against the per-call lines.

    Only the six nebular lines are compared. The total SED is not, because the stars outshine
    the lines.
    """
    from tengri.forward.sed_model import FeaturePrecomp, WavePrecomp
    from tests._cloudy_grid import (
        _LINE_WAVE_AA,
        synthetic_ionizing_ssp,
        write_synthetic_cloudy_grid,
    )
    from tests.contract._table_accuracy import _center_params, grid_points

    with tempfile.TemporaryDirectory() as tmp:
        grid = write_synthetic_cloudy_grid(Path(tmp) / "grid.h5")
        source = {"ssp": synthetic_ionizing_ssp(), "grid": str(grid)}
        pair = _cloudy_model(source, (WavePrecomp(), FeaturePrecomp()))
        ref = _cloudy_model(source, (WavePrecomp(),))
        waves = jnp.asarray(_LINE_WAVE_AA, dtype=jnp.float64)
        base = _center_params(pair)
        pair.enable_fast_nebular(_LINE_WAVE_AA)  # the photometry-only table holds no lines
        assert pair._lines_served_state_free(), "the lines do not come from the table"
        assert not ref._lines_served_state_free(), "the reference lines come from a table"
        table = pair._nebular_grid_table
        points = grid_points(tuple(table.axis_names), tuple(table.axes), "centers")
        stacked = {name: jnp.asarray([point[name] for point in points]) for name in points[0]}
        got, want = (
            np.asarray(
                jax.jit(
                    lambda grid, model=model: jax.lax.map(
                        lambda point: model.predict_line_fluxes({**base, **point}, waves), grid
                    )
                )(stacked),
                dtype=np.float64,
            )
            for model in (pair, ref)
        )
    labels = [", ".join(f"{n}={v:.4g}" for n, v in p.items()) for p in points]
    # Each line on its own scale: the synthetic grid boosts Ly-alpha by 12 dex.
    peak = want.max(axis=0)
    return Comparison(got / peak, want / peak, labels)


def _composable_agn() -> Comparison:
    """The composable AGN band table at the centers of its axes, against the exact AGN SED.

    Reuses the cheap power-law family of the AGN table test. Only the AGN band fluxes are
    compared, never the total photometry.
    """
    from tengri.components.agn.component import AGNSEDComponent
    from tengri.observation.photometry import lnu_filter_integral
    from tests.contract.test_agn_precompute_table_wired import (
        _BANDS_AA,
        _band_table,
        _decline_reason,
        _family_model,
        _tophat,
    )

    key = "powerlaw+simple+smc_prevot/lbol+ebv"
    table_model = _family_model("table", key)
    table = _band_table(table_model)
    assert table is not None, f"{key} declined its table: {_decline_reason(table_model)}"
    exact_model = _family_model("exact", key)
    names = sorted(table["axes"])
    mesh, labels = _tensor_centers(names, [table["axes"][n] for n in names])
    base = dict(exact_model.spec.sample(jax.random.PRNGKey(0)))
    bands = [_tophat(center) for center in _BANDS_AA]

    def table_row(row):
        params = {**table_model.spec.get_fixed_values(), **base, **dict(zip(names, row))}
        return AGNSEDComponent._band_table_phot(params, table)[0]

    def exact_row(row):
        state = exact_model.predict_state({**base, **dict(zip(names, row))})
        return jnp.stack(
            [
                lnu_filter_integral(
                    state.derived["sed_agn"],
                    state.wave,
                    band.wave,
                    band.trans,
                    redshift=jnp.asarray(0.1),
                    convention=_BESSELL,
                )
                for band in bands
            ]
        )

    got, want = (
        np.asarray(jax.jit(lambda grid, fn=fn: jax.lax.map(fn, grid))(jnp.asarray(mesh)))
        for fn in (table_row, exact_row)
    )
    return Comparison(got, want, labels)


def _ssp() -> Comparison:
    """The SSP band fluxes at the metallicity centers, against the same SSP at those centers.

    Between two library metallicities the model's spectrum is linear in metallicity, so the exact
    value at a center is the average of the two neighboring spectra, integrated in the same way.
    """
    from tengri.components.stellar.sps import precompute as sps
    from tengri.components.stellar.sps.dsps_wrapper import SSPData

    wave = jnp.logspace(2.0, 7.0, 1600)
    ages = jnp.linspace(-3.0, 1.14, 25)
    lgmet = jnp.linspace(-2.5, -1.2, 6)
    spectra = (
        jnp.abs(
            ((5000.0 / wave) ** 2)[None, None, :]
            * (1.0 + 0.15 * (ages - ages.mean()))[None, :, None]
            * jnp.exp(0.4 * lgmet)[:, None, None]
        )
        + 1e-12
    )
    ssp = SSPData(ssp_wave=wave, ssp_flux=spectra, ssp_lg_age_gyr=ages, ssp_lgmet=lgmet)
    filters = [load_tophat_filter(c, 0.3 * c, name=f"b{int(c)}") for c in (5500.0, 2.2e4)]
    fw = [np.asarray(f.wave, dtype=np.float64) for f in filters]
    ft = [np.asarray(f.trans, dtype=np.float64) for f in filters]
    table = sps.precompute_photometry(
        ssp_data=ssp,
        filter_waves=fw,
        filter_trans=ft,
        redshift=_REDSHIFT,
        dl_cm=1.0,
        convention=_BESSELL,
    )
    nodes = np.asarray(lgmet, dtype=np.float64)
    centers = 0.5 * (nodes[1:] + nodes[:-1])
    midspectra = SSPData(
        ssp_wave=wave,
        ssp_flux=0.5 * (spectra[:-1] + spectra[1:]),
        ssp_lg_age_gyr=ages,
        ssp_lgmet=jnp.asarray(centers),
    )
    exact = sps.precompute_photometry(
        ssp_data=midspectra,
        filter_waves=fw,
        filter_trans=ft,
        redshift=_REDSHIFT,
        dl_cm=1.0,
        convention=_BESSELL,
    )
    got = [
        np.asarray(sps.interpolate_ssp_phot_metallicity(table.ssp_phot, lgmet, c)) for c in centers
    ]
    want = [np.asarray(row) for row in exact.ssp_phot]
    labels = [f"met_logzsol={c:.3f}" for c in centers]
    return Comparison(
        np.stack([g.ravel() for g in got]), np.stack([w.ravel() for w in want]), labels
    )


_GAMMA_AGN = _declared_bounds(XRAY_PARAMS, "xray_gamma_agn")

#: Adapter name -> the check of its own output. The literal ranges belong to indices that declare
#: no free prior (``radio_alpha_ff``, ``xray_gamma_hmxb``, ``xray_gamma_lmxb``).
CHECKS: dict[str, Callable[[], Comparison]] = {
    "radio_synchrotron": lambda: _radio(
        "radio_synchrotron", "radio_alpha_sf", _declared_bounds(RADIO_PARAMS, "radio_alpha_sf")
    ),
    "radio_freefree": lambda: _radio(
        "radio_freefree", "radio_alpha_ff", (-0.2, 0.0), fixed={"radio_T_e": _RADIO_T_E}
    ),
    "radio_agn_jet": lambda: _radio(
        "radio_agn_jet",
        "radio_alpha_agn",
        _declared_bounds(RADIO_PARAMS, "radio_alpha_agn"),
        fixed={"radio_log_nu_cut": _NU_CUT},
    ),
    "xray_xrb": lambda: _stack(
        _xray("xray_xrb", "hmxb", "xray_gamma_hmxb", (1.7, 2.3)),
        _xray("xray_xrb", "lmxb", "xray_gamma_lmxb", (1.4, 1.9)),
    ),
    "xray_corona": lambda: _xray("xray_corona", "agn", "xray_gamma_agn", _GAMMA_AGN),
    "xray_corona_lopez24": lambda: _xray(
        "xray_corona_lopez24", "agn", "xray_gamma_agn", _GAMMA_AGN
    ),
    "modified_blackbody": lambda: _dust_analytic("modified_blackbody"),
    "graybody": lambda: _dust_analytic("graybody"),
    "dale2014": _dale2014,
    "cloudy": _cloudy_lines,
    "composable_agn": _composable_agn,
    "ssp": _ssp,
}

#: Adapter name -> why its table does not interpolate its own approximation over the axes. Only
#: for an adapter whose table read and exact path use the same interpolation of the same nodes.
EXACT_ON_ITS_AXES: dict[str, str] = {
    "mappings_shock": (
        "the band table contracts the line luminosities with fixed per-line coefficients, so it "
        "holds no axis-dependent values, and those luminosities come from the same PCHIP over the "
        "MAPPINGS nodes on both paths (ShockNebular's Halpha anchor calls shock_line_ratios)"
    ),
}


def _worst(cmp: Comparison) -> tuple[float, str]:
    """Worst ``|got / want - 1|`` over the live channels, and where it occurs."""
    got = np.asarray(cmp.got, dtype=np.float64)
    want = np.asarray(cmp.want, dtype=np.float64)
    assert got.shape == want.shape and got.ndim == 2, f"got {got.shape}, want {want.shape}"
    assert np.all(np.isfinite(want)), "the exact value is not finite at some center"
    assert np.all(np.isfinite(got)), "the table is not finite at some center"
    brightest = want.max(axis=1, keepdims=True)
    assert np.all(brightest > 0.0), "a center has no positive exact value"
    live = want >= LIVE_FRACTION * brightest
    never_live = np.flatnonzero(~live.any(axis=0)).tolist()
    assert not never_live, f"channels {never_live} are too faint to be checked at any center"
    assert np.all(want[live] > 0.0), "a live channel has a non-positive exact value"
    rel = np.where(live, np.abs(got / np.where(live, want, 1.0) - 1.0), 0.0)
    i, j = np.unravel_index(int(np.argmax(rel)), rel.shape)
    return float(rel[i, j]), f"center {cmp.points[i]}, channel {j}"


def test_every_registered_adapter_is_checked():
    registered = set(registered_components())
    checked = set(CHECKS) | set(EXACT_ON_ITS_AXES)
    overlap = sorted(set(CHECKS) & set(EXACT_ON_ITS_AXES))
    missing = sorted(registered - checked)
    extra = sorted(checked - registered)
    assert not overlap, f"adapters listed both as checked and exact: {overlap}"
    assert not missing, f"registered precompute adapters with no cell-center check: {missing}"
    assert not extra, f"cell-center checks for unregistered adapters: {extra}"


@pytest.mark.parametrize("name", sorted(CHECKS))
def test_table_matches_exact_at_cell_centers(name):
    worst, where = _worst(CHECKS[name]())
    tol = TOLERANCE.get(name, DEFAULT_TOLERANCE)
    assert worst <= tol, (
        f"{name}: worst |got/want - 1| = {worst:.3e} at {where}, tolerance {tol:g}"
    )


def test_the_check_sees_a_coarse_table():
    """Thinning the xray_corona axis to its end nodes pushes the same measure past tolerance."""
    name = "xray_corona"
    worst, where = _worst(_xray(name, "agn", "xray_gamma_agn", _GAMMA_AGN, coarse=True))
    tol = TOLERANCE.get(name, DEFAULT_TOLERANCE)
    assert worst > tol, f"a two-node {name} table is within {tol:g} (worst {worst:.3e} at {where})"

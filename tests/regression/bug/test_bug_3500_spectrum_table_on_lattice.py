# SPDX-License-Identifier: BSD-3-Clause
r"""The spectrum table holds the templates on the projection's ln-lambda lattice (#3500).

``approx=SpectrumPrecomp()`` used to hold the SSP templates at the pixel centers, broadened
on the native grid in 16 index segments, and to convolve the instrument kernel on the
pixels. The table now holds each template as the cell means the exact projection loads onto
its :math:`\ln\lambda` lattice, and ends in the same kernel and readout
(``lattice_pixel_read``), at the pixel centers or as the mean between the pixel edges.

The flux-conserving exact path with a Gaussian resolution moved onto the same lattice. Its
reference here is the pixel mean of ``tests/_lsf_reference.convolve_piecewise_linear``,
which integrates the model's interpolant segment by segment and shares no code with the
lattice.
"""

from __future__ import annotations

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.integrate import simpson

from tengri import DEFAULT, Fixed, Observation, SEDModel, Uniform
from tengri.components.stellar.sps.precompute import (
    SpectrumLatticeTable,
    spectrum_lattice_table_nbytes,
)
from tengri.forward.precompute_report import precompute_engagement_report
from tengri.forward.sed_model import SpectrumPrecomp
from tengri.observation.observation import _instrument_only_rest_sed
from tengri.observation.spectroscopy import Spectroscopy
from tengri.observation.spectrum import (
    _pixel_edges,
    apply_lsf,
    compute_spectrum_conserving,
    lattice_span,
    project_spectrum,
)
from tengri.units import lnu_to_fnu
from tengri.utils.physics_constants import C_KM_S, GAUSSIAN_FWHM_PER_SIGMA
from tests._data_skip import requires_cue_weights
from tests._lsf_reference import convolve_piecewise_linear

pytestmark = pytest.mark.regression_bug

_Z = 0.1
_FINE = np.linspace(4000.0, 7900.0, 1800)
_COARSE = np.linspace(4000.0, 7900.0, 300)


def _build(
    ssp,
    *,
    approx,
    wave_obs,
    resample,
    resolution,
    sigma_v,
    redshift=None,
    resolution_matrix=None,
    **components,
):
    obs = Observation(
        spectroscopy=Spectroscopy(
            resample=resample,
            wave_obs=wave_obs,
            resolution=resolution,
            resolution_matrix=resolution_matrix,
        )
    )
    base = SEDModel.build(
        ssp_data=ssp,
        observation=obs,
        redshift=Fixed(_Z) if redshift is None else redshift,
        sfh={"type": "tsnorm", "all_params": Fixed(DEFAULT)},
        neb={"type": "none"},
        **components,
    )
    spec = base.spec.merge_observation_params(sigma_v_kms=sigma_v)
    return SEDModel(spec, ssp, observation=obs, approx=approx)


def _pair(ssp, **kwargs):
    """The exact model and its spectrum-table twin; the table must be active."""
    exact = _build(ssp, approx=None, **kwargs)
    table = _build(ssp, approx=SpectrumPrecomp(), **kwargs)
    assert table._approx.get("spectrum_precomp"), "the table declined; the test would be vacuous"
    return exact, table


def _max_rel(a, b) -> float:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


# ── the table against the exact path ─────────────────────────────────────────


@pytest.mark.parametrize(
    ("resample", "wave_obs", "resolution", "bound"),
    [
        # Measured 9.5e-5: the per-pixel library width puts the instrument kernel in 16
        # segments, applied to the combined kernel on one side and after sigma_v on the other.
        ("point", _FINE, 2000.0, 3e-4),
        # Measured 1.2e-6.
        ("point", _FINE, None, 1e-5),
        # Measured 1.3e-5 and 1.2e-5.
        ("conserving", _COARSE, 2000.0, 5e-5),
        ("conserving", _COARSE, None, 5e-5),
    ],
)
def test_table_matches_the_exact_path(ssp_data_wne, resample, wave_obs, resolution, bound):
    exact, table = _pair(
        ssp_data_wne,
        wave_obs=wave_obs,
        resample=resample,
        resolution=resolution,
        sigma_v=Fixed(150.0),
    )
    assert _max_rel(table.predict_spectrum({}), exact.predict_spectrum({})) < bound


def test_table_with_dust_and_igm_matches_away_from_the_calzetti_branch_join(ssp_data_wne):
    """The table applies dust after the velocity kernel; the exact path before it.

    The two orders differ only where the curve is not smooth. The Calzetti law's two
    branches meet at 0.63 micron with a step of 0.025 in k, which the exact path smooths
    by sigma_v and the table does not.
    """
    exact, table = _pair(
        ssp_data_wne,
        wave_obs=_FINE,
        resample="point",
        resolution=2000.0,
        sigma_v=Fixed(150.0),
        igm={"type": "madau"},
        dust_attenuation={
            "type": "two_component",
            "law": "calzetti",
            "all_params": Fixed(DEFAULT),
        },
    )
    f_exact = np.asarray(exact.predict_spectrum({}), dtype=float)
    f_table = np.asarray(table.predict_spectrum({}), dtype=float)
    rest = _FINE / (1.0 + _Z)
    near_join = np.abs(rest - 6300.0) < 30.0
    peak = np.max(np.abs(f_exact))
    # Measured: 4.5e-4 of peak at the join, at most 1e-4 elsewhere.
    assert np.max(np.abs(f_table - f_exact)[near_join]) / peak < 1.5e-3
    assert np.max(np.abs(f_table - f_exact)[~near_join]) / peak < 3e-4


def test_conserving_table_with_a_single_screen_at_the_calzetti_join(ssp_data_wne):
    """One pixel straddles the 0.63 micron join; the worst pixel is reported against exact."""
    exact, table = _pair(
        ssp_data_wne,
        wave_obs=_COARSE,
        resample="conserving",
        resolution=2000.0,
        sigma_v=Fixed(150.0),
        dust_attenuation={
            "type": "single_component",
            "law": "calzetti",
            "all_params": Fixed(DEFAULT),
        },
    )
    edges = np.asarray(_pixel_edges(jnp.asarray(_COARSE))) / (1.0 + _Z)
    assert np.any((edges[:-1] < 6300.0) & (edges[1:] > 6300.0)), "no pixel straddles the join"
    # Measured: 3.5e-4 of peak, at the join (tau_v = 1); 1.8e-5 elsewhere.
    assert _max_rel(table.predict_spectrum({}), exact.predict_spectrum({})) < 5e-4


@pytest.mark.parametrize("resample", ["point", "conserving"])
def test_one_table_serves_a_free_redshift(ssp_data_wne, resample):
    kwargs = dict(
        wave_obs=_FINE,
        resample=resample,
        resolution=2000.0,
        sigma_v=Fixed(150.0),
        redshift=Uniform(0.05, 0.3),
    )
    exact, table = _pair(ssp_data_wne, **kwargs)
    for z in (0.06, 0.171, 0.29):
        params = {"redshift": z}
        assert _max_rel(table.predict_spectrum(params), exact.predict_spectrum(params)) < 3e-4


# ── what the table holds ─────────────────────────────────────────────────────


def test_table_is_on_the_lattice_and_its_size_is_predicted(ssp_data_wne):
    model = _build(
        ssp_data_wne,
        approx=SpectrumPrecomp(),
        wave_obs=_FINE,
        resample="point",
        resolution=2000.0,
        sigma_v=Fixed(150.0),
    )
    chain = model._cached_component_chain or model._build_component_chain()
    table = chain[0]._state.ssp_spec_lut
    assert isinstance(table, SpectrumLatticeTable)
    origin, n_cells = lattice_span(_FINE, _Z, _Z)
    assert (table.origin, table.n_cells) == (origin, n_cells)
    cube = ssp_data_wne.ssp_flux
    assert table.ssp_on_lattice.shape == (*cube.shape[:-1], n_cells)
    assert table.ssp_on_lattice_slope.shape == table.ssp_on_lattice.shape
    held = table.ssp_on_lattice.nbytes + table.ssp_on_lattice_slope.nbytes
    assert spectrum_lattice_table_nbytes(cube.shape, n_cells, cube.dtype.itemsize) == held


# ── where the table declines ─────────────────────────────────────────────────


def test_table_declines_a_kernel_the_lattice_does_not_resolve(ssp_data_wne):
    """MILES at R = 2000 with no dispersion: the library width cancels the instrument's."""
    with pytest.warns(UserWarning, match="lattice does not resolve"):
        model = _build(
            ssp_data_wne,
            approx=SpectrumPrecomp(),
            wave_obs=_FINE,
            resample="point",
            resolution=2000.0,
            sigma_v=Fixed(0.0),
        )
    assert not model._approx.get("spectrum_precomp")


# A runtime redshift with no declared range keeps a static cell count and lets the lattice
# origin follow the redshift. With no resolution it equals a build fixed at that redshift
# to round-off. With one, the library width varies along the spectrum and is applied in
# segments of the lattice, whose count of cells differs by one or two between the two
# builds: measured 4.4e-7 (point) and 1.3e-7 (flux-conserving) of peak.
@pytest.mark.parametrize(
    ("resample", "resolution", "bound"),
    [("point", 2000.0, 2e-6), ("conserving", 2000.0, 2e-6), ("conserving", None, 1e-10)],
)
def test_runtime_redshift_is_not_read_from_the_placeholder_lattice(
    ssp_data_wne, resample, resolution, bound
):
    """The lattice of the placeholder redshift returned fluxes 36 to 326 times the peak."""
    kwargs = dict(wave_obs=_COARSE, resample=resample, resolution=resolution, sigma_v=Fixed(150.0))
    promoted = _build(ssp_data_wne, approx=None, **kwargs).with_runtime_redshift()
    for z in (0.1, 0.25):
        fixed = _build(ssp_data_wne, approx=None, redshift=Fixed(z), **kwargs)
        got = promoted.predict_spectrum({"redshift": z})
        assert _max_rel(got, fixed.predict_spectrum({})) < bound


def test_table_declines_a_runtime_redshift_with_no_range(ssp_data_wne):
    """The table's cells are built for a redshift range; a rangeless promotion runs exact."""
    kwargs = dict(wave_obs=_COARSE, resample="point", resolution=2000.0, sigma_v=Fixed(150.0))
    table = _build(ssp_data_wne, approx=SpectrumPrecomp(), **kwargs)
    assert table._approx.get("spectrum_precomp")
    with pytest.warns(UserWarning, match="runtime redshift with no declared range"):
        promoted = table.with_runtime_redshift()
    assert not promoted._approx.get("spectrum_precomp")
    assert "runtime redshift" in _recorded_reason(promoted)
    fixed = _build(ssp_data_wne, approx=None, redshift=Fixed(0.25), **kwargs)
    # Measured 150 times the peak when the placeholder's table was read.
    assert (
        _max_rel(promoted.predict_spectrum({"redshift": 0.25}), fixed.predict_spectrum({})) < 3e-4
    )


def test_joint_promotion_judges_the_catalog_range_not_the_placeholder(ssp_data_wne):
    """At the placeholder z = 0.1 no pixel is blueward of Lyman-alpha; at z = 3 they are."""
    from tengri import Photometry, WavePrecomp

    obs = Observation(
        photometry=Photometry.from_names(["sdss_g", "sdss_r", "sdss_i"]),
        spectroscopy=Spectroscopy(resample="conserving", wave_obs=_COARSE, resolution=2000.0),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        base = SEDModel.build(
            ssp_data=ssp_data_wne,
            observation=obs,
            redshift=Fixed(_Z),
            sfh={"type": "tsnorm", "all_params": Fixed(DEFAULT)},
            neb={"type": "none"},
            igm={"type": "madau"},
        )
        model = SEDModel(
            base.spec.merge_observation_params(sigma_v_kms=Fixed(150.0)),
            ssp_data_wne,
            observation=obs,
            approx=WavePrecomp(catalog_z_range=(0.05, 3.0)),
        )
    assert not model._approx.get("spectrum_precomp")
    assert "Lyman-alpha" in _recorded_reason(model)
    assert "Lyman-alpha" in model._spectrum_auto_exact_reason(model.observation)


@pytest.mark.parametrize("z", [0.0, 0.1, 0.37, 1.5, 6.2])
def test_the_runtime_lattice_window_is_the_static_one_at_that_redshift(z):
    """Same origin as the static lattice of one redshift, and at least as many cells."""
    from tengri.observation.spectrum import lattice_cells_for, lattice_window_at

    origin, n_cells = lattice_window_at(jnp.asarray(_COARSE), z, lattice_cells_for(_COARSE))
    static_origin, static_cells = lattice_span(_COARSE, z, z)
    assert float(origin) == pytest.approx(static_origin, abs=1e-12)
    assert static_cells <= n_cells <= static_cells + 2


def test_table_refuses_a_redshift_outside_the_range_it_was_built_for(ssp_data_wne):
    kwargs = dict(wave_obs=_COARSE, resample="conserving", resolution=2000.0)
    table = _build(
        ssp_data_wne,
        approx=SpectrumPrecomp(),
        sigma_v=Fixed(150.0),
        redshift=Uniform(0.05, 0.3),
        **kwargs,
    )
    assert table._approx.get("spectrum_precomp")
    assert np.all(np.isfinite(np.asarray(table.predict_spectrum({"redshift": 0.3}))))
    with pytest.raises(ValueError, match="outside the range"):
        table.predict_spectrum({"redshift": 0.45})


@requires_cue_weights
def test_emission_lines_match_an_independent_convolution():
    """The nebular family on flux-conserving pixels against a reference that shares no code.

    The Cue model of the line-kinematics golden (R = 1500, 5 Angstrom pixels). Its nebular
    contribution, the spectrum with lines minus the spectrum without, is compared with
    the pixel mean of ``convolve_piecewise_linear`` of the nebular SED at the instrument
    width. Measured 1.3e-5 of the line peak; the model-grid kernel this replaced was
    2.0e-2 off in the wing of H-alpha.
    """
    from tests.contract import _line_kinematics_cases as cases

    wave, z, resolution = np.linspace(4500.0, 7500.0, 600), 0.1, 1500.0

    def build(**kw):
        spectroscopy = Spectroscopy(
            wave_obs=jnp.asarray(wave), resolution=resolution, resample="conserving"
        )
        return cases.build(Observation(spectroscopy=spectroscopy), **kw)

    with_lines, without = build(), build(neb={"type": "none"})
    params = with_lines.spec.sample(jax.random.PRNGKey(1))
    nebular = np.asarray(with_lines.predict_spectrum(params)) - np.asarray(
        without.predict_spectrum(params)
    )
    state = with_lines.predict_state(params)
    edges = np.asarray(_pixel_edges(jnp.asarray(wave)))
    sub = np.linspace(edges[:-1], edges[1:], 33)
    width = 1.0 / (GAUSSIAN_FWHM_PER_SIGMA * resolution)
    values = convolve_piecewise_linear(
        np.asarray(state.wave),
        np.asarray(_instrument_only_rest_sed(state)),
        sub.ravel(),
        z,
        np.full(sub.size, width),
        quantity="nufnu",
    ).reshape(sub.shape)
    dimming = float(lnu_to_fnu(jnp.ones(()), float(with_lines._get_dl_cm(params)), z))
    reference = dimming * simpson(values, x=sub, axis=0) / (edges[1:] - edges[:-1])
    assert _max_rel(nebular, reference) < 1e-4


def test_table_declines_a_configured_range_narrower_than_the_redshift_prior(ssp_data_wne):
    """Cells built to z = 0.2 cannot serve a prior that reaches 0.3; the build says so."""
    kwargs = dict(wave_obs=_COARSE, resample="conserving", resolution=2000.0)
    with pytest.warns(UserWarning, match="set z_min and z_max to cover the prior"):
        model = _build(
            ssp_data_wne,
            approx=SpectrumPrecomp(z_max=0.2),
            sigma_v=Fixed(150.0),
            redshift=Uniform(0.05, 0.3),
            **kwargs,
        )
    assert not model._approx.get("spectrum_precomp")
    assert "cells built for" in _recorded_reason(model)
    # A range that covers the prior is served, and the refusal at predict reads that range.
    wide = _build(
        ssp_data_wne,
        approx=SpectrumPrecomp(z_min=0.04, z_max=0.31),
        sigma_v=Fixed(150.0),
        redshift=Uniform(0.05, 0.3),
        **kwargs,
    )
    assert wide._approx.get("spectrum_precomp")
    assert wide._spectrum_table_z_range() == (0.04, 0.31)


def test_a_traced_pixel_grid_with_no_lattice_window_raises_and_names_the_fix():
    """Flux-conserving pixels need a lattice; a traced grid cannot size one."""
    from tengri.observation.spectrum import lattice_cells_for

    sed, rest = jnp.asarray(_SED), jnp.asarray(_WAVE_REST)

    def project(wave_obs, window):
        return project_spectrum(
            sed, rest, wave_obs, _Z, _DL_CM, resolution=2000.0, conserving=True,
            lattice_window=window,
        )  # fmt: skip

    with pytest.raises(ValueError, match=r"pass lattice_window=\(None, n_cells\)"):
        jax.jit(lambda w: project(w, None))(jnp.asarray(_COARSE))
    window = (None, lattice_cells_for(_COARSE))
    traced = jax.jit(lambda w: project(w, window))(jnp.asarray(_COARSE))
    assert _max_rel(traced, project(jnp.asarray(_COARSE), None)) < 1e-10


def _recorded_reason(model):
    decline = model.band_table_decline("stellar", "spectrum_table")
    return None if decline is None else decline.reason


_SCREEN = {"type": "single_component", "law": "calzetti", "all_params": Fixed(DEFAULT)}
_SERVED = dict(wave_obs=_COARSE, resample="conserving", resolution=2000.0, sigma_v=Fixed(150.0))
# name -> (how the table is asked for, build overrides, text of the recorded reason)
_DECLINE_CELLS = {
    "explicit_narrow_kernel": (
        "explicit",
        dict(resample="point", sigma_v=Fixed(0.0), wave_obs=_FINE),
        "lattice does not resolve",
    ),
    "explicit_banded_matrix": ("explicit", dict(resolution=None, matrix=True), "banded"),
    "auto_narrow_kernel": (
        "auto",
        dict(resample="point", sigma_v=Fixed(0.0), wave_obs=_FINE),
        "lattice does not resolve",
    ),
    "auto_dust_step": ("auto", dict(dust_attenuation=_SCREEN), "dust law with a step"),
    "auto_igm_edge": (
        "auto",
        dict(redshift=Fixed(3.0), igm={"type": "madau"}),
        "blueward of rest Lyman-alpha",
    ),
    "auto_free_sigma_v": ("auto", dict(sigma_v=Uniform(20.0, 2000.0)), "free sigma_v_kms"),
}


@pytest.mark.parametrize("cell", sorted(_DECLINE_CELLS))
def test_every_decline_is_recorded_with_its_reason(ssp_data_wne, cell):
    """Each way the table does not serve leaves one Decline in the model's store."""
    from tengri.inference.fitter import _spectrum_lut_for_auto
    from tengri.observation.banded import gaussian_resolution_bands

    how, overrides, text = _DECLINE_CELLS[cell]
    kwargs = {**_SERVED, **overrides}
    if kwargs.pop("matrix", False):
        wave = jnp.asarray(kwargs["wave_obs"])
        kwargs["resolution_matrix"] = gaussian_resolution_bands(wave, 2000.0, 11)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if how == "explicit":
            model = _build(ssp_data_wne, approx=SpectrumPrecomp(), **kwargs)
            assert not model._approx.get("spectrum_precomp")
        else:
            model = _build(ssp_data_wne, approx=None, **kwargs)
            assert _recorded_reason(model) is None
            assert _spectrum_lut_for_auto(model) is None
    assert text in _recorded_reason(model)
    summary = precompute_engagement_report(model).summary_text()
    assert "Spectrum table: DECLINED" in summary and text in summary


@pytest.mark.parametrize(
    ("overrides", "texts"),
    [
        (dict(dust_attenuation=_SCREEN), ("dust-law step",)),
        (dict(redshift=Fixed(3.0), igm={"type": "madau"}), ("Lyman-alpha",)),
    ],
)
def test_an_explicit_table_serving_with_a_known_difference_records_it(
    ssp_data_wne, overrides, texts
):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = _build(ssp_data_wne, approx=SpectrumPrecomp(), **{**_SERVED, **overrides})
    assert model._approx.get("spectrum_precomp")
    assert _recorded_reason(model) is None
    bound = model.band_table_decline("stellar", "spectrum_table_bound").reason
    assert bound.startswith("served, not exact: ")
    assert all(text in bound for text in texts)
    # A second difference joins the first in the one record.
    model._record_spectrum_table_bound("a second difference")
    joined = model.band_table_decline("stellar", "spectrum_table_bound").reason
    assert joined == bound + "; a second difference"
    assert f"Spectrum table: {joined}" in precompute_engagement_report(model).summary_text()


def test_auto_takes_the_table_where_it_serves_and_records_nothing(ssp_data_wne):
    from tengri.inference.fitter import _spectrum_lut_for_auto

    model = _build(ssp_data_wne, approx=None, **_SERVED)
    assert isinstance(_spectrum_lut_for_auto(model), SpectrumPrecomp)
    assert _recorded_reason(model) is None
    assert model.band_table_decline("stellar", "spectrum_table_bound") is None


def test_conserving_pixels_are_served_at_any_kernel_width(ssp_data_wne):
    """The pixel mean integrates the cell means exactly, so a narrow kernel is no limit."""
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*spectrum table cannot serve.*")
        exact, table = _pair(
            ssp_data_wne,
            wave_obs=_COARSE,
            resample="conserving",
            resolution=2000.0,
            sigma_v=Fixed(0.0),
        )
    # Measured: 8.4e-14 of peak; with no baked dispersion the two run the same operations.
    assert _max_rel(table.predict_spectrum({}), exact.predict_spectrum({})) < 5e-5


# ── the conserving exact path against an analytic reference ──────────────────

_LINES = (
    (3934.8, 0.60, 1.2),
    (3969.6, 0.50, 1.2),
    (4861.3, 0.40, 1.0),
    (5175.0, 0.30, 1.5),
    (5895.0, 0.35, 1.3),
    (6564.6, 0.50, 1.0),
)
_WAVE_REST = np.concatenate(
    [
        np.linspace(1000.0, 3500.0, 400, endpoint=False),
        np.arange(3500.0, 7500.0, 0.9),
        np.linspace(7500.0, 20000.0, 600),
    ]
)
_SED = (
    1.0e28
    * (_WAVE_REST / 5500.0) ** -0.7
    * (1.0 - sum(d * np.exp(-0.5 * ((_WAVE_REST - c) / w) ** 2) for c, d, w in _LINES))
)
_DL_CM = 1.4e27


def _pixel_mean_reference(wave_obs, resolution, sigma_v_kms, n_sub=33):
    """Pixel mean of the closed-form convolution, by Simpson's rule over each pixel."""
    edges = np.asarray(_pixel_edges(jnp.asarray(wave_obs)))
    width = np.sqrt((C_KM_S / (GAUSSIAN_FWHM_PER_SIGMA * resolution)) ** 2 + sigma_v_kms**2)
    sub = np.linspace(edges[:-1], edges[1:], n_sub)
    values = convolve_piecewise_linear(
        _WAVE_REST, _SED, sub.ravel(), _Z, np.full(sub.size, width / C_KM_S), quantity="nufnu"
    ).reshape(sub.shape)
    dimming = float(lnu_to_fnu(jnp.ones(()), _DL_CM, _Z))
    return dimming * simpson(values, x=sub, axis=0) / (edges[1:] - edges[:-1])


@pytest.mark.parametrize(
    ("wave_obs", "resolution", "sigma_v_kms"),
    [(_FINE, 2000.0, 0.0), (_FINE, 2000.0, 150.0), (_COARSE, 500.0, 150.0), (_FINE, 5000.0, 30.0)],
)
def test_conserving_exact_path_matches_the_pixel_mean_reference(wave_obs, resolution, sigma_v_kms):
    reference = _pixel_mean_reference(wave_obs, resolution, sigma_v_kms)
    out = project_spectrum(
        jnp.asarray(_SED),
        jnp.asarray(_WAVE_REST),
        jnp.asarray(wave_obs),
        _Z,
        _DL_CM,
        resolution=resolution,
        sigma_v_kms=sigma_v_kms,
        conserving=True,
    )
    # Measured: 1.6e-5, 2.3e-6, 3.2e-7 and 2.9e-5 of peak.
    assert _max_rel(out, reference) < 1e-4


def test_the_kernel_on_the_model_grid_is_measurably_different():
    """The fixture can see the defect: the model-grid route is off by more than 1e-3."""
    reference = _pixel_mean_reference(_FINE, 2000.0, 150.0)
    # The route this PR removed: the kernel in index segments of the model grid
    # (``apply_lsf``), then the pixel integral.
    broadened = apply_lsf(
        jnp.asarray(_SED), jnp.asarray(_WAVE_REST) * (1.0 + _Z), 2000.0, sigma_v_kms=150.0
    )
    old = compute_spectrum_conserving(
        broadened, jnp.asarray(_WAVE_REST), jnp.asarray(_FINE), _Z, _DL_CM
    )
    # Measured: 2.8e-3 of peak.
    assert _max_rel(old, reference) > 1e-3


def test_conserving_gradient_in_sigma_v_matches_a_finite_difference():
    def loss(sigma_v):
        flux = project_spectrum(
            jnp.asarray(_SED),
            jnp.asarray(_WAVE_REST),
            jnp.asarray(_COARSE),
            _Z,
            _DL_CM,
            resolution=2000.0,
            sigma_v_kms=sigma_v,
            conserving=True,
            lattice_window=lattice_span(_COARSE, _Z, _Z),
        )
        return jnp.sum(flux**2) * 1.0e54

    sigma_v, step = 150.0, 1.0e-1
    grad = float(jax.grad(loss)(sigma_v))
    reference = float((loss(sigma_v + step) - loss(sigma_v - step)) / (2.0 * step))
    assert np.isfinite(grad), "a positive kernel width has a finite derivative"
    assert grad != 0.0, "150 km/s broadens every absorption line of the fixture"
    np.testing.assert_allclose(grad, reference, rtol=1e-5)

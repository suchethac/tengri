# SPDX-License-Identifier: BSD-3-Clause
"""The observation's kinematic groups are the one width and offset of every rendered line.

The forward spectrum, the band tables and the band line projection read the same
``line_kinematics_at``; the nebular parameter ``neb_eline_sigma_kms`` no longer exists. The
tests pin that photometry through a narrow, steep-edged filter follows the group width and
agrees with an independent fine-grid integral of the line profile (a triweight for the
rendered spectrum, a Gaussian in ln lambda for the band tables), that a named group moves only
its own lines, that a table with a fixed width agrees with the exact path and declines a free
one, and the gradient and the zero-width limit of the band projection.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri import (
    DEFAULT,
    Fixed,
    LineTreatment,
    Observation,
    Photometry,
    SEDModel,
    Spectroscopy,
    Uniform,
)
from tengri._data_setup import find_data_str
from tengri.observation.photometry import FilterCurve
from tengri.utils.band_projection import BandSpec, delta_line_matrix, line_band_weights
from tengri.utils.filter_convention import FilterConvention
from tengri.utils.physics_constants import C_KM_S
from tests._cloudy_grid import write_synthetic_cloudy_grid
from tests._data_skip import requires_cue_weights
from tests.contract import _line_kinematics_cases as cases

pytestmark = pytest.mark.contract

_Z = 0.1
_H_BETA_REST = 4862.68
# Exact path against the fine-grid Gaussian: measured 5.0e-3 (cue; the rest-frame grid's 0.9 A
# nodes against the 1 A filter ramp), 1e-6 for line_band_weights.
_EXACT_RTOL = 8e-3
_WIDTHS = (150.0, 400.0, 800.0)  # resolved on the SSP grid (0.9 A) at every width


def _edge_filter(lam_obs: float) -> FilterCurve:
    """A top hat whose upper edge ramps from 1 to 0 over 1 A, 2 A beyond the line."""
    wave = np.array([-40.0, -39.0, 2.0, 3.0, 4.0]) + lam_obs
    return FilterCurve(
        wave=jnp.asarray(wave), trans=jnp.asarray([0.0, 1.0, 1.0, 0.0, 0.0]), name="edge"
    )


def _gaussian_response(lam0, sigma_kms, fw, ft, weight):
    """Band response of a unit line, Gaussian in ln lambda, integrated on a fine grid (numpy)."""
    width = sigma_kms / C_KM_S
    s = np.linspace(-9.0 * width, 9.0 * width, 40001)
    lam = lam0 * np.exp(s)
    profile = np.exp(-0.5 * (s / width) ** 2) / (width * np.sqrt(2.0 * np.pi))
    trans = np.interp(lam, fw, ft, left=0.0, right=0.0)
    return np.trapezoid(trans * weight(lam) * lam * lam * profile, s)


def _ratio(values):
    """Change from the first width relative to the last: free of the line flux."""
    return (values[1] - values[0]) / (values[2] - values[0])


def _photometry_at_widths(build, filt):
    """One-band photometry of the model built at each width in ``_WIDTHS``."""
    out = []
    for sigma in _WIDTHS:
        model = build(Observation(photometry=Photometry(filters=(filt,))), Fixed(sigma))
        params = model.spec.sample(jax.random.PRNGKey(1))
        out.append(float(np.asarray(model.predict_photometry(params))[0]))
    return np.array(out)


def _rendered_line(build, rest):
    """The rendered line wavelength nearest ``rest``, from a model's published catalog."""
    model = build(Observation(photometry=Photometry.from_names(["sdss_r"])), Fixed(100.0))
    waves = np.asarray(
        model.predict_state(model.spec.sample(jax.random.PRNGKey(1))).derived["line_waves"]
    )
    return float(waves[np.argmin(np.abs(waves - rest))])


def _cue_or_gutkin(neb):
    def build(observation, sigma):
        return cases.build(observation, redshift=Fixed(_Z), eline_sigma_kms=sigma, neb=neb)

    return build


@requires_cue_weights
@pytest.mark.parametrize(
    "neb",
    [
        {"type": "cue", "ionizing_combine": "per_age", "all_params": Fixed(DEFAULT)},
        {"type": "gutkin16", "all_params": Fixed(DEFAULT)},
    ],
    ids=["cue", "gutkin16"],
)
def test_exact_photometry_follows_the_group_width(neb):
    """Through a steep edge the band moves with the width, as the rendered profile integrates."""
    build = _cue_or_gutkin(neb)
    lam0 = _rendered_line(build, _H_BETA_REST) * (1.0 + _Z)
    filt = _edge_filter(lam0)
    phot = _photometry_at_widths(build, filt)
    assert np.all(np.diff(phot) != 0.0)
    fw, ft = np.asarray(filt.wave), np.asarray(filt.trans)
    ref = np.array([_gaussian_response(lam0, s, fw, ft, lambda lam: 1.0 / lam) for s in _WIDTHS])
    assert _ratio(phot) == pytest.approx(_ratio(ref), rel=_EXACT_RTOL)


@pytest.fixture(scope="module")
def cloudy_source(tmp_path_factory):
    # The synthetic grid's lines are ~1e-8 of the stellar flux of a synthetic SSP, below what a
    # band change can show; the tracked bare-stellar SSP keeps them resolved in float64.
    from tengri import load_ssp_data

    path = find_data_str("fsps_prsc_miles_chabrier.h5")
    if path is None:
        pytest.skip("needs data/fsps_prsc_miles_chabrier.h5")
    grid = write_synthetic_cloudy_grid(tmp_path_factory.mktemp("cloudy") / "grid.h5")
    return {"ssp": load_ssp_data(path), "grid": str(grid)}


def _cloudy_builder(source, approx, **top):
    from tengri import WavePrecomp

    def build(observation, sigma=None, redshift=_Z):
        neb = {
            "type": "cloudy",
            "grid": source["grid"],
            "neb_logU": Uniform(-4.0, -1.0),
            "neb_logZ_gas": Uniform(-1.3, 0.2),
            "all_params": Fixed(DEFAULT),
        }
        extra = dict(top)
        if sigma is not None:
            extra["eline_sigma_kms"] = sigma
        return SEDModel.build(
            ssp_data=source["ssp"],
            observation=observation,
            sfh={"type": "delayed", "all_params": Fixed(DEFAULT)},
            dust_attenuation={"type": "none"},
            neb=neb,
            redshift=Fixed(redshift),
            approx=WavePrecomp() if approx else None,
            **extra,
        )

    return build


def test_band_table_photometry_follows_the_group_width(cloudy_source):
    """The CLOUDY band table renders each line as the spectrum does: the same Gaussian."""
    build = _cloudy_builder(cloudy_source, approx=True)
    lam0 = 4861.0 * (1.0 + _Z)
    filt = _edge_filter(lam0)
    probe = build(Observation(photometry=Photometry(filters=(filt,))), Fixed(150.0))
    assert probe.band_table_decline("nebular", "band_table") is None
    phot = _photometry_at_widths(build, filt)
    fw, ft = np.asarray(filt.wave), np.asarray(filt.trans)
    ref = np.array([_gaussian_response(lam0, s, fw, ft, lambda lam: 1.0 / lam) for s in _WIDTHS])
    assert _ratio(phot) == pytest.approx(_ratio(ref), rel=_EXACT_RTOL)


def test_table_matches_the_exact_path_at_a_fixed_width_and_declines_a_free_one(cloudy_source):
    """A table agrees with the exact path to 1e-3; a free width declines, the exact path serves."""
    obs = Observation(
        photometry=Photometry.from_names(["sdss_g", "sdss_r", "galex_fuv", "2mass_ks"])
    )
    params = {"neb_logU": jnp.asarray(-2.3), "neb_logZ_gas": jnp.asarray(-0.4)}
    table = _cloudy_builder(cloudy_source, approx=True)(obs, Fixed(300.0))
    exact = _cloudy_builder(cloudy_source, approx=False)(obs, Fixed(300.0))
    assert table.band_table_decline("nebular", "band_table") is None
    got = np.asarray(table.predict_photometry(params))
    want = np.asarray(exact.predict_photometry(params))
    np.testing.assert_allclose(got, want, rtol=1e-3)

    free = _cloudy_builder(cloudy_source, approx=True)(obs, Uniform(50.0, 500.0))
    free_exact = _cloudy_builder(cloudy_source, approx=False)(obs, Uniform(50.0, 500.0))
    assert "eline_sigma_kms" in free.band_table_decline("nebular", "band_table").reason
    free_params = {**params, "eline_sigma_kms": jnp.asarray(300.0)}
    np.testing.assert_allclose(
        np.asarray(free.predict_photometry(free_params)),
        np.asarray(free_exact.predict_photometry(free_params)),
        rtol=1e-12,
    )


@requires_cue_weights
def test_a_named_group_changes_only_its_own_lines():
    """The rendered nebular spectrum moves near H-alpha for a broad H-alpha group, nowhere else."""
    spectroscopy = Spectroscopy(
        wave_obs=jnp.linspace(4500.0, 7500.0, 50),
        resolution=1500.0,
    )
    observation = Observation(
        spectroscopy=spectroscopy,
        line_treatment=LineTreatment(
            mode="marginalized",
            prior_sigma=1.0e-14,
            kinematics={"broad": {"lines": ["Halpha"]}},
        ),
    )
    seds = []
    for sigma in (100.0, 900.0):
        model = cases.build(
            observation,
            redshift=Fixed(_Z),
            eline_sigma_kms=Fixed(100.0),
            eline_sigma_kms_broad=Fixed(sigma),
        )
        state = model.predict_state({})
        seds.append((np.asarray(state.wave), np.asarray(state.derived["sed_nebular"])))
    wave, narrow = seds[0]
    # Round-off from the render switching to the whole grid for the wide line is not a move.
    moved = np.abs(seds[0][1] - seds[1][1]) > 1e-9 * np.abs(seds[0][1]).max()
    assert moved.any()
    assert np.all(np.abs(wave[moved] - 6564.61) < 200.0)
    assert not (moved & (np.abs(wave - 5008.24) < 40.0)).any()
    np.testing.assert_array_equal(
        narrow[np.abs(wave - 4862.68) < 20.0], seds[1][1][np.abs(wave - 4862.68) < 20.0]
    )


@requires_cue_weights
def test_a_photometry_only_observation_uses_the_default_group():
    """No spectroscopy: the default width reads every rendered line, and no group is declared."""
    peaks = []
    for sigma in (100.0, 900.0):
        model = cases.build(
            Observation(photometry=Photometry.from_names(["sdss_r"])),
            redshift=Fixed(_Z),
            eline_sigma_kms=Fixed(sigma),
        )
        assert not [p for p in model.spec.all_params if p.startswith("eline_sigma_kms_")]
        sed = np.asarray(model.predict_state({}).derived["sed_nebular"])
        peaks.append(sed.max())
    assert peaks[1] < 0.7 * peaks[0]


@requires_cue_weights
def test_neb_eline_sigma_kms_is_rejected():
    """The removed nebular width is an unknown parameter, in the grammar and in Parameters."""
    from tengri.parameters.parameters import Parameters

    obs = Observation(photometry=Photometry.from_names(["sdss_r"]))
    with pytest.raises(ValueError, match="neb_eline_sigma_kms"):
        cases.build(
            obs,
            neb={
                "type": "cue",
                "ionizing_combine": "per_age",
                "all_params": Fixed(DEFAULT),
                "neb_eline_sigma_kms": Fixed(1.0),
            },
        )
    with pytest.raises((ValueError, TypeError), match="neb_eline_sigma_kms"):
        Parameters(
            mean_sfh_type="dpl",
            nebular_cue=True,
            cue_ionizing_combine="per_age",
            neb_eline_sigma_kms=Fixed(1.0),
        )


@requires_cue_weights
def test_models_differing_only_in_group_membership_differ_in_compile_signature():
    def signature(line):
        spectroscopy = Spectroscopy(
            wave_obs=jnp.linspace(4500.0, 7500.0, 50),
            resolution=1500.0,
        )
        treatment = LineTreatment(
            mode="marginalized",
            prior_sigma=1.0e-14,
            kinematics={"broad": {"lines": [line]}},
        )
        observation = Observation(spectroscopy=spectroscopy, line_treatment=treatment)
        return cases.build(observation).compile_signature()

    assert signature("Halpha") != signature("Hbeta")
    assert signature("Halpha") == signature("Halpha")


# ---- the band projection of a line of finite width ---------------------------------------------


def _band_spec(lam0, convention=FilterConvention.BESSELL):
    filt = _edge_filter(lam0)
    return BandSpec(
        filters=([np.asarray(filt.wave)], [np.asarray(filt.trans)]),
        convention=convention,
        n_subbands=None,
        lyc_gate=False,
    )


@pytest.mark.parametrize("convention", [FilterConvention.BESSELL, FilterConvention.ENERGY])
@pytest.mark.parametrize("offset", [0.0, -2.5])
def test_line_band_weights_match_a_fine_grid_gaussian(convention, offset):
    """The analytic Gaussian response equals the numpy integral, at an edge and offset from it."""
    lam_rest = 4862.68
    lam0 = lam_rest * (1.0 + _Z)
    spec = _band_spec(lam0 + offset, convention)
    fw, ft = spec.filters[0][0], spec.filters[1][0]
    norm = np.trapezoid(ft * (1.0 / fw if convention == FilterConvention.BESSELL else fw**-2), fw)
    weight = (
        (lambda lam: 1.0 / lam)
        if convention == FilterConvention.BESSELL
        else (lambda lam: lam**-2)
    )
    for sigma in (30.0, 150.0, 800.0):
        got = float(
            line_band_weights(
                np.array([lam_rest]), spec, _Z, per_hz=False, sigma_kms=np.array([sigma])
            )[0, 0]
        )
        # per_hz=False is the response per observed Angstrom: T w, averaged over the profile
        profile_avg = _gaussian_average_weight(lam0, sigma, fw, ft, weight) / norm
        assert got == pytest.approx(profile_avg, rel=1e-6), sigma


def _gaussian_average_weight(lam0, sigma_kms, fw, ft, weight):
    """Gaussian-in-ln-lambda average of T(lambda) w(lambda), on a fine grid (numpy)."""
    width = sigma_kms / C_KM_S
    s = np.linspace(-9.0 * width, 9.0 * width, 40001)
    lam = lam0 * np.exp(s)
    profile = np.exp(-0.5 * (s / width) ** 2) / (width * np.sqrt(2.0 * np.pi))
    trans = np.interp(lam, fw, ft, left=0.0, right=0.0)
    return np.trapezoid(trans * weight(lam) * profile, s)


def test_a_zero_width_is_bit_identical_to_the_delta_line():
    lam_rest = np.array([4862.68, 5008.24, 6564.61])
    spec = _band_spec(lam_rest[0] * (1.0 + _Z) + 1.0)
    delta = np.asarray(line_band_weights(lam_rest, spec, _Z, per_hz=True))
    zero = np.asarray(line_band_weights(lam_rest, spec, _Z, per_hz=True, sigma_kms=np.zeros(3)))
    assert np.array_equal(delta, zero)
    zero_offset = np.asarray(
        line_band_weights(
            lam_rest, spec, _Z, per_hz=True, sigma_kms=np.zeros(3), delta_v_kms=np.zeros(3)
        )
    )
    assert np.array_equal(delta, zero_offset)
    # per line: one finite width leaves the other lines' delta values untouched
    mixed = np.asarray(
        line_band_weights(lam_rest, spec, _Z, per_hz=True, sigma_kms=np.array([0.0, 200.0, 0.0]))
    )
    assert np.array_equal(mixed[[0, 2]], delta[[0, 2]])


def test_delta_line_matrix_takes_the_width_and_offset():
    lam_rest = np.array([4862.68])
    lam0 = lam_rest[0] * (1.0 + _Z)
    spec = _band_spec(lam0)
    fw, ft = (np.asarray(a) for a in (spec.filters[0][0], spec.filters[1][0]))
    sigma, dv = 300.0, 150.0
    got = delta_line_matrix(
        lam_rest, [fw], [ft], _Z, FilterConvention.BESSELL, sigma_kms=[sigma], delta_v_kms=[dv]
    )[0, 0]
    norm = np.trapezoid(ft / fw, fw)
    want = _per_hz(lam_rest[0], dv, sigma, fw, ft, norm)
    assert got == pytest.approx(want, rel=1e-6)


def _per_hz(lam_rest, dv, sigma, fw, ft, norm):
    """Response per Hz of a Gaussian line: the profile average of the delta response (numpy)."""
    c_aa = 2.99792458e18
    width = sigma / C_KM_S
    center = lam_rest * (1.0 + dv / C_KM_S) * (1.0 + _Z)
    s = np.linspace(-9.0 * width, 9.0 * width, 40001)
    lam = center * np.exp(s)
    profile = np.exp(-0.5 * (s / width) ** 2) / (width * np.sqrt(2.0 * np.pi))
    trans = np.interp(lam, fw, ft, left=0.0, right=0.0)
    delta_response = lam_rest * (1.0 + dv / C_KM_S) * trans / (c_aa * norm)
    return np.trapezoid(delta_response * profile, s)


@pytest.mark.gradient
@pytest.mark.parametrize("sigma", [0.0, 1e-3, 1.0, 100.0, 1000.0])
def test_float32_gradient_wrt_the_width_is_finite_at_an_edge_and_at_zero(sigma):
    """In float32 the response and its width gradient are finite; non-zero for sigma > 0."""
    lam_rest = np.array([4862.68])
    # the line sits one filter-ramp width inside the upper edge: the response depends on the width
    spec = _band_spec(lam_rest[0] * (1.0 + _Z) + 2.5)

    def response(s):
        return line_band_weights(
            jnp.asarray(lam_rest, dtype=jnp.float32),
            spec,
            jnp.float32(_Z),
            per_hz=True,
            sigma_kms=jnp.reshape(s, (1,)),
        ).sum()

    with jax.enable_x64(False):
        value = response(jnp.float32(sigma))
        grad = jax.grad(response)(jnp.float32(sigma))
    assert np.isfinite(float(value))
    assert np.isfinite(float(grad))
    if sigma > 0.0:
        assert float(grad) != 0.0


@requires_cue_weights
def test_exact_photometry_gradient_wrt_the_width_is_finite_and_nonzero():
    build = _cue_or_gutkin(
        {"type": "cue", "ionizing_combine": "per_age", "all_params": Fixed(DEFAULT)}
    )
    lam0 = _rendered_line(build, _H_BETA_REST) * (1.0 + _Z)
    model = build(
        Observation(photometry=Photometry(filters=(_edge_filter(lam0),))), Uniform(50.0, 900.0)
    )
    params = model.spec.sample(jax.random.PRNGKey(1))
    grad = jax.grad(lambda p: model.predict_photometry(p).sum() * 1e27)(params)
    value = float(grad["eline_sigma_kms"])
    assert np.isfinite(value) and value != 0.0


def test_a_sub_pixel_line_keeps_its_flux_on_a_non_uniform_grid():
    """Cells integrate the Gaussian: a line narrower than a node spacing returns its luminosity."""
    from tengri.components.nebular._shared import _nu_quadrature_weights, render_nebular_lines

    grid = jnp.asarray(
        np.concatenate(
            [
                np.geomspace(3000.0, 3500.0, 40)[:-1],
                np.arange(3500.0, 7500.0, 0.9),
                np.geomspace(7500.0, 30000.0, 200),
            ]
        )
    )
    lines = jnp.array([3300.0, 4862.68, 5008.24, 6564.61, 12000.0])
    lums = jnp.array([1.0, 3.0, 2.0, 5.0, 0.5])
    weights = _nu_quadrature_weights(grid)
    for sigma in (0.0, 1.0, 5.0, 100.0, 2000.0):
        sed = render_nebular_lines(lines, lums, grid, sigma)
        assert float((sed * weights).sum()) == pytest.approx(float(lums.sum()), rel=1e-12)


def test_float32_render_gradient_wrt_the_width_is_finite_and_non_zero():
    from tengri.components.nebular._shared import render_nebular_lines

    grid = np.arange(4800.0, 4930.0, 0.9)
    with jax.enable_x64(False):
        wave = jnp.asarray(grid, dtype=jnp.float32)
        line = jnp.asarray([4862.68], dtype=jnp.float32)
        lum = jnp.asarray([1.0], dtype=jnp.float32)
        weights = jnp.linspace(0.5, 1.5, wave.shape[0], dtype=jnp.float32)

        def edge_flux(s):
            return (render_nebular_lines(line, lum, wave, s) * weights).sum()

        for sigma in (0.0, 1e-3, 30.0, 300.0):
            value = float(edge_flux(jnp.float32(sigma)))
            grad = float(jax.grad(edge_flux)(jnp.float32(sigma)))
            assert np.isfinite(value) and np.isfinite(grad), sigma
            if sigma >= 30.0:
                assert grad != 0.0, sigma


def test_no_triweight_line_profile_remains_in_src():
    from pathlib import Path

    import tengri
    from tengri.components.nebular import _shared

    for name in ("place_line_profiles", "place_line_profiles_velocity", "VELOCITY_WINDOW_NODES"):
        assert not hasattr(_shared, name), name
    src = Path(tengri.__file__).parent
    offenders = [
        str(path.relative_to(src))
        for path in src.rglob("*.py")
        if "place_line_profiles" in path.read_text(encoding="utf-8")
    ]
    assert not offenders, offenders
    assert "triweight" not in Path(_shared.__file__).read_text(encoding="utf-8").lower()


# ---- the composable shock reads the same width --------------------------------------------------


def _shock_model(*, approx, **top):
    from tengri import WavePrecomp

    ssp = _bare_ssp()
    return SEDModel.build(
        ssp_data=ssp,
        observation=Observation(
            photometry=Photometry.from_names(["sdss_g", "sdss_r", "2mass_ks"])
        ),
        sfh={"type": "delayed", "all_params": Fixed(DEFAULT)},
        dust_attenuation={"type": "none"},
        neb={"type": "cue", "ionizing_combine": "per_age", "all_params": Fixed(DEFAULT)},
        shock={
            "type": "mappings",
            "norm": "lhalpha",
            "log_lhalpha": Fixed(40.0),
            "velocity": Fixed(300.0),
        },
        redshift=Fixed(0.1),
        approx=WavePrecomp() if approx else None,
        **top,
    )


def _bare_ssp():
    from tengri import load_ssp_data

    path = find_data_str("fsps_prsc_miles_chabrier.h5")
    if path is None:
        pytest.skip("needs data/fsps_prsc_miles_chabrier.h5")
    return load_ssp_data(path)


@requires_cue_weights
def test_shock_lines_have_the_group_width():
    """The shock SED is the same flux at every width, lower and broader at a larger one."""
    from tengri.components.nebular._shared import _nu_quadrature_weights

    peaks, fluxes = [], []
    for sigma in (0.0, 100.0, 600.0):
        model = _shock_model(approx=False, eline_sigma_kms=Fixed(sigma))
        state = model.predict_state({})
        shock = np.asarray(state.derived["sed_shock"])
        peaks.append(shock.max())
        fluxes.append(float((shock * np.asarray(_nu_quadrature_weights(state.wave))).sum()))
    assert peaks[0] > peaks[1] > peaks[2]
    np.testing.assert_allclose(fluxes, fluxes[0], rtol=1e-3)


@requires_cue_weights
def test_shock_table_follows_the_width_and_declines_a_free_one():
    fixed = _shock_model(approx=True, eline_sigma_kms=Fixed(300.0))
    exact = _shock_model(approx=False, eline_sigma_kms=Fixed(300.0))
    assert fixed.band_table_decline("shock", "band_table") is None
    np.testing.assert_allclose(
        np.asarray(fixed.predict_photometry({})),
        np.asarray(exact.predict_photometry({})),
        rtol=1e-3,
    )
    free = _shock_model(approx=True, eline_sigma_kms=Uniform(50.0, 500.0))
    assert "eline_sigma_kms" in free.band_table_decline("shock", "band_table").reason

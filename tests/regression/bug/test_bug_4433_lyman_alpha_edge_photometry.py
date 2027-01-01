# SPDX-License-Identifier: BSD-3-Clause
r"""Band fluxes across the Lyman-alpha step of the IGM match the direct integral (#4433).

The mean IGM transmission (Inoue et al. 2014, MNRAS 442, 1805) steps at rest-frame 1215.67
Angstrom, inside one cell of the rest grid. The band flux is :math:`\int S\,T\,R\,d\ln\lambda`
with :math:`S` linear between nodes; the product of node values makes a ramp of the step.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import tengri
from tengri import DEFAULT, Fixed, Observation, Photometry, SEDModel, Uniform, WavePrecomp
from tengri.components.igm.edge_nodes import edge_node_transmission
from tengri.components.igm.igm import igm_mean_transmission
from tengri.observation.line_projection import exact_line_splits

pytestmark = pytest.mark.regression_bug

LYA = 1215.67
C_KMS = 299792.458
C_AA = 2.99792458e18
BANDS = [
    "lsst_g", "sdss_i", "hsc_i", "jwst_f070w", "sdss_z", "lsst_z", "jwst_f090w", "lsst_y",
    "hsc_y", "euclid_vis",
]  # fmt: skip
REDSHIFTS = [3.5, 5.0, 6.0, 7.0]


@pytest.fixture(scope="module")
def obs():
    return Observation(photometry=Photometry.from_names(BANDS))


@pytest.fixture(scope="module")
def ssp_with_lines():
    return tengri.load_ssp_data("data/ssp_prsc_miles_chabrier_wNE_logGasU-3.0_logGasZ0.0.h5")


def _model(ssp, obs, igm, z, *, approx=None, **groups):
    return SEDModel.build(
        ssp_data=ssp,
        observation=obs,
        sfh={"type": "dpl", "all_params": Fixed(DEFAULT)},
        igm={"type": igm},
        redshift=z if isinstance(z, Uniform) else Fixed(z),
        approx=approx,
        **groups,
    )


def _transmission(wave_rest, z):
    return np.asarray(
        igm_mean_transmission(jnp.asarray(wave_rest * (1 + z)), z, igm_model="inoue14")
    )


def _direct_ratios(model_no_igm, z, line_transmission=None):
    """``{band: flux with IGM / flux without}`` for the bands that hold Ly-alpha.

    Integrates the linear interpolant of the grid spectrum on a fine grid that holds every
    node, and each separately carried line as a Gaussian in the rest frame.
    ``line_transmission`` replaces the curve under each Gaussian by one value per line.
    """
    state = model_no_igm.predict_state({})
    wave = np.asarray(state.wave)
    grid = np.asarray(model_no_igm.predict({}).rest_sed())
    lines = []
    for split in exact_line_splits(state):
        grid = grid - np.asarray(split.nodes)
        lum = np.asarray(split.amp) * 10.0 ** np.asarray(split.log_lums)
        center = np.asarray(split.waves)
        lines += list(zip(center, np.asarray(split.sigma_kms) / C_KMS * center, lum, strict=True))
    u = np.linspace(-6, 6, 2401)
    profile = np.exp(-(u**2) / 2)
    profile /= np.trapezoid(profile, u)
    ratios = {}
    for i, curve in enumerate(model_no_igm.observation.photometry.filters):
        fw, ft = np.asarray(curve.wave) / (1 + z), np.asarray(curve.trans)
        if not fw[0] < LYA < fw[-1]:
            continue
        x = np.concatenate([np.linspace(fw[0], fw[-1], 100_001), wave, [LYA, LYA + 1e-6]])
        x = np.unique(x[(x >= fw[0]) & (x <= fw[-1])])
        flux = np.interp(x, wave, grid) * np.interp(x, fw, ft) / x
        plain, absorbed = np.trapezoid(flux, x), np.trapezoid(flux * _transmission(x, z), x)
        for k, (center, sigma, lum) in enumerate(lines):
            y = center + u * sigma
            part = lum * profile * y / C_AA * np.interp(y, fw, ft, left=0, right=0)
            curve_t = _transmission(y, z) if line_transmission is None else line_transmission[k]
            plain += np.trapezoid(part, u)
            absorbed += np.trapezoid(part * curve_t, u)
        ratios[i] = absorbed / plain
    return ratios


def _assert_match(ratio, direct, rtol, floor):
    bright = {i: r for i, r in direct.items() if r > floor}
    assert bright
    errors = {BANDS[i]: float(ratio[i] / r - 1) for i, r in bright.items()}
    assert max(map(abs, errors.values())) < rtol, errors


@pytest.mark.parametrize("z", REDSHIFTS)
def test_bright_bands_match_the_direct_integral_with_lines_on_the_grid(ssp_with_lines, obs, z):
    """What is left at z = 7 is the slope of the y filters across the 10 Angstrom cell."""
    dark = _model(ssp_with_lines, obs, "none", z)
    absorbed = _model(ssp_with_lines, obs, "inoue14", z)
    ratio = np.asarray(absorbed.predict_photometry({}) / dark.predict_photometry({}))
    _assert_match(ratio, _direct_ratios(dark, z), 6e-3, 0.3)


@pytest.mark.parametrize("z", REDSHIFTS)
def test_bright_bands_match_the_direct_integral_with_cue_lines(synthetic_ssp_wide, obs, z):
    """Cue's lines are projected apart from the grid, each with one transmission.

    The grid share is held tightly by giving the direct integral that same value per line.
    The total also carries the error of one value for a half-absorbed Ly-alpha.
    """
    cue = {"neb": {"type": "cue"}}
    dark = _model(synthetic_ssp_wide, obs, "none", z, **cue)
    absorbed = _model(synthetic_ssp_wide, obs, "inoue14", z, **cue)
    ratio = np.asarray(absorbed.predict_photometry({}) / dark.predict_photometry({}))
    splits = exact_line_splits(absorbed.predict_state({}))
    assert splits
    per_line = np.concatenate([np.asarray(split.igm) for split in splits])
    _assert_match(ratio, _direct_ratios(dark, z, per_line), 1.5e-3, 0.3)
    _assert_match(ratio, _direct_ratios(dark, z), 1e-2, 0.5)


@pytest.mark.parametrize("z", [5.0, 6.0])
@pytest.mark.parametrize("free", [False, True], ids=["fixed-z", "free-z"])
def test_fast_and_exact_photometry_agree(ssp_with_lines, obs, z, free):
    prior = Uniform(z - 0.4, z + 0.4) if free else z
    params = {"redshift": z} if free else {}
    exact, fast = (
        np.asarray(
            _model(ssp_with_lines, obs, "inoue14", prior, approx=a).predict_photometry(params)
        )
        for a in (None, WavePrecomp())
    )
    lit = exact > 1e-3 * exact.max()
    np.testing.assert_allclose(fast[lit], exact[lit], rtol=1e-4)


def test_redshift_gradient_is_smooth_as_the_step_crosses_a_filter_edge(ssp_with_lines, obs):
    """The slope falls smoothly from 0.2 to -2 as Ly-alpha enters sdss_z from the blue.

    The filter curve is tabulated, so the slope has kinks of about 1e-3 where a rest-grid
    node crosses one of its nodes; a difference taken across a kink averages its two sides.
    """
    band = BANDS.index("sdss_z")
    model = _model(ssp_with_lines, obs, "inoue14", Uniform(5.0, 7.0))

    @jax.jit
    def log_flux(z):
        return jnp.log(model.predict_photometry({"redshift": z})[band])

    zs = jnp.linspace(5.5, 6.3, 17)
    step = 1e-5
    grads = np.asarray(jax.vmap(jax.grad(log_flux))(zs))
    diffs = np.asarray(
        (jax.vmap(log_flux)(zs + step) - jax.vmap(log_flux)(zs - step)) / (2 * step)
    )
    assert np.all(np.isfinite(grads))
    assert np.any(grads != 0.0), "the band flux must respond to redshift"
    np.testing.assert_allclose(grads, diffs, rtol=1e-3, atol=3e-3)
    assert np.max(np.abs(np.diff(grads))) < 0.4


# -- the weights themselves ---------------------------------------------------------------

_WAVE = jnp.asarray([1190.0, 1202.0, 1213.0, 1224.0, 1239.0, 1250.0])


def _flat(wave):
    return jnp.where(wave < 1215.6701, 0.3, 1.0)


def _wing(wave):
    """A step with a red damping wing that recovers over a few Angstrom."""
    red = jnp.maximum(wave - 1215.6701, 1e-3)
    return jnp.where(wave < 1215.6701, 0.05, jnp.exp(-3.0 / red))


@pytest.mark.parametrize("node", range(6))
@pytest.mark.parametrize(("curve", "atol"), [(_flat, 1e-12), (_wing, 2e-3)])
def test_weights_integrate_the_step_cell_exactly(curve, atol, node):
    """Each node's weight is the average of T over that node's interpolation share."""
    wave = np.asarray(_WAVE)
    j = int(np.searchsorted(wave, LYA)) - 1
    weights = np.asarray(edge_node_transmission(curve(_WAVE), _WAVE, curve))
    if node not in (j, j + 1):
        assert weights[node] == float(curve(_WAVE)[node])
        return
    edge = 1215.6701
    share = 0.0
    for lo, hi in ((wave[j], edge), (edge, wave[j + 1])):
        mid = lo + (hi - lo) * (np.arange(200_000) + 0.5) / 200_000
        hat = np.interp(mid, wave, np.eye(6)[node])
        share += np.mean(hat * np.asarray(curve(jnp.asarray(mid)))) * (hi - lo)
    other = 0.5 * (wave[j] - wave[j - 1] if node == j else wave[j + 2] - wave[j + 1])
    expected = (share + other * float(curve(_WAVE)[node])) / (
        other + 0.5 * (wave[j + 1] - wave[j])
    )
    np.testing.assert_allclose(weights[node], expected, rtol=0, atol=atol)


def test_weights_reduce_to_two_values_without_a_wing():
    """T = b below the step and 1 above gives the closed form in the cell fraction s."""
    b, (left, w0, w1, right) = 0.3, np.asarray(_WAVE)[1:5]
    h = w1 - w0
    s = (1215.6701 - w0) / h
    a0 = 2 * (b * (s - s**2 / 2) + (1 - s) ** 2 / 2)
    a1 = b * s**2 + 1 - s**2
    weights = np.asarray(edge_node_transmission(_flat(_WAVE), _WAVE, _flat))
    expected = [((w0 - left) * b + h * a0) / (w1 - left), ((right - w1) + h * a1) / (right - w0)]
    np.testing.assert_allclose(weights[2:4], expected, rtol=1e-12)


@pytest.mark.parametrize("wave", [_WAVE[3:], _WAVE[:3], _WAVE[2:]], ids=["red", "blue", "edge"])
def test_a_grid_that_misses_the_step_keeps_its_transmission(wave):
    np.testing.assert_array_equal(edge_node_transmission(_flat(wave), wave, _flat), _flat(wave))


def test_displayed_spectrum_keeps_the_transmission_at_each_wavelength(ssp_with_lines, obs):
    """The node weights are for band integrals only: ``obs_sed`` shows T at the pixel."""
    z = 6.0
    model = _model(ssp_with_lines, obs, "inoue14", z)
    prediction = model.predict({})
    wave = np.asarray(prediction.wave_rest)
    near = np.abs(wave - LYA) < 30
    ratio = np.asarray(prediction.obs_sed())[near] / np.asarray(prediction.rest_sed())[near]
    np.testing.assert_allclose(ratio, _transmission(wave[near], z), rtol=1e-10)

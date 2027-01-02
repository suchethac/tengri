# SPDX-License-Identifier: BSD-3-Clause
"""The Cue ionizing-shape gradient is finite and right in float32 (#1388).

Cue fits its ionizing shape to ``log10`` of the stellar ionizing cube, per formed Msun.
A cube cell sits near 1e-38 in float32, so the derivative of its log formed
``cotangent / cell`` and overflowed: a spectroscopic fit at log mass 9.5 or more had a NaN
gradient in the ``per_age`` and ``young_old`` modes. The stellar component now publishes
the log itself (``log_lnu_age_ion``), with the derivative taken on the table scaled per cell.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri import (
    DEFAULT,
    FREE,
    Fixed,
    Observation,
    Photometry,
    SEDModel,
    Spectroscopy,
    Uniform,
    load_ssp_data,
)
from tengri.components.stellar.component import _log10_ion_cube
from tengri.components.stellar.sps.dsps_wrapper import SSPData
from tengri.inference.context import InferenceContext
from tengri.inference.fitter import Fitter
from tengri.observation.photometry import FilterCurve
from tengri.utils.scale import log10_magnitude, log10_weighted_sum, with_tangent_of

pytestmark = pytest.mark.regression_bug

_SSP = "data/fsps_prsc_miles_chabrier.h5"
_WAVE = np.arange(4000.0, 7000.0, 2.0)  # observed frame [Angstrom]
_TRUE = {
    "sfh_dpl_log_total_mass": 10.0,
    "sfh_dpl_tau_gyr": 2.0,
    "sfh_dpl_alpha": 2.0,
    "sfh_dpl_beta": 2.0,
    "sfh_dpl_age_frac": 0.7,
    "met_logzsol": -0.1,
}
#: A point far from the truth, where the loss is about 2.7e11.
_FAR = {
    "sfh_dpl_log_total_mass": 10.9421,
    "sfh_dpl_tau_gyr": 4.4149,
    "sfh_dpl_alpha": 2.7193,
    "sfh_dpl_beta": 1.974,
    "sfh_dpl_age_frac": 0.2242,
    "met_logzsol": -0.31,
}
#: Float32 against float64, per parameter. Measured worst: 3.7e-4 (per_age).
_RTOL = 1e-3


def _fit_gradient(combine, dtype):
    """Gradient of the fit objective at ``_FAR``, in ``dtype``; free metallicity.

    With the metallicity free, 27-30 % of its gradient runs through the ionizing shape
    (measured in float64), so a shape derivative that is finite but wrong fails too.
    """
    with jax.enable_x64(dtype == "float64"):
        model = SEDModel.build(
            ssp_data=load_ssp_data(_SSP),
            observation=Observation(
                spectroscopy=Spectroscopy(
                    wave_obs=jnp.asarray(_WAVE), resolution=3000.0, resample="conserving"
                )
            ),
            sfh={"type": "dpl", "all_params": FREE, "log_total_mass": Uniform(8.0, 12.0)},
            met={"type": "delta", "logzsol": Uniform(-1.0, 0.3)},
            redshift=Fixed(0.05),
            neb={"type": "cue", "ionizing_combine": combine, "all_params": Fixed(DEFAULT)},
        )
        clean = np.asarray(model.predict_spectrum({k: jnp.asarray(v) for k, v in _TRUE.items()}))
        sigma = 1e-3 * float(np.max(np.abs(clean)))
        fitter = Fitter(
            model,
            data=jnp.asarray(clean),
            noise=jnp.full(clean.shape, sigma),
            data_type="spectroscopy",
            approx=None,
            profile_mass=False,
        )
        context = InferenceContext.from_target(fitter)
        u = {
            name: fitter.spec.get_distribution(name).standardize(jnp.asarray(_FAR[name]))
            for name in fitter._free_names
        }
        grad = jax.grad(context.neg_log_posterior_fn)(u, context.data_args)
        assert all(str(g.dtype) == dtype for g in grad.values())
        return {name: float(g) for name, g in grad.items()}


@pytest.mark.parametrize("combine", ["per_age", "young_old", "composite"])
def test_fit_gradient_float32_matches_float64(combine):
    """The unscaled float32 fit gradient is finite and agrees with float64."""
    ref = _fit_gradient(combine, "float64")
    got = _fit_gradient(combine, "float32")
    worst = {name: abs(got[name] / ref[name] - 1.0) for name in ref}
    assert max(worst.values()) < _RTOL, worst


def _cube_case():
    """A table with cells near 1e-36, weights over (met, age), a cotangent near 1e5."""
    rng = np.random.default_rng(3)
    table = 10.0 ** rng.uniform(-37.0, -36.0, (3, 4, 5))
    return table, rng.uniform(0.05, 0.3, (3, 4)), 1e5 * rng.standard_normal((4, 5))


def _contract_with(weights, ratio=1.0):
    return lambda table: jnp.einsum("ma,mai->ai", weights, table * ratio)


def _weight_and_table_gradient(log_cube, dtype):
    """d(sum(cot * log cube)) with respect to the weights and to a per-cell table ratio."""
    table, weights, cot = _cube_case()
    with jax.enable_x64(dtype == "float64"):
        table, weights, cot = (jnp.asarray(x, dtype) for x in (table, weights, cot))
        tilt = jnp.asarray([0.2, 0.5, 0.9], dtype)[:, None, None]

        def loss(w, z):
            return jnp.sum(cot * log_cube(table, _contract_with(w, 1.0 + z * tilt)))

        return [
            np.asarray(g, np.float64)
            for g in jax.grad(loss, (0, 1))(weights, jnp.full((4, 5), 0.1, dtype))
        ]


def test_log10_ion_cube_gradient_near_the_float32_floor():
    """Finite and equal to float64, in the weights and a table ratio; the plain log is not."""

    def carried(table, contract):
        return _log10_ion_cube(contract(table), table, contract)

    def plain(table, contract):
        return log10_magnitude(contract(table))

    ref = _weight_and_table_gradient(plain, "float64")
    for got, want in zip(_weight_and_table_gradient(carried, "float32"), ref, strict=True):
        # Against the largest entry: an entry is a signed sum over wavelength and can cancel.
        np.testing.assert_allclose(got, want, rtol=0, atol=1e-6 * np.max(np.abs(want)))
    for got, want in zip(_weight_and_table_gradient(carried, "float64"), ref, strict=True):
        np.testing.assert_allclose(got, want, rtol=1e-12)
    assert not all(np.isfinite(g).all() for g in _weight_and_table_gradient(plain, "float32"))


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_log10_ion_cube_value_is_the_log_of_the_cube(dtype):
    """Bit for bit, with -inf and a zero derivative where the table is zero at every Z."""
    table, weights, _ = _cube_case()
    table[:, 1, 2] = 0.0
    with jax.enable_x64(dtype == "float64"):
        table, weights = jnp.asarray(table, dtype), jnp.asarray(weights, dtype)
        cube = _contract_with(weights)(table)
        got = _log10_ion_cube(cube, table, _contract_with(weights))
        np.testing.assert_array_equal(np.asarray(got), np.asarray(log10_magnitude(cube)))
        assert np.isneginf(np.asarray(got)[1, 2])
        cell = jax.grad(lambda w: _log10_ion_cube(cube, table, _contract_with(w))[1, 2])(weights)
        np.testing.assert_array_equal(np.asarray(cell), 0.0)


def test_with_tangent_of_takes_value_from_one_and_derivatives_from_the_other():
    """Value of the first argument; first and second derivatives of the second."""
    x = jnp.asarray([0.3, 1.7])

    def f(x):
        return jnp.sum(with_tangent_of(jnp.cos(x), x**3))

    assert float(f(x)) == float(jnp.sum(jnp.cos(x)))
    np.testing.assert_allclose(jax.grad(f)(x), 3.0 * x**2, rtol=1e-14)
    np.testing.assert_allclose(jax.hessian(f)(x), jnp.diag(6.0 * x), rtol=1e-14)


def test_log10_weighted_sum_of_nothing_has_a_zero_derivative():
    """A sum whose terms are all zero is -inf with a zero derivative, not NaN."""
    logs = jnp.asarray([[-jnp.inf, -jnp.inf], [-jnp.inf, 2.0], [1.0, 2.0]])
    weights = jnp.asarray([[1.0, 1.0], [1.0, 1.0], [0.0, 0.0]])

    def live_sum(logs, weights):
        out = log10_weighted_sum(logs, weights)
        return jnp.sum(jnp.where(jnp.isfinite(out), out, 0.0))

    np.testing.assert_array_equal(
        np.asarray(log10_weighted_sum(logs, weights)), [-np.inf, 2.0, -np.inf]
    )
    d_logs, d_weights = jax.grad(live_sum, (0, 1))(logs, weights)
    np.testing.assert_allclose(d_logs, [[0.0, 0.0], [0.0, 1.0], [0.0, 0.0]], atol=1e-15)
    np.testing.assert_allclose(d_weights, [[0.0, 0.0], [0.0, 1.0 / np.log(10.0)], [0.0, 0.0]])


_MET = {"type": "delta", "logzsol": Uniform(-1.0, 0.0)}
_AGB = {"agb_dust": {"type": "fsps_shell", "weight": Uniform(0.0, 3.0)}}
_ALPHA = {"alpha_fe": Uniform(-0.2, 0.4)}
_RAMP = {"alpha_fe_evolving": True, "alpha_fe_old": Uniform(0.0, 0.4), "alpha_fe_young": 0.0}


@pytest.mark.parametrize(
    ("met", "groups"),
    [
        pytest.param(_MET, {}, id="3d"),
        pytest.param(_MET, _AGB, id="3d-agb"),
        pytest.param({**_MET, **_ALPHA}, {}, id="4d"),
        pytest.param({**_MET, **_ALPHA}, _AGB, id="4d-agb"),
        pytest.param({**_MET, **_RAMP}, _AGB, id="4d-ramp-agb"),
    ],
)
def test_published_log_cube_is_the_log_of_the_published_cube(met, groups):
    """On every table path the published log has the cube's value and, in float64, its gradient."""
    alpha = jnp.asarray([-0.2, 0.0, 0.4]) if any(k.startswith("alpha_fe") for k in met) else None
    n_age, n_wave = 6, 80
    shape = (3, n_age, n_wave) if alpha is None else (3, 3, n_age, n_wave)
    ssp = SSPData(
        ssp_wave=jnp.linspace(300.0, 9000.0, n_wave),
        ssp_flux=jnp.asarray(np.random.default_rng(7).uniform(0.5, 1.5, shape) * 1e-3),
        ssp_lg_age_gyr=jnp.linspace(-3.0, 1.0, n_age),
        ssp_lgmet=jnp.asarray([-3.0, -2.2, -1.5]),
        ssp_alpha_fe=alpha,
        source="fsps_mist_synthetic",
    )
    curve = FilterCurve(
        wave=jnp.linspace(4000.0, 5000.0, 20), trans=jnp.full(20, 0.5), name="flat"
    )
    model = SEDModel.build(
        ssp_data=ssp,
        observation=Observation(photometry=Photometry(filters=(curve,))),
        sfh={"type": "const", "log_total_mass": Uniform(8.0, 12.0)},
        met=met,
        redshift=Fixed(0.05),
        **groups,
    )
    params = dict(model.spec.sample(jax.random.PRNGKey(1)))
    derived = model.predict_state(params).derived
    log_cube, cube = derived["log_lnu_age_ion"], derived["lnu_age_ion"]
    np.testing.assert_array_equal(np.asarray(log_cube), np.asarray(log10_magnitude(cube)))
    cot = jnp.asarray(np.random.default_rng(8).standard_normal(cube.shape))

    def projected(read):
        def loss(p):
            out = read(model.predict_state(p).derived)
            return jnp.sum(cot * jnp.where(jnp.isfinite(out), out, 0.0))

        return jax.grad(loss)(params)

    got = projected(lambda d: d["log_lnu_age_ion"])
    want = projected(lambda d: log10_magnitude(d["lnu_age_ion"]))
    moving = [name for name in want if float(jnp.max(jnp.abs(want[name]))) > 1e-8]
    assert "met_logzsol" in moving
    for name in want:
        np.testing.assert_allclose(got[name], want[name], rtol=1e-10, atol=1e-12, err_msg=name)
    if groups:
        assert "agb_dust_weight" in moving


_ALPHA_NODES = (-0.2, 0.0, 0.4)
_FIXED_AGB = {"agb_dust_weight": 1.3}
_AT = {"sfh_const_log_total_mass": 10.0, "met_logzsol": -0.4}


def _ionizing_output(flux, *, alpha_nodes=None, slopes=None, met=None, groups=None, at=None):
    """``(lnu_age_ion, nion)`` of a small model on a synthetic SSP cube."""
    n_age, n_wave = flux.shape[-2:]
    ssp = SSPData(
        ssp_wave=jnp.linspace(300.0, 9000.0, n_wave),
        ssp_flux=jnp.asarray(flux),
        ssp_lg_age_gyr=jnp.linspace(-3.0, 1.0, n_age),
        ssp_lgmet=jnp.asarray([-3.0, -2.2, -1.5]),
        ssp_alpha_fe=None if alpha_nodes is None else jnp.asarray(alpha_nodes),
        ssp_flux_slopes=None if slopes is None else jnp.asarray(slopes),
        source="fsps_mist_synthetic",
    )
    curve = FilterCurve(
        wave=jnp.linspace(4000.0, 5000.0, 20), trans=jnp.full(20, 0.5), name="flat"
    )
    model = SEDModel.build(
        ssp_data=ssp,
        observation=Observation(photometry=Photometry(filters=(curve,))),
        sfh={"type": "const", "log_total_mass": Uniform(8.0, 12.0)},
        met={**_MET, **(met or {})},
        redshift=Fixed(0.05),
        **(groups or {}),
    )
    params = {**model.spec.sample(jax.random.PRNGKey(1)), **_AT, **(at or {})}
    derived = model.predict_state(params).derived
    return np.asarray(derived["lnu_age_ion"]), 10.0 ** float(derived["log_nion"])


@pytest.mark.parametrize("slopes", ["3d", "4d"])
@pytest.mark.parametrize("path", ["scalar", "scalar-agb", "ramp", "ramp-agb"])
def test_alpha_grid_ionizing_output_ignores_stored_slopes(path, slopes):
    """On an [alpha/Fe] grid the ionizing cube and photon rate are the alpha mix of 3-D models.

    Stored metallicity slopes belong to a plain 3-D cube. Attached to a 4-D cube they broke
    the contraction, so the grid carries slopes here and must give what it gives without them.
    The reference never enters the 4-D code: 3-D models without slopes, one per alpha node,
    mixed linearly. With a free AGB weight and one alpha value the cube is mixed first.
    """
    rng = np.random.default_rng(7)
    flux = rng.uniform(0.5, 1.5, (3, 3, 6, 80)) * 1e-3
    shape = flux.shape if slopes == "4d" else flux[:, 0].shape
    stored = rng.uniform(-1.0, 1.0, shape) * 1e-3
    agb = path.endswith("agb")
    groups, at = (_AGB, _FIXED_AGB) if agb else ({}, {})
    if path.startswith("ramp"):
        met = {
            "type": "delta",
            "alpha_fe_evolving": True,
            "alpha_fe_old": Fixed(0.1),
            "alpha_fe_young": Fixed(0.1),
        }
    else:
        met = {"type": "delta", "alpha_fe": Fixed(0.1)}
    cube, nion = _ionizing_output(
        flux, alpha_nodes=_ALPHA_NODES, slopes=stored, met=met, groups=groups, at=at
    )

    # alpha = 0.1 lies a quarter of the way from node 0.0 to node 0.4
    if path == "scalar-agb":
        want_cube, want_nion = _ionizing_output(
            0.75 * flux[:, 1] + 0.25 * flux[:, 2], groups=groups, at=at
        )
    else:
        low, high = (_ionizing_output(flux[:, k], groups=groups, at=at) for k in (1, 2))
        want_cube, want_nion = (0.75 * a + 0.25 * b for a, b in zip(low, high, strict=True))
    assert np.max(want_cube) > 0
    np.testing.assert_allclose(cube, want_cube, rtol=1e-12)
    np.testing.assert_allclose(nion, want_nion, rtol=1e-12)

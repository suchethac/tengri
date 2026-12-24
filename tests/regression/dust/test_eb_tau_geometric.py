# SPDX-License-Identifier: BSD-3-Clause
"""Geometric LUT node layout for the energy-balance LUT (#3199).

With ``WavePrecomp(eb_tau_nodes="geometric")`` the 24 tau-axis nodes are placed
uniformly in ``u = ln(tau + c)`` (``c = EB_TAU_LOG_OFFSET = 0.01``) and read
back with a four-node cubic window, instead of the linear-in-tau nodes and
two-node linear bracket. The option is opt-in; ``"linear"`` (the default) keeps
today's behavior bit for bit.

Tests here:

* option on: off-node relative error vs the exact path <= 1e-3 over tau_V in
  [0.01, 4], on both the native (tau_bc/tau_diff) and (tau_V, mu)
  parameterizations, plus the law_diff='chevallard13' row;
* option off (the default, and ``"linear"``): photometry at tau_V = 0.05,
  0.37, 1.0 and 3.9 equal to values pinned from the code before the option
  existed, rtol 1e-12;
* the grid-served nebular dust channels follow the stellar read's geometric
  rule (centered four-node window) to round-off;
* gradients finite and non-zero in float64 and in float32
  (``jax.enable_x64(False)``);
* the redshift-tabulated LUT path (a law that reads redshift) works with the
  option on;
* a prior whose lower bound is 0 builds and reads finitely under the offset
  (the mutation c = 0 breaks exactly this, see REPORT.md).
"""

from __future__ import annotations

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri import DEFAULT, Fixed, Observation, Photometry, SEDModel, Uniform
from tengri.components.dust.energy_balance_precompute import (
    nebular_grid_absorbed_log10,
)
from tengri.forward.sed_model import WavePrecomp

pytestmark = pytest.mark.regression_bug

FILTERS = [
    "hst_f606w",
    "hst_f160w",
    "irac_45",
    "Spitzer_MIPS_24mu",
    "Spitzer_MIPS_70mu",
    "Herschel_Pacs_green",
    "Herschel_SPIRE_PSW",
    "Herschel_SPIRE_PMW",
]

TAU_V_BOUNDS = (0.01, 4.0)
MU_BOUNDS = (0.05, 0.95)
#: Accepted off-node relative error of the geometric read vs the exact path.
GEOM_RTOL = 1e-3


def _obs(filters=FILTERS):
    return Observation(photometry=Photometry.from_names(filters))


def _rel_err(a, b):
    a = np.asarray(a)
    b = np.asarray(b)
    return float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-300)))


def _native_model(ssp, *, tau_bc, tau_diff, eb_tau_nodes="linear"):
    """Native two-screen model with free tau_bc / tau_diff priors."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return SEDModel.build(
            ssp_data=ssp,
            observation=_obs(FILTERS),
            sfh={"type": "dpl", "all_params": Fixed(DEFAULT)},
            dust_attenuation={
                "type": "two_component",
                "parameterization": "tau_bc_diff",
                "law_bc": "calzetti",
                "law_diff": "calzetti",
                "tau_bc": tau_bc,
                "tau_diff": tau_diff,
                "all_params": Fixed(DEFAULT),
            },
            dust_emission={"type": "dale2014", "all_params": Fixed(DEFAULT)},
            redshift=Fixed(0.1),
            approx=WavePrecomp(eb_tau_nodes=eb_tau_nodes),
        )


def _tauv_mu_model(ssp, *, tau_v, mu, eb_tau_nodes=None, law_diff="calzetti"):
    """(tau_V, mu) parameterization model."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return SEDModel.build(
            ssp_data=ssp,
            observation=_obs(FILTERS),
            sfh={"type": "dpl", "all_params": Fixed(DEFAULT)},
            dust_attenuation={
                "type": "two_component",
                "parameterization": "tauv_mu",
                "law_bc": "calzetti",
                "law_diff": law_diff,
                "tau_v": tau_v,
                "mu": mu,
                "all_params": Fixed(DEFAULT),
            },
            dust_emission={"type": "dale2014", "all_params": Fixed(DEFAULT)},
            redshift=Fixed(0.1),
            approx=WavePrecomp()
            if eb_tau_nodes is None
            else WavePrecomp(eb_tau_nodes=eb_tau_nodes),
        )


def _lut_vs_exact(ssp, monkeypatch, *, model_fn, tau_params, drop, points, **model_kwargs):
    """Relative photometry error of the LUT path against the exact path at each point."""
    lut_model = model_fn(ssp, **tau_params, **model_kwargs)
    assert lut_model._energy_balance_lut_cache is not None, "LUT arm did not engage"
    with monkeypatch.context() as patch:
        patch.setattr(
            SEDModel,
            "_EB_ATTEN_FREE_OK",
            frozenset(SEDModel._EB_ATTEN_FREE_OK - set(drop)),
        )
        exact_model = model_fn(ssp, **tau_params, **model_kwargs)
    assert exact_model._energy_balance_lut_cache is None, "control arm built the LUT"

    base = dict(lut_model.spec.sample(jax.random.PRNGKey(0)))
    errors = []
    for point in points:
        p = {**base, **point}
        a = np.asarray(lut_model.predict_photometry(p))
        b = np.asarray(exact_model.predict_photometry(p))
        errors.append((point, _rel_err(a, b)))
    return errors


# ---------------------------------------------------------------------------
# Option on: off-node accuracy vs exact, both parameterizations + chevallard13
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "label,model_fn,tau_params,drop,points,model_kwargs",
    [
        (
            "native",
            _native_model,
            {"tau_bc": Uniform(*TAU_V_BOUNDS), "tau_diff": Uniform(*TAU_V_BOUNDS)},
            {"dust_tau_bc", "dust_tau_diff"},
            [
                {"dust_tau_bc": 0.05, "dust_tau_diff": 0.02},
                {"dust_tau_bc": 1.0, "dust_tau_diff": 0.5},
                {"dust_tau_bc": 3.9, "dust_tau_diff": 2.0},
            ],
            {},
        ),
        (
            "tauv_mu",
            _tauv_mu_model,
            {"tau_v": Uniform(*TAU_V_BOUNDS), "mu": Fixed(0.4)},
            {"dust_tau_v"},
            [
                {"dust_tau_v": 0.05},
                {"dust_tau_v": 1.0},
                {"dust_tau_v": 3.9},
            ],
            {},
        ),
        (
            "tauv_mu_box_corners",
            _tauv_mu_model,
            {"tau_v": Uniform(*TAU_V_BOUNDS), "mu": Uniform(*MU_BOUNDS)},
            {"dust_tau_v", "dust_mu"},
            [
                {"dust_tau_v": 0.01, "dust_mu": 0.95},
                {"dust_tau_v": 4.0, "dust_mu": 0.05},
                {"dust_tau_v": 4.0, "dust_mu": 0.95},
                {"dust_tau_v": 0.01, "dust_mu": 0.05},
            ],
            {},
        ),
        (
            "chevallard13",
            _tauv_mu_model,
            {"tau_v": Uniform(*TAU_V_BOUNDS), "mu": Fixed(0.4)},
            {"dust_tau_v"},
            [{"dust_tau_v": 0.05}],
            {"law_diff": "chevallard13"},
        ),
    ],
)
def test_geometric_off_node_error_below_1e_3(
    synthetic_ssp_wide,
    monkeypatch,
    label,
    model_fn,
    tau_params,
    drop,
    points,
    model_kwargs,
):
    """Geometric read: off-node rel error vs exact <= 1e-3, all parameterizations."""
    errors = _lut_vs_exact(
        synthetic_ssp_wide,
        monkeypatch,
        model_fn=model_fn,
        tau_params=tau_params,
        drop=drop,
        points=points,
        eb_tau_nodes="geometric",
        **model_kwargs,
    )
    for point, err in errors:
        assert err <= GEOM_RTOL, (
            f"geometric LUT error {err:.3e} above {GEOM_RTOL:g} at {point} ({label})"
        )


# ---------------------------------------------------------------------------
# Option off: bit-identical at tau_V = 0.05, 1.0, 3.9
# ---------------------------------------------------------------------------


# Photometry of the linear read captured from the code before the geometric option
# existed (approx=WavePrecomp(), same model, same synthetic SSP, PRNGKey(0) sample).
_LINEAR_READ_BEFORE = {
    0.05: np.array(
        [
            1.0462695737439558e-31,
            1.6650434229239303e-32,
            2.486883696579179e-32,
            1.6717490365124232e-30,
            2.1815748776545195e-29,
            3.4723472936041695e-29,
            2.1332999708843338e-29,
            9.651177742687441e-30,
        ]
    ),
    0.37: np.array(
        [
            9.178919675447527e-32,
            2.4452899448274307e-32,
            1.5108000139345252e-31,
            1.0812087374943275e-29,
            1.4109859015545368e-28,
            2.2458243727240448e-28,
            1.3797633041935855e-28,
            6.242132393789241e-29,
        ]
    ),
    1.0: np.array(
        [
            7.088797857246352e-32,
            3.2480242968467036e-32,
            2.8757393596434317e-31,
            2.0697114177280242e-29,
            2.7009973217355554e-28,
            4.299097327881493e-28,
            2.6412291358678647e-28,
            1.1949079885104882e-28,
        ]
    ),
    3.9: np.array(
        [
            2.2173259191847884e-32,
            3.6473321418635367e-32,
            4.043520332192116e-31,
            2.9154300387930143e-29,
            3.804673317005144e-28,
            6.0557857082258575e-28,
            3.7204828040844806e-28,
            1.683168856119337e-28,
        ]
    ),
}


def test_linear_option_bit_identical_at_depths(synthetic_ssp_wide):
    """The default and explicit ``"linear"`` reads reproduce the pre-option photometry."""
    for nodes in (None, "linear"):
        kwargs = {} if nodes is None else {"eb_tau_nodes": nodes}
        model = _tauv_mu_model(
            synthetic_ssp_wide, tau_v=Uniform(*TAU_V_BOUNDS), mu=Fixed(0.4), **kwargs
        )
        assert model._energy_balance_lut_cache is not None
        base = dict(model.spec.sample(jax.random.PRNGKey(0)))
        for tau_v, reference in _LINEAR_READ_BEFORE.items():
            got = np.asarray(model.predict_photometry({**base, "dust_tau_v": tau_v}))
            # rtol 1e-12, not array_equal: the pins were taken on one CPU, and XLA may
            # reorder a float64 sum on another. The geometric read moves them by 7e-5 to 7e-2.
            np.testing.assert_allclose(got, reference, rtol=1e-12, atol=0.0)


def test_nebular_grid_channels_match_stellar_read(synthetic_ssp_wide):
    """The channel read reproduces the geometric interpolation of a table on the shared axes.

    The nebular dust channels are tabulated on the stellar LUT's tau axes, so
    one read rule serves both. Placing a stellar ``(B - G)`` slice on the
    channel axes and reading it back through
    :func:`nebular_grid_absorbed_log10` must reproduce an independent 4-point
    Lagrange interpolation in ``ln(tau + c)`` -- the same interpolation the
    stellar contraction performs -- to round-off.
    """
    model = _tauv_mu_model(
        synthetic_ssp_wide,
        tau_v=Uniform(*TAU_V_BOUNDS),
        mu=Fixed(0.4),
        eb_tau_nodes="geometric",
    )
    lut = model._energy_balance_lut_cache
    assert lut is not None and lut.tau_log_offset is not None, (
        "geometric LUT did not record its offset"
    )
    grid_a = np.asarray(lut.tau_bc_grid)
    grid_b = np.asarray(lut.tau_diff_grid)
    c = float(lut.tau_log_offset)

    # One-channel table on the shared axes: the stellar absorbed luminosity of
    # the first SSP node, positive wherever the screen absorbs.
    table = np.asarray(lut.B[0, 0] - lut.G[0, 0])  # (n_a, n_b)
    tau_a, tau_b = 0.03, 0.02  # off-node depths inside the hull

    def window(grid, x):
        """Reference window: start index and 4-point Lagrange weights in u = ln(tau + c)."""
        u = np.log(x + c)
        u0 = np.log(grid[0] + c)
        du = np.log(grid[1] + c) - u0
        i0 = int(np.clip(np.floor((u - u0) / du) - 1, 0, len(grid) - 4))
        t = float(np.clip((u - (u0 + du * i0)) / du, 0.0, 3.0))
        w = np.array(
            [
                -(t - 1.0) * (t - 2.0) * (t - 3.0) / 6.0,
                t * (t - 2.0) * (t - 3.0) / 2.0,
                -t * (t - 1.0) * (t - 3.0) / 2.0,
                t * (t - 1.0) * (t - 2.0) / 6.0,
            ]
        )
        return i0, w

    ia, wa = window(grid_a, tau_a)
    ib, wb = window(grid_b, tau_b)
    want = float(wa @ table[ia : ia + 4, ib : ib + 4] @ wb)
    assert want > 0.0, "fixture must place the query where the screen absorbs"

    log_abs, sign = nebular_grid_absorbed_log10(
        jnp.asarray(table)[None],
        jnp.asarray(0.0),
        (jnp.asarray(grid_a), jnp.asarray(grid_b)),
        jnp.asarray(tau_a),
        jnp.asarray(tau_b),
        weights=jnp.ones((1,)),
        tau_log_offset=lut.tau_log_offset,
    )
    got = float(sign) * 10.0 ** float(log_abs)  # log_nion = 0
    err = abs(got - want) / abs(want)
    assert np.isfinite(got)
    # The window is centered on the query's cell; the same rule in numpy agrees to round-off.
    assert err <= 1e-10, f"channel read {err:.3e} vs the stellar rule's centered window"


# ---------------------------------------------------------------------------
# Gradients: finite and non-zero, float64 and float32
# ---------------------------------------------------------------------------


def test_gradient_finite_and_nonzero_float64(synthetic_ssp_wide):
    """jax.grad of a band flux wrt tau_V through the geometric LUT, float64."""
    model = _tauv_mu_model(
        synthetic_ssp_wide,
        tau_v=Uniform(*TAU_V_BOUNDS),
        mu=Fixed(0.4),
        eb_tau_nodes="geometric",
    )
    assert model._energy_balance_lut_cache is not None
    base = dict(model.spec.sample(jax.random.PRNGKey(0)))

    def total(v):
        return jnp.sum(model.predict_photometry({**base, "dust_tau_v": v}))

    d_v = jax.grad(total)(jnp.asarray(1.0))
    assert jnp.isfinite(d_v)
    assert d_v != 0.0


def test_gradient_finite_and_nonzero_float32(synthetic_ssp_wide):
    """jax.grad of a band flux wrt tau_V through the geometric LUT, float32."""
    model = _tauv_mu_model(
        synthetic_ssp_wide,
        tau_v=Uniform(*TAU_V_BOUNDS),
        mu=Fixed(0.4),
        eb_tau_nodes="geometric",
    )
    assert model._energy_balance_lut_cache is not None
    base = dict(model.spec.sample(jax.random.PRNGKey(0)))

    with jax.enable_x64(False):

        def total(v):
            return jnp.sum(model.predict_photometry({**base, "dust_tau_v": v}))

        d_v = jax.grad(total)(jnp.asarray(1.0, dtype=jnp.float32))
        assert jnp.isfinite(d_v)
        assert d_v != 0.0


# ---------------------------------------------------------------------------
# A prior whose lower bound is 0: the offset keeps ln(tau + c) defined
# ---------------------------------------------------------------------------


def test_lower_bound_zero_prior_reads_finitely(synthetic_ssp_wide):
    """A tau_V prior starting at 0 builds a geometric LUT and predicts finitely.

    With the offset the node axis is uniform in ln(tau + c), so tau = 0 is a
    legal node and a legal query; the c = 0 mutation (REPORT.md) makes this
    test fail on a NaN read.
    """
    model = _tauv_mu_model(
        synthetic_ssp_wide,
        tau_v=Uniform(0.0, *TAU_V_BOUNDS[1:]),
        mu=Fixed(0.4),
        eb_tau_nodes="geometric",
    )
    lut = model._energy_balance_lut_cache
    assert lut is not None and lut.tau_log_offset is not None
    # exp(ln(0 + c)) - c is c * (1 - 1) up to one rounding step, not exactly 0.
    assert abs(float(np.asarray(lut.tau_bc_grid[0]))) <= 1e-12
    base = dict(model.spec.sample(jax.random.PRNGKey(0)))
    for tau_v in (0.0, 0.05, 1.0):
        p = {**base, "dust_tau_v": tau_v}
        phot = np.asarray(model.predict_photometry(p))
        assert np.all(np.isfinite(phot)), f"non-finite photometry at tau_V={tau_v}"


# ---------------------------------------------------------------------------
# Redshift-tabulated LUT path (a law that reads redshift) with the option on
# ---------------------------------------------------------------------------


def test_geometric_with_redshift_law(synthetic_ssp_wide):
    """A redshift-reading law (narayanan_z) builds a geometric LUT over ln(1+z).

    The z axis exists only when the evaluation redshift moves (a free redshift,
    or a catalog range), so the model frees redshift here.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = SEDModel.build(
            ssp_data=synthetic_ssp_wide,
            observation=_obs(FILTERS),
            sfh={"type": "dpl", "all_params": Fixed(DEFAULT)},
            dust_attenuation={
                "type": "two_component",
                "parameterization": "tauv_mu",
                "law_bc": "calzetti",
                "law_diff": "narayanan_z",
                "tau_v": Uniform(*TAU_V_BOUNDS),
                "mu": Fixed(0.4),
                "all_params": Fixed(DEFAULT),
            },
            dust_emission={"type": "dale2014", "all_params": Fixed(DEFAULT)},
            redshift=Uniform(0.05, 0.5),
            approx=WavePrecomp(eb_tau_nodes="geometric"),
        )
    assert model._energy_balance_lut_cache is not None
    lut = model._energy_balance_lut_cache
    assert lut.ln1pz is not None, "narayanan_z did not tabulate over redshift"
    assert lut.tau_log_offset is not None, "geometric offset not recorded on the z-LUT"

    base = dict(model.spec.sample(jax.random.PRNGKey(0)))
    p = {**base, "dust_tau_v": 1.0, "redshift": 0.2}
    phot = np.asarray(model.predict_photometry(p))
    assert np.all(np.isfinite(phot))

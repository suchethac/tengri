# SPDX-License-Identifier: BSD-3-Clause
"""Regression: the ``skirtor_stalevski`` AGN model returns the raw SKIRTOR SED (#756).

The monolithic ``skirtor`` model pairs the SKIRTOR torus with a *power-law* disc,
under-representing the UV/optical disc (~0.28x ProSpect's SKIRTOR_interp at
2000 A). ``skirtor_stalevski`` instead returns the raw Stalevski (2016)
radiative-transfer SED (``create_skirtor_components.total``) — the disc + torus
as published, with no analytic-disc substitution or re-normalization — which
reproduces codes that read SKIRTOR directly (~0.96x ProSpect). These tests pin:

1. the model is registered and swappable;
2. it equals the raw ``create_skirtor_components.total`` (faithful template);
3. its 2000 A disc is far brighter than the power-law ``skirtor`` model.
"""

from __future__ import annotations

import chex
import numpy as np
import pytest

pytestmark = pytest.mark.regression_bug

_C_AA_PER_S = 2.99792458e18


def _grid_or_skip():
    from tengri.components.agn.skirtor import _find_skirtor_grid

    path = _find_skirtor_grid()
    if path is None:
        pytest.skip("SKIRTOR grid not available (data-gated)")
    return path


def test_skirtor_stalevski_registered():
    import warnings

    from tengri.components.agn import resolve_agn_model

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        fn = resolve_agn_model("skirtor_stalevski")
    assert callable(fn)


def test_skirtor_stalevski_is_raw_total():
    """The model SED equals the faithful raw-Stalevski total interpolator.

    Prefers the v4 grid (published RT total); falls back to the v3 component
    ``.total`` if v4 is absent — matching the loader's own fallback.
    """
    _grid_or_skip()
    from tengri.components.agn import resolve_agn_model
    from tengri.components.agn.skirtor import (
        _find_skirtor_grid,
        _find_skirtor_raw_grid,
        create_skirtor_components_from_grid,
        create_skirtor_raw_total_from_grid,
    )

    wave = np.geomspace(1e3, 1e7, 3000)
    kw = dict(
        agn_log_lbol=10.4,
        agn_tau_skirtor=7.0,
        agn_p_skirtor=1.0,
        agn_q_skirtor=1.0,
        agn_oa_skirtor=40.0,
        agn_cos_inc=float(np.cos(np.radians(30.0))),
    )
    sed = resolve_agn_model("skirtor_stalevski")(wave, agn_lum_ratio=1.0, **kw)
    v4 = _find_skirtor_raw_grid()
    if v4 is not None:
        ref = create_skirtor_raw_total_from_grid(v4)(wave, frac_agn=1.0, **kw)
    else:
        ref = create_skirtor_components_from_grid(_find_skirtor_grid())(
            wave, frac_agn=1.0, **kw
        ).total
    chex.assert_trees_all_close(np.asarray(sed), np.asarray(ref), rtol=1e-5, atol=0.0)


def test_skirtor_stalevski_disc_brighter_than_powerlaw():
    """The raw disc is far brighter at 2000 A than the power-law ``skirtor`` (#756)."""
    _grid_or_skip()
    from tengri.components.agn import resolve_agn_model

    wave = np.geomspace(1e3, 1e7, 3000)
    kw = dict(
        agn_log_lbol=10.4,
        agn_lum_ratio=1.0,
        agn_tau_skirtor=7.0,
        agn_oa_skirtor=40.0,
        agn_cos_inc=float(np.cos(np.radians(30.0))),
    )
    raw = np.asarray(resolve_agn_model("skirtor_stalevski")(wave, **kw))
    powerlaw = np.asarray(resolve_agn_model("skirtor")(wave, **kw))
    disc_raw = float(np.interp(2000.0, wave, raw)) * _C_AA_PER_S / 2000.0
    disc_pl = float(np.interp(2000.0, wave, powerlaw)) * _C_AA_PER_S / 2000.0
    # Raw Stalevski disc reads ~0.96x ProSpect vs ~0.28x for the power-law disc:
    # the raw disc must be at least ~2x brighter at the 2000 A disc continuum.
    assert disc_raw > 2.0 * disc_pl, f"raw disc {disc_raw:.2e} not >> power-law {disc_pl:.2e}"


# -- agn_radius_ratio, the torus outer to inner radius ratio R (#4635) --

_KW = dict(
    agn_log_lbol=10.4,
    agn_tau_skirtor=7.0,
    agn_p_skirtor=1.0,
    agn_q_skirtor=1.0,
    agn_oa_skirtor=40.0,
    agn_cos_inc=float(np.cos(np.radians(30.0))),
)
_BANDS = ["sdss_u", "wise_w3", "herschel_100"]


def _build(radius_ratio, approx=None):
    import tengri
    from tengri import DEFAULT, Fixed, Observation, Photometry, SEDModel

    _grid_or_skip()
    return SEDModel.build(
        ssp_data=tengri.load_ssp("fsps_prsc_miles_chabrier"),
        observation=Observation(photometry=Photometry.from_names(_BANDS)),
        redshift=Fixed(0.05),
        sfh={"type": "dpl", "all_params": Fixed(DEFAULT)},
        met={"type": "delta", "all_params": Fixed(DEFAULT)},
        agn={
            "type": "skirtor_stalevski",
            "log_lbol": Fixed(12.0),
            "radius_ratio": radius_ratio,
            "other_params": Fixed(DEFAULT),
        },
        approx=approx,
    )


def _agn_grammar(kind, radius_ratio):
    """The agn group of the self-contained model or of the composable SKIRTOR torus."""
    from tengri import DEFAULT, Fixed

    params = {"radius_ratio": radius_ratio, "other_params": Fixed(DEFAULT)}
    if kind == "self_contained":
        return {"type": "skirtor_stalevski", **params}
    return {
        "type": "composable",
        "disc": {"type": "skirtor", "all_params": Fixed(DEFAULT)},
        "torus": {"type": "skirtor", **params},
    }


def _parse(kind, radius_ratio):
    from tengri import DEFAULT, Fixed
    from tengri.parameters.groups import parse_groups

    return parse_groups(
        sfh={"type": "dpl", "all_params": Fixed(DEFAULT)},
        met={"type": "delta", "all_params": Fixed(DEFAULT)},
        redshift=Fixed(0.05),
        agn=_agn_grammar(kind, radius_ratio),
    )


@pytest.mark.parametrize("radius_ratio", [10.0, 15.0, 20.0, 30.0])
def test_radius_ratio_reaches_the_grid(radius_ratio):
    """At every R the model is the grid's own disc plus dust total at that R."""
    _grid_or_skip()
    from tengri.components.agn import resolve_agn_model, skirtor as sk

    if sk._find_skirtor_raw_grid() is not None:
        pytest.skip("the v4 grid holds a different published total")
    wave = np.geomspace(1e3, 1e7, 500)
    sed = resolve_agn_model("skirtor_stalevski")(
        wave, agn_lum_ratio=1.0, agn_radius_ratio=radius_ratio, **_KW
    )
    ref = sk.create_skirtor_components_from_grid(sk._find_skirtor_grid())(
        wave, frac_agn=1.0, agn_radius_ratio=radius_ratio, **_KW
    ).total
    chex.assert_trees_all_close(np.asarray(sed), np.asarray(ref), rtol=1e-10, atol=0.0)


@pytest.mark.parametrize("precomp", [False, True])
def test_radius_ratio_moves_the_photometry(precomp):
    """A larger torus is colder: R = 30 brightens 100 um by tens of percent over R = 20."""
    from tengri import Fixed, WavePrecomp

    flux = {
        r: np.asarray(_build(Fixed(r), WavePrecomp() if precomp else None).predict_photometry({}))
        for r in (20.0, 30.0)
    }
    ratio = flux[30.0] / flux[20.0]
    assert 1.4 < ratio[2] < 1.6, ratio
    assert ratio[0] < 0.99, ratio


@pytest.mark.parametrize("x64", [True, False])
@pytest.mark.parametrize("precomp", [False, True])
def test_free_radius_ratio_has_the_finite_difference_gradient(precomp, x64):
    """d ln(flux) / dR is finite, nonzero and equal to a float64 finite difference."""
    import jax
    import jax.numpy as jnp

    from tengri import FREE, WavePrecomp

    def log_flux(model, r):
        return jnp.log(model.predict_photometry({"agn_radius_ratio": r}))

    approx = WavePrecomp() if precomp else None
    reference = _build(FREE, approx)
    assert reference.spec.free_params == ["agn_radius_ratio"]
    step = 1e-3
    fd = np.asarray(log_flux(reference, 15.0 + step) - log_flux(reference, 15.0 - step))
    fd = fd / (2.0 * step)
    with jax.enable_x64(x64):
        model = reference if x64 else _build(FREE, approx)
        grad = np.asarray(jax.jacfwd(lambda r: log_flux(model, r))(jnp.asarray(15.0)))
    assert np.all(np.isfinite(grad)) and np.all(grad != 0.0), grad
    np.testing.assert_allclose(grad, fd, rtol=1e-6 if x64 else 5e-3)


@pytest.mark.parametrize("kind", ["self_contained", "composable"])
def test_radius_ratio_outside_the_grid_is_refused_at_build(kind):
    """The grid covers R = 10 to 30; a value or prior past it raises, naming the range."""
    _grid_or_skip()
    from tengri import FREE, Fixed, Uniform
    from tengri.config.exceptions import ParameterError

    for bad in (Fixed(35.0), Fixed(5.0), Uniform(10.0, 40.0)):
        with pytest.raises(ParameterError, match=r"agn_radius_ratio.*\[10, 30\]"):
            _parse(kind, bad)
    for good in (Fixed(10.0), Fixed(30.0), Uniform(12.0, 28.0), FREE):
        _parse(kind, good)


@pytest.mark.parametrize("kind", ["self_contained", "composable"])
def test_grid_without_the_axis_refuses_a_free_ratio_at_build(kind, monkeypatch, tmp_path):
    """A grid with one torus size takes only the default R, and says so at build."""
    import h5py

    from tengri import FREE, Fixed, Uniform
    from tengri.components.agn import skirtor as sk
    from tengri.config.exceptions import ParameterError

    path = tmp_path / "one_size.h5"
    with h5py.File(path, "w") as f:
        f["grid/tau_97"] = np.array([3.0, 11.0])
    monkeypatch.setattr(sk, "_find_skirtor_grid", lambda: str(path))
    monkeypatch.setattr(sk, "_find_skirtor_raw_grid", lambda: None)
    for bad in (FREE, Uniform(12.0, 28.0), Fixed(30.0)):
        with pytest.raises(ParameterError, match="holds only agn_radius_ratio = 20"):
            _parse(kind, bad)
    _parse(kind, Fixed(20.0))


def test_grid_without_the_axis_refuses_the_flat_default_prior(monkeypatch, tmp_path):
    """``Parameters(...)`` frees R by default, which a one-size grid cannot serve either."""
    import h5py

    from tengri import Fixed, Parameters
    from tengri.components.agn import skirtor as sk
    from tengri.config.exceptions import ParameterError

    path = tmp_path / "one_size.h5"
    with h5py.File(path, "w") as f:
        f["grid/tau_97"] = np.array([3.0, 11.0])
    monkeypatch.setattr(sk, "_find_skirtor_grid", lambda: str(path))
    monkeypatch.setattr(sk, "_find_skirtor_raw_grid", lambda: None)
    kw = dict(mean_sfh_type="dpl", agn_model="skirtor_stalevski", redshift=Fixed(0.05))
    with pytest.raises(ParameterError, match="holds only agn_radius_ratio = 20"):
        Parameters(**kw)
    Parameters(**kw, agn_radius_ratio=Fixed(20.0))


def test_query_point_on_a_grid_without_the_axis():
    """Direct calls: a non-default R raises, or is NaN where a trace cannot raise."""
    import jax

    from tengri.components.agn.skirtor import _match_point_to_axes
    from tengri.config.exceptions import ConfigError

    five = tuple(np.arange(2.0) for _ in range(5))

    def point(r):
        return (7.0, 1.0, 1.0, 40.0, r, 0.8)

    assert _match_point_to_axes(point(20.0), five) == (7.0, 1.0, 1.0, 40.0, 0.8)
    assert _match_point_to_axes(point(30.0), (*five, five[0])) == point(30.0)
    with pytest.raises(ConfigError, match="radius_ratio axis"):
        _match_point_to_axes(point(30.0), five)
    traced = jax.jit(lambda r: _match_point_to_axes(point(r), five)[0])
    assert float(traced(20.0)) == 7.0
    assert np.isnan(float(traced(30.0)))

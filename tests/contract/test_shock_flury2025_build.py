# SPDX-License-Identifier: BSD-3-Clause
"""``shock={'type': 'flury2025'}`` builds and predicts end to end (#3993).

The Flury et al. 2025 MAPPINGS V grid is a second shock library beside the 3MdBs
``'mappings'`` grid. This file pins what the user API does with it: the build, the
band-table path against the exact path, the metallicity axis, the grammar round
trip, the wildcard scope of ``shock_logZ_gas``, the compile signature, the
citation and the menu entry, and a finite non-zero fit-objective gradient in
``shock_logZ_gas``.
"""

from __future__ import annotations

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri._data_setup import find_data_str

pytestmark = pytest.mark.contract

_SSP = find_data_str("fsps_prsc_miles_chabrier.h5")
_SKIP = pytest.mark.skipif(
    _SSP is None or find_data_str("flury2025_shock_grids.h5") is None,
    reason="needs fsps_prsc_miles_chabrier.h5 and flury2025_shock_grids.h5 (set TENGRI_DATA_DIR)",
)

_FILTERS = ["sdss_g", "sdss_r", "galex_fuv", "2mass_ks"]
_TOL = 1e-3
_DRAWS = (
    {"shock_log_lhalpha": 40.3, "shock_velocity": 351.7, "shock_log_density": 1.37,
     "shock_logZ_gas": -0.4},
    {"shock_log_lhalpha": 41.1, "shock_velocity": 620.0, "shock_log_density": 2.6,
     "shock_logZ_gas": 0.1},
)  # fmt: skip


def _build(shock_type="flury2025", *, approx=True, free_z=True):
    """A delayed-SFH model with an absolute-luminosity shock of the given library."""
    import tengri
    from tengri import DEFAULT, Fixed, Observation, Photometry, SEDModel, Uniform, WavePrecomp

    shock = {
        "type": shock_type,
        "norm": "lhalpha",
        "log_lhalpha": Uniform(39.0, 42.0),
        "velocity": Uniform(200.0, 800.0),
        "log_density": Uniform(0.5, 3.0),
    }
    if shock_type == "flury2025":
        shock["logZ_gas"] = Uniform(-1.0, 0.25) if free_z else Fixed(0.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return SEDModel.build(
            ssp_data=tengri.load_ssp_data(_SSP),
            observation=Observation(photometry=Photometry.from_names(_FILTERS)),
            sfh={"type": "delayed", "all_params": Fixed(DEFAULT)},
            dust_attenuation={"type": "none"},
            neb={"type": "cue", "all_params": Fixed(DEFAULT)},
            shock=shock,
            redshift=Fixed(0.1),
            approx=WavePrecomp() if approx else None,
        )


def _parse(**shock):
    from tengri import Fixed, parse_groups

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return parse_groups(sfh={"type": "dpl"}, shock=shock, redshift=Fixed(0.1))


def _jnp(draw):
    return {k: jnp.asarray(v, dtype=jnp.float64) for k, v in draw.items()}


@pytest.fixture(scope="module")
def table_model():
    model = _build(approx=True)
    model._template_data_for_jit()
    return model


@pytest.fixture(scope="module")
def exact_model():
    return _build(approx=False)


@_SKIP
def test_build_and_predict_photometry_are_finite(exact_model):
    """The build selects the library and predicts finite, positive photometry."""
    assert exact_model._shock_model == "flury2025"
    for draw in _DRAWS:
        phot = np.asarray(exact_model.predict_photometry(_jnp(draw)))
        assert np.all(np.isfinite(phot)) and np.all(phot > 0.0), phot


@_SKIP
def test_band_table_engages_and_matches_the_exact_path(table_model, exact_model):
    """WavePrecomp serves the Flury shock from band coefficients, within 1e-3 of exact."""
    assert table_model.band_table_decline("shock", "band_table") is None
    assert "shock_band_table" in table_model._template_data_for_jit()
    worst = 0.0
    for draw in _DRAWS:
        approx = np.asarray(table_model.predict_photometry(_jnp(draw)))
        exact = np.asarray(exact_model.predict_photometry(_jnp(draw)))
        worst = max(worst, float(np.max(np.abs(approx - exact) / np.abs(exact))))
    assert worst < _TOL, f"worst relative photometry error {worst:.3e} exceeds {_TOL:.0e}"


def _shock_part(model, draw, log_z):
    """The shock's band contribution: photometry at L = 1e42 minus 1e39, rescaled (linear in L)."""
    point = {**draw, "shock_logZ_gas": log_z}
    on = np.asarray(model.predict_photometry(_jnp({**point, "shock_log_lhalpha": 42.0})))
    off = np.asarray(model.predict_photometry(_jnp({**point, "shock_log_lhalpha": 39.0})))
    return (on - off) / (1.0 - 1e-3)


@_SKIP
def test_logZ_gas_changes_the_shock_contribution(exact_model):
    """The metallicity axis reaches the SED: 0.7 dex moves every band's shock part by >10%."""
    lo = _shock_part(exact_model, _DRAWS[0], -0.6)
    hi = _shock_part(exact_model, _DRAWS[0], 0.1)
    assert np.all(lo > 0.0) and np.all(hi > 0.0)
    assert np.min(np.abs(hi - lo) / lo) > 0.1, (lo, hi)  # measured 0.44 to 1.20


def test_abundance_with_flury2025_raises():
    """The Flury grid has a metallicity axis, not abundance sets."""
    with pytest.raises(ValueError, match="metallicity axis"):
        _parse(type="flury2025", abundance="solar")


@pytest.mark.parametrize("shock_type", [None, "mappings"])
def test_logZ_gas_without_flury2025_raises(shock_type):
    """MAPPINGS has no metallicity axis, so a logZ_gas there would be inert."""
    from tengri import Fixed

    kwargs = {"logZ_gas": Fixed(-0.5)} | ({} if shock_type is None else {"type": shock_type})
    with pytest.raises(ValueError, match="no metallicity axis"):
        _parse(**kwargs)


def test_flury2025_group_round_trips():
    """``to_groups`` returns the library and ``parse_groups`` rebuilds the same spec."""
    from tengri import Fixed, parse_groups

    spec = _parse(type="flury2025", logZ_gas=Fixed(-0.3), frac=Fixed(0.1))
    assert spec.shock_model == "flury2025"
    groups = spec.to_groups()
    assert groups["shock"]["type"] == "flury2025"
    assert "abundance" not in groups["shock"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        again = parse_groups(**groups)
    assert again.shock_model == "flury2025"
    assert float(again.get_distribution("shock_logZ_gas").value) == pytest.approx(-0.3)


def test_mappings_group_round_trips_with_its_abundance():
    """The default library and its abundance still round trip."""
    from tengri import parse_groups

    spec = _parse(type="mappings", abundance="2xsolar")
    groups = spec.to_groups()
    assert groups["shock"]["type"] == "mappings"
    assert groups["shock"]["abundance"] == "2xsolar"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert parse_groups(**groups).shock_abundance == "2xsolar"


@pytest.mark.parametrize(("shock_type", "frees_logZ"), [("flury2025", True), ("mappings", False)])
def test_all_params_free_scopes_logZ_gas_to_flury2025(shock_type, frees_logZ):
    """The wildcard frees ``shock_logZ_gas`` for the library that reads it, and no other."""
    from tengri import FREE

    spec = _parse(type=shock_type, all_params=FREE)
    assert ("shock_logZ_gas" in spec.free_params) is frees_logZ
    assert "shock_velocity" in spec.free_params


@pytest.mark.parametrize(
    ("library", "key", "bad"),
    [
        ("mappings", "velocity", 75.0),
        ("mappings", "velocity", 1200.0),
        ("flury2025", "velocity", 40.0),
        ("flury2025", "velocity", 1200.0),
        ("flury2025", "log_density", -1.0),
        ("flury2025", "log_density", 6.0),
        ("flury2025", "logZ_gas", 0.5),
        ("flury2025", "logZ_gas", -1.5),
        ("flury2025", "b_over_sqrt_n", 100.0),
        ("flury2025", "b_over_sqrt_n", 1e-5),
    ],
)
def test_fixed_value_outside_the_library_support_is_refused(library, key, bad):
    """A ``Fixed`` value past a registered axis is refused, naming the grid extent."""
    from tengri import Fixed
    from tengri.config.exceptions import ParameterError

    with pytest.raises(ParameterError, match="grid extent"):
        _parse(type=library, **{key: Fixed(bad)})


@pytest.mark.parametrize(
    ("library", "pname", "extent"),
    [
        ("mappings", "shock_velocity", (100.0, 1000.0)),
        ("flury2025", "shock_velocity", (50.0, 1000.0)),
        ("flury2025", "shock_log_density", (0.0, 5.0)),
        ("flury2025", "shock_logZ_gas", (np.log10(0.05), np.log10(2.0))),
    ],
)
def test_free_resolves_to_the_library_support(library, pname, extent):
    """A declaration-sourced free prior resolves to the stored axis extent of its library."""
    from tengri import FREE

    dist = _parse(type=library, all_params=FREE).get_distribution(pname)
    np.testing.assert_allclose(dist.bounds, extent, atol=1e-12)


@_SKIP
def test_compile_signature_differs_between_libraries(exact_model):
    """The two libraries are different compiled programs."""
    mappings = _build("mappings", approx=False)
    assert exact_model.compile_signature() != mappings.compile_signature()


def test_citations_include_flury2025():
    """An enabled Flury shock cites Flury+2025 and the registry resolves the key."""
    import tengri
    from tengri.citations.associations import SHOCK_CITATIONS

    assert SHOCK_CITATIONS["flury2025"] == ["flury2025"]
    spec = _parse(type="flury2025")
    rows = [r for r in tengri.cite_components(spec) if r["component"] == "shock"]
    assert rows
    assert "Flury" in rows[0]["citation"]
    assert "Allen" not in rows[0]["citation"]


def test_live_model_citation_keys_follow_the_shock_library():
    """The citation walk over a live model's spec picks the key of the selected library."""
    from types import SimpleNamespace

    from tengri.citations.collect import _keys_from_live_registry

    for library, key, other in (
        ("flury2025", "flury2025", "mappings"),
        ("mappings", "mappings", "flury2025"),
    ):
        keys = _keys_from_live_registry(
            SimpleNamespace(spec=_parse(type=library), _uses_shock=True)
        )
        assert key in keys and other not in keys, keys


def test_list_shock_models_has_flury2025():
    import tengri

    rows = {r["name"]: r for r in tengri.list_shock_models()}
    assert "flury2025" in rows
    assert "MNRAS 543, 3367" in rows["flury2025"]["citation"]


@_SKIP
@pytest.mark.gradient
def test_loglikelihood_gradient_in_logZ_gas_is_finite_nonzero_and_matches_a_difference():
    """d log-likelihood / d shock_logZ_gas is finite, non-zero and equals a central difference.

    The likelihood alone is differentiated: the fit objective also carries a prior
    Jacobian in shock_logZ_gas, which would be non-zero even if the kernel ignored it.
    """
    from tengri import Fitter
    from tengri.inference.loss_functions import build_loglikelihood_fn

    model = _build(approx=False)
    phot = np.asarray(model.predict_photometry(_jnp(_DRAWS[0])))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fitter = Fitter(model, data=phot, noise=0.05 * np.abs(phot), approx=None)
    loglike = build_loglikelihood_fn(fitter)
    data_args = fitter._data_args
    point = _jnp({**_DRAWS[0], "shock_logZ_gas": 0.1})  # away from the data's -0.4
    grad = float(jax.grad(lambda p: loglike(p, data_args))(point)["shock_logZ_gas"])
    assert np.isfinite(grad), "non-finite log-likelihood gradient in shock_logZ_gas"
    assert grad != 0.0, "the likelihood does not respond to shock_logZ_gas"
    h = 1e-4
    up = float(loglike({**point, "shock_logZ_gas": point["shock_logZ_gas"] + h}, data_args))
    dn = float(loglike({**point, "shock_logZ_gas": point["shock_logZ_gas"] - h}, data_args))
    np.testing.assert_allclose(grad, (up - dn) / (2 * h), rtol=1e-3)

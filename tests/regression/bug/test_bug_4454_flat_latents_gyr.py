# SPDX-License-Identifier: BSD-3-Clause
"""Age/tau latents: one latent decision for both constructors, and the Gyr spelling (#4454).

A flat ``Parameters(...)`` spec used to register the two latents whatever the physical
names were, and a latent-mode model refused ``age_gyr`` although it took ``age_frac``.
"""

from __future__ import annotations

import warnings

import jax
import numpy as np
import pytest

from tengri import (
    DEFAULT,
    FREE,
    Fitter,
    Fixed,
    ForwardModel,
    Observation,
    Parameters,
    Photometry,
    SEDModel,
    Uniform,
    generate_mock,
)
from tengri.components.stellar.sfh.registry import (
    SFH_REGISTRY,
    _spec_public_prefix,
    resolve_sfh,
)
from tengri.config.exceptions import ConfigError, ParameterError
from tengri.cosmology import age_at_z
from tengri.parameters import parse_groups

pytestmark = pytest.mark.regression_bug

KEY = jax.random.PRNGKey(0)
Z = 0.5
TAU_V, AGE_GYR = 1.3, 4.0
FAMILIES = ["declining_exp", "delayed"]


def _n(family, leaf):
    return f"sfh_{family}_{leaf}"


def _latents(family):
    return {_n(family, "u_w"), _n(family, "u_age")}


def _flat(family, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return Parameters(
            mean_sfh_type=family,
            redshift=Fixed(Z),
            **{_n(family, k): v for k, v in kwargs.items()},
        )


@pytest.mark.parametrize("family", FAMILIES)
def test_flat_spec_with_fixed_tau_and_age_has_no_latents(family):
    spec = _flat(family, tau_gyr=Fixed(1.0), age_gyr=Fixed(5.0), log_total_mass=Fixed(10.0))
    assert not _latents(family) & set(spec.all_params)


@pytest.mark.parametrize("family", FAMILIES)
def test_flat_spec_with_uniform_tau_keeps_the_physical_priors(family):
    spec = _flat(family, tau_gyr=Uniform(0.5, 5.0))
    free = set(spec.free_params)
    assert not _latents(family) & set(spec.all_params)
    assert {_n(family, "tau_gyr"), _n(family, "age_frac")} <= free


@pytest.mark.parametrize("family", FAMILIES)
def test_flat_default_matches_the_grouped_all_free_spec(family, ssp_data_fsps):
    """Both names left at the library's free default: latent mode, as ``all_params: FREE``."""
    flat = _flat(family)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        grouped = SEDModel.build(
            ssp_data=ssp_data_fsps,
            neb={"type": "none"},
            sfh={"type": family, "all_params": FREE},
            redshift=Fixed(Z),
        )
    sfh = lambda names: {n for n in names if n.startswith("sfh_")}  # noqa: E731
    assert sfh(flat.free_params) == sfh(grouped.spec.free_params)
    assert _latents(family) <= set(flat.free_params)


@pytest.mark.parametrize("family", FAMILIES)
def test_flat_latent_with_a_named_physical_prior_is_refused(family):
    with pytest.raises(ValueError, match="latent mode"):
        _flat(family, tau_gyr=Uniform(0.5, 5.0), u_w=Uniform(0.0, 1.0))


@pytest.mark.parametrize("family", FAMILIES)
def test_flat_spec_predicts(family, ssp_data_fsps):
    fixed = _flat(family, tau_gyr=Fixed(1.0), age_gyr=Fixed(5.0), log_total_mass=Fixed(10.0))
    free_tau = _flat(family, tau_gyr=Uniform(0.5, 5.0))
    for spec, params in (
        (fixed, {}),
        (free_tau, {k: v for k, v in free_tau.sample(KEY).items() if k.startswith("sfh_")}),
    ):
        model = SEDModel(spec, ssp_data_fsps)
        full = {**{n: spec.sample(KEY)[n] for n in spec.free_params}, **params}
        assert np.all(np.isfinite(np.asarray(model.predict(full).rest_sed())))


def _obs():
    return Observation(
        photometry=Photometry.from_names(["sdss_u", "sdss_g", "sdss_r", "sdss_i", "sdss_z"])
    )


def _grouped(family, ssp, redshift):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return SEDModel.build(
            ssp_data=ssp,
            observation=_obs(),
            neb={"type": "none"},
            sfh={"type": family, "all_params": FREE},
            met={"type": "delta", "logzsol": Fixed(-0.3)},
            dust_attenuation={
                "type": "single_component",
                "law": "calzetti",
                "all_params": Fixed(DEFAULT),
            },
            redshift=redshift,
        )


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("free_z", [False, True])
def test_age_in_gyr_predicts_as_the_fraction(family, free_z, ssp_data_fsps):
    model = _grouped(family, ssp_data_fsps, Uniform(0.1, 1.0) if free_z else Fixed(Z))
    base = {_n(family, "log_total_mass"): 10.0, _n(family, "tau_gyr"): TAU_V}
    if free_z:
        base["redshift"] = 0.8
    z = 0.8 if free_z else Z
    frac = AGE_GYR / float(age_at_z(z))
    by_frac = model.predict_photometry({**base, _n(family, "age_frac"): frac})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        by_gyr = model.predict_photometry({**base, _n(family, "age_gyr"): AGE_GYR})
    np.testing.assert_allclose(np.asarray(by_gyr), np.asarray(by_frac), rtol=1e-6)


@pytest.mark.parametrize("family", FAMILIES)
def test_age_in_gyr_wins_over_the_latents_beside_it(family, ssp_data_fsps):
    model = _grouped(family, ssp_data_fsps, Fixed(Z))
    base = {_n(family, "log_total_mass"): 10.0, _n(family, "tau_gyr"): TAU_V}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        physical = {**base, _n(family, "age_gyr"): AGE_GYR}
        both = {**physical, _n(family, "u_w"): 0.2, _n(family, "u_age"): 0.9}
        np.testing.assert_array_equal(
            np.asarray(model.predict_photometry(both)),
            np.asarray(model.predict_photometry(physical)),
        )


@pytest.mark.parametrize("family", FAMILIES)
def test_age_in_gyr_alone_beside_the_latents_is_refused(family, ssp_data_fsps):
    model = _grouped(family, ssp_data_fsps, Fixed(Z))
    params = {
        _n(family, "log_total_mass"): 10.0,
        _n(family, "u_w"): 0.2,
        _n(family, "u_age"): 0.9,
        _n(family, "age_gyr"): AGE_GYR,
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        with pytest.raises(Exception, match="missing"):
            model.predict_photometry(params)


def _fitter(family, ssp, redshift):
    sed = _grouped(family, ssp, redshift)
    mock = generate_mock(sed, sed.spec.sample(KEY), key=KEY, snr=30.0)
    return Fitter(
        ForwardModel.build(sed=sed),
        np.asarray(mock["flux_obs"]),
        np.asarray(mock["noise"]),
        approx=None,
    )


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("free_z", [False, True])
def test_init_from_in_gyr_is_the_start_in_fraction(family, free_z, ssp_data_fsps):
    fitter = _fitter(family, ssp_data_fsps, Uniform(0.1, 1.0) if free_z else Fixed(Z))
    z = 0.8 if free_z else Z
    start = {_n(family, "log_total_mass"): 10.0, _n(family, "tau_gyr"): TAU_V}
    if free_z:
        start["redshift"] = z
    by_frac = fitter.run(
        "map",
        key=KEY,
        init_from={**start, _n(family, "age_frac"): AGE_GYR / float(age_at_z(z))},
    )
    by_gyr = fitter.run("map", key=KEY, init_from={**start, _n(family, "age_gyr"): AGE_GYR})
    for name in (_n(family, "tau_gyr"), _n(family, "age_frac")):
        np.testing.assert_allclose(by_gyr.params[name], by_frac.params[name], rtol=1e-5)


@pytest.mark.parametrize("family", FAMILIES)
def test_init_from_one_gyr_name_is_refused(family, ssp_data_fsps):
    fitter = _fitter(family, ssp_data_fsps, Fixed(Z))
    with pytest.raises(ParameterError, match="missing"):
        fitter.run("map", key=KEY, init_from={_n(family, "age_gyr"): AGE_GYR})


@pytest.mark.parametrize("family", FAMILIES)
def test_init_from_age_older_than_the_prior_is_refused(family, ssp_data_fsps):
    fitter = _fitter(family, ssp_data_fsps, Fixed(Z))
    with pytest.raises(ParameterError, match="prior allows"):
        fitter.run(
            "map",
            key=KEY,
            init_from={_n(family, "tau_gyr"): TAU_V, _n(family, "age_gyr"): 30.0},
        )


@pytest.mark.parametrize("family", FAMILIES)
def test_init_from_gyr_without_a_redshift_is_refused(family, ssp_data_fsps):
    fitter = _fitter(family, ssp_data_fsps, Uniform(0.1, 1.0))
    with pytest.raises(ParameterError, match="add 'redshift'"):
        fitter.run(
            "map",
            key=KEY,
            init_from={_n(family, "tau_gyr"): TAU_V, _n(family, "age_gyr"): AGE_GYR},
        )


@pytest.mark.parametrize("family", FAMILIES)
def test_init_from_gyr_and_fraction_together_is_refused(family, ssp_data_fsps):
    fitter = _fitter(family, ssp_data_fsps, Fixed(Z))
    start = {_n(family, "tau_gyr"): TAU_V, _n(family, "age_gyr"): AGE_GYR}
    with pytest.raises(ParameterError, match="not both"):
        fitter.run("map", key=KEY, init_from={**start, _n(family, "age_frac"): 0.5})


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("u_w", [None, Fixed(0.25)])
def test_latent_mode_spec_round_trips_through_to_groups(family, u_w):
    spec = _flat(family) if u_w is None else _flat(family, u_w=u_w)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        again = parse_groups(**spec.to_groups())
    assert set(again.free_params) >= {n for n in spec.free_params if n.startswith("sfh_")}
    assert {n for n in again.all_params if n.startswith("sfh_")} == {
        n for n in spec.all_params if n.startswith("sfh_")
    }
    if u_w is not None:
        assert again.fixed_value(_n(family, "u_w")) == 0.25


def _sfh_priors(spec):
    return {n: repr(spec.get_distribution(n)) for n in spec.free_params if n.startswith("sfh_")}


@pytest.mark.parametrize("family", FAMILIES)
def test_flat_default_has_the_priors_of_the_grouped_all_free_spec(family):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        grouped = parse_groups(sfh={"type": family, "all_params": FREE}, redshift=Fixed(Z))
    assert _sfh_priors(_flat(family)) == _sfh_priors(grouped)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize(
    "named",
    [
        {"tau_gyr": Fixed(1.0)},
        {"tau_gyr": Uniform(0.5, 5.0)},
        {"age_gyr": Fixed(5.0)},
        {"age_frac": Fixed(0.4)},
        {"age_frac": Uniform(0.2, 0.8)},
    ],
)
def test_naming_one_of_tau_or_age_keeps_both_physical(family, named):
    spec = _flat(family, **named)
    declared = set(spec.all_params)
    age = "age_gyr" if "age_gyr" in named else "age_frac"
    assert not _latents(family) & declared
    assert {_n(family, "tau_gyr"), _n(family, age)} <= declared


@pytest.mark.parametrize("family", FAMILIES)
def test_flat_default_spec_predicts_from_physical_values(family, ssp_data_fsps):
    model = SEDModel(_flat(family), ssp_data_fsps, observation=_obs())
    base = {
        **{n: v for n, v in model.spec.sample(KEY).items() if not n.startswith("sfh_")},
        _n(family, "log_total_mass"): 10.0,
        _n(family, "tau_gyr"): TAU_V,
    }
    by_frac = np.asarray(
        model.predict_photometry({**base, _n(family, "age_frac"): AGE_GYR / float(age_at_z(Z))})
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        by_gyr = np.asarray(model.predict_photometry({**base, _n(family, "age_gyr"): AGE_GYR}))
    assert np.all(np.isfinite(by_frac)) and np.all(by_frac > 0)
    np.testing.assert_allclose(by_gyr, by_frac, rtol=1e-6)


@pytest.mark.parametrize("shape", ["twice", "with_burst", "with_other_family"])
@pytest.mark.parametrize("family", FAMILIES)
def test_composite_has_no_latents_and_predicts(family, shape, ssp_data_fsps):
    """A composite samples physical names only; no latent is free or reaches a kernel."""
    other = next(f for f in FAMILIES if f != family)
    second = {"twice": family, "with_burst": "burst", "with_other_family": other}[shape]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        flat = Parameters(mean_sfh_type=[family, second], redshift=Fixed(Z))
        model = SEDModel(flat, ssp_data_fsps, observation=_obs())
        phot = np.asarray(model.predict_photometry(flat.sample(KEY)))

    assert not [n for n in flat.all_params if n.endswith(("_u_w", "_u_age"))]
    assert np.all(np.isfinite(phot) & (phot > 0))


@pytest.mark.parametrize("family", FAMILIES)
def test_repeated_member_age_in_gyr_predicts_as_its_fraction(family, ssp_data_fsps):
    """The second member of a family listed twice pairs its own fraction and Gyr names."""
    frac = _n(family, "2_age_frac")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        flat = Parameters(mean_sfh_type=[family, family], redshift=Fixed(Z))
        model = SEDModel(flat, ssp_data_fsps, observation=_obs())
        params = dict(flat.sample(KEY))
        base = np.asarray(model.predict_photometry(params))
        age_gyr = params.pop(frac) * float(age_at_z(Z))
        params[_n(family, "2_age_gyr")] = age_gyr
        got = np.asarray(model.predict_photometry(params))
        params[_n(family, "2_age_gyr")] = 0.5 * age_gyr
        halved = np.asarray(model.predict_photometry(params))

    np.testing.assert_allclose(got, base, rtol=1e-6)
    assert not np.allclose(halved, base, rtol=1e-5, atol=0.0)


def _public_names():
    return {name for spec in SFH_REGISTRY.values() for name in spec.params}


def test_no_registered_name_reads_as_a_repeat():
    """A single member keeps its name; numbering any registered name is read back exactly."""
    from tengri.parameters.timing import _split_instance

    names = _public_names()
    for name in names:
        assert _split_instance(name, names) is None, name
        spec_prefix = next(
            _spec_public_prefix(s) for s in SFH_REGISTRY.values() if name in s.params
        )
        numbered = f"{spec_prefix}2_{name[len(spec_prefix) :]}"
        prefix, ordinal, rest = _split_instance(numbered, names)
        assert (f"{prefix}_{rest}", ordinal) == (name, "2"), numbered


def _moved(distribution, value):
    """A second value of a parameter, inside its prior."""
    lo, hi = getattr(distribution, "lo", None), getattr(distribution, "hi", None)
    if lo is None or hi is None:
        return value + 0.3
    low, high = lo + 0.3 * (hi - lo), lo + 0.7 * (hi - lo)
    return high if abs(value - low) < 0.1 * (hi - lo) else low


def _responses(types, ssp):
    """``free SFH name -> largest relative photometry change`` when that parameter moves."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        spec = Parameters(mean_sfh_type=types, redshift=Fixed(Z))
        model = SEDModel(spec, ssp, observation=_obs())
        params = dict(spec.sample(KEY))
        base = np.asarray(model.predict_photometry(params))
        assert np.all(np.isfinite(base) & (base > 0))
        out = {}
        for name in spec.free_params:
            if not name.startswith("sfh_"):
                continue
            moved = _moved(spec.get_distribution(name), float(params[name]))
            got = np.asarray(model.predict_photometry({**params, name: moved}))
            out[name] = float(np.max(np.abs(got / base - 1.0)))
    return out


@pytest.mark.parametrize("family", sorted(SFH_REGISTRY))
def test_family_listed_twice_answers_to_the_second_member(family, ssp_data_fsps):
    """Every free parameter of the second member acts wherever the first member's does."""
    if SFH_REGISTRY[family].composition_type != "additive":
        with pytest.raises(ValueError, match=r"At most one|needs a smooth member|At least one"):
            resolve_sfh([family, family])
        return
    try:
        _responses(family, ssp_data_fsps)
    except (NotImplementedError, ValueError, ConfigError) as single:
        # A family that cannot be evaluated alone refuses the pair the same way.
        with pytest.raises(type(single)):
            _responses([family, family], ssp_data_fsps)
        return
    got = _responses([family, family], ssp_data_fsps)

    prefix = _spec_public_prefix(SFH_REGISTRY[family])
    second = {n: v for n, v in got.items() if n.startswith(f"{prefix}2_")}
    first = {n: v for n, v in got.items() if n not in second}
    assert len(second) == len(first), sorted(got)
    for name, change in second.items():
        twin = prefix + name[len(prefix) + 2 :]
        if first[twin] > 1e-9:
            assert change > 1e-9, f"{name} is ignored; {twin} moves the photometry {first[twin]}"


def test_mixed_pair_with_prefixed_names_answers_to_both(ssp_data_fsps):
    """``delayed`` beside ``delayed_bq``: neither member reads the other's names."""
    got = _responses(["delayed", "delayed_bq"], ssp_data_fsps)

    assert any(n.startswith("sfh_delayed_bq_") for n in got)
    assert all(change > 1e-9 for change in got.values()), got

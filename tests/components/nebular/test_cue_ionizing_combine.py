# SPDX-License-Identifier: BSD-3-Clause
"""Cue ``ionizing_combine``: how the counted stellar ages are grouped into Cue calls.

``per_age`` (default) gives every SSP age bin its own call, with the shape of that age's
row of the stellar ionizing cube. ``young_old`` (selectable) splits the counted ages at
1e7 yr (Prospector's add_cue), one call per group. ``composite`` (selectable) is one call
on the summed ionizing spectrum. All three are served by the one ``CueBackend``; grouped
line luminosities are summed over the calls.

Data-gated: needs ``data/fsps_prsc_miles_chabrier.h5`` and ``data/cue_weights.npz``.
"""

from __future__ import annotations

from functools import cache
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri import DEFAULT, Fixed
from tengri.components.lyc import LYMAN_LIMIT_AA
from tengri.components.nebular.cue import CueBackend, per_age_log_qion
from tengri.components.nebular.ionizing_spectrum import IONSPEC_NAMES
from tengri.config.exceptions import ConfigError, ParameterError
from tengri.parameters.groups import parse_groups
from tests._cue_lnu import cue_log_nion, cue_population_kwargs
from tests._old_lyc_ssp import FSPS_PRSC, ssp_with_old_lyc

_CUE_WEIGHTS = Path("data/cue_weights.npz")
_HBETA_AA = 4861.33
_YOUNG_OLD_YR = 1.0e7

pytestmark = [
    pytest.mark.contract,
    pytest.mark.skipif(
        not (FSPS_PRSC.is_file() and _CUE_WEIGHTS.is_file()),
        reason="needs data/fsps_prsc_miles_chabrier.h5 and data/cue_weights.npz",
    ),
]


@cache
def _ssp():
    return ssp_with_old_lyc()


@cache
def _backend(mode):
    return CueBackend(str(_CUE_WEIGHTS), ssp_data=_ssp(), ionizing_combine=mode)


def _ages_yr():
    return 10.0 ** (np.asarray(_ssp().ssp_lg_age_gyr) + 9.0)


def _log_ages():
    return jnp.log10(jnp.asarray(_ages_yr()))


def _lines(mode, weights, log_z, neb_logU=None):
    w = jnp.asarray(weights)
    kwargs = {} if neb_logU is None else {"neb_logU": neb_logU}
    wav, lum = _backend(mode).predict_nebular_line_luminosities(
        ssp_weights=w,
        **cue_population_kwargs(_ssp(), w, log_z),
        ssp_log_ages_yr=_log_ages(),
        log_z=log_z,
        **kwargs,
    )
    return np.asarray(wav), np.asarray(lum)


def _bright(wav, lum_ref):
    """Mask of lines above 1% of H-beta in the reference luminosities."""
    hbeta = lum_ref[np.argmin(np.abs(wav - _HBETA_AA))]
    return lum_ref > 0.01 * hbeta


def _met_node(index):
    return float(np.asarray(_ssp().ssp_lgmet)[index])


@pytest.mark.parametrize("age_index", [0, 20])
def test_per_age_single_bin_matches_composite(age_index):
    log_z = _met_node(3)
    weights = np.zeros(_ages_yr().shape[0])
    weights[age_index] = 1.0e6
    wav, lum_c = _lines("composite", weights, log_z)
    _, lum_p = _lines("per_age", weights, log_z)
    bright = _bright(wav, lum_c)
    assert bright.sum() > 10
    np.testing.assert_allclose(lum_p[bright], lum_c[bright], rtol=1e-3)


def test_young_old_all_young_equals_composite():
    log_z = _met_node(3)
    ages = _ages_yr()
    weights = np.where(ages < _YOUNG_OLD_YR, 1.0e6, 0.0)
    wav, lum_c = _lines("composite", weights, log_z)
    _, lum_y = _lines("young_old", weights, log_z)
    bright = _bright(wav, lum_c)
    np.testing.assert_allclose(lum_y[bright], lum_c[bright], rtol=1e-6)


def test_per_age_constant_sfr_hbeta_matches_composite_within_1pct():
    log_z = _met_node(3)
    ages = _ages_yr()
    # Constant SFR: each bin's mass is its age width.
    weights = np.diff(np.concatenate([[0.0], ages]))
    wav, lum_c = _lines("composite", weights, log_z)
    _, lum_p = _lines("per_age", weights, log_z)
    i_hb = np.argmin(np.abs(wav - _HBETA_AA))
    assert abs(lum_p[i_hb] / lum_c[i_hb] - 1.0) < 0.01


@pytest.mark.parametrize("mode", ["composite", "young_old", "per_age"])
@pytest.mark.parametrize("case", ["old_only", "zeros_inside"])
def test_gradient_is_finite_for_every_mode(mode, case):
    ages = _ages_yr()
    weights = np.zeros_like(ages)
    if case == "old_only":
        # No age younger than 1e7 yr: the young_old young group is empty.
        weights[ages >= _YOUNG_OLD_YR] = 1.0e6
    else:
        weights[::3] = 1.0e6
        weights[1] = 2.0e5
    w = jnp.asarray(weights)

    def total(log_z, neb_logU):
        _, lum = _backend(mode).predict_nebular_line_luminosities(
            ssp_weights=w,
            **cue_population_kwargs(_ssp(), w, log_z),
            ssp_log_ages_yr=_log_ages(),
            log_z=log_z,
            neb_logU=neb_logU,
        )
        return jnp.sum(lum)

    grads = jax.grad(total, argnums=(0, 1))(jnp.asarray(_met_node(3)), jnp.asarray(-2.0))
    assert all(bool(jnp.all(jnp.isfinite(g))) for g in grads)
    assert all(bool(jnp.any(g != 0.0)) for g in grads)


@pytest.mark.parametrize("mode", ["young_old", "per_age"])
def test_group_q_h_sums_to_composite_total(mode):
    log_z = _met_node(3)
    ages = _ages_yr()
    weights = np.zeros_like(ages)
    weights[::2] = 1.0e6
    w = jnp.asarray(weights)
    pop = cue_population_kwargs(_ssp(), w, log_z)
    total = _backend("composite")._compute_weighted_cue_params(w, _log_ages(), log_z, **pop)[
        "gas_logqion"
    ]
    groups = _backend(mode)._compute_weighted_cue_params(w, _log_ages(), log_z, **pop)[
        "gas_logqion"
    ]
    assert groups.ndim == 1
    np.testing.assert_allclose(float(jnp.log10(jnp.sum(10.0**groups))), float(total), rtol=1e-9)


def test_default_is_per_age_and_composite_is_selectable():
    neb = {"type": "cue", "ionizing_combine": "per_age", "all_params": Fixed(DEFAULT)}
    spec = parse_groups(
        sfh={"type": "dpl", "all_params": Fixed(DEFAULT)}, neb=neb, redshift=Fixed(0.1)
    )
    assert spec.cue_ionizing_combine == "per_age"
    composite = parse_groups(
        sfh={"type": "dpl", "all_params": Fixed(DEFAULT)},
        neb={**neb, "ionizing_combine": "composite"},
        redshift=Fixed(0.1),
    )
    assert composite.cue_ionizing_combine == "composite"


@pytest.mark.parametrize(
    "value, error",
    [
        ("young", ConfigError),
        ("Composite", ConfigError),
        (None, ParameterError),
        (3, ConfigError),
    ],
)
def test_bad_ionizing_combine_is_refused(value, error):
    with pytest.raises(error, match="ionizing_combine"):
        parse_groups(
            sfh={"type": "dpl", "all_params": Fixed(DEFAULT)},
            neb={"type": "cue", "all_params": Fixed(DEFAULT), "ionizing_combine": value},
            redshift=Fixed(0.1),
        )


def test_only_cue_accepts_ionizing_combine():
    with pytest.raises(ConfigError, match="ionizing_combine"):
        parse_groups(
            sfh={"type": "dpl", "all_params": Fixed(DEFAULT)},
            neb={"type": "cloudy", "ionizing_combine": "per_age"},
            redshift=Fixed(0.1),
        )


def _single_row_cube(cube, index):
    """The cube with every age row but ``index`` zeroed (one occupied age)."""
    return jnp.zeros_like(cube).at[index].set(cube[index])


@pytest.mark.parametrize("age_index", [0, 20, 40])
def test_per_age_row_shape_equals_composite_of_the_single_row_cube(age_index):
    """One occupied age: the per-age shape is the composite fit of that row, exactly."""
    log_z = _met_node(3)
    weights = np.zeros(_ages_yr().shape[0])
    weights[age_index] = 1.0e6
    w = jnp.asarray(weights)
    pop = cue_population_kwargs(_ssp(), w, log_z)
    per_age = _backend("per_age")._compute_weighted_cue_params(w, _log_ages(), log_z, **pop)
    single = _single_row_cube(pop["ssp_lnu_ion"], age_index)
    composite = _backend("composite")._compute_weighted_cue_params(
        w,
        _log_ages(),
        log_z,
        ssp_lnu_ion=single,
        ssp_log_nion=pop["ssp_log_nion"],
    )
    names = [k for k in composite if k.startswith("ionspec_")]
    for k in names:
        # same fit; vmap batching moves the last bit
        np.testing.assert_allclose(
            float(per_age[k][age_index]), float(composite[k]), rtol=1e-12, atol=0
        )


@pytest.mark.parametrize("history", ["constant", "burst"])
def test_per_age_group_q_h_sums_to_the_published_log_nion(history):
    log_z = _met_node(3)
    ages = _ages_yr()
    if history == "constant":
        weights = np.diff(np.concatenate([[0.0], ages]))
    else:
        weights = np.zeros_like(ages)
        weights[12] = 1.0e9
    w = jnp.asarray(weights)
    pop = cue_population_kwargs(_ssp(), w, log_z)
    logq = np.asarray(
        _backend("per_age")._compute_weighted_cue_params(w, _log_ages(), log_z, **pop)[
            "gas_logqion"
        ]
    )
    np.testing.assert_allclose(np.log10(np.sum(10.0**logq)), float(pop["ssp_log_nion"]), rtol=1e-6)


@pytest.mark.parametrize("history", ["constant", "quenched"])
def test_per_age_log_qion_shares_sum_to_one_and_empty_ages_are_minus_99(history):
    """The per-age split is a partition of the cube's Q_H; a row with no photon gets -99."""
    ages = _ages_yr()
    weights = np.diff(np.concatenate([[0.0], ages]))
    if history == "quenched":
        weights = weights * (ages > 1.0e9)  # SFR off in the last 1 Gyr: young rows empty
    log_z = _met_node(3)
    pop = cue_population_kwargs(_ssp(), jnp.asarray(weights), log_z)
    cube = pop["ssp_lnu_ion"]
    n_ion = cube.shape[1]
    log_nion = float(pop["ssp_log_nion"])
    logq = np.asarray(
        per_age_log_qion(cube, jnp.asarray(np.asarray(_ssp().ssp_wave)[:n_ion]), log_nion)
    )
    occupied = np.asarray(jnp.sum(cube, axis=1) > 0)
    assert abs(np.sum(10.0 ** (logq - log_nion)) - 1.0) < 1e-12
    assert np.all(np.isfinite(logq[occupied]))
    np.testing.assert_array_equal(logq[~occupied], -99.0)
    if history == "quenched":
        assert np.any(~occupied) and np.any(occupied)


def _evolving_population():
    """A constant-SFR population on an evolving-Z history: cube, log_nion and a scalar-Z twin.

    Young bins sit at the lowest node and old bins at the highest. The stellar component's
    per-age read (``interpolate_metallicity_evolving``) gives each row its own log Z.
    """
    from tengri.components.stellar.sps.dsps_wrapper import interpolate_metallicity_evolving

    ssp = _ssp()
    ages = _ages_yr()
    w = jnp.asarray(np.diff(np.concatenate([[0.0], ages])))
    lgmet = np.asarray(ssp.ssp_lgmet)
    n_ion = int(np.count_nonzero(np.asarray(ssp.ssp_wave) < 2.0 * LYMAN_LIMIT_AA))
    flux = jnp.asarray(ssp.ssp_flux)[..., :n_ion]
    log_z_age = jnp.asarray(np.where(np.log10(ages) < 8.0, lgmet[0], lgmet[-1]))
    cube = w[:, None] * interpolate_metallicity_evolving(flux, jnp.asarray(lgmet), log_z_age)
    scalar_cube = w[:, None] * interpolate_metallicity_evolving(
        flux, jnp.asarray(lgmet), jnp.full(ages.shape, float(lgmet[3]))
    )
    return (
        w,
        cube,
        cue_log_nion(ssp, cube),
        cue_log_nion(ssp, scalar_cube),
        lgmet,
        ages,
    )


def _composite_shape(w, cube, log_nion, log_z):
    fit = _backend("composite")._compute_weighted_cue_params(
        w, _log_ages(), log_z, ssp_lnu_ion=cube, ssp_log_nion=log_nion
    )
    return np.array([float(fit[k]) for k in IONSPEC_NAMES])


def test_per_age_shape_follows_the_evolving_metallicity_history():
    """Each per-age row has the shape of its own row, not of the total, on one cube."""
    w, cube, log_nion, _, lgmet, ages = _evolving_population()
    log_z = float(lgmet[3])
    per_age = _backend("per_age")._compute_weighted_cue_params(
        w, _log_ages(), log_z, ssp_lnu_ion=cube, ssp_log_nion=log_nion
    )
    shape = np.stack([np.asarray(per_age[k]) for k in IONSPEC_NAMES], axis=-1)
    total_shape = _composite_shape(w, cube, log_nion, log_z)
    young = int(np.argmax(np.log10(ages) >= 7.0))
    for a in (2, young, 60):
        row_fit = _composite_shape(w, _single_row_cube(cube, a), log_nion, log_z)
        np.testing.assert_allclose(shape[a], row_fit, rtol=1e-12, atol=1e-12)
    gap = max(np.max(np.abs(shape[a] - total_shape)) for a in (2, young))
    assert gap > 1e-6, f"young per-age shapes match the total fit (max gap {gap:.3g})"


_EXPLICIT_SHAPE = dict(
    ionspec_index1=19.7,
    ionspec_index2=5.3,
    ionspec_index3=1.6,
    ionspec_index4=0.6,
    ionspec_logLratio1=3.9,
    ionspec_logLratio2=0.01,
    ionspec_logLratio3=0.2,
)


def _explicit_lines(mode, w, log_z):
    pop = cue_population_kwargs(_ssp(), w, log_z)
    wav, lum = _backend(mode).predict_nebular_line_luminosities(
        ssp_weights=w, **pop, ssp_log_ages_yr=_log_ages(), log_z=log_z, **_EXPLICIT_SHAPE
    )
    return np.asarray(wav), np.asarray(lum)


def test_explicit_seven_gives_the_same_lines_in_every_mode_and_one_call():
    """All seven ionspec_* explicit: every mode equals one call with the summed Q_H."""
    log_z = _met_node(3)
    w = jnp.asarray(np.diff(np.concatenate([[0.0], _ages_yr()])))
    wav, lum_c = _explicit_lines("composite", w, log_z)
    bright = _bright(wav, lum_c)
    assert bright.sum() > 10
    for mode in ("young_old", "per_age"):
        _, lum = _explicit_lines(mode, w, log_z)
        np.testing.assert_allclose(lum[bright], lum_c[bright], rtol=1e-6)
    groups = _backend("per_age")._resolve_cue_params(
        ssp_weights=w,
        **cue_population_kwargs(_ssp(), w, log_z),
        ssp_log_ages_yr=_log_ages(),
        log_z=log_z,
        **_EXPLICIT_SHAPE,
    )["gas_logqion"]
    total = float(np.log10(np.sum(10.0 ** np.asarray(groups, dtype=np.float64))))
    _, lum1 = _backend("composite").predict_nebular_line_luminosities(
        gas_logqion=total,
        neb_logZ_gas=log_z,
        **_EXPLICIT_SHAPE,
    )
    np.testing.assert_allclose(np.asarray(lum1)[bright], lum_c[bright], rtol=1e-6)


def test_explicit_shape_q_h_follows_the_evolving_history():
    """An explicit shape replaces the fit only: Q_H stays the cube's log_nion, not scalar-Z's."""
    w, cube, log_nion, scalar_log_nion, lgmet, _ = _evolving_population()
    got = _backend("composite")._resolve_cue_params(
        ssp_weights=w,
        ssp_lnu_ion=cube,
        ssp_log_nion=log_nion,
        ssp_log_ages_yr=_log_ages(),
        log_z=float(lgmet[3]),
        **_EXPLICIT_SHAPE,
    )
    np.testing.assert_allclose(float(got["gas_logqion"]), float(log_nion), rtol=1e-6)
    assert abs(float(log_nion) - float(scalar_log_nion)) > 1e-3


def test_explicit_shape_with_weights_and_no_cube_is_refused():
    w = jnp.asarray(np.diff(np.concatenate([[0.0], _ages_yr()])))
    with pytest.raises(ValueError, match="ssp_lnu_ion"):
        _backend("per_age")._resolve_cue_params(
            ssp_weights=w, ssp_log_ages_yr=_log_ages(), log_z=_met_node(3), **_EXPLICIT_SHAPE
        )


@pytest.mark.parametrize("history", ["young_constant", "burst"])
def test_clamped_qh_share_measures_the_clamp_on_the_group_shapes(history):
    """A burst at 1e8 yr sits in the bins whose shape the clamp moves (all its Q_H); a
    young constant SFR moves only a small Q_H share (measured 0.00613 per_age)."""
    log_z = _met_node(3)
    ages = _ages_yr()
    if history == "young_constant":
        weights = np.where(ages < 1.0e8, np.diff(np.concatenate([[0.0], ages])), 0.0)
    else:
        weights = np.zeros_like(ages)
        weights[50] = 1.0e9
    w = jnp.asarray(weights)
    pop = cue_population_kwargs(_ssp(), w, log_z)
    share = float(
        _backend("per_age")._clamped_qh_share(
            dict(ssp_weights=w, ssp_log_ages_yr=_log_ages(), **pop)
        )
    )
    print(f"clamped_qh_share[{history}] = {share:.6g}")
    assert 0.0 <= share <= 1.0
    if history == "burst":
        assert share > 0.0
    else:
        assert share == pytest.approx(0.00613, rel=1e-3)


def test_clamped_qh_share_is_published_for_a_cue_model_and_zero_for_explicit_shape():
    import dataclasses
    import types

    from tengri.protocols.derived_state import DerivedState

    log_z = _met_node(3)
    w = jnp.asarray(np.diff(np.concatenate([[0.0], _ages_yr()])))
    pop = cue_population_kwargs(_ssp(), w, log_z)
    state = types.SimpleNamespace(
        derived=dict(
            age_weights=w,
            ssp_ages_yr=jnp.asarray(_ages_yr()),
            lnu_age_ion=pop["ssp_lnu_ion"],
            log_nion=pop["ssp_log_nion"],
        )
    )
    be = _backend("per_age")
    common = {"neb_logZ_gas": log_z, "neb_logU": jnp.asarray(-2.0)}
    out = be.extra_derived(common, {}, state)
    assert "cue_clamped_qh_share" in out
    assert 0.0 <= float(out["cue_clamped_qh_share"]) < 0.05
    assert "cue_clamped_qh_share" in {f.name for f in dataclasses.fields(DerivedState)}
    explicit = be.extra_derived(common, dict(_EXPLICIT_SHAPE), state)
    assert float(explicit["cue_clamped_qh_share"]) == 0.0


@cache
def _grad_backend(x64, mode):
    """One backend per (precision, mode): built inside the precision context, reused by cases."""
    with jax.enable_x64(x64):
        return CueBackend(str(_CUE_WEIGHTS), ssp_data=_ssp(), ionizing_combine=mode)


@pytest.mark.gradient
@pytest.mark.parametrize("x64", [False, True])
@pytest.mark.parametrize("mode", ["per_age", "young_old"])
@pytest.mark.parametrize("history", ["constant", "burst"])
def test_weight_gradient_is_finite_and_nonzero_with_empty_groups(x64, mode, history):
    """d(summed line luminosity)/d(SSP weights), through the cube and log_nion, in f32 and f64.

    The burst history leaves most per-age groups (and the young_old old group) empty.
    """
    ages = _ages_yr()
    if history == "constant":
        base = np.diff(np.concatenate([[0.0], ages]))
    else:
        base = np.zeros_like(ages)
        base[12] = 1.0e9
    log_z = _met_node(3)
    with jax.enable_x64(x64):
        dtype = jnp.float64 if x64 else jnp.float32
        ssp = _ssp()
        be = _grad_backend(x64, mode)
        log_ages = jnp.log10(jnp.asarray(ages, dtype=dtype))

        def total(w):
            _, lum = be.predict_nebular_line_luminosities(
                ssp_weights=w,
                **cue_population_kwargs(ssp, w, log_z),
                ssp_log_ages_yr=log_ages,
                log_z=log_z,
            )
            return jnp.sum(lum)

        grad = jax.grad(total)(jnp.asarray(base, dtype=dtype))
    g = np.asarray(grad)
    assert np.all(np.isfinite(g))
    assert np.any(g != 0.0)


@pytest.mark.parametrize("mode", ["per_age", "young_old"])
def test_explicit_gas_logqion_rescales_groups_to_the_total(mode):
    """An explicit total Q_H rescales every group to it; the group ratios are kept."""
    log_z = _met_node(3)
    ages = _ages_yr()
    w = jnp.asarray(np.diff(np.concatenate([[0.0], ages])))  # constant SFR
    pop = cue_population_kwargs(_ssp(), w, log_z)
    kwargs = dict(
        ssp_weights=w,
        ssp_lnu_ion=pop["ssp_lnu_ion"],
        ssp_log_nion=pop["ssp_log_nion"],
        ssp_log_ages_yr=_log_ages(),
        log_z=log_z,
    )
    with jax.enable_x64(True):
        be = _grad_backend(True, mode)
        natural = np.asarray(be._resolve_cue_params(**kwargs)["gas_logqion"], dtype=np.float64)
        explicit = float(np.log10(np.sum(10.0 ** natural[natural > -99.0]))) + 0.3
        got = np.asarray(
            be._resolve_cue_params(**kwargs, gas_logqion=explicit)["gas_logqion"],
            dtype=np.float64,
        )
    occupied = natural > -99.0
    assert occupied.sum() > 1
    np.testing.assert_allclose(np.log10(np.sum(10.0 ** got[occupied])), explicit, rtol=1e-9)
    shift = got[occupied] - natural[occupied]
    np.testing.assert_allclose(shift, shift[0], rtol=1e-9, atol=1e-9)

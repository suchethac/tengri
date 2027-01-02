# SPDX-License-Identifier: BSD-3-Clause
r"""Regression: Fixed redshift propagation to line-flux calculations with catalog_z_range.

When using ``WavePrecomp(catalog_z_range=...)`` with a ``Fixed(z)`` redshift, the model's
own ``_z_fixed`` / ``_dl_cm_fixed`` are deliberately left ``None`` (so many galaxies can
share one compiled kernel with a runtime redshift). Before the fix, every line-flux
evaluation path (build-time nebular precompute, and the ``predict_line_fluxes`` /
``predict_line_ratios`` / ``measure_line_fluxes`` evaluation methods) resolved redshift
through ``_get_redshift``'s old ``_z_fixed``-only fallback, so it raised ``KeyError``
the moment a ``Fixed`` redshift was legitimately absent from the free-only ``params``
dict.

The fix makes ``_get_redshift`` / ``_get_dl_cm`` resolve through
``SEDModel._evaluation_params`` (the spec's own declared ``Fixed`` values, merged with
an optional evaluation-time ``fixed_values`` override -- e.g. a ``Fitter``'s runtime
redshift under ``catalog_z_range``, see ``fitter.py``'s ``_runtime_redshift`` / spec
#1320 Section 9.4), and threads that ``fixed_values`` channel through every line/feature
evaluation method and their internal ``merge_fixed_params`` call sites.

These are VALUE tests (not just "does it build"): every comparison below matches a
catalog-built model against a plain model built directly at the same redshift, and every
positive comparison is paired with a vacuity check that a genuinely different redshift
produces a genuinely different answer.
"""

from __future__ import annotations

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri import (
    DEFAULT,
    FREE,
    FeaturePrecomp,
    Fitter,
    Fixed,
    Observation,
    SEDModel,
    Uniform,
    WavePrecomp,
)
from tengri.components.stellar.sfh.registry import _AGE_FRAC_PRIORS
from tengri.components.stellar.sps.dsps_wrapper import SSPData
from tengri.inference.context import InferenceContext
from tengri.observation.line_flux_data import LineFluxData
from tengri.observation.line_list import LineList
from tengri.observation.line_ratio_data import LineRatioData
from tengri.observation.photometry_config import Photometry
from tengri.observation.spectral_indices import STANDARD_INDICES, SpectralIndexData
from tests._old_lyc_ssp import young_ionizing_only

pytestmark = pytest.mark.regression_bug

BANDS = ["des_g", "des_r", "des_z", "wise_w1", "wise_w2"]
LINES = ["OII_3726", "Hbeta", "OIII_5007", "Halpha", "SII_6717"]

#: Shared evaluation point. Hand-picked (not sampled) so every test runs on the
#: identical, physically valid point regardless of how the model's free-parameter
#: spec was declared, and stays valid across every build redshift used below
#: (0.1-1.5): age_at_z at the highest of those is still >> sfh_dpl_age_gyr.
PARAMS = {
    "sfh_dpl_log_total_mass": 10.0,
    "sfh_dpl_alpha": 2.0,
    "sfh_dpl_tau_gyr": 3.0,
    "sfh_dpl_age_gyr": 0.5,
    "sfh_dpl_beta": 1.0,
    "neb_logU": -2.5,
    "neb_logZ_gas": 0.0,
    "dust_tau_bc": 0.5,
    "dust_tau_diff": 0.2,
}
SFH_PARAMS = {k: v for k, v in PARAMS.items() if k.startswith("sfh_")}

#: Loose enough to comfortably cover float64 rounding between two independently
#: built models (a cached ``_dl_cm_fixed`` vs a freshly computed one, etc.), tight
#: enough that a redshift resolved from the wrong value cannot pass by accident.
RTOL = 1e-6
#: A vacuity threshold: two genuinely different redshifts must disagree by far
#: more than RTOL, or the "positive" comparison above it would be uninformative.
VACUITY_FLOOR = 1000 * RTOL


def synthetic_ssp_wide():
    """Minimal synthetic SSP for testing."""
    n_met, n_age = 3, 25
    wave = jnp.logspace(2.0, 7.0, 1600)
    ages_gyr = jnp.linspace(-3.0, 1.14, n_age)
    lgmet = jnp.array([-4.0, -2.65, -1.3])
    base = (5000.0 / wave) ** 2
    flux = (
        base[None, None, :]
        * (1.0 + 0.15 * (ages_gyr - ages_gyr.mean()))[None, :, None]
        * (1.0 + 0.10 * (lgmet - lgmet.mean()))[:, None, None]
    )
    flux = jnp.abs(flux) + 1e-12
    return SSPData(ssp_wave=wave, ssp_flux=flux, ssp_lg_age_gyr=ages_gyr, ssp_lgmet=lgmet)


def synthetic_ssp_with_break():
    """Synthetic SSP whose spectral SHAPE (not just amplitude) depends on age.

    ``synthetic_ssp_wide()`` scales every age's flux by the SAME wavelength
    shape (one power law); an age-weighted RATIO (a break/slope spectral
    index) is then invariant to the age mix by construction, since a uniform
    per-age amplitude factor cancels exactly in any ratio of two windows on
    that same shape -- measured: D4000 moved by 6e-5 relative between a
    z=0.1 and a z=2.0 build of the SAME strongly-truncating SFH, three
    orders of magnitude below this file's VACUITY_FLOOR, regardless of how
    the SFH shape was tuned. This fixture instead suppresses flux blueward
    of 4000 Angstrom by an amount that grows with age and with distance from
    4000 Angstrom (a toy stand-in for real metal-line blanketing below the
    4000 Angstrom break, and for a genuine age-dependent UV continuum
    slope), so an age-weight shift genuinely moves both a break index
    (D4000) and a slope index (``uv_slope_beta``, measured on 1250-2600
    Angstrom, entirely within the suppressed region).
    """
    n_met, n_age = 3, 25
    wave = jnp.logspace(2.0, 7.0, 1600)
    ages_gyr = jnp.linspace(-3.0, 1.14, n_age)
    lgmet = jnp.array([-4.0, -2.65, -1.3])
    base = (5000.0 / wave) ** 2
    break_strength = 0.9 * (ages_gyr - ages_gyr.min()) / (ages_gyr.max() - ages_gyr.min())
    frac_below_4000 = jnp.clip(1.0 - wave / 4000.0, 0.0, 1.0)
    suppression = 1.0 - break_strength[None, :, None] * frac_below_4000[None, None, :]
    flux = base[None, None, :] * suppression * (1.0 + 0.10 * (lgmet - lgmet.mean()))[:, None, None]
    flux = jnp.abs(flux) + 1e-12
    return SSPData(ssp_wave=wave, ssp_flux=flux, ssp_lg_age_gyr=ages_gyr, ssp_lgmet=lgmet)


def line_data():
    """Minimal line-flux data for testing."""
    cat = LineList.default_optical()
    waves = jnp.asarray([float(w) for n, w in zip(cat.names, cat.wavelengths) if n in LINES])
    f = jnp.ones(len(LINES))
    return LineFluxData(
        names=tuple(LINES),
        fluxes=f,
        errors=jnp.abs(f) * 0.1 + 1e-30,
        wavelengths=waves,
    )


#: Gutkin+2016 lines count only stars younger than 100 Myr, so its lines per ionizing photon
#: are fixed only if older stars emit no ionizing light. The Gutkin16 builds below therefore
#: take ``young_ionizing_only(synthetic_ssp_wide())``; with that library the grid serves a
#: free history and a runtime redshift.
_GUTKIN_NEB = {
    "type": "gutkin16",
    "all_params": Fixed(DEFAULT),
    "neb_logU": Uniform(-4.0, -1.0),
    "neb_logZ_gas": Uniform(-1.5, 0.3),
}


def _build_model(ssp, obs, z, approx, neb=None):
    """One builder for every test below: only ``z`` / ``approx`` vary.

    Cue nebular backend (Q_H-linear, required for ``FeaturePrecomp``'s per-Q_H
    grid). ``met_logzsol`` is Fixed (not a grid axis) so ``FeaturePrecomp``'s
    grid stays 2-D (``neb_logU`` x ``neb_logZ_gas``) and small ``n_grid`` builds
    run in well under a second. The composite combine is pinned: the per-age grid refuses
    a runtime redshift (PrecomputeRefusal), and these tests exercise the redshift path.
    """
    if neb is None:
        neb = {
            "type": "cue",
            "ionizing_combine": "composite",
            "all_params": Fixed(DEFAULT),
            "logU": Uniform(-4.0, -1.0),
            "logZ_gas": Uniform(-1.5, 0.3),
        }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return SEDModel.build(
            ssp_data=ssp,
            observation=obs,
            redshift=Fixed(z),
            sfh={"type": "dpl", "all_params": FREE},
            met={"type": "delta", "logzsol": Fixed(0.0)},
            neb=neb,
            dust_attenuation={
                "type": "two_component",
                "law": "calzetti",
                "all_params": Fixed(DEFAULT),
                "tau_bc": Uniform(0.0, 4.0),
                "tau_diff": Uniform(0.0, 3.0),
            },
            dust_emission={"type": "none"},
            approx=approx,
        )


def _build_model_fixed_dust(ssp, obs, z, approx, *, tau_bc):
    """A variant with EVERY dust/nebular parameter Fixed (only SFH is free).

    Used by the ``params_override`` dust test: ``params_override`` (and
    ``predict_line_fluxes(..., fixed_values=...)``) may only re-pin a Fixed
    parameter (#1329), so the parameter under test must not be free here.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return SEDModel.build(
            ssp_data=ssp,
            observation=obs,
            redshift=Fixed(z),
            sfh={"type": "dpl", "all_params": FREE},
            met={"type": "delta", "logzsol": Fixed(0.0)},
            neb={
                "type": "cue",
                "ionizing_combine": "per_age",
                "all_params": Fixed(DEFAULT),
                "logU": Fixed(-2.5),
                "logZ_gas": Fixed(0.0),
            },
            dust_attenuation={
                "type": "two_component",
                "law": "calzetti",
                "all_params": Fixed(DEFAULT),
                "tau_bc": Fixed(tau_bc),
                "tau_diff": Fixed(0.2),
            },
            dust_emission={"type": "none"},
            approx=approx,
        )


def _relative_diff(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.max(np.abs(a - b) / np.abs(b)))


def _share_free_priors(reference_spec, built_model):
    """Rebuild ``built_model`` so its free-parameter priors ARE ``reference_spec``'s.

    A "plain model built directly at the override redshift" is the wrong
    comparison for a Fitter runtime-redshift test whenever a z-capped onset
    parameter is free: ``parameters/groups.py``'s ``_narrow_free_priors_to_z``
    narrows that parameter's free-prior ceiling against the model's OWN build
    redshift, so a catalog model (built at the catalog's placeholder/lowest z)
    and a plain model built directly at the override z carry two DIFFERENT
    ceilings for the same parameter -- the identical standardized point then
    unstandardizes to two different physical values, and the two losses have
    no reason to agree even though the override mechanism itself is correct
    (#1316 Sec. 9.4 promises that one compiled program, re-evaluated at a
    different runtime redshift, matches a plain build at THAT redshift -- not
    that two independently-narrowed priors happen to coincide).

    This keeps ``built_model``'s own machinery (ztable/precompute, baked at
    its own build redshift) untouched and swaps in ``reference_spec``'s own
    Distribution objects for every one of ``built_model``'s free parameters
    (redshift is Fixed in every build this helper serves, so it is never a
    free name and is never touched -- each side keeps evaluating at its own
    built z). Only the PHYSICS of the evaluation redshift then differs
    between the two sides, which is the actual claim under test.
    """
    import copy as _copy

    new_distributions = dict(built_model.spec._distributions)
    for name in built_model.spec.free_params:
        if name in reference_spec._distributions:
            new_distributions[name] = reference_spec.get_distribution(name)
    new_spec = _copy.copy(built_model.spec)
    object.__setattr__(new_spec, "_distributions", new_distributions)
    patched = _copy.copy(built_model)
    patched.spec = new_spec
    return patched


def _full_fixed_values(model, **overrides):
    """A COMPLETE fixed-values dict (every spec Fixed value) with overrides.

    ``predict_state``'s ``fixed_values`` kwarg is an "already resolved, trust
    me" escape hatch (see its docstring): when not ``None`` it skips
    ``merge_fixed_params`` entirely and merges ``{**fixed_values, **params}``
    verbatim, so a caller-supplied ``fixed_values`` must be the model's FULL
    Fixed-value set, not a sparse override -- exactly what
    ``Fitter._build_data_args`` passes (``dict(model.spec.get_fixed_values())``
    updated with ``params_override``). A test calling ``predict_line_fluxes(...,
    fixed_values=...)`` with only the one key under test would hit this
    contract the moment the method's ``state is None`` branch threads it into
    ``predict_state`` internally, and raise ``KeyError`` for every OTHER Fixed
    parameter instead.
    """
    return {**dict(model.spec.get_fixed_values()), **overrides}


# ── A: build-time (enable_fast_nebular / FeaturePrecomp) ──────────────────


def test_catalog_grid_matches_plain_grid_and_fast_line_fluxes():
    """catalog_z_range + FeaturePrecomp builds the SAME grid/line fluxes as plain.

    Before the fix this raised ``KeyError`` inside ``_snap_to_nebular_catalog``
    (build-time) the moment ``_z_fixed`` was left ``None`` under
    ``catalog_z_range``. This upgrades the old "builds without raising" smoke
    check to a VALUE comparison against a non-catalog build at the same z.
    """
    ssp = young_ionizing_only(synthetic_ssp_wide())
    obs = Observation(photometry=Photometry.from_names(BANDS), line_fluxes=line_data())

    catalog_model = _build_model(
        ssp,
        obs,
        0.1,
        (WavePrecomp(catalog_z_range=(0.01, 1.5), n_z=50), FeaturePrecomp(n_grid=4)),
        neb=_GUTKIN_NEB,
    )
    plain_model = _build_model(
        ssp, obs, 0.1, (WavePrecomp(), FeaturePrecomp(n_grid=4)), neb=_GUTKIN_NEB
    )

    np.testing.assert_allclose(
        np.asarray(catalog_model._nebular_grid_table.wavelengths),
        np.asarray(plain_model._nebular_grid_table.wavelengths),
        rtol=RTOL,
    )

    lf_catalog = np.asarray(catalog_model.predict_line_fluxes(PARAMS))
    lf_plain = np.asarray(plain_model.predict_line_fluxes(PARAMS))
    np.testing.assert_allclose(lf_catalog, lf_plain, rtol=RTOL)


# ── B: evaluation methods (exact path, no build-time FeaturePrecomp) ──────


@pytest.fixture(scope="module")
def line_models() -> dict:
    """Catalog and plain models at z = 0.1 and 0.8, built once for the B-section tests."""
    ssp = synthetic_ssp_wide()
    obs = Observation(photometry=Photometry.from_names(BANDS), line_fluxes=line_data())
    return {
        "catalog_01": _build_model(
            ssp, obs, 0.1, WavePrecomp(catalog_z_range=(0.01, 1.5), n_z=50)
        ),
        "plain_01": _build_model(ssp, obs, 0.1, WavePrecomp()),
        "plain_08": _build_model(ssp, obs, 0.8, WavePrecomp()),
    }


def test_predict_line_fluxes_matches_plain_model_at_same_z(line_models):
    """predict_line_fluxes: catalog model == plain model at the same Fixed(z)."""
    catalog_01, plain_01, plain_08 = (
        line_models["catalog_01"],
        line_models["plain_01"],
        line_models["plain_08"],
    )

    lf_catalog = np.asarray(catalog_01.predict_line_fluxes(PARAMS))
    lf_plain01 = np.asarray(plain_01.predict_line_fluxes(PARAMS))
    lf_plain08 = np.asarray(plain_08.predict_line_fluxes(PARAMS))

    np.testing.assert_allclose(lf_catalog, lf_plain01, rtol=RTOL)
    assert _relative_diff(lf_plain08, lf_plain01) > VACUITY_FLOOR, (
        "vacuity: z=0.8 and z=0.1 line fluxes must differ by far more than RTOL"
    )


def test_measure_line_fluxes_matches_plain_model_at_same_z(line_models):
    """measure_line_fluxes: catalog model == plain model at the same Fixed(z)."""
    catalog_01, plain_01, plain_08 = (
        line_models["catalog_01"],
        line_models["plain_01"],
        line_models["plain_08"],
    )

    mlf_catalog = np.asarray(catalog_01.measure_line_fluxes(PARAMS))
    mlf_plain01 = np.asarray(plain_01.measure_line_fluxes(PARAMS))
    mlf_plain08 = np.asarray(plain_08.measure_line_fluxes(PARAMS))

    np.testing.assert_allclose(mlf_catalog, mlf_plain01, rtol=RTOL)
    assert _relative_diff(mlf_plain08, mlf_plain01) > VACUITY_FLOOR, (
        "vacuity: z=0.8 and z=0.1 measured line fluxes must differ by far more than RTOL"
    )


def test_predict_line_ratios_matches_plain_model_at_same_z(line_models):
    """predict_line_ratios: catalog model == plain model at the same Fixed(z).

    ``LineRatioData`` is constructible here (``LineRatioData.from_dict``); the
    observed ratio/error values are irrelevant to ``predict_line_ratios`` (it
    returns the MODEL ratio only), only the numerator/denominator line names
    matter.
    """
    catalog_01, plain_01, plain_08 = (
        line_models["catalog_01"],
        line_models["plain_01"],
        line_models["plain_08"],
    )

    lrd = LineRatioData.from_dict({("Halpha", "Hbeta"): (2.86, 0.1)})

    lr_catalog = np.asarray(catalog_01.predict_line_ratios(PARAMS, lrd))
    lr_plain01 = np.asarray(plain_01.predict_line_ratios(PARAMS, lrd))
    lr_plain08 = np.asarray(plain_08.predict_line_ratios(PARAMS, lrd))

    np.testing.assert_allclose(lr_catalog, lr_plain01, rtol=RTOL)
    # No vacuity-by-redshift check here: the observed-flux scale
    # `1 / (4 pi d_L(z)^2)` is COMMON to the numerator and denominator and
    # cancels exactly in the ratio (see predict_line_ratios's own comment on
    # this), so a line ratio is provably z-independent by design -- z=0.8 and
    # z=0.1 line ratios are expected to agree, not differ. The equality check
    # above still exercises (and would catch a KeyError from) the redshift
    # resolution inside `_get_dl_cm`.
    np.testing.assert_allclose(lr_plain08, lr_plain01, rtol=RTOL)


# ── C: Fitter runtime redshift under catalog_z_range ───────────────────────


def _mock_photometry(model, truth):
    phot = np.asarray(model.predict_photometry(truth))
    return phot, 0.05 * np.abs(phot) + 1e-31


def test_fitter_runtime_redshift_matches_plain_model_loss():
    """A Fitter's runtime z override (catalog_z_range) matches a direct build.

    Must match a model built directly at that redshift -- same loss, at the
    same standardized point, for
    the SAME (photometry + line-flux) data. Explicitly hands ``approx=`` to
    every Fitter (matching the model's own build-time config) so the comparison
    stays on the EXACT line-flux path on both sides: FeaturePrecomp's per-Q_H
    grid is a genuine (if small, ~0.1-1%) reconstruction approximation, and its
    reference SFH depends on the model's OWN build redshift, so two
    differently-built grids would not agree to RTOL even with a correct fix.

    The "plain" models share ``catalog_model``'s own free-parameter priors
    (``_share_free_priors``): ``sfh_dpl_age_gyr`` is a z-capped onset
    parameter, narrowed at build time against each model's OWN redshift, so
    ``plain_08``/``plain_03`` built directly at 0.8/0.3 would otherwise carry
    a DIFFERENT ceiling than ``catalog_model`` (built at the catalog's
    placeholder z, with a WIDE catalog_z_range-derived cap) -- the same
    standardized point would then unstandardize to a different physical
    age_gyr on each side, and the losses would have no reason to agree
    regardless of whether the runtime-override mechanism itself is correct.
    Sharing the prior objects isolates the comparison to the PHYSICS of the
    evaluation redshift, which is what #1316 Sec. 9.4 actually promises.
    """
    ssp = synthetic_ssp_wide()
    obs = Observation(photometry=Photometry.from_names(BANDS), line_fluxes=line_data())

    wp_catalog = WavePrecomp(catalog_z_range=(0.01, 1.5), n_z=50)
    catalog_model = _build_model(ssp, obs, 0.1, wp_catalog)
    plain_08 = _build_model(ssp, obs, 0.8, WavePrecomp())
    plain_03 = _build_model(ssp, obs, 0.3, WavePrecomp())

    phot, phot_err = _mock_photometry(plain_08, PARAMS)

    plain_08 = _share_free_priors(catalog_model.spec, plain_08)
    plain_03 = _share_free_priors(catalog_model.spec, plain_03)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        f_catalog = Fitter(
            catalog_model,
            data=phot,
            noise=phot_err,
            data_type="photometry",
            approx=wp_catalog,
            params_override={"redshift": 0.8},
        )
        f_plain08 = Fitter(
            plain_08, data=phot, noise=phot_err, data_type="photometry", approx=WavePrecomp()
        )
        f_plain03 = Fitter(
            plain_03, data=phot, noise=phot_err, data_type="photometry", approx=WavePrecomp()
        )

    assert "redshift" in f_catalog._data_args, (
        "catalog_z_range + params_override redshift must route through data_args (#1316)"
    )

    ctx_c = InferenceContext.from_target(f_catalog)
    ctx_08 = InferenceContext.from_target(f_plain08)
    ctx_03 = InferenceContext.from_target(f_plain03)
    p_u = ctx_c.initial_params(jax.random.PRNGKey(7))

    loss_c_at_08 = float(ctx_c.neg_log_posterior_fn(p_u, ctx_c.data_args))
    loss_plain_08 = float(ctx_08.neg_log_posterior_fn(p_u, ctx_08.data_args))
    np.testing.assert_allclose(loss_c_at_08, loss_plain_08, rtol=RTOL)

    # ONE compiled catalog loss, re-evaluated at a different data_args redshift,
    # must match a SEPARATELY built plain model at that redshift too (#1316
    # spec Sec. 9.4: distinct runtime z must not fork the compiled program).
    data_args_03 = {**ctx_c.data_args, "redshift": jnp.asarray(0.3)}
    loss_c_at_03 = float(ctx_c.neg_log_posterior_fn(p_u, data_args_03))
    loss_plain_03 = float(ctx_03.neg_log_posterior_fn(p_u, ctx_03.data_args))
    np.testing.assert_allclose(loss_c_at_03, loss_plain_03, rtol=RTOL)

    assert _relative_diff(loss_c_at_03, loss_c_at_08) > VACUITY_FLOOR, (
        "vacuity: the same compiled loss at two different runtime redshifts "
        "must give genuinely different values"
    )


# ── D: params_override redshift on a NON-catalog model (compile-time bake) ─


def test_non_catalog_params_override_redshift_matches_direct_build():
    """params_override redshift on a non-catalog model equals a build at that z.

    Without catalog_z_range the fixed-z model is promoted to a runtime-redshift
    model (#3505) and the override rides data_args; the evaluation methods must
    still see the OVERRIDDEN z, not the model's own declared Fixed value -- this is
    exactly mutant M3's target (``_get_dl_cm`` preferring a build-time distance over
    the value the call carries).
    """
    ssp = synthetic_ssp_wide()
    obs = Observation(photometry=Photometry.from_names(BANDS), line_fluxes=line_data())

    plain_01 = _build_model(ssp, obs, 0.1, WavePrecomp())
    plain_08 = _build_model(ssp, obs, 0.8, WavePrecomp())

    phot, phot_err = _mock_photometry(plain_08, PARAMS)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        f_override = Fitter(
            plain_01,
            data=phot,
            noise=phot_err,
            data_type="photometry",
            approx=WavePrecomp(),
            params_override={"redshift": 0.8},
        )
        f_direct = Fitter(
            plain_08, data=phot, noise=phot_err, data_type="photometry", approx=WavePrecomp()
        )

    assert float(f_override._data_args["redshift"]) == 0.8, (
        "a fixed-z model is promoted to a runtime-redshift model and the override "
        "rides data_args (#3505)"
    )

    ctx_o = InferenceContext.from_target(f_override)
    ctx_d = InferenceContext.from_target(f_direct)
    p_u = ctx_o.initial_params(jax.random.PRNGKey(11))

    loss_o = float(ctx_o.neg_log_posterior_fn(p_u, ctx_o.data_args))
    loss_d = float(ctx_d.neg_log_posterior_fn(p_u, ctx_d.data_args))
    np.testing.assert_allclose(loss_o, loss_d, rtol=RTOL)

    # Photometry, not just the loss: this test's loss is line-dominated, and lines
    # do not read the build-time photometry tables (fixed-z stellar LUT, IGM band
    # factors, ...), so the loss equality above was vacuous for them. The override
    # must evaluate a model built at the override redshift, so its predicted
    # photometry must equal a direct build's, and differ from the z=0.1 model's.
    phot_o = np.asarray(f_override.model.predict_photometry({**PARAMS, "redshift": 0.8}))
    phot_d = np.asarray(plain_08.predict_photometry(PARAMS))
    np.testing.assert_allclose(phot_o, phot_d, rtol=RTOL)
    assert _relative_diff(np.asarray(plain_01.predict_photometry(PARAMS)), phot_d) > VACUITY_FLOOR


# ── Mutation-targeted guards ─────────────────────────────────────────────


def test_predict_line_fluxes_dust_merge_respects_fixed_values_override():
    """M6 guard: predict_line_fluxes' dust-attenuation merge must respect fixed_values.

    Must consult fixed_values, not just the spec's own Fixed value. Exercises the
    non-``FeaturePrecomp`` (exact) merge site: ``redden=True`` with no grid
    attached, so ``full_params`` is built solely by that site.
    """
    ssp = synthetic_ssp_wide()
    obs = Observation(photometry=Photometry.from_names(BANDS), line_fluxes=line_data())

    model = _build_model_fixed_dust(ssp, obs, 0.1, WavePrecomp(), tau_bc=1.0)

    baseline = np.asarray(model.predict_line_fluxes(SFH_PARAMS))
    overridden = np.asarray(
        model.predict_line_fluxes(
            SFH_PARAMS, fixed_values=_full_fixed_values(model, dust_tau_bc=2.5)
        )
    )

    direct_model = _build_model_fixed_dust(ssp, obs, 0.1, WavePrecomp(), tau_bc=2.5)
    direct = np.asarray(direct_model.predict_line_fluxes(SFH_PARAMS))

    np.testing.assert_allclose(overridden, direct, rtol=RTOL)
    assert _relative_diff(overridden, baseline) > VACUITY_FLOOR, (
        "vacuity: overriding dust_tau_bc via fixed_values did not change the predicted line fluxes"
    )


def test_predict_line_fluxes_grid_branch_dust_merge_respects_fixed_values_override():
    """M6 sibling: the SAME check on the ``FeaturePrecomp`` grid-branch site.

    ``predict_line_fluxes`` has TWO dust/nebular ``merge_fixed_params`` ->
    ``_evaluation_params`` sites: this one (``grid is not None``, feeding both
    the DIG mix and its reused redden screen) and the exact-path fallback the
    sibling test above exercises. A ``fixed_values``-blind mutation at THIS
    site is invisible to every test that calls ``predict_line_fluxes`` with
    ``fixed_values=None`` (identical execution, not merely unmeasured, since
    ``_evaluation_params(p, None) == merge_fixed_params(self.spec, p)``
    exactly) -- which is every other test in this file, including test A.
    """
    ssp = synthetic_ssp_wide()
    obs = Observation(photometry=Photometry.from_names(BANDS), line_fluxes=line_data())

    approx = (WavePrecomp(), FeaturePrecomp(n_grid=4))
    model = _build_model_fixed_dust(ssp, obs, 0.1, approx, tau_bc=1.0)

    baseline = np.asarray(model.predict_line_fluxes(SFH_PARAMS))
    overridden = np.asarray(
        model.predict_line_fluxes(
            SFH_PARAMS, fixed_values=_full_fixed_values(model, dust_tau_bc=2.5)
        )
    )

    direct_model = _build_model_fixed_dust(ssp, obs, 0.1, approx, tau_bc=2.5)
    direct = np.asarray(direct_model.predict_line_fluxes(SFH_PARAMS))

    np.testing.assert_allclose(overridden, direct, rtol=RTOL)
    assert _relative_diff(overridden, baseline) > VACUITY_FLOOR, (
        "vacuity: overriding dust_tau_bc via fixed_values did not change the "
        "predicted line fluxes on the grid branch"
    )


def test_compute_log_nion_respects_fixed_values_redshift_override():
    """Guard for the grid branch's no-state ``_compute_log_nion`` fallback.

    Not one of the four lettered scenarios above (A-D deliberately avoid
    FeaturePrecomp for an exact rtol=1e-6 cross-build comparison, see test C's
    docstring), but ``_compute_log_nion`` shares the exact same
    ``merge_fixed_params`` -> ``_evaluation_params`` bug/fix as
    ``predict_line_fluxes``'s own merges, and reaching it needs a
    FeaturePrecomp-attached model called with ``state=None`` -- the ``fast_lines
    and not needs_state`` case in ``loss_functions._build_prediction``. Compares
    it against the SAME model's ``predict_state``-published ``log_nion`` at the
    SAME overridden redshift (both single-source the identical stellar Q_H
    computation, so this is grid-approximation-free unlike a cross-build
    comparison).
    """
    ssp = young_ionizing_only(synthetic_ssp_wide())
    obs = Observation(photometry=Photometry.from_names(BANDS), line_fluxes=line_data())
    model = _build_model(
        ssp,
        obs,
        0.1,
        (WavePrecomp(catalog_z_range=(0.01, 1.5), n_z=50), FeaturePrecomp(n_grid=4)),
        neb=_GUTKIN_NEB,
    )

    # log_nion is dominated by the youngest SSP age bin's weight, and #2521's
    # mass-conserving truncation pins the TOTAL mass to 10**log_total_mass
    # regardless of z: masking the SFH to [0, age(z)] and renormalizing
    # within that support preserves each surviving bin's weight RELATIVE to
    # every other survivor (a uniform rescale), so log_nion is far less
    # sensitive to where the old tail gets cut than it was pre-truncation --
    # the age-of-universe SFH cutoff still measurably moves it, but only
    # through how much of the declining age-weight distribution's UNCUT mass
    # sat beyond the cut, not through the removed mass itself (already
    # absorbed by the pinned total). A steep, front-loaded DPL (beta >> alpha,
    # short tau, age_gyr near the age of the universe) concentrates unrenormalized
    # mass at the OLDEST lookback times, so an aggressive age(z) cut removes
    # the largest fraction of it, and a high override redshift maximizes that
    # cut -- measured 0.107 dex apart between z=0.1 (age_at_z ~ 12.4 Gyr, no
    # clip) and z=15 (age_at_z ~ 0.27 Gyr), comfortably above VACUITY_FLOOR
    # once expressed as this test's relative difference of two ~73-dex
    # log_nion values (0.107 / 73 ~ 1.5e-3). The shared PARAMS' age_gyr=0.5
    # measures bit-identical Q_H at both redshifts (all its star formation
    # sits at lookback << either age_at_z), which is why it is not used for
    # this check.
    params = {
        **PARAMS,
        "sfh_dpl_age_gyr": 13.7,
        "sfh_dpl_tau_gyr": 0.5,
        "sfh_dpl_alpha": 1.0,
        "sfh_dpl_beta": 30.0,
    }

    fixed_at_15 = _full_fixed_values(model, redshift=15.0)
    log_nion_helper = np.asarray(model._compute_log_nion(params, fixed_values=fixed_at_15))
    with warnings.catch_warnings():
        # SFHBeforeBigBangWarning: this SFH deliberately forms most of its
        # mass before the Big Bang at the override redshift (see comment
        # above) so the orchestrator's own age-of-universe guard (distinct
        # from, and downstream of, the `_compute_log_nion` fix under test)
        # fires here; not the subject of this test.
        warnings.simplefilter("ignore")
        state_15 = model.predict_state(params, fixed_values=fixed_at_15)
    log_nion_from_state = np.asarray(state_15.derived["log_nion"])
    if log_nion_from_state.ndim:
        log_nion_from_state = np.asarray(np.log10(np.sum(10.0**log_nion_from_state)))
    np.testing.assert_allclose(log_nion_helper, log_nion_from_state, rtol=RTOL)

    log_nion_baked = np.asarray(model._compute_log_nion(params))
    assert _relative_diff(log_nion_helper, log_nion_baked) > VACUITY_FLOOR, (
        "vacuity: overriding redshift via fixed_values did not change log_nion "
        "(the age-of-universe SFH cutoff must depend on the evaluation z)"
    )


def _index_defs():
    """Minimal spectral index definitions for testing.

    D4000 (break ratio) is sensitive to age, which is affected by the cosmic
    age at z via the SFH truncation.
    """
    return (STANDARD_INDICES["D4000"],)


def _build_bare_stellar_model(ssp, obs, z, approx):
    """Bare-stellar (no nebular) model for the ``approx=True`` index tests.

    ``_feature_fast_indices`` (``predict_spectral_indices(approx=True)``)
    contracts SED-free SFH+met weights with the dust screen only -- no
    nebular term -- so a nebular component is not needed here, and omitting
    it keeps ``FeaturePrecomp`` from also having to satisfy its (unrelated)
    per-Q_H photometry grid requirements.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return SEDModel.build(
            ssp_data=ssp,
            observation=obs,
            redshift=Fixed(z),
            sfh={"type": "dpl", "all_params": FREE},
            met={"type": "delta", "logzsol": Fixed(0.0)},
            dust_attenuation={
                "type": "two_component",
                "law": "calzetti",
                "all_params": Fixed(DEFAULT),
                "tau_bc": Uniform(0.0, 4.0),
                "tau_diff": Uniform(0.0, 3.0),
            },
            dust_emission={"type": "none"},
            approx=approx,
        )


#: A deliberately old SFH age. PARAMS' own ``sfh_dpl_age_gyr=0.5`` sits well
#: inside ``age_at_z`` at every z used below (0.1-2.0), so the SFH's
#: age-of-universe truncation (components/stellar/component.py's
#: ``_cic_parcels``) never actually engages and every index comparison built
#: on it would be vacuously equal -- the exact failure mode this file's
#: rejected draft shipped (see test_compute_log_nion_respects_fixed_values_
#: redshift_override's comment for the line-flux analog, measured 0.26 dex
#: apart there). age_at_z(2.0) ~ 3.3 Gyr, age_at_z(0.1) ~ 12.4 Gyr: 13.0 Gyr
#: is clipped hard at z=2.0 and (almost) not at all at z=0.1.
_OLD_AGE_PARAMS = {**PARAMS, "sfh_dpl_age_gyr": 13.0}


def test_predict_spectral_indices_approx_true_matches_plain_model_at_same_z():
    """predict_spectral_indices(approx=True): fixed_values override matches model built at z.

    FeaturePrecomp window-LUT path: plain_01 with fixed_values={"redshift": 2.0}
    must match plain_20 built directly at z=2.0, proving evaluation-time z override
    reaches the SFH age truncation -- paired with an UNCONDITIONAL vacuity check
    that plain_01's own NATIVE (un-overridden) indices are genuinely different,
    so the equality above cannot be satisfied merely because D4000 does not
    depend on z at these parameters.
    """
    ssp = synthetic_ssp_with_break()
    obs = Observation(photometry=Photometry.from_names(BANDS), line_fluxes=line_data())

    plain_01 = _build_bare_stellar_model(ssp, obs, 0.1, FeaturePrecomp(n_grid=4))
    plain_20 = _build_bare_stellar_model(ssp, obs, 2.0, FeaturePrecomp(n_grid=4))

    index_defs = _index_defs()
    fixed_at_20 = _full_fixed_values(plain_01, redshift=2.0)

    # plain_01 with overridden z=2.0 should match plain_20
    idx_plain01_override = np.asarray(
        plain_01.predict_spectral_indices(
            _OLD_AGE_PARAMS, index_defs, approx=True, fixed_values=fixed_at_20
        )
    )
    idx_plain20 = np.asarray(
        plain_20.predict_spectral_indices(_OLD_AGE_PARAMS, index_defs, approx=True)
    )
    np.testing.assert_allclose(idx_plain01_override, idx_plain20, rtol=RTOL)

    # Vacuity: plain_01's NATIVE (un-overridden, z=0.1) indices must genuinely
    # differ from the z=2.0 answer above, or the equality check is satisfied
    # trivially by an index this override cannot move.
    idx_plain01_native = np.asarray(
        plain_01.predict_spectral_indices(_OLD_AGE_PARAMS, index_defs, approx=True)
    )
    assert _relative_diff(idx_plain01_override, idx_plain01_native) > VACUITY_FLOOR, (
        "vacuity: overriding redshift via fixed_values did not change the "
        "approx=True spectral indices (the age-of-universe SFH cutoff must "
        "depend on the evaluation z)"
    )


def test_predict_spectral_indices_approx_true_slope_index_matches_plain_model_at_same_z():
    """``_feature_fast_indices``'s slope fallback must also honor fixed_values.

    ``approx=True`` measures break/EW indices straight from the window LUT,
    but a slope index (``uv_slope_beta``) is not a single-window functional:
    ``_feature_fast_indices`` fills it in from ONE extra exact
    ``_predict_rest_sed`` call (the ``pc.has_slope`` branch). That fallback
    call must thread the SAME evaluation-time ``fixed_values`` the window-LUT
    slots use in the same call, or a slope index silently disagrees with
    every other index in ``index_defs`` under a runtime redshift override --
    the sibling of the bug this file's D4000 tests guard, in the one branch
    D4000 (a break index) never reaches.
    """
    ssp = synthetic_ssp_with_break()
    obs = Observation(photometry=Photometry.from_names(BANDS), line_fluxes=line_data())

    plain_01 = _build_bare_stellar_model(ssp, obs, 0.1, FeaturePrecomp(n_grid=4))
    plain_20 = _build_bare_stellar_model(ssp, obs, 2.0, FeaturePrecomp(n_grid=4))

    index_defs = (STANDARD_INDICES["D4000"], STANDARD_INDICES["uv_slope_beta"])
    fixed_at_20 = _full_fixed_values(plain_01, redshift=2.0)

    idx_plain01_override = np.asarray(
        plain_01.predict_spectral_indices(
            _OLD_AGE_PARAMS, index_defs, approx=True, fixed_values=fixed_at_20
        )
    )
    idx_plain20 = np.asarray(
        plain_20.predict_spectral_indices(_OLD_AGE_PARAMS, index_defs, approx=True)
    )
    np.testing.assert_allclose(idx_plain01_override, idx_plain20, rtol=RTOL)

    idx_plain01_native = np.asarray(
        plain_01.predict_spectral_indices(_OLD_AGE_PARAMS, index_defs, approx=True)
    )
    assert _relative_diff(idx_plain01_override, idx_plain01_native) > VACUITY_FLOOR, (
        "vacuity: overriding redshift via fixed_values did not change the "
        "slope index (uv_slope_beta) under approx=True"
    )


def test_predict_spectral_indices_approx_false_matches_plain_model_at_same_z():
    """predict_spectral_indices(approx=False): fixed_values override matches model built at z.

    Exact path (no FeaturePrecomp): plain_01 with fixed_values={"redshift": 2.0}
    must match plain_20 built directly at z=2.0, with the same unconditional
    vacuity guard as the ``approx=True`` test above.

    Bare-stellar (no nebular), like the ``approx=True`` test: Cue's own
    ionizing-photon sanity check (``CueWNESSPError``) refuses
    ``synthetic_ssp_with_break()`` once its age-dependent blue suppression is
    read as baked-in nebular continuum, so this comparison -- which needs
    that fixture for a genuinely age-sensitive D4000 -- cannot carry a Cue
    nebular component the way ``_build_model`` does.
    """
    ssp = synthetic_ssp_with_break()
    obs = Observation(photometry=Photometry.from_names(BANDS))

    plain_01 = _build_bare_stellar_model(ssp, obs, 0.1, WavePrecomp())
    plain_20 = _build_bare_stellar_model(ssp, obs, 2.0, WavePrecomp())

    index_defs = _index_defs()
    fixed_at_20 = _full_fixed_values(plain_01, redshift=2.0)

    # plain_01 with overridden z=2.0 should match plain_20
    idx_plain01_override = np.asarray(
        plain_01.predict_spectral_indices(
            _OLD_AGE_PARAMS, index_defs, approx=False, fixed_values=fixed_at_20
        )
    )
    idx_plain20 = np.asarray(
        plain_20.predict_spectral_indices(_OLD_AGE_PARAMS, index_defs, approx=False)
    )
    np.testing.assert_allclose(idx_plain01_override, idx_plain20, rtol=RTOL)

    idx_plain01_native = np.asarray(
        plain_01.predict_spectral_indices(_OLD_AGE_PARAMS, index_defs, approx=False)
    )
    assert _relative_diff(idx_plain01_override, idx_plain01_native) > VACUITY_FLOOR, (
        "vacuity: overriding redshift via fixed_values did not change the "
        "approx=False spectral indices (the age-of-universe SFH cutoff must "
        "depend on the evaluation z)"
    )


def test_measure_line_fluxes_state_none_respects_fixed_values_redshift_override():
    """measure_line_fluxes' exact (state=None) branch must honor fixed_values.

    Distinct from test_measure_line_fluxes_matches_plain_model_at_same_z
    above: that test never passes an explicit ``fixed_values`` override (it
    only exercises the model's OWN spec-declared Fixed redshift resolving
    under ``catalog_z_range``). This exercises the ``fixed_values`` kwarg
    itself on the ``state is None`` branch, which computed ``dl_cm`` (the
    luminosity-distance rescale) from the OVERRIDDEN z via ``_get_redshift``
    but the rest-frame SED itself from ``_predict_rest_sed(params)`` with no
    ``fixed_values`` -- silently the model's own build-time z, disagreeing
    with the distance it was just rescaled to.
    """
    ssp = synthetic_ssp_wide()
    obs = Observation(photometry=Photometry.from_names(BANDS), line_fluxes=line_data())

    plain_01 = _build_model(ssp, obs, 0.1, WavePrecomp())
    plain_20 = _build_model(ssp, obs, 2.0, WavePrecomp())

    fixed_at_20 = _full_fixed_values(plain_01, redshift=2.0)

    mlf_plain01_override = np.asarray(
        plain_01.measure_line_fluxes(_OLD_AGE_PARAMS, fixed_values=fixed_at_20)
    )
    mlf_plain20 = np.asarray(plain_20.measure_line_fluxes(_OLD_AGE_PARAMS))
    np.testing.assert_allclose(mlf_plain01_override, mlf_plain20, rtol=RTOL)

    mlf_plain01_native = np.asarray(plain_01.measure_line_fluxes(_OLD_AGE_PARAMS))
    assert _relative_diff(mlf_plain01_override, mlf_plain01_native) > VACUITY_FLOOR, (
        "vacuity: overriding redshift via fixed_values did not change "
        "measure_line_fluxes on the state=None (exact) branch"
    )


def _standardized_old_age_point(spec):
    """The deliberately old point, standardized against ``spec``'s free priors (#2748).

    The onset is sampled as a fraction of age(z), so the old-age point is the
    oldest fraction the prior admits: its onset is then truncated by age(z) at
    every redshift the shared priors cover, which keeps the redshift comparison
    sensitive. Only the free names of ``spec`` are returned.
    """
    old_age_point = {
        **{k: v for k, v in _OLD_AGE_PARAMS.items() if k != "sfh_dpl_age_gyr"},
        "sfh_dpl_age_frac": _AGE_FRAC_PRIORS["sfh_dpl_age_frac"].bounds[1],
    }
    return {
        name: spec.get_distribution(name).standardize(jnp.asarray(float(value)))
        for name, value in old_age_point.items()
        if name in spec.free_params
    }


def test_fitter_spectral_indices_with_runtime_redshift_matches_plain_model_loss():
    """A Fitter's runtime z override reaches the spectral-index channel's loss.

    Same contract as ``test_fitter_runtime_redshift_matches_plain_model_loss``
    (loss from a ``catalog_z_range`` + ``params_override`` Fitter must match a
    plain model built directly at that redshift, at an identical standardized
    point), but for a SPECTRAL-INDEX observation rather than line fluxes --
    this is the level at which #2499's line-method fix left indices behind,
    and where the previous (rejected) draft's loss-level test used line-flux
    data instead and so could not have caught a defect confined to
    ``_build_prediction``'s ``predict_spectral_indices`` call.

    The photometry channel is given deliberately enormous noise so its own
    (real, but already covered by the sibling line-flux test) z-sensitivity
    cannot mask a defect confined to the index channel: with it silenced, the
    loss is dominated by the index chi-squared term, which is what M1 (see
    the module docstring / task table) targets.

    Bare-stellar (no nebular), same reason as the sibling ``approx=False``
    index test: ``synthetic_ssp_with_break()`` (needed for a genuinely
    age-sensitive D4000) fails Cue's ionizing-photon sanity check.

    ``plain_20``/``plain_01`` share ``catalog_model``'s own free-parameter
    priors (``_share_free_priors``) for the same reason the line-flux sibling
    test does: ``sfh_dpl_age_gyr``'s free-prior ceiling is narrowed at build
    time against each model's OWN redshift, so built directly at 2.0/0.1 it
    would carry a different cap than ``catalog_model`` (built at the
    catalog's placeholder z, with the catalog_z_range-derived cap) -- without
    sharing, the SAME standardized ``p_u`` below unstandardizes to a
    different physical age_gyr on each side and the comparison is not
    between the same thing.
    """
    ssp = synthetic_ssp_with_break()
    index_defs = _index_defs()
    idx_obs = SpectralIndexData.from_names(names=["D4000"], values=[1.3], errors=[0.05])
    obs = Observation(photometry=Photometry.from_names(BANDS), spectral_indices=idx_obs)

    wp_catalog = WavePrecomp(catalog_z_range=(0.01, 2.5), n_z=50)
    catalog_model = _build_bare_stellar_model(ssp, obs, 0.1, wp_catalog)
    plain_20 = _build_bare_stellar_model(ssp, obs, 2.0, WavePrecomp())
    plain_01 = _build_bare_stellar_model(ssp, obs, 0.1, WavePrecomp())

    phot, _ = _mock_photometry(plain_20, _OLD_AGE_PARAMS)

    plain_20 = _share_free_priors(catalog_model.spec, plain_20)
    plain_01 = _share_free_priors(catalog_model.spec, plain_01)
    # Enormous noise: silences the photometry channel's own z-sensitivity so
    # the compiled loss is dominated by the index chi-squared term.
    phot_err = 1e8 * (0.05 * np.abs(phot) + 1e-31)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        f_catalog = Fitter(
            catalog_model,
            data=phot,
            noise=phot_err,
            data_type="photometry",
            approx=wp_catalog,
            params_override={"redshift": 2.0},
        )
        f_plain20 = Fitter(
            plain_20, data=phot, noise=phot_err, data_type="photometry", approx=WavePrecomp()
        )
        f_plain01 = Fitter(
            plain_01, data=phot, noise=phot_err, data_type="photometry", approx=WavePrecomp()
        )

    assert "index_obs" in f_catalog._data_args, (
        "spectral-index channel must be wired into data_args, or this "
        "comparison never touches predict_spectral_indices at all"
    )

    ctx_c = InferenceContext.from_target(f_catalog)
    ctx_20 = InferenceContext.from_target(f_plain20)
    ctx_01 = InferenceContext.from_target(f_plain01)

    # Standardize the SAME deliberately-old-age point every model above
    # shares the free-parameter declarations for (see _OLD_AGE_PARAMS), so
    # the SFH truncation genuinely differs between the compared redshifts
    # instead of a random draw that might land on an age too young to be
    # clipped by either.
    p_u = _standardized_old_age_point(catalog_model.spec)

    loss_c_at_20 = float(ctx_c.neg_log_posterior_fn(p_u, ctx_c.data_args))
    loss_plain_20 = float(ctx_20.neg_log_posterior_fn(p_u, ctx_20.data_args))
    np.testing.assert_allclose(loss_c_at_20, loss_plain_20, rtol=RTOL)

    # ONE compiled catalog loss, re-evaluated at a different data_args
    # redshift, must match a SEPARATELY built plain model at that redshift
    # too (#1316 spec Sec. 9.4: distinct runtime z must not fork the compiled
    # program).
    data_args_01 = {**ctx_c.data_args, "redshift": jnp.asarray(0.1)}
    loss_c_at_01 = float(ctx_c.neg_log_posterior_fn(p_u, data_args_01))
    loss_plain_01 = float(ctx_01.neg_log_posterior_fn(p_u, ctx_01.data_args))
    np.testing.assert_allclose(loss_c_at_01, loss_plain_01, rtol=RTOL)

    assert _relative_diff(loss_c_at_01, loss_c_at_20) > VACUITY_FLOOR, (
        "vacuity: the same compiled loss (spectral-index channel, photometry "
        "silenced) at two different runtime redshifts must give genuinely "
        "different values, or this comparison proves nothing"
    )

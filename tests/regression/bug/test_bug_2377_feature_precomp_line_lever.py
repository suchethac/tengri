# SPDX-License-Identifier: BSD-3-Clause
r"""Cue ``FeaturePrecomp`` attachment has one lever, not two (#2377).

``FeaturePrecomp`` has two independent levers. A Cue backend's per-Q_H grid serves
photometry (disarmed by dust), while the SSP-window LUT serves line fluxes (unaffected by
dust). Four call sites in ``fitter.py`` used to check ``fast_nebular_can_engage`` in
isolation, which checks only the photometry lever. So dusty Cue fits were offered (and
auto-attached) a line LUT that measured 1.00x in compiled FLOPs — a second compiled kernel
for nothing.

**The root cause:** a Cue backend does not run the SSP-window branch of
``_resolve_feature_precomp``, so there is no ``_fast_line_measurement`` flag and no line
lever at all. The per-Q_H grid serves the photometry half, and that half is disarmed only
when the dust cannot take its nebular from the grid. Since #3267 a dusty chain with no IR
emission can take it (two-component dust with no ``dust_emission``), so a dusty Cue
line-flux fit is no longer a grid worth 0 compiled FLOPs. Measured on this file's
fixture (3 bands and 3 line fluxes, gradient FLOPs of the fit objective, float64):

==========================  ====================  ====================  ========
model                       ``WavePrecomp``       ``+FeaturePrecomp``   ratio
==========================  ====================  ====================  ========
dust-free                   54,103,816            2,241,922             **24.13x**
two-component, no IR        61,318,708            12,859,558            **4.77x**
==========================  ====================  ====================  ========

The explicit pair is what the grid buys. Since #4396 ``auto`` attaches the
``(WavePrecomp, FeaturePrecomp)`` pair to a dusty per-age Cue photometry-plus-lines fit,
asked of the clone (``_line_fit_grid_engages``); the two-component, no-IR row now measures
its 4.77x under auto too (``test_auto_attaches_the_table_on_a_dusty_cue_line_fit``). The
control is a two-component screen with a free ``Rv``: the grid cannot engage there, and
the two objectives must cost the same to the digit. Other Cue modes
(``ionizing_combine="composite"``), spectroscopy and joint fits keep the raw answer.

Before #3267 the two-component row measured 1.00x (58,497,272 both arms), and the grid's
build cost (7.2 s ``enable_fast_nebular``, an in-process re-trace) bought nothing. That
was the grid disarmed by dust, not the line channel.

This is not a regression to undo. Pre-#2377 a dusty Cue line-flux fit paid:

- 7.2 s for the ``enable_fast_nebular`` grid build.
- A changed ``compile_signature()`` despite no compiled-graph benefit.
- Silently zero gradient FLOPs improvement.

The guard ``feature_lut_serves_line_channel`` asks "does the SSP-window-LUT branch
run?" (true only when the backend is not Q_H-linear). On Cue it returns False, so the
line lever does not exist. Callers must ask ``fast_nebular_can_engage`` to decide
photometry-only leverage.
"""

from __future__ import annotations

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri import (
    DEFAULT,
    FeaturePrecomp,
    Fitter,
    Fixed,
    Observation,
    Photometry,
    SEDModel,
    Uniform,
    WavePrecomp,
)
from tengri.inference.fitter import _resolve_batch_fit_approx
from tengri.observation.line_flux_data import LineFluxData
from tengri.profiling import compiled_flops

pytestmark = pytest.mark.regression_bug

_LINES = ("Halpha", "Hbeta", "OIII_5007")
_WAVES = jnp.array([6564.61, 4862.71, 5008.24])


def _model(
    ssp,
    obs,
    approx,
    *,
    dust_attenuation: bool,
    free_curve: bool = False,
    ionizing_combine: str = "per_age",
):
    """Build a Cue SED model with optional dust.

    ``free_curve=True`` frees the R_V of the two-component curve: dust without a stellar
    energy-balance LUT, so the per-Q_H grid cannot take its nebular and stays disarmed
    (the control arm of the compiled-graph test).
    ``ionizing_combine`` selects the Cue ionizing-combining mode passed in the neb
    dict (``"per_age"`` is the default; ``"composite"`` is not per-age).
    """
    dust_block = (
        {
            "type": "two_component",
            "law": "calzetti",
            "all_params": Fixed(DEFAULT),
            "tau_diff": Uniform(0.0, 1.5),
            "tau_bc": 0.0,
        }
        if dust_attenuation
        else {"type": "none"}
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if free_curve:
            dust_block = {**dust_block, "law": "cardelli", "Rv": Uniform(2.0, 5.0)}
        return SEDModel.build(
            ssp_data=ssp,
            observation=obs,
            sfh={
                "type": "delayed",
                "all_params": Fixed(DEFAULT),
                "log_total_mass": Uniform(9.0, 11.0),
                "tau_gyr": 1.0,
                "age_gyr": 5.0,
            },
            dust_attenuation=dust_block,
            neb={
                "type": "cue",
                "all_params": Fixed(DEFAULT),
                "ionizing_combine": ionizing_combine,
            },
            redshift=Fixed(0.1),
            approx=approx,
        )


def _line_flux_setup(ssp, *, dust_attenuation: bool):
    """A photometry + 3-line-flux observation with data at truth."""
    obs = Observation(photometry=Photometry.from_names(["sdss_g", "sdss_r", "sdss_i"]))
    base = _model(ssp, obs, WavePrecomp(), dust_attenuation=dust_attenuation)
    truth = base.spec.sample(jax.random.PRNGKey(0))
    phot = np.asarray(base.predict_photometry(truth))
    lf = np.asarray(base.measure_line_fluxes(truth, approx=False))[:3]
    obs = Observation(
        photometry=obs.photometry,
        line_fluxes=LineFluxData(
            names=_LINES,
            fluxes=jnp.asarray(lf),
            errors=jnp.asarray(np.abs(lf) * 0.05 + 1e-30),
            wavelengths=_WAVES,
        ),
    )
    return obs, phot


@pytest.fixture(scope="module")
def dusty_setup(ssp_data_fsps):
    """The dusty no-IR line-flux observation, shared by every dusty case in this file."""
    obs, phot = _line_flux_setup(ssp_data_fsps, dust_attenuation=True)
    return ssp_data_fsps, obs, phot


def _fitter(model, phot, **kw):
    """Construct a Fitter, suppressing warnings."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return Fitter(
            model,
            data=phot,
            noise=0.05 * np.abs(phot) + 1e-31,
            data_type="photometry",
            **kw,
        )


def _objective_flops(fitter) -> int:
    """Gradient FLOPs of the real fit objective, not of ``predict_photometry``."""
    from tengri.inference.context import InferenceContext

    ctx = InferenceContext.from_target(fitter)
    nlp, args = ctx.neg_log_posterior_fn, ctx.data_args
    p0 = ctx.initial_params(jax.random.PRNGKey(1))
    return int(compiled_flops(jax.grad(lambda p: nlp(p, args)), p0))


def _photometry_flops(fitter) -> int:
    """Gradient FLOPs of the photometry-only objective (sum of predicted photometry)."""
    model = fitter.model
    p0 = model.spec.sample(jax.random.PRNGKey(1))
    grad = jax.grad(lambda p: jnp.sum(model.predict_photometry(p)))
    return int(compiled_flops(grad, p0))


def _arm(ssp, obs, phot, policy, *, dust_attenuation: bool, free_curve: bool = False, flops=None):
    """One benchmark arm, set at the surface it is measured on.

    The ``approx=`` that governs a FIT is the fit-time one: ``Fitter`` defaults to
    ``"auto"`` and re-resolves whatever the model was built with, so two models
    differing only in their BUILD-time ``approx=`` are one configuration wearing two
    labels. That is the defect this file's sibling PR fixed in notebook 10, and it
    reappeared in the first draft of this file -- every arm read 1.00x because every
    arm was the same graph.

    Returns ``(flops, feature_precomp_resolved, fits_lines)`` so a caller can prove
    the arms differ before it compares their cost.
    """
    model = _model(ssp, obs, None, dust_attenuation=dust_attenuation, free_curve=free_curve)
    fitter = _fitter(model, phot, approx=policy)
    state = getattr(fitter.model, "approx", None)
    measure = _objective_flops if flops is None else flops
    return (
        measure(fitter),
        bool(state is not None and getattr(state, "feature_precomp", False)),
        "line_flux_waves" in fitter._data_args,
    )


def test_setup_the_control_is_really_dust_free(dusty_setup):
    """Guard the guard: if both arms carry dust, every ratio below is meaningless."""
    from tengri.forward.sed_model import _nebular_continuum_consumers

    ssp_data_fsps, obs, _ = dusty_setup
    dusty = _model(ssp_data_fsps, obs, None, dust_attenuation=True)
    clean = _model(ssp_data_fsps, obs, None, dust_attenuation=False)

    dusty_consumers = _nebular_continuum_consumers(dusty._build_component_chain())
    clean_consumers = _nebular_continuum_consumers(clean._build_component_chain())

    assert dusty_consumers, "the dusty arm has no sed_nebular consumer — it is not dusty"
    assert not clean_consumers, (
        f"the control still consumes sed_nebular ({[type(c).__name__ for c in clean_consumers]}), "
        "so it is not a control. Omitting dust= builds a dust component; pass "
        "dust={'type': 'none'}."
    )


def test_feature_precomp_still_pays_on_a_dust_free_cue_line_fit(ssp_data_fsps):
    """The lever must still work where it is legitimately available.

    Asserted before the dusty cases, so a fix that disabled the LUT everywhere
    cannot pass this file.
    """
    obs, phot = _line_flux_setup(ssp_data_fsps, dust_attenuation=False)

    wave, wave_feat, wave_lines = _arm(
        ssp_data_fsps, obs, phot, WavePrecomp(), dust_attenuation=False
    )
    pair, pair_feat, pair_lines = _arm(
        ssp_data_fsps, obs, phot, (WavePrecomp(), FeaturePrecomp()), dust_attenuation=False
    )

    # Prove the arms are two configurations before comparing their cost. Without
    # this, an equal-FLOPs reading is uninterpretable: it is what a benchmark
    # measuring one configuration twice looks like.
    assert wave_lines and pair_lines, "the line-flux channel never reached the objective"
    assert not wave_feat, "the WavePrecomp arm resolved WITH FeaturePrecomp"
    assert pair_feat, "the pair arm resolved WITHOUT FeaturePrecomp"

    # The dust-free Cue model: per-Q_H grid engages in photometry, and the line
    # fluxes benefit from the faster state. Measured 17.15x on the real SSP.
    assert pair < wave / 5.0, (
        f"FeaturePrecomp buys only {wave / pair:.2f}x on a dust-free Cue line-flux "
        f"fit ({wave:,} -> {pair:,} gradient FLOPs of the objective). Measured at "
        "17.15x when #2377 landed; the refusal added there is conditioned on dust, "
        "so if this collapses the predicate has over-reached."
    )
    print(f"Dust-free Cue line-flux fit: {wave:,} -> {pair:,} FLOPs ({wave / pair:.2f}x speedup)")


def _feature_attached(model) -> bool:
    """The one read of "FeaturePrecomp is attached": ``model.approx.feature_precomp``."""
    state = getattr(model, "approx", None)
    return bool(state is not None and getattr(state, "feature_precomp", False))


@pytest.mark.parametrize(
    "build_approx", [None, WavePrecomp()], ids=["build-None", "build-WavePrecomp"]
)
def test_auto_attaches_the_table_on_a_dusty_cue_line_fit(dusty_setup, build_approx):
    """``auto`` attaches ``(WavePrecomp, FeaturePrecomp)`` to a dusty per-age Cue line-flux fit.

    Pinned on both build paths: ``build_approx=None`` followed by the fitter's default
    ``approx="auto"``, and an explicit build-time ``WavePrecomp()``. #4396 closes the
    former known gap (#3267) for dusty per-age Cue photometry-plus-lines fits.
    """
    ssp_data_fsps, obs, phot = dusty_setup

    resolved = _fitter(_model(ssp_data_fsps, obs, build_approx, dust_attenuation=True), phot).model

    assert _feature_attached(resolved), (
        f"auto did not attach FeaturePrecomp to a dusty per-age Cue line-flux fit "
        f"(build_approx={build_approx!r}); the line table is not served"
    )


def test_positive_control_the_attached_read_can_be_true(ssp_data_fsps, dusty_setup):
    """The read used above must be able to report True, or the refusal pins prove nothing.

    Two cases read through the same ``_feature_attached``: a dust-free Cue line-flux fit
    under ``auto`` (attaches, measured 24x), and an explicitly built dusty pair (attaches
    by construction). If either reads False, the refusal assertions are vacuous.
    """
    obs_clean, phot_clean = _line_flux_setup(ssp_data_fsps, dust_attenuation=False)
    clean_auto = _fitter(
        _model(ssp_data_fsps, obs_clean, WavePrecomp(), dust_attenuation=False), phot_clean
    ).model
    assert _feature_attached(clean_auto), (
        "positive control failed: auto did not attach FeaturePrecomp to a dust-free Cue "
        "line-flux fit, so _feature_attached cannot be trusted to read True"
    )

    _ssp, obs, _phot = dusty_setup
    dusty_pair = _model(
        ssp_data_fsps, obs, (WavePrecomp(), FeaturePrecomp()), dust_attenuation=True
    )
    assert _feature_attached(dusty_pair), (
        "positive control failed: an explicitly built pair does not read as attached"
    )


def test_the_grid_pays_on_dusty_no_ir_cue_and_equality_holds_where_disarmed(dusty_setup):
    """The ENGAGEMENT half, measured on the objective (not the photometry alone).

    Dusty no-IR two-component Cue: the explicit pair pays in gradient FLOPs of the fit
    objective. Control: a free R_V, on the photometry-only objective. The
    control is scoped to photometry because dust disarms only the photometry half of
    FeaturePrecomp, and a free curve still serves the line channel, so the full objective
    legitimately differs there.
    """
    ssp_data_fsps, obs, phot = dusty_setup

    # Force the grid explicitly and check it measures 1.00x. Both arms are set at
    # the FIT surface, and the resolutions are asserted to differ, so the equality
    # below is a statement about the compiled graph rather than about the harness.
    explicit, explicit_feat, explicit_lines = _arm(
        ssp_data_fsps, obs, phot, (WavePrecomp(), FeaturePrecomp()), dust_attenuation=True
    )
    auto, auto_feat, auto_lines = _arm(
        ssp_data_fsps, obs, phot, WavePrecomp(), dust_attenuation=True
    )

    assert explicit_lines and auto_lines, "the line-flux channel never reached the objective"
    assert explicit_feat, "the explicit arm resolved WITHOUT FeaturePrecomp"
    assert not auto_feat, "the WavePrecomp arm resolved WITH FeaturePrecomp"

    assert explicit * 4 <= auto, (
        f"explicit FeaturePrecomp on a dusty no-IR Cue line-flux fit buys only "
        f"{auto / explicit:.2f}x ({auto:,} -> {explicit:,} gradient FLOPs of the "
        "objective); measured 4.77x under #3267. If the grid no longer serves this "
        "photometry, revisit the top-up predicate (#2377)."
    )
    print(f"Dusty no-IR Cue line-flux fit: {auto:,} -> {explicit:,} FLOPs")

    # Control: a free curve (no stellar LUT) disarms the grid, so the pair and the
    # build-time WavePrecomp must compile to the same objective.
    fc_wave, fc_feat_w, fc_lines_w = _arm(
        ssp_data_fsps,
        obs,
        phot,
        WavePrecomp(),
        dust_attenuation=True,
        free_curve=True,
        flops=_photometry_flops,
    )
    fc_pair, fc_feat_p, fc_lines_p = _arm(
        ssp_data_fsps,
        obs,
        phot,
        (WavePrecomp(), FeaturePrecomp()),
        dust_attenuation=True,
        free_curve=True,
        flops=_photometry_flops,
    )
    assert fc_lines_w and fc_lines_p, "the line-flux channel never reached the objective"
    assert fc_feat_p and not fc_feat_w, "the free-curve arms did not resolve as two configurations"
    assert fc_pair == fc_wave, (
        f"with a free curve (photometry grid disarmed) FeaturePrecomp changed the photometry "
        f"objective's gradient FLOPs: {fc_wave:,} vs {fc_pair:,}. The photometry half "
        "engaged where it cannot serve (#3267)."
    )


def test_the_batch_surface_attaches_it_too(dusty_setup):
    """The batch surface reaches the same verdict as the single-galaxy resolver: attached."""
    ssp_data_fsps, obs, _phot = dusty_setup
    model = _model(ssp_data_fsps, obs, None, dust_attenuation=True)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        batch = _resolve_batch_fit_approx(model, "auto", "photometry")

    state = getattr(batch, "approx", None)
    attached = state is not None and getattr(state, "feature_precomp", False)
    assert attached, (
        "the batch resolver did not attach FeaturePrecomp to a dusty Cue model, "
        "where the single-galaxy resolver attaches it. The two surfaces must agree "
        "on the same model (#4396)."
    )


def test_auto_still_refuses_where_the_table_cannot_serve(dusty_setup):
    """A free curve shape (no stellar energy-balance LUT) still keeps the auto pair off.

    ``_line_fit_grid_engages`` declines a free R_V before any clone is built,
    so the fit stays on the exact line path, exactly as before #4396.
    """
    ssp_data_fsps, obs, phot = dusty_setup

    resolved = _fitter(
        _model(ssp_data_fsps, obs, None, dust_attenuation=True, free_curve=True), phot
    ).model

    assert not _feature_attached(resolved), (
        "auto attached FeaturePrecomp to a free-curve-shape Cue line-flux "
        "fit, where the per-Q_H grid cannot serve the photometry and the table "
        "cannot pay"
    )


def test_auto_leaves_composite_cue_line_fits_alone(dusty_setup):
    """Only per-age Cue (the default ionizing_combine) gets the auto pair.

    ``ionizing_combine='composite'`` is not per-age (``_is_per_age_cue`` reads
    False), so ``_line_fit_grid_engages`` declines before any clone is built and
    the fit stays as the caller built it.
    """
    ssp_data_fsps, obs, phot = dusty_setup

    resolved = _fitter(
        _model(
            ssp_data_fsps,
            obs,
            None,
            dust_attenuation=True,
            ionizing_combine="composite",
        ),
        phot,
    ).model

    assert not _feature_attached(resolved), (
        "auto attached FeaturePrecomp to a composite-mode Cue line-flux fit, "
        "whose line and band errors the per-age table was never measured for"
    )


def test_an_explicit_choice_builds_no_table(dusty_setup):
    """``approx=None`` and an explicit ``WavePrecomp()`` stay exactly as asked.

    Both must leave the model on the path the caller chose: no ``FeaturePrecomp``,
    no clone attempt, and none of the "without FeaturePrecomp" advice, which
    would name a remedy the caller deliberately did not take.
    """
    ssp_data_fsps, obs, phot = dusty_setup
    import tengri.inference.fitter as fitter_module

    for approx in (None, WavePrecomp()):
        model = _model(ssp_data_fsps, obs, None, dust_attenuation=True)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            # Any clone attempt under an explicit approx goes through this probe;
            # raising here proves the resolver never asked for one.
            monkey_clone = pytest.MonkeyPatch()
            monkey_clone.setattr(fitter_module, "_grid_engages_on_clone", _raise_clone_probe)
            try:
                fitter = Fitter(
                    model,
                    data=phot,
                    noise=0.05 * np.abs(phot) + 1e-31,
                    data_type="photometry",
                    approx=approx,
                )
            finally:
                monkey_clone.undo()
        lut_advice = [
            wi
            for wi in w
            if issubclass(wi.category, UserWarning) and "without FeaturePrecomp" in str(wi.message)
        ]
        assert not lut_advice, (
            f"approx={approx!r} warned 'without FeaturePrecomp' on a dusty Cue "
            f"line-flux fit: {[str(wi.message) for wi in lut_advice]}"
        )
        assert not _feature_attached(fitter.model), (
            f"approx={approx!r} attached FeaturePrecomp to a dusty Cue line-flux "
            "fit; an explicit choice must build no table"
        )


def _raise_clone_probe(model, configs):
    """Stand-in for ``_grid_engages_on_clone`` that fails if the resolver probes a clone."""
    raise AssertionError(
        f"the resolver probed a clone with configs={configs!r} under an explicit "
        "approx: an explicit choice must never attempt the FeaturePrecomp top-up"
    )


def test_a_configured_wave_table_survives_the_top_up(dusty_setup, monkeypatch):
    """The top-up adds the line table beside the built ``WavePrecomp``, settings included.

    The probe asks about those same settings: any other would build a second table.
    """
    import tengri.inference.fitter as fitter_module

    ssp_data_fsps, obs, phot = dusty_setup
    probed = []
    engages = fitter_module._grid_engages_on_clone
    monkeypatch.setattr(
        fitter_module,
        "_grid_engages_on_clone",
        lambda model, configs: probed.append(configs) or engages(model, configs),
    )

    built = _model(ssp_data_fsps, obs, WavePrecomp(n_subbands=10), dust_attenuation=True)
    resolved = _fitter(built, phot).model

    assert probed
    assert all(configs == resolved.approx_configs for configs in probed)

    assert _feature_attached(resolved)
    wave = [cfg for cfg in resolved.approx_configs if isinstance(cfg, WavePrecomp)]
    assert [cfg.n_subbands for cfg in wave] == [10]


def test_a_configured_redshift_range_keeps_exact_lines(dusty_setup):
    """``catalog_z_range`` makes redshift vary, which the table refuses: the fit falls back."""
    ssp_data_fsps, obs, phot = dusty_setup

    built = _model(
        ssp_data_fsps, obs, WavePrecomp(catalog_z_range=(0.05, 0.2)), dust_attenuation=True
    )
    with pytest.warns(UserWarning, match="redshift"):
        resolved = _fitter(built, phot).model

    assert not _feature_attached(resolved)
    wave = [cfg for cfg in resolved.approx_configs if isinstance(cfg, WavePrecomp)]
    assert [cfg.catalog_z_range for cfg in wave] == [(0.05, 0.2)]

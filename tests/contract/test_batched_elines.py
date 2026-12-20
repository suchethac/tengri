# SPDX-License-Identifier: BSD-3-Clause
"""Emission lines on the batched spectroscopic path with ``eline_mode="fitted"``.

The batched likelihood must score the same model as the per-galaxy
``ELineFittedLikelihood``: the line design matrix is added to the calibrated
continuum with one amplitude per independent line. These tests pin that
parity, the mask and padding behavior, the one-compile-per-spec property, the
refusals, and the amplitude latents of the MAP fit.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri import DEFAULT, Fixed, LineTreatment, Observation, SEDModel, Spectroscopy, Uniform
from tengri.forward.batched_spectrum import (
    check_template_model,
    make_batched_predict,
    require_model_spec,
)
from tengri.inference.batched_spectro import (
    batched_log_likelihood,
    fit_spectra_map_vmap,
)
from tengri.inference.likelihoods.marginalized import ELineFittedLikelihood
from tengri.observation.banded import gaussian_resolution_bands
from tengri.observation.batched import GalaxySpectrum, build_spectro_batches
from tengri.observation.eline_marginalization import (
    apply_doublet_constraints,
    eline_amplitude_names,
)
from tengri.observation.line_list import LineList

pytestmark = pytest.mark.contract

_LINES = ["Hbeta", "OIII_4959", "OIII_5007", "Halpha"]
_R = 300.0  # FWHM = lambda/R is 17.8 A at Hbeta (z=0.1): 3.2 px on the 600-pixel grid
# The model renders lines on its 100-node rest grid (70 A, 4200 km/s at [OIII]). The centroid-exact
# renderer (#3694) cannot show a width below that spacing (the old cell-edge split smeared 120 km/s
# over two cells), so the width-wiring test pins 3000 km/s (0.26 of peak away from a delta).
_WIDE_SIGMA_KMS = 3000.0
_SIGMA_KMS = 120.0  # pinned on the template through Parameters.with_fixed_value
_PRIOR_SIGMA = 1.0e-15  # eline_prior_sigma [F_nu]; the synthetic continuum median is 1.3e-15
# Line amplitudes are F_nu times Angstrom: the design columns are unit-area Gaussians.
_AMPS = {"eline_amp_Hbeta": 3.0e-16, "eline_amp_OIII_5007": 5.0e-16, "eline_amp_Halpha": 8.0e-16}


def _grid(n_pix: int, lo: float, hi: float) -> np.ndarray:
    return np.linspace(lo, hi, n_pix)


def _wing_floor(reference) -> float:
    """Absolute floor for a line-design comparison: 1e-12 of the reference's peak.

    The batch and the per-galaxy model apply the kernel on lattices of different length
    (#3500), so far from a line one holds an exact zero and the other FFT round-off of
    about 1e-19. Measured agreement: 9e-14 of each column's peak.
    """
    return 1e-12 * float(np.max(np.abs(np.asarray(reference))))


def _template(
    ssp,
    wave,
    *,
    eline_mode="fitted",
    kinematics=None,
    lines=_LINES,
    banded=False,
    prior=None,
    redshift=None,
    prior_type="flat",
    build_extra=None,
):
    """Template with lines; the stellar mass is the only physical latent.

    The redshift is free on ``Uniform(0, 0.5)`` unless ``redshift`` names a prior or a
    ``Fixed`` value.

    ``banded`` swaps the Gaussian line-spread function for a banded resolution matrix
    (padding-exact) and keeps ``resolution=_R`` as the scalar the line profile uses.
    """
    extra = (
        {"resolution_matrix": gaussian_resolution_bands(jnp.asarray(wave), _R, 21)}
        if banded
        else {}
    )
    spectroscopy = Spectroscopy(
        wave_obs=jnp.asarray(wave), resolution=_R, resample="conserving", **extra
    )
    model = SEDModel.build(
        ssp_data=ssp,
        observation=Observation(
            spectroscopy=spectroscopy,
            line_treatment=LineTreatment(
                mode=eline_mode,
                catalog=LineList.from_names(list(lines)),
                prior_sigma=_PRIOR_SIGMA if prior is None else prior,
                prior_type=prior_type,
                kinematics=kinematics,
            ),
        ),
        sfh={
            "type": "dpl",
            "all_params": Fixed(DEFAULT),
            "sfh_dpl_log_total_mass": Uniform(8.0, 12.0),
        },
        neb={"type": "none"},
        redshift=Uniform(0.0, 0.5) if redshift is None else redshift,
        **(build_extra or {}),
    )
    return model if eline_mode == "off" else _with_width(model, _SIGMA_KMS)


def _with_width(model, sigma_kms):
    """Pin ``eline_sigma_kms`` at ``sigma_kms`` with the rebuild ``with_fixed_redshift`` uses."""
    spec = model.spec.with_fixed_value("eline_sigma_kms", float(sigma_kms))
    return SEDModel(spec, model.ssp_data, observation=model.observation)


def _galaxy(wave, z, flux, ivar, resolution=_R):
    return GalaxySpectrum(wave=wave, flux=flux, ivar=ivar, z=z, resolution=resolution)


def _stack(params: dict, batch: int) -> dict:
    return {k: jnp.broadcast_to(jnp.asarray(v), (batch,)) for k, v in params.items()}


def _stellar_params(model, mass: float = 10.0) -> dict:
    return {"sfh_dpl_log_total_mass": mass}


def _line_design(model, wave, z, sigma_kms=_SIGMA_KMS):
    """Doublet-constrained design matrix of the template's catalog, as the model projects it."""
    catalog = model.observation.line_treatment.effective_catalog
    n_lines = len(catalog.wavelengths)
    full = {**dict(model.spec.get_fixed_values()), "redshift": z}
    G = model.line_design(
        {},
        jnp.asarray(catalog.wavelengths),
        jnp.full(n_lines, sigma_kms),
        jnp.zeros(n_lines),
        fixed_values=full,
    )
    return apply_doublet_constraints(G, catalog.build_constraint_matrix())


def _amp_vector(names):
    return jnp.asarray([_AMPS[nm] for nm in names])


def test_eline_amplitude_names_skip_doublet_secondaries():
    """One amplitude name per line that is not a doublet secondary, in catalog order."""
    catalog = LineList.from_names(_LINES)
    names = eline_amplitude_names(catalog)
    secondary = {dc.secondary_idx for dc in catalog.doublets}
    expected = [f"eline_amp_{nm}" for i, nm in enumerate(catalog.names) if i not in secondary]
    assert names == expected
    assert len(names) == catalog.n_lines - len(secondary)
    assert all(nm.startswith("eline_amp_") for nm in names)


def test_batched_spectrum_is_continuum_plus_line_model(synthetic_ssp):
    """Parity (a): spec_fnu equals the per-galaxy continuum plus G_eff @ amplitudes."""
    wave = _grid(160, 4000.0, 7500.0)
    z = 0.1
    template = _template(synthetic_ssp, wave)
    names = eline_amplitude_names(template.observation.line_treatment.effective_catalog)
    n = wave.size
    flux = np.zeros(n) + 1.0
    ivar = np.ones(n)
    spec, batch, _ = build_spectro_batches([_galaxy(wave, z, flux, ivar)], model=template)[0]
    params = {**_stellar_params(template), **_AMPS}
    out = make_batched_predict(template, spec)(_stack(params, 1), batch)
    got = np.asarray(out["spec_fnu"])[0]

    stellar = {k: v for k, v in params.items() if not k.startswith("eline_amp_")}
    continuum = np.asarray(template.predict_spectrum({**stellar, "redshift": z}))
    ref = continuum + np.asarray(_line_design(template, wave, z) @ _amp_vector(names))
    np.testing.assert_allclose(got, ref, rtol=1e-10)


def test_batched_loglik_and_gradient_match_eline_fitted_likelihood(synthetic_ssp):
    """Parity (a): log-likelihood equals ELineFittedLikelihood; gradient is finite and nonzero."""
    wave = _grid(160, 4000.0, 7500.0)  # Halpha at z=0.1 sits near 7220 A: keep it on the grid
    z = 0.1
    template = _template(synthetic_ssp, wave)
    names = eline_amplitude_names(template.observation.line_treatment.effective_catalog)
    rng = np.random.default_rng(0)
    flux = rng.normal(0.0, 0.05, wave.size)
    ivar = np.full(wave.size, 1.0 / 0.05**2)
    spec, batch, _ = build_spectro_batches([_galaxy(wave, z, flux, ivar)], model=template)[0]
    loglik = batched_log_likelihood(template, spec)
    params = {**_stellar_params(template), **_AMPS}
    obs = batch.galaxy(0)
    got = float(loglik(params, obs))

    stellar = {k: v for k, v in params.items() if not k.startswith("eline_amp_")}
    m_single = template.predict_spectrum({**stellar, "redshift": z})
    G_eff = _line_design(template, wave, z)
    fitted = ELineFittedLikelihood(
        jnp.asarray(flux),
        jnp.asarray(1.0 / np.sqrt(ivar)),
        design_matrix_builder=lambda _p: G_eff,
        amplitude_names=tuple(names),
    )
    ref = float(fitted.log_prob({"spec_fnu": m_single}, params))
    np.testing.assert_allclose(got, ref, rtol=1e-10)

    grad = jax.grad(lambda p: loglik(p, obs))(params)
    for key in params:
        g = float(grad[key])
        assert np.isfinite(g), key
        assert g != 0.0, key


def _spectra(wave, zs, flux, ivar):
    return [_galaxy(wave, z, flux, ivar) for z in zs]


def test_lines_outside_grid_are_bit_identical_to_lines_off(synthetic_ssp):
    """(b): a line just beyond the grid edge is masked: the spectrum equals the lines-off one.

    Halpha lands at 7516 A, 16 A past the 7500 A edge and 1.5 line widths from it, so its
    unmasked profile would add flux to the last pixels.
    """
    wave = _grid(160, 4000.0, 7500.0)
    z = 0.145
    on = _template(synthetic_ssp, wave, lines=("Halpha",))
    off = _template(synthetic_ssp, wave, eline_mode="off", lines=("Halpha",))
    flux = np.ones(wave.size)
    ivar = np.ones(wave.size)
    spec_on, batch_on, _ = build_spectro_batches(_spectra(wave, [z], flux, ivar), model=on)[0]
    spec_off, batch_off, _ = build_spectro_batches(_spectra(wave, [z], flux, ivar), model=off)[0]
    assert np.all(np.asarray(batch_on.line_mask) == 0.0)
    unmasked = _line_design(on, wave, z)
    assert np.any(np.asarray(unmasked) != 0.0)
    params = {**_stellar_params(on), "eline_amp_Halpha": _AMPS["eline_amp_Halpha"]}
    got = np.asarray(make_batched_predict(on, spec_on)(_stack(params, 1), batch_on)["spec_fnu"])
    ref = np.asarray(make_batched_predict(off, spec_off)(_stack(params, 1), batch_off)["spec_fnu"])
    assert np.any(ref != 0.0)
    assert np.array_equal(got, ref)


def test_one_compile_per_spec_for_predict_and_vmapped_loglik(synthetic_ssp):
    """(c): a second batch of the same spec, with different line masks, triggers no compile."""
    from jax._src import test_util as jtu

    wave = _grid(160, 4000.0, 7500.0)
    model = _template(synthetic_ssp, wave)
    flux = np.ones(wave.size)
    ivar = np.ones(wave.size)
    spec_a, batch_a, _ = build_spectro_batches(
        _spectra(wave, [0.1, 1.5], flux, ivar), model=model
    )[0]
    spec_b, batch_b, _ = build_spectro_batches(
        _spectra(wave, [0.2, 0.3], flux, ivar), model=model
    )[0]
    assert spec_a == spec_b
    assert not np.array_equal(np.asarray(batch_a.line_mask), np.asarray(batch_b.line_mask))

    params_a = _stack({**_stellar_params(model), **_AMPS}, 2)
    params_b = _stack({**_stellar_params(model), **_AMPS}, 2)

    predict = make_batched_predict(model, spec_a)
    jax.block_until_ready(predict(params_a, batch_a)["spec_fnu"])
    with jtu.count_jit_compilation_cache_miss() as counter:
        jax.block_until_ready(predict(params_b, batch_b)["spec_fnu"])
    assert counter() == 0

    loglik = jax.jit(jax.vmap(batched_log_likelihood(model, spec_a), in_axes=(0, 0)))
    jax.block_until_ready(loglik(params_a, batch_a))
    with jtu.count_jit_compilation_cache_miss() as counter:
        jax.block_until_ready(loglik(params_b, batch_b))
    assert counter() == 0


def test_padding_quantum_leaves_loglik_unchanged_with_lines(synthetic_ssp):
    """(d): quantum=None and quantum=64 give the same log-likelihood at rtol 1e-10.

    Uses the banded instrument: the Gaussian-LSF template refuses ``quantum=64`` by design.
    The line profile takes the scalar ``Spectroscopy.resolution``, as the per-galaxy path does.
    """
    wave = _grid(160, 4000.0, 7500.0)
    model = _template(synthetic_ssp, wave, banded=True)
    banded = model.observation.spectroscopy.resolution_matrix
    rng = np.random.default_rng(1)
    flux = rng.normal(0.0, 0.05, wave.size)
    ivar = np.full(wave.size, 1.0 / 0.05**2)
    params = {**_stellar_params(model), **_AMPS}
    values = []
    for quantum in (None, 64):
        spec, batch, _ = build_spectro_batches(
            [_galaxy(wave, 0.1, flux, ivar, resolution=banded)], model=model, quantum=quantum
        )[0]
        values.append(float(batched_log_likelihood(model, spec)(params, batch.galaxy(0))))
    np.testing.assert_allclose(values[1], values[0], rtol=1e-10)


def test_refusals_marginalized_broad_and_line_count(synthetic_ssp):
    """(e): a different line count is refused; flat lines and kinematic groups pass."""
    wave = _grid(160, 4000.0, 7500.0)
    marginalized = _template(synthetic_ssp, wave, eline_mode="marginalized")
    check_template_model(marginalized)

    grouped = _template(
        synthetic_ssp, wave, kinematics={"broad": {"lines": ["Halpha"], "add": True}}
    )
    check_template_model(grouped)

    fitted = _template(synthetic_ssp, wave)
    three = _template(synthetic_ssp, wave, lines=("Hbeta", "OIII_5007", "Halpha"))
    flux = np.ones(wave.size)
    ivar = np.ones(wave.size)
    spec_three, _, _ = build_spectro_batches(_spectra(wave, [0.1], flux, ivar), model=three)[0]
    assert spec_three.n_lines == 3
    with pytest.raises(ValueError, match="rebuild the batch with model=template"):
        require_model_spec(fitted, spec_three)


def test_map_recovers_injected_line_amplitudes(synthetic_ssp):
    """(f): MAP recovers each injected amplitude within 10% after 300 Adam steps.

    The design matrix samples the profile at pixel centers, so the grid is 600 pixels over
    4000-7500 A (5.83 A per pixel) with R = 300 and sigma_v = 120 km/s: the line FWHM,
    lambda/R combined with sigma_v, is 17.9 A at Hbeta (z = 0.1), 3.1 pixels. Amplitudes are
    F_nu times Angstrom; the injected ones give equivalent widths near 10 A against the
    1.3e-15 median continuum, so the prior scale is 1e-14.
    """
    wave = _grid(600, 4000.0, 7500.0)
    z = 0.1
    model = _template(synthetic_ssp, wave, prior=1.0e-14)
    names = eline_amplitude_names(model.observation.line_treatment.effective_catalog)
    amps = {
        "eline_amp_Hbeta": 1.0e-14,
        "eline_amp_OIII_5007": 2.0e-14,
        "eline_amp_Halpha": 3.0e-14,
    }
    cont = np.asarray(model.predict_spectrum({"sfh_dpl_log_total_mass": 10.0, "redshift": z}))
    G = np.asarray(_line_design(model, wave, z))
    a_true = np.asarray([amps[nm] for nm in names])
    noise_sigma = 1.0e-17
    rng = np.random.default_rng(2)
    flux = cont + G @ a_true + rng.normal(0.0, noise_sigma, wave.size)
    ivar = np.full(wave.size, 1.0 / noise_sigma**2)
    batches = build_spectro_batches(_spectra(wave, [z], flux, ivar), model=model)
    out = fit_spectra_map_vmap(model, batches, n_steps=300, learning_rate=0.05, seed=0)
    for nm, truth in zip(names, a_true):
        recovered = float(np.asarray(out["params"][nm])[0])
        print(f"{nm}: injected {truth:.4e} recovered {recovered:.4e}")
        assert abs(recovered - truth) <= 0.1 * abs(truth), nm


def test_float32_gradients_are_finite_and_nonzero(synthetic_ssp):
    """(g): with x64 off, the log-likelihood and its gradients are finite and nonzero.

    The stellar mass is log10 M = 4.0 because the unbatched ``predict_spectrum`` of the same
    template is itself NaN in float32 from log10 M = 4.5 upward (a linear L_sun-scale
    intermediate leaves the float32 range), so the batched path can only be tested below
    that. The flux scale there is about 2.5e-21, so the amplitudes and the prior scale are
    the 1e-6 multiples of the double-precision tests.
    """
    wave = _grid(160, 4000.0, 7500.0)
    z = 0.1
    scale = 1.0e-6
    noise_sigma = 1.0e-22
    rng = np.random.default_rng(3)
    flux = rng.normal(0.0, noise_sigma, wave.size)
    ivar = np.full(wave.size, 1.0 / noise_sigma**2)
    with jax.enable_x64(False):
        model = _template(synthetic_ssp, wave, prior=_PRIOR_SIGMA * scale)
        spec, batch, _ = build_spectro_batches(_spectra(wave, [z], flux, ivar), model=model)[0]
        loglik = batched_log_likelihood(model, spec)
        obs = batch.galaxy(0)
        params = {
            "sfh_dpl_log_total_mass": 4.0,
            **{k: v * scale for k, v in _AMPS.items()},
        }
        value = float(loglik(params, obs))
        grad = jax.grad(lambda p: loglik(p, obs))(params)
        values = {k: float(grad[k]) for k in ("sfh_dpl_log_total_mass", "eline_amp_Halpha")}
    print(f"float32 loglik {value:.6e} gradients {values}")
    assert np.isfinite(value)
    for key, g in values.items():
        assert np.isfinite(g), key
        assert g != 0.0, key


#: A broad Halpha group, wide and offset, so the group's kinematics are visible.
_BROAD = {"broad": {"lines": ["Halpha"], "add": True}}
_BROAD_VALUES = {"eline_sigma_kms_broad": 1500.0, "eline_delta_v_kms_broad": 300.0}


def _grouped_template(ssp, wave, eline_mode="fitted"):
    """Template with a broad Halpha group pinned at ``_BROAD_VALUES``."""
    model = _template(ssp, wave, eline_mode=eline_mode, kinematics=_BROAD)
    spec = model.spec
    for name, value in _BROAD_VALUES.items():
        spec = spec.with_fixed_value(name, value)
    return SEDModel(spec, model.ssp_data, observation=model.observation)


def test_kinematic_group_design_and_its_derivative_match_the_per_galaxy_builder(synthetic_ssp):
    """The batched line design of a grouped catalog is the per-galaxy one, value and gradient.

    The reference is the per-galaxy builder ``_build_eline_G_eff`` on the same model
    and parameters; the derivative is taken in the group's width and offset.
    """
    from tengri.forward.batched_spectrum import batched_eline_design, batched_line_set
    from tengri.inference.likelihood import _build_eline_G_eff

    wave = _grid(160, 4000.0, 7500.0)
    z = 0.1
    template = _grouped_template(synthetic_ssp, wave)
    catalog = template.observation.line_treatment.effective_catalog
    assert "Halpha__broad" in catalog.names
    flux = np.zeros(wave.size)
    ivar = np.ones(wave.size)
    spec, batch, _ = build_spectro_batches([_galaxy(wave, z, flux, ivar)], model=template)[0]
    obs = batch.galaxy(0)
    line_set = batched_line_set(template)
    fixed = dict(template.spec.get_fixed_values())
    constraint = catalog.build_constraint_matrix()

    def batched(sigma, dv):
        full = {**fixed, "eline_sigma_kms_broad": sigma, "eline_delta_v_kms_broad": dv}
        return batched_eline_design(template, spec, line_set, obs, full)[: wave.size]

    def per_galaxy(sigma, dv):
        full = {**fixed, "redshift": z, "eline_sigma_kms_broad": sigma}
        full["eline_delta_v_kms_broad"] = dv
        return _build_eline_G_eff(full, fixed, template, catalog.wavelengths, constraint)

    args = (jnp.asarray(1500.0), jnp.asarray(300.0))
    want = per_galaxy(*args)
    np.testing.assert_allclose(batched(*args), want, rtol=1e-10, atol=_wing_floor(want))
    for argnum in (0, 1):
        got = jax.jacfwd(batched, argnums=argnum)(*args)
        want = jax.jacfwd(per_galaxy, argnums=argnum)(*args)
        assert float(jnp.max(jnp.abs(want))) > 0.0, "the group parameter has no effect"
        np.testing.assert_allclose(got, want, rtol=1e-10, atol=_wing_floor(want))


def test_kinematic_group_loglik_and_gradient_match_eline_fitted_likelihood(synthetic_ssp):
    """Batched log-likelihood and its gradient equal ELineFittedLikelihood with a broad group."""
    from tengri.inference.likelihood import _build_eline_G_eff

    wave = _grid(160, 4000.0, 7500.0)
    z = 0.1
    template = _grouped_template(synthetic_ssp, wave)
    catalog = template.observation.line_treatment.effective_catalog
    names = eline_amplitude_names(catalog)
    rng = np.random.default_rng(1)
    flux = rng.normal(0.0, 0.05, wave.size)
    ivar = np.full(wave.size, 1.0 / 0.05**2)
    spec, batch, _ = build_spectro_batches([_galaxy(wave, z, flux, ivar)], model=template)[0]
    loglik = batched_log_likelihood(template, spec)
    obs = batch.galaxy(0)
    params = {**_stellar_params(template), **{n: 4.0e-16 for n in names}}
    fixed = dict(template.spec.get_fixed_values())
    constraint = catalog.build_constraint_matrix()
    G_eff = _build_eline_G_eff(
        {**fixed, "redshift": z}, fixed, template, catalog.wavelengths, constraint
    )
    fitted = ELineFittedLikelihood(
        jnp.asarray(flux),
        jnp.asarray(1.0 / np.sqrt(ivar)),
        design_matrix_builder=lambda _p: G_eff,
        amplitude_names=tuple(names),
    )

    def reference(p):
        stellar = {k: v for k, v in p.items() if not k.startswith("eline_amp_")}
        model_spec = template.predict_spectrum({**stellar, "redshift": z})
        return fitted.log_prob({"spec_fnu": model_spec}, p)

    np.testing.assert_allclose(float(loglik(params, obs)), float(reference(params)), rtol=1e-10)
    got = jax.grad(lambda p: loglik(p, obs))(params)
    want = jax.grad(reference)(params)
    for key in params:
        # grad-assert: finite-only — a single amplitude's gradient may be zero; the value is
        # pinned to the per-galaxy reference at atol 0 on the next line.
        assert np.isfinite(float(got[key])), key
        np.testing.assert_allclose(float(got[key]), float(want[key]), rtol=1e-10, atol=0.0)


def test_kinematic_groups_compile_once_per_spec(synthetic_ssp):
    """A second batch of a grouped template's spec triggers no compile."""
    from jax._src import test_util as jtu

    wave = _grid(160, 4000.0, 7500.0)
    model = _grouped_template(synthetic_ssp, wave)
    names = eline_amplitude_names(model.observation.line_treatment.effective_catalog)
    flux = np.ones(wave.size)
    ivar = np.ones(wave.size)
    spec_a, batch_a, _ = build_spectro_batches(
        _spectra(wave, [0.1, 0.12], flux, ivar), model=model
    )[0]
    spec_b, batch_b, _ = build_spectro_batches(
        _spectra(wave, [0.2, 0.15], flux, ivar), model=model
    )[0]
    assert spec_a == spec_b
    params = _stack({**_stellar_params(model), **{n: 4.0e-16 for n in names}}, 2)
    loglik = jax.jit(jax.vmap(batched_log_likelihood(model, spec_a), in_axes=(0, 0)))
    jax.block_until_ready(loglik(params, batch_a))
    with jtu.count_jit_compilation_cache_miss() as counter:
        jax.block_until_ready(loglik(params, batch_b))
    assert counter() == 0


def test_kinematic_group_changes_the_batched_spectrum(synthetic_ssp):
    """Engagement: moving the broad group's width changes the batched line design."""
    from tengri.forward.batched_spectrum import batched_eline_design, batched_line_set

    wave = _grid(160, 4000.0, 7500.0)
    template = _grouped_template(synthetic_ssp, wave)
    spec, batch, _ = build_spectro_batches(
        _spectra(wave, [0.1], np.zeros(wave.size), np.ones(wave.size)), model=template
    )[0]
    obs = batch.galaxy(0)
    fixed = dict(template.spec.get_fixed_values())
    line_set = batched_line_set(template)
    narrow = batched_eline_design(
        template, spec, line_set, obs, {**fixed, "eline_sigma_kms_broad": 100.0}
    )
    broad = batched_eline_design(
        template, spec, line_set, obs, {**fixed, "eline_sigma_kms_broad": 1500.0}
    )
    assert float(jnp.max(jnp.abs(broad - narrow))) > 0.0


#: Priors that make the broad group's width and offset sampled latents.
_BROAD_PRIORS = {
    "eline_sigma_kms_broad": Uniform(300.0, 3000.0),
    "eline_delta_v_kms_broad": Uniform(-600.0, 600.0),
}


def _sampled_group_template(ssp, wave, eline_mode="fitted"):
    """Template whose broad Halpha group width and offset are sampled, not pinned."""
    return _template(
        ssp, wave, eline_mode=eline_mode, kinematics=_BROAD, build_extra=_BROAD_PRIORS
    )


def _per_galaxy_loglik(template, wave, flux, ivar, z, *, marginalized=False):
    """Per-galaxy reference: the per-galaxy line builder and likelihood class on one galaxy."""
    from tengri.inference.likelihood import _build_eline_G_eff
    from tengri.inference.likelihoods.marginalized import ELineMarginalizedLikelihood

    catalog = template.observation.line_treatment.effective_catalog
    fixed = dict(template.spec.get_fixed_values())
    constraint = catalog.build_constraint_matrix()

    def design(p):
        return _build_eline_G_eff(
            {**p, "redshift": z}, fixed, template, catalog.wavelengths, constraint
        )

    def loglik(p):
        stellar = {k: v for k, v in p.items() if not k.startswith("eline_amp_")}
        model_spec = template.predict_spectrum({**stellar, "redshift": z})
        if marginalized:
            ref = ELineMarginalizedLikelihood(
                fnu_obs=jnp.asarray(flux),
                fnu_err=jnp.asarray(1.0 / np.sqrt(ivar)),
                design_matrix=design(p),
                prior_variance=_PRIOR_SIGMA**2,
            )
            return ref.log_prob({"spec_fnu": model_spec})
        names = eline_amplitude_names(catalog)
        ref = ELineFittedLikelihood(
            jnp.asarray(flux),
            jnp.asarray(1.0 / np.sqrt(ivar)),
            design_matrix_builder=design,
            amplitude_names=tuple(names),
        )
        return ref.log_prob({"spec_fnu": model_spec}, p)

    return loglik, design


def test_sampled_group_width_two_galaxies_match_per_galaxy(synthetic_ssp):
    """Two galaxies at different redshifts, sampled group kinematics, one batch.

    Each galaxy's batched log-likelihood and gradient (the group width and offset
    included) equal its per-galaxy reference at rtol 1e-10, and so does its design.
    """
    from tengri.forward.batched_spectrum import batched_eline_design, batched_line_set

    wave = _grid(160, 4000.0, 7500.0)
    zs = (0.10, 0.12)
    template = _sampled_group_template(synthetic_ssp, wave)
    assert {"eline_sigma_kms_broad", "eline_delta_v_kms_broad"} <= set(template.spec.free_params)
    names = eline_amplitude_names(template.observation.line_treatment.effective_catalog)
    rng = np.random.default_rng(7)
    data = [(rng.normal(0.0, 0.05, wave.size), np.full(wave.size, 1.0 / 0.05**2)) for _ in zs]
    galaxies = [_galaxy(wave, z, f, iv) for z, (f, iv) in zip(zs, data)]
    spec, batch, _ = build_spectro_batches(galaxies, model=template)[0]
    assert batch.wave.shape[0] == 2
    loglik = batched_log_likelihood(template, spec)
    kinematics = (
        {"eline_sigma_kms_broad": 900.0, "eline_delta_v_kms_broad": 150.0},
        {"eline_sigma_kms_broad": 2100.0, "eline_delta_v_kms_broad": -250.0},
    )
    line_set = batched_line_set(template)
    fixed = dict(template.spec.get_fixed_values())
    for k in range(2):
        params = {**_stellar_params(template), **{n: 4.0e-16 for n in names}, **kinematics[k]}
        obs = batch.galaxy(k)
        ref_loglik, ref_design = _per_galaxy_loglik(template, wave, *data[k], zs[k])
        np.testing.assert_allclose(
            float(loglik(params, obs)), float(ref_loglik(params)), rtol=1e-10
        )
        got = jax.grad(lambda p, o=obs: loglik(p, o))(params)
        want = jax.grad(ref_loglik)(params)
        for key in params:
            np.testing.assert_allclose(float(got[key]), float(want[key]), rtol=1e-10, atol=0.0)
        w = float(want["eline_sigma_kms_broad"])
        assert np.isfinite(w) and w != 0.0
        design = batched_eline_design(template, spec, line_set, obs, {**fixed, **params})
        want_design = ref_design(params)
        np.testing.assert_allclose(design, want_design, rtol=1e-10, atol=_wing_floor(want_design))


def test_sampled_group_padded_rows_carry_no_line(synthetic_ssp):
    """Padding a grouped galaxy leaves its design's padded rows zero and its loglik unchanged.

    Banded resolution, the padding-exact LSF (the flux-conserving Gaussian LSF refuses
    padding); ``quantum=64`` pads 160 pixels to 192.
    """
    from tengri.forward.batched_spectrum import batched_eline_design, batched_line_set

    wave = _grid(160, 4000.0, 7500.0)
    z = 0.1
    template = _template(
        synthetic_ssp, wave, banded=True, kinematics=_BROAD, build_extra=_BROAD_PRIORS
    )
    names = eline_amplitude_names(template.observation.line_treatment.effective_catalog)
    rng = np.random.default_rng(9)
    flux = rng.normal(0.0, 0.05, wave.size)
    ivar = np.full(wave.size, 1.0 / 0.05**2)
    params = {
        **_stellar_params(template),
        **{n: 4.0e-16 for n in names},
        "eline_sigma_kms_broad": 1500.0,
        "eline_delta_v_kms_broad": 300.0,
    }
    fixed = dict(template.spec.get_fixed_values())
    banded = template.observation.spectroscopy.resolution_matrix
    values = []
    for quantum in (None, 64):
        spec, batch, _ = build_spectro_batches(
            [_galaxy(wave, z, flux, ivar, resolution=banded)], model=template, quantum=quantum
        )[0]
        obs = batch.galaxy(0)
        values.append(float(batched_log_likelihood(template, spec)(params, obs)))
        if quantum is not None:
            assert spec.n_max > wave.size, "no padded rows to test"
            design = batched_eline_design(
                template, spec, batched_line_set(template), obs, {**fixed, **params}
            )
            assert float(jnp.max(jnp.abs(design[wave.size :]))) == 0.0
            assert float(jnp.max(jnp.abs(design[: wave.size]))) > 0.0
    np.testing.assert_allclose(values[1], values[0], rtol=1e-10)


def test_grouped_marginalized_matches_per_galaxy(synthetic_ssp):
    """eline_mode='marginalized' with a sampled broad group equals ELineMarginalizedLikelihood."""
    wave = _grid(160, 4000.0, 7500.0)
    z = 0.1
    template = _sampled_group_template(synthetic_ssp, wave, eline_mode="marginalized")
    rng = np.random.default_rng(11)
    flux = rng.normal(0.0, 0.05, wave.size)
    ivar = np.full(wave.size, 1.0 / 0.05**2)
    spec, batch, _ = build_spectro_batches([_galaxy(wave, z, flux, ivar)], model=template)[0]
    loglik = batched_log_likelihood(template, spec)
    obs = batch.galaxy(0)
    params = {
        **_stellar_params(template),
        "eline_sigma_kms_broad": 1500.0,
        "eline_delta_v_kms_broad": 300.0,
    }
    ref_loglik, _ = _per_galaxy_loglik(template, wave, flux, ivar, z, marginalized=True)
    np.testing.assert_allclose(float(loglik(params, obs)), float(ref_loglik(params)), rtol=1e-10)
    got = jax.grad(lambda p: loglik(p, obs))(params)
    want = jax.grad(ref_loglik)(params)
    for key in params:
        np.testing.assert_allclose(float(got[key]), float(want[key]), rtol=1e-10, atol=0.0)


def test_model_prior_with_an_added_component_is_refused_by_the_one_check(synthetic_ssp):
    """The batched template cannot carry eline_prior_type='model' with an added component.

    The refusal is ``Spectroscopy``'s own construction check, which the per-galaxy path
    uses too: the combination never reaches either likelihood.
    """
    wave = _grid(160, 4000.0, 7500.0)
    with pytest.raises(ValueError, match="no share for a second"):
        _template(
            synthetic_ssp, wave, eline_mode="marginalized", kinematics=_BROAD, prior_type="model"
        )


def test_float32_grouped_gradients_are_finite_and_nonzero(synthetic_ssp):
    """With x64 off and a sampled broad group, the gradients are finite and the width's is nonzero.

    Same regime as the ungrouped float32 cell above (log10 M = 4.0, amplitudes at the
    1e-6 scale).
    """
    wave = _grid(160, 4000.0, 7500.0)
    z = 0.1
    scale = 1.0e-6
    noise_sigma = 1.0e-22
    rng = np.random.default_rng(5)
    flux = rng.normal(0.0, noise_sigma, wave.size)
    ivar = np.full(wave.size, 1.0 / noise_sigma**2)
    with jax.enable_x64(False):
        model = _template(
            synthetic_ssp,
            wave,
            prior=_PRIOR_SIGMA * scale,
            kinematics=_BROAD,
            build_extra=_BROAD_PRIORS,
        )
        names = eline_amplitude_names(model.observation.line_treatment.effective_catalog)
        spec, batch, _ = build_spectro_batches(_spectra(wave, [z], flux, ivar), model=model)[0]
        loglik = batched_log_likelihood(model, spec)
        obs = batch.galaxy(0)
        params = {
            "sfh_dpl_log_total_mass": 4.0,
            **{n: 4.0e-16 * scale for n in names},
            "eline_sigma_kms_broad": 1500.0,
            "eline_delta_v_kms_broad": 300.0,
        }
        value = float(loglik(params, obs))
        grad = jax.grad(lambda p: loglik(p, obs))(params)
        grads = {k: float(v) for k, v in grad.items()}
    assert np.isfinite(value)
    assert all(np.isfinite(g) for g in grads.values()), grads
    assert grads["eline_sigma_kms_broad"] != 0.0, grads


@pytest.mark.regression_bug
def test_per_galaxy_builder_reads_a_fixed_default_width(synthetic_ssp):
    """A Fixed ``eline_sigma_kms`` sets the per-galaxy line width (it read only sampled values).

    The per-galaxy design builder took the default group's width from the sampled
    parameters alone, so a width fixed at build time drew the lines at the instrument
    resolution; it now reads it through ``line_kinematics``, sampled or Fixed, as the
    batched path does. The template pins ``eline_sigma_kms`` at 3000 km/s.
    """
    from tengri.inference.likelihood import _build_eline_G_eff

    wave = _grid(160, 4000.0, 7500.0)
    z = 0.1
    template = _with_width(_template(synthetic_ssp, wave), _WIDE_SIGMA_KMS)
    fixed = dict(template.spec.get_fixed_values())
    assert fixed["eline_sigma_kms"] == _WIDE_SIGMA_KMS
    catalog = template.observation.line_treatment.effective_catalog
    got = _build_eline_G_eff(
        {"redshift": z}, fixed, template, catalog.wavelengths, catalog.build_constraint_matrix()
    )
    np.testing.assert_allclose(
        got, _line_design(template, wave, z, sigma_kms=_WIDE_SIGMA_KMS), rtol=1e-12, atol=1e-30
    )
    unresolved = _line_design(template, wave, z, sigma_kms=0.0)
    assert float(jnp.max(jnp.abs(got - unresolved))) > 1e-3 * float(jnp.max(got))

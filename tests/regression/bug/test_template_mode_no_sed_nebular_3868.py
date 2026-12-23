# SPDX-License-Identifier: BSD-3-Clause
"""#3868 item 2: template mode must not publish ``sed_nebular`` at all.

The baked-in (``neb={'type': 'ssp'}``, non-additive backend) nebular
component used to publish ``sed_nebular`` as an all-zeros array because
the nebular light is already inside the SSP templates. Every spectrum
evaluation then projected those zeros through the instrument-only LSF
path for nothing. The fix removes the key instead (decided statically
by the backend class's declared ``additive`` capability), and every
direct reader treats absence as zero.

Frozen here, per the ``regression_bug`` contract (issue #3868):

* the template-mode forward state carries no ``sed_nebular``, with or
  without dust (the dust components must not re-publish zeros they read
  as absent);
* the spectrum and photometry of the dust-free template-mode model are
  pinned against values measured on the PRE-CHANGE tree (this
  worktree's parent state, reproduced by the mutation that re-published
  ``sed_nebular = zeros`` in ``NebularSEDComponent.apply``) at
  ``rel=1e-13`` -- the published spectrum is bit-identical across the
  change, verified with ``jnp.array_equal`` in the measurement run;
* the compiled FLOPs of ``predict_spectrum`` are strictly below the
  pre-change counts, also measured on this machine (CPU, JAX
  0.12.1) on the pre-change tree by the same script:
  140,313,200 (dust-free) and 139,935,568 (two-component dust).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from tengri import (
    Observation,
    Photometry,
    SEDModel,
    Spectroscopy,
    builders,
    recipes,
)

pytestmark = pytest.mark.regression_bug

# Measured on the pre-change tree (mutation: re-publish zeros in
# NebularSEDComponent.apply), JAX_PLATFORMS=cpu, this machine, via
# jax.jit(model.predict_spectrum).lower(params).compile().cost_analysis()["flops"].
_OLD_SPEC_FLOPS = 140_313_200.0
_OLD_DUSTY_SPEC_FLOPS = 139_935_568.0

# Spectrum of the dust-free template-mode model on the pre-change tree,
# identical to the last digits below (verified bit-for-bit post-change).
_SPEC_SUM = 4.865467067616799e-22
_SPEC_MAX = 9.777737068891335e-24
# Non-zero samples at spec[25], spec[50], ..., spec[175] of the 200-pixel grid.
_SPEC_SAMPLES = (
    3.4395454550269165e-93,
    2.6421146343968803e-33,
    3.738337739285304e-25,
    8.5696109333241e-25,
    4.3693010487759505e-24,
    9.396998518963751e-24,
    4.3067511409976e-24,
)

# Photometry (sdss_g, sdss_r, sdss_i) of the template-mode photometry-only
# model on the pre-change tree; unchanged by the fix (nebular light is in
# the SSP and the photometry LUT never read the published zeros).
_PHOT_VALUES = (
    2.6219453971378416e-24,
    3.570423800077863e-24,
    4.5270690270796526e-24,
)

_WNE_FILE = "data/ssp_prsc_miles_chabrier_wNE_logGasU-3.0_logGasZ0.0.h5"


@pytest.fixture(scope="module")
def ssp():
    from pathlib import Path

    from tengri.components.stellar.sps.dsps_wrapper import load_ssp_data

    path = Path(__file__).resolve().parents[3] / _WNE_FILE
    if not path.is_file():
        pytest.skip(f"SSP data not found: {path}")
    return load_ssp_data(str(path))


def _recipe():
    recipe = recipes.mock_recovery_minimal()
    recipe["neb"] = builders.neb.ssp()
    return recipe


def _spectroscopy_obs():
    wave_obs = jnp.logspace(2.0, 5.0, 200)
    return Observation(
        spectroscopy=Spectroscopy(wave_obs=wave_obs, resolution=3000.0, calibration_order=0)
    )


@pytest.fixture(scope="module")
def spec_model(ssp):
    return SEDModel.build(ssp_data=ssp, observation=_spectroscopy_obs(), **_recipe())


@pytest.fixture(scope="module")
def spec_params(spec_model):
    return spec_model.spec.sample(jax.random.PRNGKey(0))


def test_template_mode_publishes_no_sed_nebular_and_spectrum_unchanged(spec_model, spec_params):
    """Issue #3868: no ``sed_nebular`` in the state; the observable spectrum and
    the photometry are the pre-change values (frozen above, rel 1e-13)."""
    state = spec_model.predict_state(spec_params)
    assert "sed_nebular" not in state.derived

    spec = jnp.asarray(spec_model.predict_spectrum(spec_params), dtype=jnp.float64)
    assert float(spec.sum()) == pytest.approx(_SPEC_SUM, rel=1e-13)
    assert float(spec.max()) == pytest.approx(_SPEC_MAX, rel=1e-13)
    for i, pinned in zip(range(25, 200, 25), _SPEC_SAMPLES):
        assert float(spec[i]) == pytest.approx(pinned, rel=1e-13)


def test_template_mode_photometry_unchanged(ssp):
    """Issue #3868: the photometry-only template-mode model reproduces the
    pre-change filter fluxes (frozen above, rel 1e-13)."""
    obs = Observation(photometry=Photometry.from_names(["sdss_g", "sdss_r", "sdss_i"]))
    model = SEDModel.build(ssp_data=ssp, observation=obs, **_recipe())
    params = model.spec.sample(jax.random.PRNGKey(0))
    assert "sed_nebular" not in model.predict_state(params).derived
    phot = jnp.asarray(model.predict_photometry(params), dtype=jnp.float64)
    assert phot.shape == (3,)
    for got, pinned in zip(phot, _PHOT_VALUES):
        assert float(got) == pytest.approx(pinned, rel=1e-13)


def test_dusty_template_mode_does_not_republish_zeros(ssp):
    """Issue #3868: a two-component dust screen reads no ``sed_nebular`` on a
    template-mode model and must not re-publish the zeros it fell back to."""
    recipe = _recipe()
    recipe["dust_attenuation"] = builders.dust.two_component(law="power_law")
    model = SEDModel.build(ssp_data=ssp, observation=_spectroscopy_obs(), **recipe)
    params = model.spec.sample(jax.random.PRNGKey(0))
    assert "sed_nebular" not in model.predict_state(params).derived


def test_template_mode_spectrum_flops_below_pre_change(ssp, spec_model, spec_params):
    """Issue #3868: the compiled spectrum kernel drops the instrument-only
    projection of the absent group: strictly fewer FLOPs than the measured
    pre-change count, dust-free and with dust."""

    def flops(model, params):
        return jax.jit(model.predict_spectrum).lower(params).compile().cost_analysis()["flops"]

    assert flops(spec_model, spec_params) < _OLD_SPEC_FLOPS

    recipe = _recipe()
    recipe["dust_attenuation"] = builders.dust.two_component(law="power_law")
    dusty = SEDModel.build(ssp_data=ssp, observation=_spectroscopy_obs(), **recipe)
    dusty_params = dusty.spec.sample(jax.random.PRNGKey(0))
    assert flops(dusty, dusty_params) < _OLD_DUSTY_SPEC_FLOPS

# SPDX-License-Identifier: BSD-3-Clause
"""#1110: the spectrum table keeps two sums over age, not one spectrum per age.

Two-component dust screens age row ``F[a]`` by ``t_diff * (y[a] * t_bc + 1 - y[a])``, with
``y`` the mass fraction younger than the birth cloud. The screened sum needs only
``sum_a F[a]`` and ``sum_a y[a] * F[a]``.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri import DEFAULT, Fixed, Observation, SEDModel, SpectrumPrecomp, Uniform
from tengri.components.stellar.component import StellarSEDComponent
from tengri.observation.spectroscopy import Spectroscopy
from tengri.profiling import compiled_flops

pytestmark = pytest.mark.regression_bug

WAVE_OBS = np.linspace(4000.0, 9000.0, 300)

# Forward cost with a free velocity dispersion: 35.2 MFLOP measured, about 1.3x allowed.
# Broadening one row per age, as before #1110, does not fit in it.
FLOP_BUDGET = 46_000_000

DEFAULT_PRIOR = Fixed(DEFAULT)


def _build(ssp_data_wne, sigma_v, *, table=True, tau_bc=DEFAULT_PRIOR):
    obs = Observation(
        spectroscopy=Spectroscopy(resample="point", wave_obs=WAVE_OBS, resolution=2000.0)
    )
    base = SEDModel.build(
        ssp_data=ssp_data_wne,
        observation=obs,
        redshift=Fixed(0.05),
        igm={"type": "none"},
        sfh={"type": "dpl", "all_params": Fixed(DEFAULT)},
        dust_attenuation={
            "type": "two_component",
            "law": "calzetti",
            "tau_bc": tau_bc,
            "all_params": Fixed(DEFAULT),
        },
        neb={"type": "none"},
    )
    spec = base.spec.merge_observation_params(sigma_v_kms=sigma_v)
    approx = SpectrumPrecomp(n_z=16, z_min=0.0, z_max=0.1) if table else None
    return SEDModel(spec, ssp_data_wne, observation=obs, approx=approx)


def _params(model):
    return {k: jnp.asarray(v) for k, v in model.spec.sample(jax.random.PRNGKey(0)).items()}


@pytest.mark.parametrize("sigma_v", [Fixed(300.0), Uniform(20.0, 2000.0)])
def test_young_family_is_the_y_weighted_sum_over_age(ssp_data_wne, sigma_v):
    """stellar_spec_lnu_precomp = sum_a F[a]; stellar_spec_lnu_young_precomp = sum_a y[a]*F[a]."""
    model = _build(ssp_data_wne, sigma_v)
    params = _params(model)

    collected = {"F": None}

    original = StellarSEDComponent._spectrum_lut_families

    def wrapper(
        self,
        state,
        *,
        joint_weights,
        total_mass,
        template_data=None,
        alpha_bracket=None,
        met_read=None,
        younger_fraction=None,
    ):
        # Call the original once normally: its return dict publishes spec_eff_waves
        # (n_cells,) and the combined young_precomp. We need n_cells before the
        # per-age one-hot calls.
        result = original(
            self,
            state,
            joint_weights=joint_weights,
            total_mass=total_mass,
            template_data=template_data,
            alpha_bracket=alpha_bracket,
            met_read=met_read,
            younger_fraction=younger_fraction,
        )
        n_cells = len(np.asarray(result["spec_eff_waves"]))
        n_age = joint_weights.shape[1]
        rows = np.empty((n_age, n_cells))
        for a in range(n_age):
            yh = np.zeros((1, n_age))
            yh[0, a] = 1.0
            result_a = original(
                self,
                state,
                joint_weights=joint_weights,
                total_mass=total_mass,
                template_data=template_data,
                alpha_bracket=alpha_bracket,
                met_read=met_read,
                younger_fraction=yh,
            )
            rows[a] = np.asarray(result_a["stellar_spec_lnu_young_precomp"])
        collected["F"] = rows
        return result

    StellarSEDComponent._spectrum_lut_families = wrapper
    try:
        state = model.predict_state(params)
    finally:
        StellarSEDComponent._spectrum_lut_families = original

    derived = state.derived
    total = np.asarray(derived["stellar_spec_lnu_precomp"])
    young = np.asarray(derived["stellar_spec_lnu_young_precomp"])
    y = np.asarray(derived["dust_young_indicator"])

    F = collected["F"]
    assert F is not None, "monkeypatch wrapper did not capture age rows"

    # sum_a F[a] == stellar_spec_lnu_precomp
    sum_F = np.sum(F, axis=0)
    max_total = max(np.max(np.abs(total)), np.max(np.abs(sum_F)), 1e-30)
    rel_total = np.max(np.abs(total - sum_F)) / max_total
    assert rel_total < 1e-10, (
        f"sum_a F[a] vs stellar_spec_lnu_precomp: max rel diff {rel_total:.2e} > 1e-10"
    )

    # sum_a y[a]*F[a] == stellar_spec_lnu_young_precomp
    y_weighted = np.sum(y[:, None] * F, axis=0)
    max_young = max(np.max(np.abs(young)), np.max(np.abs(y_weighted)), 1e-30)
    rel_young = np.max(np.abs(young - y_weighted)) / max_young
    assert rel_young < 1e-10, (
        f"sum_a y[a]*F[a] vs stellar_spec_lnu_young_precomp: max rel diff {rel_young:.2e} > 1e-10"
    )

    # y must have at least one node strictly between 0 and 1
    assert np.any((y > 0.0) & (y < 1.0)), "y needs at least one node strictly between 0 and 1"

    # young sum must be between 1% and 99% of total somewhere (test not trivially passed)
    ratio = np.abs(young) / np.maximum(np.abs(total), 1e-30)
    assert np.any((ratio > 0.01) & (ratio < 0.99)), (
        "young sum must be between 1% and 99% of total somewhere"
    )


def test_no_age_by_cell_family_is_published(ssp_data_wne):
    """No derived field has shape (n_age, n_cells)."""
    model = _build(ssp_data_wne, Fixed(300.0))
    params = _params(model)
    derived = model.predict_state(params).derived

    n_cells = len(derived["spec_eff_waves"])
    n_age = ssp_data_wne.ssp_flux.shape[1]

    for key, val in derived.items():
        arr = np.asarray(val)
        assert not (
            arr.ndim == 2 and (arr.shape == (n_age, n_cells) or arr.shape == (n_cells, n_age))
        ), f"derived[{key}] has shape {arr.shape} == (n_age, n_cells) or (n_cells, n_age)"


@pytest.mark.parametrize("sigma_v", [Fixed(300.0), Uniform(20.0, 2000.0)])
def test_screened_spectrum_matches_the_exact_path(ssp_data_wne, sigma_v):
    """With a thick birth cloud the table spectrum follows the exact age-by-age screen."""
    thick = Fixed(3.0)
    model = _build(ssp_data_wne, sigma_v, tau_bc=thick)
    params = _params(model)
    table = np.asarray(model.predict_spectrum(params))
    exact = np.asarray(
        _build(ssp_data_wne, sigma_v, table=False, tau_bc=thick).predict_spectrum(params)
    )
    no_cloud = np.asarray(
        _build(ssp_data_wne, sigma_v, table=False, tau_bc=Fixed(0.0)).predict_spectrum(params)
    )

    error = np.max(np.abs(table / exact - 1.0))
    cloud = np.max(np.abs(no_cloud / exact - 1.0))
    assert cloud > 0.05, f"the birth cloud changes the spectrum by only {cloud:.2e}"
    assert error < 5e-3, f"table against exact: {error:.2e}"


def test_compiled_cost(ssp_data_wne):
    """A free velocity dispersion broadens two sums, not one row per age."""
    model = _build(ssp_data_wne, Uniform(20.0, 2000.0))
    flops = compiled_flops(jax.jit(model.predict_spectrum), _params(model))
    assert flops < FLOP_BUDGET, f"{flops:,} FLOPs, budget {FLOP_BUDGET:,}"

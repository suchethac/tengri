# SPDX-License-Identifier: BSD-3-Clause
"""#3642: line ratios share catalog matching and IGM attenuation with line fluxes."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri import Fixed, SEDModel, recipes
from tengri.observation import LineRatioData
from tengri.observation.line_ratio_data import _NAME_TO_WAVELENGTH

pytestmark = pytest.mark.regression_bug


def _model(ssp, z, *, dusty=False):
    recipe = dict(recipes.star_forming_photometry(), redshift=Fixed(z))
    recipe["igm"] = {"type": "inoue14"}
    recipe["dust_attenuation"] = (
        {"type": "two_component", "law": "calzetti"} if dusty else {"type": "none"}
    )
    recipe["dust_emission"] = {"type": "none"}
    return SEDModel.build(ssp_data=ssp, observation=None, **recipe)


def _ratio_data(numerator, denominator, log_space=False):
    return LineRatioData.from_dict({(numerator, denominator): (1.0, 0.1)}, log_space=log_space)


@pytest.fixture(scope="module")
def cue_model_and_state(synthetic_ssp_wide):
    model = _model(synthetic_ssp_wide, 0.1)
    params = model.spec.sample(jax.random.PRNGKey(24))
    return model, params, model.predict_state(params)


@pytest.mark.parametrize("line_name", sorted(_NAME_TO_WAVELENGTH))
def test_every_ratio_line_name_matches_or_names_missing_wavelength(line_name, cue_model_and_state):
    model, params, state = cue_model_and_state
    wavelength = _NAME_TO_WAVELENGTH[line_name]
    catalog = np.asarray(state.derived["line_waves"])
    distance = float(np.min(np.abs(catalog - wavelength)))
    if distance <= max(5.0, 1.0e-4 * wavelength):
        model.predict_line_fluxes(params, target_wavelengths=np.asarray([wavelength]), state=state)
    else:
        with pytest.raises(ValueError, match=rf"{wavelength:.3f} Aa"):
            model.predict_line_fluxes(
                params, target_wavelengths=np.asarray([wavelength]), state=state
            )


def test_line_ratio_data_is_static_pytree_leaf():
    data = _ratio_data("Halpha", "Hbeta")
    assert jax.tree_util.tree_leaves(data) == [data]


def test_uv_ratio_matches_line_fluxes_with_igm(synthetic_ssp_wide):
    model = _model(synthetic_ssp_wide, 7.0)
    data = _ratio_data("Lya", "Hbeta")
    params = model.spec.sample(jax.random.PRNGKey(20))
    waves = jnp.concatenate([data.numerator_waves, data.denominator_waves])
    expected = model.predict_line_fluxes(params, target_wavelengths=waves)
    actual = model.predict_line_ratios(params, data)
    np.testing.assert_allclose(np.asarray(actual), np.asarray(expected[:1] / expected[1:]))


def test_fast_nebular_line_ratios_are_supported(synthetic_ssp_wide):
    model = _model(synthetic_ssp_wide, 0.1)
    data = _ratio_data("Halpha", "Hbeta")
    params = model.spec.sample(jax.random.PRNGKey(25))
    waves = jnp.concatenate([data.numerator_waves, data.denominator_waves])
    model.enable_fast_nebular(waves, n_grid=2)
    ratio = model.predict_line_ratios(params, data)
    assert jnp.isfinite(ratio[0])


def test_missing_ratio_line_names_wavelength_under_jit(synthetic_ssp_wide):
    model = _model(synthetic_ssp_wide, 0.1)
    data = _ratio_data("CIV_1549", "Hbeta")
    data = LineRatioData(
        numerators=data.numerators,
        denominators=data.denominators,
        ratios=data.ratios,
        errors=data.errors,
        numerator_waves=jnp.array([19000.0]),
        denominator_waves=data.denominator_waves,
        log_space=data.log_space,
    )
    params = model.spec.sample(jax.random.PRNGKey(21))
    with pytest.raises(ValueError, match=r"19000\.000") as eager_error:
        model.predict_line_ratios(params, data)
    with pytest.raises(ValueError, match=r"19000\.000") as jit_error:
        jax.jit(lambda p: model.predict_line_ratios(p, data))(params)
    assert str(eager_error.value) == str(jit_error.value)
    assert "closest=" in str(eager_error.value)
    assert "Pass tolerance_aa=None" in str(eager_error.value)


def test_low_redshift_optical_ratio_and_log_gradient(synthetic_ssp_wide):
    model = _model(synthetic_ssp_wide, 0.1, dusty=True)
    data = _ratio_data("Halpha", "Hbeta", log_space=True)
    params = model.spec.sample(jax.random.PRNGKey(22))

    def ratio(log_mass):
        p = {**params, "sfh_dpl_log_total_mass": log_mass}
        return model.predict_line_ratios(p, data)[0]

    waves = jnp.concatenate([data.numerator_waves, data.denominator_waves])
    state = model.predict_state(params)
    fluxes = model.predict_line_fluxes(params, target_wavelengths=waves, state=state)
    np.testing.assert_allclose(
        np.asarray(ratio(params["sfh_dpl_log_total_mass"])),
        np.log10(np.asarray(fluxes[0] / fluxes[1])),
        rtol=1e-6,
    )
    attenuated = state.derived["log_line_lums_attenuated"]
    catalog_waves = np.asarray(state.derived["line_waves"])
    ha_index = int(np.argmin(np.abs(catalog_waves - float(data.numerator_waves[0]))))
    hb_index = int(np.argmin(np.abs(catalog_waves - float(data.denominator_waves[0]))))
    old_ratio = attenuated[ha_index] - attenuated[hb_index]
    np.testing.assert_allclose(
        np.asarray(ratio(params["sfh_dpl_log_total_mass"])),
        np.asarray(old_ratio),
        rtol=1e-6,
    )
    grad = jax.grad(ratio)(params["sfh_dpl_log_total_mass"])
    assert jnp.isfinite(grad)
    assert grad != 0
    with jax.enable_x64(False):
        model32 = _model(synthetic_ssp_wide, 0.1)
        params32 = model32.spec.sample(jax.random.PRNGKey(23))

        def ratio32(log_mass):
            p = {**params32, "sfh_dpl_log_total_mass": log_mass}
            return model32.predict_line_ratios(p, data)[0]

        mass32 = jnp.asarray(params32["sfh_dpl_log_total_mass"], dtype=jnp.float32)
        value32 = ratio32(mass32)
        grad32 = jax.grad(ratio32)(mass32)
    assert jnp.isfinite(value32)
    assert jnp.isfinite(grad32)
    assert grad32 != 0

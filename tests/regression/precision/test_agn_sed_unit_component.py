# SPDX-License-Identifier: BSD-3-Clause
"""The AGN component converts to the float32 SED unit at source (#1388, stage 3).

In float32 the SED arrays are carried as ``hat = L_nu / U`` with ``U = 2**100``. The AGN
component is inert until its ``supports_sed_unit`` flag flips, so this test switches the unit on
for the chain by hand (the unconverted radio and X-ray classes are patched too; their own keys
are not compared) and checks, in float64 with the unit forced, that every SED the AGN owns is
the unit-0 one divided by ``U`` and every published log10 quantity is unchanged. A site that
forgets the conversion, or converts twice, breaks this by 30 dex.
"""

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import tengri
from tengri import (
    DEFAULT,
    Fixed,
    Observation,
    Photometry,
    SEDModel,
    Spectroscopy,
    recipes,
)
from tengri.utils.scale import SED_UNIT_LOG10_F32, force_sed_unit_log10

pytestmark = [pytest.mark.regression_bug, pytest.mark.slow]

BANDS = ["sdss_g", "sdss_r", "sdss_i", "wise_w1", "wise_w2"]
BARE_SSP = "fsps_prsc_miles_chabrier"
RTOL = 1e-9
_HAT_KEYS = ("agn_phot_lnu_precomp", "agn_restband_lnu_precomp", "agn_spec_lnu_precomp")


def _observation(kind):
    """No filters for ``composable_nophot``: the 6 and 12 um logs then come from the SED itself."""
    if kind == "composable_nophot":
        return Observation(spectroscopy=Spectroscopy(wave_obs=np.linspace(4000.0, 9000.0, 120)))
    return Observation(photometry=Photometry.from_names(BANDS))


def _config(kind):
    config = recipes.agn_panchromatic()
    if kind == "monolithic":
        config["agn"] = {"type": "skirtor", "all_params": Fixed(DEFAULT)}
    return config


def _state(kind, forced):
    """Evaluate the chain at the prior draw, with the unit forced on every component or off."""
    jax.clear_caches()
    model = SEDModel.build(
        ssp_data=tengri.load_ssp(BARE_SSP),
        observation=_observation(kind),
        **_config(kind),
    )
    params = {
        k: jnp.asarray(float(v))
        for k, v in dict(model.spec.sample(jax.random.PRNGKey(0))).items()
        if k in model.spec.free_params
    }
    if not forced:
        return model.predict_state(params)
    with force_sed_unit_log10(SED_UNIT_LOG10_F32):
        return model.predict_state(params)


@pytest.mark.parametrize("kind", ["monolithic", "composable", "composable_nophot"])
def test_agn_forced_unit_reproduces_the_unit_zero_outputs(monkeypatch, kind):
    plain = _state(kind, forced=False)
    assert plain.sed_unit_log10 == 0.0
    model = SEDModel.build(
        ssp_data=tengri.load_ssp(BARE_SSP),
        observation=_observation(kind),
        **_config(kind),
    )
    for component in model._full_state_chain():
        if not getattr(type(component), "supports_sed_unit", False):
            monkeypatch.setattr(type(component), "supports_sed_unit", True, raising=False)
    forced = _state(kind, forced=True)
    # Not vacuous: the chain really ran in hat units.
    assert forced.sed_unit_log10 == SED_UNIT_LOG10_F32

    hat_keys = [
        k
        for k in plain.derived
        if k.startswith("sed_agn") or k in _HAT_KEYS
        if k in forced.derived
    ]
    assert "sed_agn" in hat_keys
    for key in hat_keys:
        want = np.asarray(plain.derived[key], dtype=float)
        got = np.asarray(forced.derived[key], dtype=float) * 2.0**100
        scale = np.max(np.abs(want)) or 1.0
        np.testing.assert_allclose(got, want, rtol=0, atol=RTOL * scale, err_msg=key)

    for key in ("L_2500_intrinsic", "L_4400_intrinsic"):
        np.testing.assert_allclose(
            np.asarray(forced.derived[key], dtype=float),
            np.asarray(plain.derived[key], dtype=float),
            rtol=0,
            atol=RTOL * (np.max(np.abs(np.asarray(plain.derived[key], dtype=float))) or 1.0),
            err_msg=key,
        )

    log_keys = [
        k
        for k in plain.derived
        if (k.startswith("log_L_agn") or k in ("log_L_6um", "log_L_12um"))
        and np.ndim(plain.derived[k]) == 0
        and np.isfinite(float(plain.derived[k]))
    ]
    assert log_keys
    for key in log_keys:
        np.testing.assert_allclose(
            float(forced.derived[key]), float(plain.derived[key]), rtol=0, atol=RTOL, err_msg=key
        )


def _table_band_fluxes(unit):
    """``agn_phot_lnu_precomp`` / ``agn_restband_lnu_precomp`` of the registry-band-table AGN.

    ``predict_state`` does not thread the model's template data, so the AGN component is applied
    directly with it, as the precompute reader does.
    """
    from tengri.forward.orchestrator import slice_params_for_component
    from tengri.protocols.component import ForwardState
    from tests.contract.test_agn_precompute_table_wired import (
        _GATE_FAMILY,
        FAMILIES,
        _band_table,
        _model,
        _wavepre,
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = _model(FAMILIES[_GATE_FAMILY], _wavepre())
    # Not vacuous: the registry built the table, so the AGN reads it.
    assert _band_table(model) is not None
    agn = next(c for c in model._full_state_chain() if c.name == "agn")
    full = dict(model.spec.get_fixed_values())
    for k in model.spec.free_params:
        dist = model.spec.get_distribution(k)
        full[k] = jnp.asarray(0.5 * (float(dist.lo) + float(dist.hi)))
    wave = model._rest_wavelength
    state = ForwardState(wave=wave, sed_observed=jnp.ones_like(wave), sed_unit_log10=unit)
    out = agn.apply(
        state, slice_params_for_component(agn, full), template_data=model._template_data_for_jit()
    )
    return {
        k: np.asarray(out.derived[k], dtype=float)
        for k in ("agn_phot_lnu_precomp", "agn_restband_lnu_precomp")
    }


def test_registry_band_table_is_published_in_the_unit():
    """The table's physical band fluxes are published as ``flux / U``."""
    plain = _table_band_fluxes(0.0)
    forced = _table_band_fluxes(SED_UNIT_LOG10_F32)
    for key, want in plain.items():
        np.testing.assert_allclose(forced[key] * 2.0**100, want, rtol=1e-9, atol=0.0, err_msg=key)

# SPDX-License-Identifier: BSD-3-Clause
"""The float32 SED unit changes no physical output on the non-L_ir-factored dust-IR models (#1388).

``bosa``, ``dh02_ce01`` and ``energy_balance_split`` have ``factors_l_ir = False``, so
``EmissionComponent.apply`` creates a physical L_nu with ``predict(...)`` and converts it to hat
units: the ``sed_ir / 2.0**100`` and ``_hat_published`` pair in each of its two branches, the
WavePrecomp branch (``_component_base.py`` ~608, the ``approx=WavePrecomp()`` recipe default, the
"precomp" row) and the per-pixel exact branch (~663, the ``approx=None`` "exact" row).
Each row builds ``recipes.star_forming_photometry()`` with the template swapped in,
runs plain float64 and with the unit forced, and demands the forced outputs reproduce the
unit-0 outputs to 1e-9 of scale. A
template that leaves a physical L_nu unconverted is off by 30 dex.

Mutation-checked per row: dropping ``sed_ir / 2.0**100`` in one branch fails only that row.
The published "/Hz" families are compared as ``forced == plain / 2**100``, so dropping the
``_hat_published`` calls fails too.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import tengri
from tengri import DEFAULT, Fixed, Observation, Photometry, SEDModel, recipes
from tengri.utils.scale import SED_UNIT_LOG10_F32, force_sed_unit_log10

from .test_sed_unit_forced_consistency import BANDS, BARE_SSP, RTOL

pytestmark = [pytest.mark.regression_bug, pytest.mark.slow]

TEMPLATES = ["bosa", "dh02_ce01", "energy_balance_split"]


def _hz_published(model):
    """Names of the L_nu-valued ("/Hz") families the dust-IR component publishes."""
    from tengri.components.dust.emission._component_base import EmissionComponent

    names = set()
    for comp in model._full_state_chain():
        if isinstance(comp, EmissionComponent):
            names |= {k for k, u in comp._published_units().items() if "/Hz" in u}
    return names


def _evaluate(template, approx_kind):
    recipe = recipes.star_forming_photometry()
    recipe["dust_emission"] = {"type": template, "all_params": Fixed(DEFAULT)}
    if approx_kind == "exact":
        recipe["approx"] = None
    model = SEDModel.build(
        ssp_data=tengri.load_ssp(BARE_SSP),
        observation=Observation(photometry=Photometry.from_names(BANDS)),
        **recipe,
    )
    params = {
        k: jnp.asarray(float(v))
        for k, v in dict(model.spec.sample(jax.random.PRNGKey(0))).items()
        if k in model.spec.free_params
    }
    state = model._predict_state_scaled(params)
    out = {
        "photometry": np.asarray(model.predict_photometry(params), dtype=float),
        "rest_sed": np.asarray(model.predict_rest_sed(params).sed, dtype=float),
    }
    for key, value in state.derived.items():
        if key.startswith("log_") and np.ndim(value) == 0 and np.isfinite(float(value)):
            out[key] = np.asarray(float(value))
    hz = _hz_published(model)
    published = {
        f"derived:{k}": np.asarray(v, dtype=float)
        for k, v in state.derived.items()
        if k in hz and np.ndim(v) > 0
    }
    return state.sed_unit_log10, out, published


@pytest.mark.parametrize("approx_kind", ["precomp", "exact"])
@pytest.mark.parametrize("template", TEMPLATES)
def test_forced_unit_reproduces_the_unit_zero_outputs(template, approx_kind):
    try:
        tengri.load_ssp(BARE_SSP)
    except FileNotFoundError as exc:
        pytest.skip(f"bare SSP {BARE_SSP!r} not on disk: {exc}")
    jax.clear_caches()
    unit0, plain, pub0 = _evaluate(template, approx_kind)
    assert unit0 == 0.0
    jax.clear_caches()
    with force_sed_unit_log10(SED_UNIT_LOG10_F32):
        unit, forced, pub = _evaluate(template, approx_kind)
    # Not vacuous: the chain really ran in hat units.
    assert unit == SED_UNIT_LOG10_F32
    assert set(plain) == set(forced)
    for key in plain:
        scale = np.max(np.abs(plain[key])) or 1.0
        np.testing.assert_allclose(
            forced[key],
            plain[key],
            rtol=0,
            atol=RTOL * scale,
            err_msg=f"{template}/{approx_kind}:{key}",
        )
    # The published "/Hz" families sit in state.derived in hat units: forced == plain / 2**100.
    # Dropping the ``_hat_published`` calls leaves them physical and fails here.
    assert pub0.keys() == pub.keys()
    assert pub, f"{template}/{approx_kind}: no published /Hz family was compared (vacuous)"
    for key in pub0:
        np.testing.assert_allclose(
            pub[key],
            pub0[key] / 2.0**100,
            rtol=1e-9,
            atol=0.0,
            err_msg=f"{template}/{approx_kind}:{key}",
        )

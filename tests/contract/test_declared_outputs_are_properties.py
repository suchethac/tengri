# SPDX-License-Identifier: BSD-3-Clause
"""Contract: every scalar output a dust emission component declares is
reachable as a property (#3144).

A component's ``outputs`` dict (collected into ``_outputs_tuple`` by
``SEDModelComponent.__init_subclass__``) lists the derived keys it publishes.
Every scalar key a dust emission backend publishes must be queryable through
the property API: either it is a registered property on the active
``dust_emission`` chain component, or the backend's publishing condition is off
(for ``log_L_ir_emergent`` that means ``diffuse_screen`` is False). Array-valued
SED outputs (``sed_*``) are not scalar properties.

This is the regression guard for #3144: a declared output that is neither a
registered property nor conditionally unpublished is a silent failure — the
model publishes a quantity no caller can reach through
:meth:`SEDModel.predict_properties`.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from tengri import DEFAULT, Fixed, SEDModel, list_dust_emission_models
from tests._data_skip import requires_pahspec

pytestmark = pytest.mark.contract


def _dust_emission_model_kwargs() -> dict:
    """Shared SFH / attenuation / dust emission build kwargs (mirrors
    tests/contract/test_dust_emission_umean_output.py)."""
    return dict(
        met={"type": "delta", "logzsol": Fixed(0.0), "all_params": Fixed(DEFAULT)},
        sfh={
            "type": "delayed",
            "tau_gyr": Fixed(1.0),
            "age_gyr": Fixed(5.0),
            "log_total_mass": Fixed(10.0),
            "all_params": Fixed(DEFAULT),
        },
        dust_attenuation={
            "type": "two_component",
            "law_bc": "power_law",
            "law_diff": "power_law",
            "tau_bc": Fixed(0.2),
            "tau_diff": Fixed(0.5),
            "all_params": Fixed(DEFAULT),
        },
        neb={"type": "none"},
        redshift=Fixed(0.0),
    )


def _build_dust_emission_model(ssp, emission_type, diffuse_screen=False):
    """Build a model with one dust emission backend; None if its data file is missing."""
    kwargs = dict(_dust_emission_model_kwargs())
    kwargs["dust_emission"] = {"type": emission_type, "all_params": Fixed(DEFAULT)}
    if diffuse_screen:
        kwargs["dust_emission"]["diffuse_screen"] = True
    try:
        return SEDModel.build(ssp_data=ssp, **kwargs)
    except FileNotFoundError:
        return None


class TestDeclaredOutputsReachable:
    """End-to-end: dust-emission outputs declared in ``outputs`` are reachable
    through the property API (#3144)."""

    @pytest.fixture
    def emergent_model(self, synthetic_ssp_wide):
        """modified_blackbody with the diffuse screen on, publishing
        log_L_ir_emergent."""
        return _build_dust_emission_model(
            synthetic_ssp_wide, "modified_blackbody", diffuse_screen=True
        )

    @pytest.fixture
    def lir_emission_model(self, synthetic_ssp_wide):
        """draine2021_pah, publishing L_ir_emission."""
        return _build_dust_emission_model(synthetic_ssp_wide, "draine2021_pah")

    @pytest.fixture
    def umean_model(self, synthetic_ssp_wide):
        """draine_li2014, publishing dust_umean."""
        return _build_dust_emission_model(synthetic_ssp_wide, "draine_li2014")

    def test_log_L_ir_emergent_is_a_property(self, emergent_model):
        """log_L_ir_emergent is listed and equals state.derived."""
        assert emergent_model is not None
        assert "log_L_ir_emergent" in emergent_model.available_properties
        params = emergent_model.spec.sample(jax.random.PRNGKey(0))
        props = emergent_model.predict_properties(params, names=("log_L_ir_emergent",))
        state = emergent_model.predict_state(params)
        value = props["log_L_ir_emergent"]
        assert jnp.isfinite(value)
        assert float(value) == float(state.derived["log_L_ir_emergent"])

    @requires_pahspec
    def test_L_ir_emission_is_a_property(self, lir_emission_model):
        """L_ir_emission is listed and equals state.derived."""
        assert lir_emission_model is not None
        assert "L_ir_emission" in lir_emission_model.available_properties
        params = lir_emission_model.spec.sample(jax.random.PRNGKey(0))
        props = lir_emission_model.predict_properties(params, names=("L_ir_emission",))
        state = lir_emission_model.predict_state(params)
        value = props["L_ir_emission"]
        assert jnp.isfinite(value)
        assert float(value) == float(state.derived["L_ir_emission"])

    def test_dust_umean_is_a_property(self, umean_model):
        """dust_umean is listed and equals state.derived."""
        assert umean_model is not None
        assert "dust_umean" in umean_model.available_properties
        params = umean_model.spec.sample(jax.random.PRNGKey(0))
        props = umean_model.predict_properties(params, names=("dust_umean",))
        state = umean_model.predict_state(params)
        value = props["dust_umean"]
        assert jnp.isfinite(value)
        assert float(value) == float(state.derived["dust_umean"])


# ─────────────────────────────────────────────────────────────────────
# Chain sweep: every registered dust emission backend
# ─────────────────────────────────────────────────────────────────────


def _dust_emission_chain(ssp, emission_type):
    """Build a model with one dust emission backend and return (model, chain).

    Returns (None, None) when the backend's data file is missing
    (FileNotFoundError). Building-block backends that cannot be a model's only
    dust emitter (energy_balanced=False) raise at build time and are skipped
    before the chain is built.
    """
    from tengri.parameters.groups import _dust_emission_component_class

    cls = _dust_emission_component_class(emission_type)
    if not getattr(cls, "energy_balanced", True):
        return None, None
    model = _build_dust_emission_model(ssp, emission_type)
    if model is None:
        return None, None
    return model, model._build_component_chain()


@pytest.mark.parametrize(
    "emission_type",
    [
        pytest.param(name, marks=requires_pahspec) if name == "draine2021_pah" else name
        for name in list_dust_emission_models().names()
    ],
)
def test_every_declared_dust_emission_output_is_reachable(synthetic_ssp_wide, emission_type):
    """Each scalar output a dust emission backend declares is a property, unless
    its publishing condition is off (log_L_ir_emergent needs diffuse_screen)."""
    model, chain = _dust_emission_chain(synthetic_ssp_wide, emission_type)
    if model is None:
        pytest.skip(f"{emission_type}: building block or dust emission data file is missing")

    dust_emission = None
    for component in chain:
        if getattr(component, "name", None) == "dust_emission":
            dust_emission = component
            break
    assert dust_emission is not None, (
        f"{emission_type}: no dust_emission component in the forward chain"
    )

    declared = {
        d.name
        for d in getattr(type(dust_emission), "_outputs_tuple", ())
        if not d.name.startswith("sed_")
    }
    for name in declared:
        if name == "log_L_ir_emergent" and not getattr(dust_emission, "diffuse_screen", False):
            continue  # publishing condition off: not a property on this model
        assert name in model.available_properties, (
            f"{emission_type} declares output {name!r}, but it is not a registered "
            f"property reachable via predict_properties. Register it or mark its "
            f"publishing condition off."
        )

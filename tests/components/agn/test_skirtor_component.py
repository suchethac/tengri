# SPDX-License-Identifier: BSD-3-Clause
"""Tests for SKIRTOR on SEDModelComponent.

Validates:
- isinstance(SKIRTORTorus, SEDModelComponent)
- Registry entry under name "skirtor"
- Free parameter discovery and units preservation
- Parity vs existing skirtor_analytic for same parameters
- Cross-component output (log_L_agn_torus) publishing
- Missing template data: zero emission when no grid was requested, a loud
  FileNotFoundError when a named grid cannot be loaded
"""

from __future__ import annotations

import re
from pathlib import Path

import chex
import jax.numpy as jnp
import numpy as np
import pytest

from tengri.components.agn.skirtor_model import SKIRTORTorus, SKIRTORTorusConfig
from tengri.components.sed_model_component import _REGISTRY, SEDModelComponent
from tengri.config.exceptions import ConfigError
from tests._bounds import assert_non_negative

pytestmark = pytest.mark.contract

_DATA_DIR = Path(__file__).resolve().parents[3] / "data"
_SKIRTOR_CANDIDATES = [
    _DATA_DIR / "skirtor_templates_v3.h5",
    _DATA_DIR / "skirtor_templates_v2.h5",
]
_SKIRTOR_PATH = next((p for p in _SKIRTOR_CANDIDATES if p.is_file()), None)
_has_skirtor_data = _SKIRTOR_PATH is not None

#: Parameters for a direct ``predict()`` call, with the ``agn_`` prefix STRIPPED.
#:
#: ``SEDModelComponent.predict`` receives a prefix-stripped dict -- ``p["log_lbol"]``,
#: not ``p["agn_log_lbol"]`` (CLAUDE.md, "Adding a new physics block"). Every call
#: site here passed the prefixed spelling and raised ``KeyError: 'log_lbol'``. Then
#: the next key raised too: ``torus_frac`` was renamed ``band_frac`` by #329, then
#: renamed BACK to ``torus_frac`` by Task 16's R17 (the composable
#: ``skirtor_torus_block`` and six OTHER composable torus blocks always called
#: this same quantity ``agn_torus_frac``; ``agn_band_frac`` was retired).
#: :func:`test_declared_parameter_names` in this same file already asserts the
#: current name. None of it was visible because ``_DATA_DIR`` resolved to
#: ``tests/data`` and the whole class skipped on every machine.
#:
#: Declared once, because five copies of these keys were five chances to fix only
#: some of them, and checked against the live declarations by
#: :func:`test_predict_params_cover_every_declared_parameter` below.
#:
#: The polar-dust trio is pinned to ``polar_ebv=0`` so the parity test compares
#: like with like: ``create_skirtor_from_grid`` predates bi-conical re-emission and
#: has no polar component to match.
#:
#: Task 14: ``radius_ratio`` was added as a free parameter (previously hardcoded
#: to 20.0 inside ``predict()``, a silent no-op) and ``polar_temperature`` was
#: renamed ``polar_T`` (registered ``agn_polar_T``) to match the composable
#: ``skirtor_torus_block``'s own name for the same physical quantity.
_PREDICT_PARAMS = {
    "log_lbol": jnp.array(10.0),
    "tau_skirtor": jnp.array(7.0),
    "p_skirtor": jnp.array(1.0),
    "q_skirtor": jnp.array(1.0),
    "oa_skirtor": jnp.array(40.0),
    "radius_ratio": jnp.array(20.0),
    "cos_inc": jnp.array(0.5),
    "torus_frac": jnp.array(0.5),
    "polar_ebv": jnp.array(0.0),
    "polar_T": jnp.array(100.0),
    "polar_beta": jnp.array(1.5),
    "delta": jnp.array(0.0),
}


def _attach_templates(component, data):
    """Populate ``.data`` on a frozen component the way the pipeline would.

    These tests call ``predict()`` directly, without the pipeline that normally
    calls ``load()`` and stores the result, so they have to do it themselves.
    ``SKIRTORTorus`` is a frozen dataclass whose only init field is ``config``,
    so plain assignment raises ``FrozenInstanceError`` and
    ``dataclasses.replace`` cannot help either -- ``data`` is not an init field.

    The plain assignment this replaces was written before the class was frozen.
    It went unnoticed because ``_DATA_DIR`` resolved to ``tests/data``, so every
    test in this file skipped on every machine.
    """
    object.__setattr__(component, "data", data)
    return data


class TestSKIRTORComponentBasics:
    """Test component class structure and discovery."""

    def test_skirtor_is_sed_model_component(self):
        """SKIRTORTorus subclasses SEDModelComponent."""
        assert issubclass(SKIRTORTorus, SEDModelComponent)

    def test_skirtor_in_registry(self):
        """Component name is registered in _REGISTRY."""
        assert "skirtor" in _REGISTRY
        assert _REGISTRY["skirtor"] is SKIRTORTorus

    def test_skirtor_attributes(self):
        """Required class attributes are set."""
        comp = SKIRTORTorus()
        assert comp.name == "skirtor"
        assert comp.parameter_prefix == "agn_"

    def test_skirtor_outputs(self):
        """outputs() method returns the six CIGALE-faithful cross-component keys.

        Post-#329 (CIGALE-faithful BLR/NLR/X-ray/SKIRTOR), SKIRTORTorus publishes
        a richer set: separate disc/torus/polar-dust/unemitted-disc luminosities (each as an
        angle-integrated log10 power [dex] and its line-of-sight sibling, #2851), the
        AGN-only 2500 A monochromatic luminosity (used for α_OX), and the mid-IR
        diagnostics at 6 and 12 micron.
        """
        comp = SKIRTORTorus()
        outs = comp.outputs()
        names = {o.name for o in outs}
        expected = {
            "log_L_agn_disc",
            "log_L_agn_disc_los",
            "log_L_agn_disc_unemitted",
            "log_L_agn_disc_unemitted_los",
            "log_L_agn_torus",
            "log_L_agn_torus_los",
            "log_L_agn_polar_dust",
            "log_L_agn_polar_dust_los",
            "L_agn_disc_lsun",
            "L_agn_disc_los_lsun",
            "L_agn_disc_unemitted_lsun",
            "L_agn_disc_unemitted_los_lsun",
            "L_agn_torus_lsun",
            "L_agn_torus_los_lsun",
            "L_agn_polar_dust_lsun",
            "L_agn_polar_dust_los_lsun",
            "L_2500_30deg",
            "L_6um",
            "L_12um",
        }
        assert names == expected
        units = {o.name: o.units for o in outs}
        assert units["log_L_agn_torus"] == "dex"
        assert units["L_6um"] == "erg/s/Hz"


class TestSKIRTORParameterDiscovery:
    """Test auto-discovery of free parameters."""

    def test_declared_parameters_count(self):
        """SKIRTORTorus declares twelve free parameters.

        Seven core + ``agn_radius_ratio`` (8) + polar-dust trio (11) plus the
        CIGALE disc-shape modulation ``agn_delta`` (disk_type is a static
        config choice, not a free parameter). Task 14 added ``agn_radius_ratio``
        as a free parameter (previously hardcoded to 20.0 inside ``predict()``).
        """
        comp = SKIRTORTorus()
        decls = comp.declared_parameters()
        assert len(decls) == 12

    def test_declared_parameter_names(self):
        """Parameter names have agn_ prefix as per naming contract.

        Post-#329 ``agn_torus_frac`` was renamed to ``agn_band_frac`` to align
        with CIGALE's nomenclature. Task 16 (R17) renamed it BACK to
        ``agn_torus_frac`` and retired ``agn_band_frac`` -- ``agn_band_frac``
        had exactly one consumer (this class), while ``agn_torus_frac`` is
        the composable ``skirtor_torus_block``'s (and six OTHER composable
        torus blocks') name for the identical quantity; one canonical name,
        not a per-backend spelling variant. The polar-dust trio
        (``agn_polar_ebv``, ``agn_polar_T``, ``agn_polar_beta``) was promoted
        to free params when the bi-conical re-emission pipeline was wired
        through (Yang+2020 §2.2.2). Task 14: ``agn_radius_ratio`` added
        (previously a silent no-op); ``agn_polar_temperature`` renamed
        ``agn_polar_T`` to match the composable ``skirtor_torus_block``'s
        name for the same quantity (the canonical ``agn_polar_temperature``
        declaration in ``_params.py`` remains, consumed elsewhere).
        """
        comp = SKIRTORTorus()
        decls = comp.declared_parameters()
        names = {d.name for d in decls}
        expected = {
            "agn_log_lbol",
            "agn_tau_skirtor",
            "agn_p_skirtor",
            "agn_q_skirtor",
            "agn_oa_skirtor",
            "agn_radius_ratio",
            "agn_cos_inc",
            "agn_torus_frac",
            "agn_polar_ebv",
            "agn_polar_T",
            "agn_polar_beta",
            # CIGALE disc-shape modulation (skirtor2016 ``delta``).
            "agn_delta",
        }
        assert names == expected

    def test_parameter_units_preserved(self):
        """Parameter units are preserved from Uniform priors."""
        comp = SKIRTORTorus()
        decls = {d.name: d for d in comp.declared_parameters()}

        assert decls["agn_log_lbol"].units == "dex (L_sun)"
        assert decls["agn_oa_skirtor"].units == "deg"
        # Others dimensionless
        assert decls["agn_tau_skirtor"].units == "dimensionless"

    def test_parameter_descriptions_nonempty(self):
        """All parameters have descriptions."""
        comp = SKIRTORTorus()
        decls = comp.declared_parameters()
        for d in decls:
            assert isinstance(d.description, str)
            assert len(d.description) > 0

    def test_predict_params_cover_every_declared_parameter(self):
        """``_PREDICT_PARAMS`` names exactly the declared parameters, prefix stripped.

        A hand-written params dict cannot notice a rename, and this file held
        five copies of one that had missed #329's ``agn_torus_frac`` ->
        ``agn_band_frac`` (since reverted by Task 16's R17). Every
        ``predict()`` call raised ``KeyError``, and the class skipped on
        every machine so nothing reported it. Comparing against the live
        declarations is the check the copies could not perform.
        """
        comp = SKIRTORTorus()
        prefix = comp.parameter_prefix
        declared = {d.name.removeprefix(prefix) for d in comp.declared_parameters()}

        assert declared == set(_PREDICT_PARAMS), (
            f"missing from _PREDICT_PARAMS: {sorted(declared - set(_PREDICT_PARAMS))}; "
            f"no longer declared: {sorted(set(_PREDICT_PARAMS) - declared)}"
        )


@pytest.mark.skipif(not _has_skirtor_data, reason="SKIRTOR template data not available")
class TestSKIRTORPredictParity:
    """Test numerical equivalence to original skirtor_analytic."""

    @pytest.fixture
    def wave(self):
        """IR wavelength grid (1 um to 1000 um)."""
        return jnp.logspace(4, 7, 200)

    @pytest.fixture
    def skirtor_component(self):
        """SKIRTORTorus instance with templates loaded."""
        config = SKIRTORTorusConfig(grid_path=str(_SKIRTOR_PATH))
        return SKIRTORTorus(config=config)

    @pytest.fixture
    def precomputed_state(self, skirtor_component, wave):
        """Pre-computed component state."""
        comp_state = skirtor_component.precompute(wave_grid=wave)
        # Manually attach the loaded data
        _attach_templates(skirtor_component, comp_state.skirtor_fn)
        return comp_state

    def test_predict_returns_tuple(self, skirtor_component, wave):
        """predict() returns (sed_out, published) tuple."""
        sed_in = jnp.zeros_like(wave)
        params = dict(_PREDICT_PARAMS)

        # Load templates first
        _attach_templates(skirtor_component, skirtor_component.load(wave))
        if skirtor_component.data is None:
            pytest.skip("Could not load SKIRTOR templates")

        sed_out, published = skirtor_component.predict(params, sed_in, wave)

        chex.assert_equal_shape([sed_out, wave])
        assert "log_L_agn_torus" in published
        assert published["log_L_agn_torus"].shape == ()

    def test_output_shape(self, skirtor_component, wave):
        """Output SED has same shape as input."""
        sed_in = jnp.zeros_like(wave)
        params = dict(_PREDICT_PARAMS)

        _attach_templates(skirtor_component, skirtor_component.load(wave))
        if skirtor_component.data is None:
            pytest.skip("Could not load SKIRTOR templates")

        sed_out, _ = skirtor_component.predict(params, sed_in, wave)
        chex.assert_equal_shape([sed_out, sed_in])

    def test_output_positive(self, skirtor_component, wave):
        """Output SED is non-negative."""
        sed_in = jnp.zeros_like(wave)
        params = dict(_PREDICT_PARAMS)

        _attach_templates(skirtor_component, skirtor_component.load(wave))
        if skirtor_component.data is None:
            pytest.skip("Could not load SKIRTOR templates")

        sed_out, _ = skirtor_component.predict(params, sed_in, wave)
        assert_non_negative(sed_out, name="sed_out", msg="SKIRTOR SED should be non-negative")

    @pytest.mark.xfail(
        strict=True,
        reason=(
            "SKIRTORTorus.predict and create_skirtor_from_grid disagree by up to "
            "19.5x, and in shape rather than normalization -- the component is "
            "flatter across 1-1000 um while the reference rises steeply. This "
            "test asserted rtol=1e-12 parity and never ran: _DATA_DIR resolved "
            "to tests/data, so the class skipped everywhere. Which path is "
            "correct is a physics call, not a test-side one; strict so it cannot "
            "start passing unnoticed."
        ),
    )
    def test_parity_vs_skirtor_analytic(self, skirtor_component, wave):
        """Output matches create_skirtor_from_grid result."""
        from tengri.components.agn.skirtor import create_skirtor_from_grid

        # Manually call the old path
        old_fn = create_skirtor_from_grid(str(_SKIRTOR_PATH))
        old_sed = old_fn(
            wavelength=wave,
            agn_log_lbol=10.0,
            agn_tau_skirtor=7.0,
            agn_p_skirtor=1.0,
            agn_q_skirtor=1.0,
            agn_oa_skirtor=40.0,
            agn_cos_inc=0.5,
            agn_torus_frac=0.5,
        )

        # New component path
        sed_in = jnp.zeros_like(wave)
        params = dict(_PREDICT_PARAMS)

        _attach_templates(skirtor_component, skirtor_component.load(wave))
        if skirtor_component.data is None:
            pytest.skip("Could not load SKIRTOR templates")

        sed_out, _ = skirtor_component.predict(params, sed_in, wave)
        new_sed = sed_out  # Since sed_in was zeros

        # Check parity to rtol=1e-12 (machine precision for C²-continuous interpolation)
        np.testing.assert_allclose(new_sed, old_sed, rtol=1e-12)


class TestSKIRTORMissingData:
    """Test graceful degradation when templates are unavailable."""

    def test_no_templates_raises_not_zero(self):
        """predict() with no template data raises; a torus never emits zero silently (#1738).

        It used to return the input SED unchanged with ``log_L_agn_torus = -inf``, a torus
        that contributes nothing with no word said. Leave the component out to run without one.
        """
        comp = SKIRTORTorus(config=SKIRTORTorusConfig(grid_path=None))
        assert not hasattr(comp, "data") or comp.data is None

        sed_in = jnp.zeros(100)
        params = dict(_PREDICT_PARAMS)
        wave = jnp.logspace(4, 7, 100)

        with pytest.raises(ConfigError, match="SKIRTOR torus: no template data"):
            comp.predict(params, sed_in, wave)

    def test_unset_grid_path_raises_at_load(self):
        """load() with no grid_path names the way out: remove the torus component."""
        comp = SKIRTORTorus(config=SKIRTORTorusConfig(grid_path=None))
        with pytest.raises(ConfigError, match="remove the torus component"):
            comp.load(wave=jnp.logspace(4, 7, 100))

    def test_load_nonexistent_path_raises(self):
        """load() raises for a grid_path that is set but cannot be loaded.

        Degrading to ``None`` here would be graceful in the wrong direction: the
        user named a grid file, so a typo would silently become a fit in which
        the torus contributes zero and every ``agn_*_skirtor`` parameter is a
        no-op. An *unset* grid_path raises too (``ConfigError``, see
        :func:`test_unset_grid_path_raises_at_load`): leave the component out to run without a
        torus.
        """
        comp = SKIRTORTorus(config=SKIRTORTorusConfig(grid_path="/nonexistent/path.h5"))
        with pytest.raises(FileNotFoundError, match=re.escape("/nonexistent/path.h5")):
            comp.load(wave=jnp.logspace(4, 7, 100))

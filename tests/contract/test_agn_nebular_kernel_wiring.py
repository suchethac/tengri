# SPDX-License-Identifier: BSD-3-Clause
"""Test AGN-nebular emitter wiring into the forward kernel.

Tests that BLR-Gaussian and NLR-Gaussian emitters are properly wired,
with default-off behavior.
"""

import pytest

pytestmark = pytest.mark.contract


class TestAGNNebularConfigFlags:
    """Test that AGN-nebular config flags work correctly."""

    def test_agn_config_creation(self):
        """Test that AGNConfig() carries the six remaining field defaults."""
        from tengri.config import AGNConfig

        cfg = AGNConfig()
        assert cfg.disc == "multicolor"
        assert cfg.torus == "skirtor"
        assert cfg.nlr == "analytic"
        assert cfg.blr is True
        assert cfg.polar_dust is False
        assert cfg.fe2 is False

    @pytest.mark.parametrize(
        ("name", "value"),
        [
            ("agn_blr_enabled", True),
            ("agn_blr_enabled", False),
            ("agn_blr_enabled", None),
            ("agn_nlr_gaussian_enabled", True),
            ("agn_nlr_gaussian_enabled", False),
            ("agn_nlr_gaussian_enabled", None),
            ("agn_nlr_backend", "feltre"),
            ("agn_nlr_backend", False),
            ("agn_nlr_backend", None),
        ],
    )
    def test_removed_flags_raise_type_error(self, name, value):
        """Removed AGNConfig keywords raise TypeError naming the replacement grammar."""
        from tengri.config import AGNConfig

        with pytest.raises(TypeError) as excinfo:
            AGNConfig(**{name: value})
        message = str(excinfo.value)
        assert name in message
        assert "agn={" in message

    def test_removed_names_are_not_fields(self):
        """The removed names are not dataclass fields of AGNConfig."""
        import dataclasses

        from tengri.config import AGNConfig

        field_names = {f.name for f in dataclasses.fields(AGNConfig)}
        assert "agn_blr_enabled" not in field_names
        assert "agn_nlr_gaussian_enabled" not in field_names
        assert "agn_nlr_backend" not in field_names

    def test_agn_config_validation(self):
        """Test AGNConfig validation."""
        from tengri.config import AGNConfig

        # Invalid nlr choice should raise
        with pytest.raises(ValueError, match=r"AGNConfig\.nlr"):
            AGNConfig(nlr="bogus")

    def test_free_params_exist(self):
        """Test that new free parameters are registered."""
        from tengri.parameters._builders import _resolve_lazy_bucket

        _AGN_PARAMS = _resolve_lazy_bucket("_AGN_PARAMS")

        # Check that the new params are in the registry
        assert "agn_blr_cf" in _AGN_PARAMS
        assert "agn_nlr_cf" in _AGN_PARAMS
        assert "agn_fe2_strength" in _AGN_PARAMS

    def test_sedmodel_accepts_agn_config(self):
        """Test that SEDModel can accept agn_config parameter."""
        from tengri import Parameters, SEDModel
        from tengri.config import AGNConfig

        spec = Parameters(redshift=0.1, mean_sfh_type=["dpl", "field"])

        # Should not raise when passing agn_config
        cfg = AGNConfig()
        # Just test the signature is accepted; skip full model build.
        # FileNotFoundError/AttributeError are expected from missing data; a
        # TypeError about an unexpected agn_config kwarg is a real failure.
        import contextlib

        with contextlib.suppress(FileNotFoundError, AttributeError):
            SEDModel(spec, None, agn_config=cfg)

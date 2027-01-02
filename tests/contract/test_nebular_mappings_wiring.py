# SPDX-License-Identifier: BSD-3-Clause
"""Test MAPPINGS Photo backend wiring through the build grammar.

Verifies the complete wiring path through SEDModel.build():
- Grammar translation in groups.py
- Config storage in Parameters
- Backend instantiation in sed_model.py
- Ionizing-source guards are preserved
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from tengri import DEFAULT, Fixed, SEDModel
from tengri.config.exceptions import ConfigError, TengriIOError
from tengri.observation import Observation, Photometry

pytestmark = pytest.mark.contract

MAPPINGS_BACKENDS = ["mappings", "mappings_agn"]


@pytest.mark.parametrize("backend_type", MAPPINGS_BACKENDS)
def test_bare_backend_warns_or_raises(ssp_data_fsps, backend_type):
    """Bare neb={'type': backend} raises depending on backend type.

    Both backends refuse at build time with clear errors:
    - Stellar: withheld by the grammar → ConfigError naming #2082
    - AGN: ValueError (model protocol surface incomplete)
    """
    obs = Observation(photometry=Photometry.from_names(["sdss_g", "sdss_r"]))

    if backend_type == "mappings":
        # Stellar backend is withheld: the grammar refuses it before any grid access
        with pytest.raises(ConfigError, match="#2082"):
            SEDModel.build(
                ssp_data=ssp_data_fsps,
                observation=obs,
                sfh={"type": "dpl", "all_params": Fixed(DEFAULT)},
                redshift=Fixed(0.1),
                neb={
                    "type": backend_type,
                },
            )
    elif backend_type == "mappings_agn":
        # AGN raises at build time due to protocol incompleteness
        with pytest.raises(ValueError, match="predict_nebular_sed"):
            SEDModel.build(
                ssp_data=ssp_data_fsps,
                observation=obs,
                sfh={"type": "dpl", "all_params": Fixed(DEFAULT)},
                redshift=Fixed(0.1),
                neb={
                    "type": backend_type,
                },
            )


@pytest.mark.parametrize("backend_type", MAPPINGS_BACKENDS)
def test_backend_builds_with_suppress(ssp_data_fsps, backend_type):
    """With ionizing_source_warning='suppress', building still refuses.

    Both backends refuse loudly at build time:
    - 'mappings': withheld by the grammar (ConfigError naming #2082)
    - 'mappings_agn': ValueError (model protocol surface incomplete, missing predict_nebular_sed)
    """
    obs = Observation(photometry=Photometry.from_names(["sdss_g", "sdss_r"]))

    if backend_type == "mappings":
        # Stellar backend is withheld before any grid access
        with pytest.raises(ConfigError) as exc_info:
            SEDModel.build(
                ssp_data=ssp_data_fsps,
                observation=obs,
                sfh={"type": "dpl", "all_params": Fixed(DEFAULT)},
                redshift=Fixed(0.1),
                neb={
                    "type": backend_type,
                    "ionizing_source_warning": "suppress",
                },
            )
        msg = str(exc_info.value)
        assert "#2082" in msg, "Issue reference not in error message"
        assert "withheld" in msg, "Withheld status not in error message"

    elif backend_type == "mappings_agn":
        # AGN backend refuses at build time due to missing protocol surface
        with pytest.raises(ValueError) as exc_info:
            SEDModel.build(
                ssp_data=ssp_data_fsps,
                observation=obs,
                sfh={"type": "dpl", "all_params": Fixed(DEFAULT)},
                redshift=Fixed(0.1),
                neb={
                    "type": backend_type,
                    "ionizing_source_warning": "suppress",
                },
            )
        # Verify the error message names the missing protocol surface
        msg = str(exc_info.value)
        assert "predict_nebular_sed" in msg, "Protocol surface not in error message"
        assert "#2082" in msg, "Issue reference not in error message"


def test_mappings_ionization_response(ssp_data_fsps):
    """MappingsPhotoStellarBackend is withheld in the grammar (Issue #2082)."""
    obs = Observation(photometry=Photometry.from_names(["sdss_g", "sdss_r"]))

    with pytest.raises(ConfigError) as exc_info:
        SEDModel.build(
            ssp_data=ssp_data_fsps,
            observation=obs,
            sfh={"type": "dpl", "all_params": Fixed(DEFAULT)},
            neb={
                "type": "mappings",
                "ionizing_source_warning": "suppress",
            },
            redshift=Fixed(0.1),
        )

    assert "#2082" in str(exc_info.value), "Issue reference not in error message"


def test_mappings_from_spec_rejects_incomplete_grid():
    """from_spec refuses the shipped grid (51.2% NaN) with TengriIOError naming #2082."""
    from tengri.components.nebular.mappings_photo import MappingsPhotoStellarBackend

    grid_path = Path(__file__).resolve().parents[2] / "data" / "flury2024_grids.h5"
    spec = SimpleNamespace(
        nebular_mappings_grid_path=str(grid_path),
        nebular_mappings_model=None,
        nebular_mappings_density=None,
        nebular_mappings_ionizing_source_warning="suppress",
    )

    try:
        with pytest.raises(TengriIOError) as exc_info:
            MappingsPhotoStellarBackend.from_spec(spec, None)
    except FileNotFoundError:
        pytest.skip(f"MAPPINGS grid not found: {grid_path}")

    msg = str(exc_info.value)
    assert "#2082" in msg
    assert "2656" in msg
    assert "5184" in msg
    assert "51.2%" in msg
    assert "scripts/build_flury2024_grids.py" in msg


def test_unknown_neb_key_refused(ssp_data_fsps):
    """Unknown keys in neb dict are refused at grammar validation."""
    obs = Observation(photometry=Photometry.from_names(["sdss_g", "sdss_r"]))

    with pytest.raises(ValueError, match="Unknown key 'densty'"):
        SEDModel.build(
            ssp_data=ssp_data_fsps,
            observation=obs,
            sfh={"type": "dpl", "all_params": Fixed(DEFAULT)},
            redshift=Fixed(0.1),
            neb={
                "type": "cue",
                "ionizing_combine": "per_age",
                "densty": "cpr",  # typo: should be 'density'
            },
        )


def test_mappings_model_in_registry():
    """'mappings' and 'mappings_agn' are registered as nebular backends."""
    from tengri.components.nebular import NEBULAR_MODELS

    assert "mappings" in NEBULAR_MODELS
    assert NEBULAR_MODELS["mappings"].callable is not None
    assert "mappings_agn" in NEBULAR_MODELS
    assert NEBULAR_MODELS["mappings_agn"].callable is not None


def test_mappings_in_list_nebular_backends():
    """tengri.list_nebular_backends() omits withheld 'mappings' and lists 'mappings_agn'."""
    from tengri import list_nebular_backends

    names = set(list_nebular_backends().names())
    assert "mappings" not in names
    assert "mappings_agn" in names


def test_mappings_precompute_registry():
    """Neither 'mappings' nor 'mappings_agn' are in precompute registry.

    Both MAPPINGS backends evaluate at runtime only due to adapter defect (#2078).
    """
    from tengri.forward.precompute.registry import registered_components

    components = registered_components()
    # Both backends use runtime evaluation only (defective adapters)
    assert "mappings" not in components
    assert "mappings_agn" not in components


def test_mappings_exact_path_predicts(ssp_data_fsps):
    """MappingsPhotoStellarBackend is withheld: building raises ConfigError naming #2082."""
    obs = Observation(photometry=Photometry.from_names(["sdss_g", "sdss_r"]))

    with pytest.raises(ConfigError) as exc_info:
        SEDModel.build(
            ssp_data=ssp_data_fsps,
            observation=obs,
            sfh={"type": "dpl", "all_params": Fixed(DEFAULT)},
            neb={
                "type": "mappings",
                "ionizing_source_warning": "suppress",
            },
            redshift=Fixed(0.1),
        )

    msg = str(exc_info.value)
    assert "#2082" in msg, "Issue reference not in error message"
    assert "withheld" in msg, "Withheld status not in error message"


def test_mappings_ionization_response_varies(ssp_data_fsps):
    """MappingsPhotoStellarBackend is withheld for any configuration (Issue #2082)."""
    from tengri.observation.filters import load_tophat_filter

    # Use a tophat filter that would capture ionization-sensitive lines (if it worked)
    filt = load_tophat_filter(6200 - 250, 6700 + 250, name="hbeta_oiii_z03")
    obs = Observation(photometry=Photometry(filters=[filt]))

    with pytest.raises(ConfigError) as exc_info:
        SEDModel.build(
            ssp_data=ssp_data_fsps,
            observation=obs,
            sfh={"type": "dpl", "all_params": Fixed(DEFAULT)},
            neb={
                "type": "mappings",
                "ionizing_source_warning": "suppress",
            },
            redshift=Fixed(0.3),
        )

    assert "#2082" in str(exc_info.value), "Issue reference not in error"

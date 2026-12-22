# SPDX-License-Identifier: BSD-3-Clause
"""A torus component without its template grid raises; it never emits zero silently (#1738).

``Silva04Torus``, ``CAT3DTorus`` and ``SKIRTORAgnfitterTorus`` used to swallow a missing or
unreadable grid and return ``None`` from ``load``, which made ``predict`` emit exactly zero.
``SKIRTORTorus`` already raised for a named grid that fails to load. All four now raise for an
unset ``grid_path`` too: "run without a torus" means leaving the component out.
"""

from __future__ import annotations

import pytest

from tengri.components.agn.cat3d_torus_model import CAT3DTorus, CAT3DTorusConfig
from tengri.components.agn.silva04_model import Silva04Torus, Silva04TorusConfig
from tengri.components.agn.skirtor_agnfitter_model import (
    SKIRTORAgnfitterTorus,
    SKIRTORAgnfitterTorusConfig,
)
from tengri.components.agn.skirtor_model import SKIRTORTorus, SKIRTORTorusConfig
from tengri.config.exceptions import ConfigError

pytestmark = pytest.mark.contract

TORI = [
    (Silva04Torus, Silva04TorusConfig),
    (CAT3DTorus, CAT3DTorusConfig),
    (SKIRTORAgnfitterTorus, SKIRTORAgnfitterTorusConfig),
    (SKIRTORTorus, SKIRTORTorusConfig),
]
IDS = [cls.__name__ for cls, _ in TORI]


@pytest.mark.parametrize(("cls", "cfg"), TORI, ids=IDS)
def test_unset_grid_path_raises(cls, cfg):
    with pytest.raises(ConfigError, match="remove the torus component"):
        cls(config=cfg(grid_path=None)).load(None)


@pytest.mark.parametrize(("cls", "cfg"), TORI, ids=IDS)
def test_a_missing_grid_file_raises_and_names_the_path(cls, cfg, tmp_path):
    missing = tmp_path / "no_such_grid.h5"
    with pytest.raises((ConfigError, FileNotFoundError)) as excinfo:
        cls(config=cfg(grid_path=str(missing))).load(None)
    assert str(missing) in str(excinfo.value)


@pytest.mark.parametrize(("cls", "cfg"), TORI, ids=IDS)
def test_predict_without_precompute_raises_instead_of_emitting_zero(cls, cfg):
    """No template data (``precompute()`` never ran) is an error from ``predict`` too (#1738)."""
    import jax.numpy as jnp

    component = cls(config=cfg(grid_path=None))
    wave = jnp.logspace(2, 5, 50)
    with pytest.raises(ConfigError, match="no template data"):
        component.predict({"log_lbol": 44.0}, jnp.zeros_like(wave), wave)

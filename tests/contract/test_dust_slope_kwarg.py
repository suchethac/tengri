# SPDX-License-Identifier: BSD-3-Clause
"""Contract test for the dust-slope keyword.

The attenuation-law keyword ``n_slope`` was renamed to ``dust_slope`` across all
dust laws. The old spelling is gone: ``n_slope=`` now raises ``TypeError``.
The new keyword ``dust_slope=`` works silently on ``power_law`` and other laws
that declare it.
"""

from __future__ import annotations

import jax.numpy as jnp
import pytest

from tengri import list_dust_laws
from tengri.components.dust.attenuation import conroy2010, power_law
from tengri.components.dust.laws._registry import (
    law_kwarg_names,
)

pytestmark = pytest.mark.contract


def test_new_keyword_is_silent():
    """New dust_slope keyword produces no DeprecationWarning."""
    import warnings

    wave = jnp.linspace(1000.0, 30000.0, 50)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        power_law(wave, dust_slope=-0.9)
    for warning in w:
        assert not issubclass(warning.category, DeprecationWarning)


def test_old_keyword_raises_typeerror():
    """The removed n_slope keyword raises TypeError naming n_slope."""
    wave = jnp.linspace(1000.0, 30000.0, 50)
    with pytest.raises(TypeError, match="n_slope"):
        power_law(wave, n_slope=-0.9)


def test_registry_reports_only_the_new_name():
    """Registry law_kwarg_names reports correct names per law.

    power_law uses dust_slope (not n_slope). conroy2010 (#2522) replaced it
    with dust_bump_strength.
    """
    # power_law still uses dust_slope
    assert "dust_slope" in law_kwarg_names("power_law")
    assert "n_slope" not in law_kwarg_names("power_law")
    # conroy2010 uses dust_bump_strength (issue #2522)
    assert "dust_bump_strength" in law_kwarg_names("conroy2010")
    assert "dust_slope" not in law_kwarg_names("conroy2010")
    assert "n_slope" not in law_kwarg_names("conroy2010")


def test_conroy2010_replaced_dust_slope_with_bump_strength():
    """conroy2010 (issue #2522) replaced dust_slope with dust_bump_strength.

    Unlike power_law, conroy2010 implements CCM89 (Cardelli curve) with a
    scalable 2175 Å bump. It takes dust_bump_strength (0-1 scale of bump)
    not dust_slope (power-law tail).
    """
    wave = jnp.linspace(1000.0, 30000.0, 50)
    # Verify conroy2010 takes dust_bump_strength, not dust_slope or n_slope
    bumped = conroy2010(wave, dust_Rv=3.1, dust_bump_strength=1.0)
    bumpless = conroy2010(wave, dust_Rv=3.1, dust_bump_strength=0.0)
    assert bumped.shape == wave.shape
    assert not jnp.allclose(bumped, bumpless)


def test_list_laws_runs():
    """list_laws() returns a non-empty listing."""
    laws = list_dust_laws()
    assert len(laws) > 0

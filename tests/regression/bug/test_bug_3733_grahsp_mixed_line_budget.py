# SPDX-License-Identifier: BSD-3-Clause
"""Mixed GRAHSP discs budget each selected line block once above the cut (#3733)."""

import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri.components.agn.blocks._protocol import AGN_BLOCKS
from tengri.components.agn.blocks.runner import (
    RecipeWarning,
    composable_agn_l_nu,
    validate_block_recipe,
)
from tengri.components.agn.grahsp.bolometric import BBB_BOL_CUT_NM
from tengri.utils.physics_constants import C_AA, L_SUN

pytestmark = pytest.mark.regression_bug

_LOG_LBOL = 12.0
_WAVE = np.geomspace(10 * BBB_BOL_CUT_NM, 1e8, 150_001)
_NU = C_AA / _WAVE
_STAGES = ("nlr", "blr", "feii")
_DISCS = ("grahsp_sbpl", "grahsp_netzer")


@pytest.fixture(scope="module")
def synthesizer_grids(tmp_path_factory):
    """Tiny on-disk grids with both lines and continuum straddling the budget cut."""
    tmp_path = tmp_path_factory.mktemp("synthesizer")
    axes = {
        "mass": [1.98841586e37, 1.98841586e39],
        "accretion_rate_eddington": [0.01, 1.0],
        "cosine_inclination": [0.0, 1.0],
        "metallicities": [0.001, 0.1],
        "ionisation_parameter": [0.001, 0.1],
        "hydrogen_density": [1e2, 1e11],
    }
    shape = (2,) * len(axes)
    wave = np.array([600.0, 800.0, 1000.0, 5000.0, 3e5, 5e5, 1e6])
    for stage in ("nlr", "blr"):
        with h5py.File(tmp_path / f"test_grid_agn-{stage}.hdf5", "w") as grid:
            for axis, nodes in axes.items():
                grid[f"axes/{axis}"] = nodes
            grid["lines/wavelength"] = [800.0, 4861.0, 6563.0]
            grid["lines/id"] = [b"H  1 800.000A", b"H  1 4861.00A", b"H  1 6563.00A"]
            grid["lines/luminosity"] = np.broadcast_to([0.12, 0.10, 0.06], (*shape, 3))
            grid["log10_specific_ionising_luminosity/HI"] = np.full(shape, 18.0)
            grid["spectra/wavelength"] = wave
            continuum = wave / C_AA * np.array([0.0, 0.04, 0.03, 0.04, 0.04, 0.03, 0.0])
            grid["spectra/nebular"] = np.broadcast_to(continuum, (*shape, wave.size))
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("TENGRI_SYNTHESIZER_AGN_GRID_DIR", str(tmp_path))
        yield


def _power(sed):
    """Power above the cut as a fraction of L_bol, by independent quadrature."""
    return -np.trapezoid(np.asarray(sed, dtype=np.float64) * _NU, np.log(_NU)) / (
        10**_LOG_LBOL * L_SUN
    )


def _recipe(disc, torus, **lines):
    return {
        "agn_disc_block": disc,
        "agn_torus_block": torus,
        "agn_attenuation_block": "none",
        **{f"agn_{stage}_block": lines.get(stage, "grahsp") for stage in _STAGES},
    }


@pytest.mark.parametrize("disc", _DISCS)
@pytest.mark.parametrize("torus, fraction", [("none", 0.0), ("simple", 0.2), ("simple", 1.0)])
@pytest.mark.parametrize(
    "stage, block",
    [
        (stage, block)
        for stage in _STAGES
        for block in sorted(AGN_BLOCKS[stage])
        if block != "none"
    ],
)
def test_registered_line_blocks_share_one_budget(disc, torus, fraction, stage, block, request):
    if block.startswith("synthesizer"):
        request.getfixturevalue("synthesizer_grids")
    sed, pieces = composable_agn_l_nu(
        jnp.asarray(_WAVE),
        _LOG_LBOL,
        **_recipe(disc, torus, **{stage: block}),
        agn_torus_frac=fraction,
        agn_norm="conserving",
        agn_cos_inc=1.0,
        return_components=True,
        **(
            {"agn_fe2_strength": 1.0}
            if block in ("analytic", "boroson_green") and stage != "nlr"
            else {}
        ),
    )
    assert _power(sed) == pytest.approx(1.0, abs=2e-6)
    assert _power(pieces["lines"]) > 0.0
    assert _power(pieces["disc"]) >= 0.0
    assert _power(pieces["torus"]) == pytest.approx(
        min(fraction, 1 - _power(pieces["lines"])), abs=2e-6
    )


def test_mixed_budget_preserves_fixed_lines_and_rescales_anchored_lines():
    recipe = _recipe("grahsp_sbpl", "none", nlr="analytic", blr="analytic", feii="grahsp")

    def powers(norm, selectors):
        _, pieces = composable_agn_l_nu(
            _WAVE, _LOG_LBOL, **selectors, agn_norm=norm, return_components=True
        )
        return _power(pieces["disc"]), _power(pieces["lines"])

    disc, lines = powers("independent", recipe)
    _, tied = powers("independent", {**recipe, "agn_nlr_block": "none"})
    fixed = lines - tied
    scale = (1 - fixed) / (disc + tied)
    conserving_disc, conserving_lines = powers("conserving", recipe)
    assert conserving_disc == pytest.approx(scale * disc, abs=2e-6)
    assert conserving_lines == pytest.approx(fixed + scale * tied, abs=2e-6)


def test_mixed_budget_jit_float32():
    recipe = _recipe("grahsp_netzer", "none", nlr="grahsp", blr="analytic", feii="boroson_green")

    @jax.jit
    def run(wave, strength):
        return composable_agn_l_nu(
            wave, _LOG_LBOL, **recipe, agn_norm="conserving", agn_fe2_strength=strength
        )

    with jax.enable_x64(False):
        sed = run(jnp.asarray(_WAVE, dtype=jnp.float32), jnp.float32(1.0))
    assert _power(sed) == pytest.approx(1.0, abs=1.5e-4)


def test_independent_warning_names_the_omitted_blocks():
    recipe = _recipe("grahsp_sbpl", "none", nlr="analytic", blr="analytic", feii="boroson_green")
    with pytest.warns(RecipeWarning, match="energy ledger does not close") as caught:
        validate_block_recipe(**recipe, agn_norm="independent")
    message = str(caught[0].message)
    for label in ("nlr='analytic'", "blr='analytic'", "feii='boroson_green'"):
        assert label in message
    assert "l5100" not in message


def test_lines_over_the_whole_budget_leave_a_zero_disc_and_gradient():
    """A bolometric line share above 1 leaves the disc no power and a zero gradient.

    The budget clamps the disc scale at 0; ``log10_magnitude(0) = -inf`` and its ``pow10``
    give an exact zero disc, not a NaN (#3733).
    """
    recipe = _recipe("grahsp_sbpl", "none", nlr="analytic", blr="none", feii="none")

    def disc_power(efficiency):
        _, pieces = composable_agn_l_nu(
            jnp.asarray(_WAVE),
            _LOG_LBOL,
            **recipe,
            agn_norm="conserving",
            agn_nlr_cf=1.0,
            agn_nlr_line_efficiency=efficiency,
            return_components=True,
        )
        return jnp.sum(pieces["disc"]) / jnp.sum(pieces["lines"])

    ratio = disc_power(5.0)
    grad = jax.grad(disc_power)(5.0)
    assert float(ratio) == 0.0
    # Exactly zero: a clamped disc has no slope; a NaN or a leak through the clamp fails this.
    assert float(grad) == 0.0

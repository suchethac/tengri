# SPDX-License-Identifier: BSD-3-Clause
"""#3750 part (b): one Eddington ratio per model.

The ``kubota_done`` and ``multicolor`` discs derive their Eddington ratio from the model's
own luminosity and mass, log10(lambda_Edd) = agn_log_lbol + log10(L_sun) - log10(L_Edd(M_BH)).
Before this fix the Synthesizer NLR/BLR line grids read a second, independent ``agn_log_ledd``
(declared default -1.0, against a disc-derived -1.5165 at the declared defaults), so one model
carried two Eddington ratios. Now the line grids read the disc-derived ratio and
``agn_log_ledd`` is not a parameter of those discs (``ParameterError``). A disc that does not
derive a ratio keeps ``agn_log_ledd`` as a real input.

Issue: #3750 (part b). The Eddington luminosity is computed here from CODATA constants
(4 pi G M m_p c / sigma_T), independently of the code under test.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import constants

from tengri import DEFAULT, FREE, Fixed, Parameters, SEDModel, parse_groups
from tengri.components.agn._params import PARAMS
from tengri.components.agn.blocks import blr as blr_module, nlr as nlr_module
from tengri.components.agn.blocks.nlr import (
    _resolve_synthesizer_grid,
    nlr_synthesizer_spectra_block,
)
from tengri.config.exceptions import ParameterError, TengriIOError
from tengri.parameters.priors import Uniform
from tengri.protocols.component import declared_default
from tengri.utils.physics_constants import C_AA, L_SUN

pytestmark = pytest.mark.regression_bug

_LOG_LBOL = 11.0
_LOG_MBH = 8.5
#: A luminosity at which the disc-derived ratio at _LOG_MBH sits inside the test grid's axis.
_LOG_LBOL_ON_GRID = 12.5
_DERIVING_DISCS = ("kubota_done", "multicolor")
_LINES = "sed_agn_lines"
_NLR_KNOBS = ("agn_nlr_cf", "agn_nlr_logU", "agn_nlr_logn", "agn_nlr_logZ")
#: The code's constants (IAU M_sun and L_sun) and CODATA's differ by 2e-4 in L_Edd (1e-4 dex).
_ATOL_DEX = 5e-4

#: Eddington luminosity per solar mass [erg/s], 4 pi G m_p c / sigma_T, from CODATA constants.
_L_EDD_PER_MSUN_ERG = (
    4.0
    * np.pi
    * constants.G
    * 1.98847e30
    * constants.m_p
    * constants.c
    / constants.physical_constants["Thomson cross section"][0]
    * 1.0e7
)


def _independent_log_ledd(log_lbol: float, log_mbh: float) -> float:
    """log10(L_bol / L_Edd) from the CODATA Eddington luminosity, no tengri helper."""
    log_l_edd = np.log10(_L_EDD_PER_MSUN_ERG) + log_mbh
    return float(log_lbol + np.log10(L_SUN) - log_l_edd)


def _sfh_and_dust():
    return dict(
        sfh={
            "type": "delayed",
            "tau_gyr": Fixed(1.0),
            "age_gyr": Fixed(5.0),
            "log_total_mass": Fixed(0.0),
            "all_params": Fixed(DEFAULT),
        },
        dust_attenuation={
            "law": "power_law",
            "type": "two_component",
            "tau_bc": Fixed(0.0),
            "tau_diff": Fixed(0.0),
            "all_params": Fixed(DEFAULT),
        },
        redshift=Fixed(0.0),
    )


def _build(
    ssp, disc, *, log_mbh=_LOG_MBH, log_lbol=_LOG_LBOL, disc_extra=None, nlr="synthesizer_spectra"
):
    """Composable AGN with a grid NLR; luminosity and mass are the model's inputs."""
    return SEDModel.build(
        ssp,
        **_sfh_and_dust(),
        agn={
            "type": "composable",
            "all_params": Fixed(DEFAULT),
            "log_lbol": log_lbol,
            "disc": {"type": disc, "log_mbh": log_mbh, **(disc_extra or {})},
            "nlr": {"type": nlr, "all_params": Fixed(DEFAULT)},
            "blr": {"type": nlr, "all_params": Fixed(DEFAULT)},
        },
    )


@pytest.fixture
def recorded(monkeypatch):
    """Record the Eddington ratio every Synthesizer line backend call receives."""
    seen: list[dict] = []

    def _recorder(wave_aa, **kwargs):
        seen.append(kwargs)
        return jnp.ones_like(wave_aa)

    for module in (nlr_module, blr_module):
        monkeypatch.setattr(module, "compute_nlr_sed_synthesizer_spectra", _recorder)
        monkeypatch.setattr(module, "_resolve_synthesizer_grid", lambda kind: f"{kind}.hdf5")
    return seen


def _grids_present():
    for kind in ("nlr", "blr"):
        try:
            _resolve_synthesizer_grid(kind)
        except TengriIOError:
            pytest.skip(f"Synthesizer AGN {kind} test grid not found")


# (i) the line grids read the disc-derived ratio ------------------------------------------


@pytest.mark.parametrize("disc", _DERIVING_DISCS)
def test_line_grids_read_the_disc_derived_ratio(synthetic_ssp_wide, recorded, disc):
    """NLR and BLR backends receive log10(L_bol / L_Edd), the declared agn_log_ledd is moot."""
    model = _build(synthetic_ssp_wide, disc)
    model.predict_state({})
    want = _independent_log_ledd(_LOG_LBOL, _LOG_MBH)
    assert recorded, "the line backends were never called"
    regions = {call["region"] for call in recorded}
    assert regions == {"nlr", "blr"}
    for call in recorded:
        np.testing.assert_allclose(float(call["log_eddington"]), want, rtol=0, atol=_ATOL_DEX)
    # The declared default is a different number: the test would pass on the old routing only
    # if the two coincided.
    assert abs(want - (-1.0)) > 0.1


@pytest.mark.parametrize("disc", _DERIVING_DISCS)
def test_derived_ratio_is_live_in_the_mass(synthetic_ssp_wide, recorded, disc):
    """Raising log M_BH by 0.7 dex lowers the ratio the line grids read by exactly 0.7 dex."""
    ratios = []
    for log_mbh in (_LOG_MBH, _LOG_MBH + 0.7):
        recorded.clear()
        _build(synthetic_ssp_wide, disc, log_mbh=log_mbh).predict_state({})
        ratios.append(float(recorded[0]["log_eddington"]))
    np.testing.assert_allclose(ratios[0] - ratios[1], 0.7, rtol=0, atol=1e-9)


def test_unified_agn_recipe_line_grids_read_the_disc_derived_ratio(synthetic_ssp_wide, recorded):
    """The shipped recipe: lines read the ratio of the drawn luminosity and mass."""
    from tengri import recipes

    model = SEDModel.build(synthetic_ssp_wide, **recipes.unified_agn())
    assert "agn_log_ledd" not in model.spec.free_params
    params = model.spec.sample(jax.random.PRNGKey(3))
    model.predict_state(params)
    want = _independent_log_ledd(float(params["agn_log_lbol"]), float(params["agn_log_mbh"]))
    assert recorded
    for call in recorded:
        np.testing.assert_allclose(float(call["log_eddington"]), want, rtol=0, atol=_ATOL_DEX)


def test_lines_equal_the_grid_at_the_derived_ratio(synthetic_ssp_wide):
    """With the real grid: the model's NLR light is the grid at the independently derived ratio."""
    _grids_present()
    model = SEDModel.build(
        synthetic_ssp_wide,
        **_sfh_and_dust(),
        agn={
            "type": "composable",
            "all_params": Fixed(DEFAULT),
            "log_lbol": _LOG_LBOL,
            "disc": {"type": "kubota_done", "log_mbh": _LOG_MBH},
            "nlr": {"type": "synthesizer_spectra", "all_params": Fixed(DEFAULT)},
        },
    )
    got = np.asarray(model.predict_state({}).derived[_LINES])
    wave = np.asarray(model.predict({}).wave_rest)
    _, nlr_lambda = nlr_synthesizer_spectra_block(
        wave,
        _LOG_LBOL,
        0.0,
        agn_log_mbh=_LOG_MBH,
        agn_log_ledd=_independent_log_ledd(_LOG_LBOL, _LOG_MBH),
        **{k: declared_default(PARAMS, k) for k in _NLR_KNOBS},
    )
    want = np.asarray(nlr_lambda) * wave**2 / C_AA  # L_lambda -> L_nu [erg/s/Hz]
    assert want.max() > 0.0
    np.testing.assert_allclose(got.sum(), want.sum(), rtol=1e-3)
    np.testing.assert_allclose(got, want, rtol=1e-3, atol=1e-6 * want.max())


# (ii) the ratio is live: the lines move with M_BH, with a finite non-zero gradient --------


def test_lines_move_with_the_mass_and_have_a_finite_gradient(synthetic_ssp_wide):
    """d(sum lines)/d(agn_log_mbh) is finite and non-zero, and the lines change with M_BH."""
    _grids_present()
    free = _build(
        synthetic_ssp_wide, "kubota_done", log_mbh=Uniform(7.5, 9.5), log_lbol=_LOG_LBOL_ON_GRID
    )
    assert "agn_log_mbh" in free.spec.free_params
    assert "agn_log_ledd" not in free.spec.free_params
    params = free.spec.sample(jax.random.PRNGKey(0))

    def lines(p):
        return jnp.sum(free.predict_state(p).derived[_LINES])

    grad = np.asarray(jax.grad(lines)(params)["agn_log_mbh"])
    assert np.isfinite(grad)
    assert grad != 0.0
    low = float(lines({**params, "agn_log_mbh": jnp.asarray(8.2)}))
    high = float(lines({**params, "agn_log_mbh": jnp.asarray(8.8)}))
    assert abs(high / low - 1.0) > 1e-2


def test_mass_gradient_includes_the_path_through_the_derived_ratio(synthetic_ssp_wide):
    """d lines/d log M_BH = grid mass partial - grid Eddington partial (the ratio falls 1:1).

    Evaluated at a luminosity where the derived ratio is inside the grid's Eddington axis, so
    the Eddington partial is non-zero. The partials come from the NLR block called directly.
    """
    _grids_present()
    free = SEDModel.build(
        synthetic_ssp_wide,
        **_sfh_and_dust(),
        agn={
            "type": "composable",
            "all_params": Fixed(DEFAULT),
            "log_lbol": _LOG_LBOL_ON_GRID,
            "disc": {"type": "kubota_done", "log_mbh": Uniform(8.0, 9.0)},
            "nlr": {"type": "synthesizer_spectra", "all_params": Fixed(DEFAULT)},
        },
    )
    wave = np.asarray(free.predict({"agn_log_mbh": jnp.asarray(_LOG_MBH)}).wave_rest)
    knobs = {k: declared_default(PARAMS, k) for k in _NLR_KNOBS}

    def direct(log_mbh, log_ledd):
        _, lam = nlr_synthesizer_spectra_block(
            wave,
            _LOG_LBOL_ON_GRID,
            0.0,
            agn_log_mbh=log_mbh,
            agn_log_ledd=log_ledd,
            **knobs,
        )
        return jnp.sum(lam * wave**2 / C_AA)

    ledd = _independent_log_ledd(_LOG_LBOL_ON_GRID, _LOG_MBH)
    assert -1.0 < ledd < 0.0, "the point must sit inside the grid's Eddington axis"
    d_mass = jax.grad(direct, argnums=0)(_LOG_MBH, ledd)
    d_edd = jax.grad(direct, argnums=1)(_LOG_MBH, ledd)
    assert abs(float(d_edd)) > 0.0
    want = float(d_mass) - float(d_edd)

    got = jax.grad(lambda m: jnp.sum(free.predict_state({"agn_log_mbh": m}).derived[_LINES]))(
        jnp.asarray(_LOG_MBH)
    )
    np.testing.assert_allclose(float(got), want, rtol=2e-3)


# (iii) agn_log_ledd is refused where the disc derives the ratio ----------------------------


@pytest.mark.parametrize("disc", _DERIVING_DISCS)
@pytest.mark.parametrize(
    "value",
    [Fixed(-1.0), Fixed(-2.0), Uniform(-2.0, 0.0), FREE],
    ids=["fixed_default_value", "fixed", "prior", "free"],
)
def test_agn_log_ledd_in_the_disc_group_is_a_config_error(disc, value):
    """Any form of agn_log_ledd in the disc group names the derived ratio and the fix."""
    with pytest.raises(ParameterError, match=r"disc-derived") as err:
        parse_groups(
            redshift=Fixed(0.1),
            agn={
                "type": "composable",
                "disc": {"type": disc, "log_ledd": value},
                "nlr": {"type": "synthesizer_spectra"},
            },
            sfh={"type": ["dpl", "field"], "all_params": FREE},
        )
    message = str(err.value)
    assert "agn_log_lbol" in message and "agn_log_mbh" in message


@pytest.mark.parametrize("disc", _DERIVING_DISCS)
def test_agn_log_ledd_on_the_flat_form_is_a_config_error(disc):
    """The expert flat constructor refuses it too."""
    with pytest.raises(ParameterError, match=r"disc-derived"):
        Parameters(
            agn_model="composable",
            agn_disc_block=disc,
            agn_nlr_block="synthesizer_spectra",
            agn_log_ledd=Uniform(-2.0, 0.0),
            redshift=Fixed(0.1),
            mean_sfh_type=["dpl", "field"],
        )


@pytest.mark.parametrize("disc", _DERIVING_DISCS)
def test_a_wildcard_does_not_trip_the_refusal(disc):
    """A scoped all_params FREE does not free agn_log_ledd on these discs, and builds."""
    spec = parse_groups(
        redshift=Fixed(0.1),
        agn={
            "type": "composable",
            "other_params": FREE,
            "disc": {"type": disc},
            "nlr": {"type": "synthesizer_spectra"},
            "blr": {"type": "synthesizer_spectra"},
        },
        sfh={"type": ["dpl", "field"], "all_params": FREE},
    )
    assert "agn_log_ledd" not in spec.free_params


# (iv) a disc that does not derive a ratio still takes agn_log_ledd -------------------------


@pytest.mark.parametrize("disc", ["powerlaw", "none", "slone_netzer"])
def test_agn_log_ledd_is_still_an_input_where_the_disc_does_not_derive_it(disc):
    """The disc-group key and the flat keyword are accepted, and the parameter is free."""
    spec = parse_groups(
        redshift=Fixed(0.1),
        agn={
            "type": "composable",
            "disc": {"type": disc, "log_ledd": Uniform(-3.0, -1.97)},
            "nlr": {"type": "synthesizer_spectra"},
        },
        sfh={"type": ["dpl", "field"], "all_params": FREE},
    )
    assert "agn_log_ledd" in spec.free_params
    flat = Parameters(
        agn_model="composable",
        agn_disc_block=disc,
        agn_nlr_block="synthesizer_spectra",
        agn_log_ledd=Uniform(-3.0, -1.97),
        redshift=Fixed(0.1),
        mean_sfh_type=["dpl", "field"],
    )
    assert "agn_log_ledd" in flat.free_params


def test_the_declared_ratio_reaches_the_line_grids_where_the_disc_does_not_derive_it(
    synthetic_ssp_wide, recorded
):
    """powerlaw disc: the line grids read the declared agn_log_ledd, unchanged."""
    model = SEDModel.build(
        synthetic_ssp_wide,
        **_sfh_and_dust(),
        agn={
            "type": "composable",
            "all_params": Fixed(DEFAULT),
            "log_lbol": _LOG_LBOL,
            "disc": {"type": "powerlaw", "log_ledd": Fixed(-1.7)},
            "nlr": {"type": "synthesizer_spectra", "all_params": Fixed(DEFAULT)},
        },
    )
    model.predict_state({})
    assert recorded
    for call in recorded:
        assert float(call["log_eddington"]) == pytest.approx(-1.7, abs=1e-12)

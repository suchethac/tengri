# SPDX-License-Identifier: BSD-3-Clause
"""A deprecated AGN preset is its composable recipe, decomposition and all (#4087, #4086).

``agn={'type': 'skirtor'}`` and the other preset names ran the composable block runner but kept
the preset's name on the spec, so everything keyed on ``agn_model == 'composable'`` was skipped:
``sed_agn_disc`` / ``_torus`` / ``_polar`` / ``_lines`` stayed zero beside a non-zero
``sed_agn``, the ``log_L_agn_*`` ledger was not registered, and the build said nothing about the
deprecation. The ``skirtor`` preset also paired the SKIRTOR torus with a power-law disc, flat in
nu L_nu out to the submillimeter: 28 times CIGALE's ``skirtor2016`` at 100 um for the geometry
tested below.
"""

from __future__ import annotations

import numpy as np
import pytest

from tengri import DEFAULT, Fixed, Parameters, SEDModel
from tengri.components.agn.unified import _AGN_PRESETS
from tengri.config.exceptions import ParameterError, TengriIOError
from tengri.parameters.groups import parse_groups
from tengri.utils.physics_constants import C_AA, L_SUN

pytestmark = pytest.mark.regression_bug

_FIXED = Fixed(DEFAULT)
_HOST = dict(
    sfh={"type": "delayed", "all_params": _FIXED},
    dust_attenuation={"type": "single_component", "law": "calzetti", "all_params": _FIXED},
    redshift=Fixed(1.0),
)
_PARTS = ("sed_agn_disc", "sed_agn_torus", "sed_agn_polar", "sed_agn_lines")

#: nu L_nu / peak of the AGN light of pcigale 2025.1 ``skirtor2016`` against rest wavelength
#: [um]: t=3, pl=1, q=1, oa=40, R=20, Mcl=0.97, i=70, disk_type=0, delta=-0.36, EBV=0, any
#: fracAGN (the shape does not depend on it). Values at CIGALE's own wavelength nodes.
_CIGALE_NU_L_NU = {
    9.94568: 0.915685,
    12.1175: 0.854136,
    14.7637: 0.69868,
    19.8547: 0.752092,
    25: 0.583876,
    30.2: 0.437109,
    40: 0.232412,
    50.12: 0.113609,
    60: 0.0580094,
    69.82: 0.0314342,
    80: 0.017655,
    100: 0.00663544,
    120: 0.00294751,
    150: 0.00107849,
    199.526: 0.00027579,
    299.2: 3.96432e-05,
    501.187: 3.27068e-06,
}


def _build(ssp, name, **agn):
    with pytest.warns(DeprecationWarning, match=f"AGN model '{name}' is deprecated"):
        try:
            return SEDModel.build(
                ssp_data=ssp, **_HOST, agn={"type": name, "all_params": _FIXED, **agn}
            )
        except (FileNotFoundError, TengriIOError) as exc:
            pytest.skip(f"template file of {name!r} not on disk: {exc}")


@pytest.mark.parametrize("name", sorted(_AGN_PRESETS))
def test_sub_components_sum_to_the_agn_sed(name, synthetic_ssp_wide):
    """The parts add up to the total, and the ledger is there to read."""
    model = _build(synthetic_ssp_wide, name)
    derived = model.predict_state({}).derived
    total = np.asarray(derived["sed_agn"])
    assert total.max() > 0.0
    parts = sum(np.asarray(derived[key]) for key in _PARTS)
    np.testing.assert_allclose(parts, total, rtol=1e-6, atol=1e-10 * total.max())
    assert np.isfinite(float(model.predict({}).properties["log_L_agn_disc"]))


@pytest.mark.parametrize("name", sorted(_AGN_PRESETS))
def test_both_routes_resolve_the_preset_and_warn_once(name, recwarn):
    """The grammar and the flat constructor give one recipe, with one warning at this file."""
    grammar = parse_groups(**_HOST, agn={"type": name, "all_params": _FIXED})
    from_grammar = [w for w in recwarn if issubclass(w.category, DeprecationWarning)]
    recwarn.clear()
    flat = Parameters(mean_sfh_type="delayed", agn_model=name)
    from_flat = [w for w in recwarn if issubclass(w.category, DeprecationWarning)]
    for spec, caught in ((grammar, from_grammar), (flat, from_flat)):
        assert spec.agn_model == "composable"
        for key, value in _AGN_PRESETS[name].items():
            if key != "_description":
                assert getattr(spec, key) == value
        assert [w.filename for w in caught] == [__file__]


@pytest.mark.parametrize(
    "selector",
    [
        {"agn_norm": "independent"},
        {"agn_disc_block": "powerlaw"},
        {"agn_nlr_block": "nlr_synthesizer"},
        {"agn_lines_block": "osterbrock"},
    ],
    ids=lambda s: next(iter(s)),
)
def test_a_selector_that_contradicts_the_preset_is_refused(selector):
    """It used to be dropped: the build ran the preset's recipe and said nothing."""
    with pytest.raises(ParameterError, match=next(iter(selector))):
        Parameters(mean_sfh_type="dpl", agn_model="skirtor", redshift=Fixed(0.3), **selector)


def test_a_selector_that_repeats_the_preset_is_accepted():
    """Stating the policy the preset already uses changes nothing."""
    spec = Parameters(
        mean_sfh_type="dpl", agn_model="skirtor", agn_norm="cigale_joint", redshift=Fixed(0.3)
    )
    assert (spec.agn_norm, spec.agn_torus_block) == ("cigale_joint", "skirtor")


@pytest.mark.parametrize("name", ["multicolor_agn", "silva04"])
def test_an_ir_fraction_out_of_reach_does_not_create_power(name, synthetic_ssp_wide):
    """The torus covers at most the whole disc, so the AGN emits at most ``agn_log_lbol``.

    The preset's norm did not reach the ``agn_ir_frac`` coupling, which then asked for a covering
    factor above 1: a 1e10 Lsun AGN emitted 3e10 Lsun at ``agn_ir_frac = 0.3``.
    """
    model = _build(
        synthetic_ssp_wide, name, log_lbol=Fixed(10.0), ir_frac=Fixed(0.3), lum_ratio=Fixed(1.0)
    )
    state = model.predict_state({})
    assert float(state.derived["agn_ir_frac_saturated"]) == 1.0
    nu = C_AA / np.asarray(state.wave)
    power = -np.trapezoid(np.asarray(state.derived["sed_agn"]), nu) / L_SUN
    assert 0.0 < power < 1.01e10


def test_the_skirtor_preset_follows_cigale_skirtor2016(synthetic_ssp_wide):
    """nu L_nu over rest 10-500 um against pcigale, where it exceeds 1e-3 of its peak."""
    model = _build(
        synthetic_ssp_wide,
        "skirtor",
        tau_skirtor=Fixed(3.0),
        p_skirtor=Fixed(1.0),
        q_skirtor=Fixed(1.0),
        oa_deg=Fixed(40.0),
        radius_ratio=Fixed(20.0),
        inc_deg=Fixed(70.0),
    )
    state = model.predict_state({})
    wave = np.asarray(state.wave)
    nu_l_nu = np.asarray(state.derived["sed_agn"]) / wave
    um, want = np.array(list(_CIGALE_NU_L_NU.items())).T
    got = np.exp(np.interp(np.log(um * 1e4), np.log(wave), np.log(nu_l_nu / nu_l_nu.max())))
    bright = want > 1e-3
    np.testing.assert_allclose(got[bright], want[bright], rtol=5e-3)
    assert np.all(got[~bright] < 1.1e-3)

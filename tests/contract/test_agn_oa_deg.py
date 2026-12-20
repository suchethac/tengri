# SPDX-License-Identifier: BSD-3-Clause
"""The torus opening angle is ``agn_oa_deg`` (owner ruling 2026-12-19, option (c)).

``agn_oa_deg`` is degrees from the equatorial plane (SKIRTOR/CIGALE ``oa``). Each torus
block keeps its own internal name, and the default of ``agn_oa_deg`` is per torus
(SKIRTOR and NK08 40, Fritz and the gray Type-1/2 tori 30). The one-time migration proof
(every default build bit-identical to the parent tree's) is recorded in the PR body, not
pinned here: a stored full-SED golden would break on any later disc, BLR or SSP change.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import tengri
from tengri.components.agn._params import PARAMS
from tengri.components.agn.blocks.torus_screen import (
    polar_follow_opening_angle,
    polar_follow_parameter,
)
from tengri.config.exceptions import ParameterError
from tengri.parameters.opening_angle import (
    OPENING_ANGLE,
    RETIRED_OPENING_ANGLE,
    internal_opening,
    opening_default,
)
from tengri.parameters.priors import Fixed, Uniform
from tengri.protocols.component import declared_default

pytestmark = pytest.mark.contract

#: The owner-ruled default of every torus with an opening axis [deg] (2026-12-19, option (c)),
#: written out here as literals: SKIRTOR family and NK08 40, Fritz and the gray tori 30.
_OWNER_DEFAULT = {
    "skirtor": 40.0,
    "skirtor_agnfitter": 40.0,
    "skirtor_agnfitter_2p": 40.0,
    "nenkova_agnfitter_2p": 40.0,
    "nenkova_agnfitter_3p": 40.0,
    "fritz": 30.0,
    "cat3d_wind": 30.0,
    "cat3d_wind_lowfwd": 30.0,
    "simple": 30.0,
    "two_temperature": 30.0,
}

_SFH = {"type": "const", "all_params": Fixed(tengri.DEFAULT), "log_total_mass": -10.0}
_DUST = {
    "law": "power_law",
    "type": "two_component",
    "all_params": Fixed(tengri.DEFAULT),
    "tau_diff": 0.0,
    "tau_bc": 0.0,
}


def _agn(torus, **torus_keys):
    """A composable AGN with a torus of the given type and the given torus-level keys."""
    return {
        "all_params": Fixed(tengri.DEFAULT),
        "log_lbol": 12.0,
        "lum_ratio": 1.0,
        "disc": {"type": "multicolor", "all_params": Fixed(tengri.DEFAULT)},
        "torus": {
            "type": torus,
            "all_params": Fixed(tengri.DEFAULT),
            "torus_frac": 0.4,
            **torus_keys,
        },
        "nlr": {"type": "none", "all_params": Fixed(tengri.DEFAULT)},
        "blr": {"type": "analytic", "all_params": Fixed(tengri.DEFAULT)},
    }


def _build(ssp, agn):
    return tengri.SEDModel.build(
        ssp, sfh=_SFH, dust_attenuation=_DUST, agn=agn, redshift=Fixed(0.0)
    )


def _rest_sed(model, params):
    return np.asarray(model.predict_rest_sed(params)[1])


@pytest.mark.parametrize("torus", sorted(_OWNER_DEFAULT))
def test_owner_default_is_the_spec_and_table_default(torus):
    """The per-torus default is the owner's literal, in the spec and in the table."""
    literal = _OWNER_DEFAULT[torus]
    assert _agn_spec(torus).get_distribution("agn_oa_deg").default == literal
    assert opening_default(torus) == literal


@pytest.mark.parametrize("torus", sorted(_OWNER_DEFAULT))
def test_default_build_equals_explicit_owner_default(ssp_data_wne, torus):
    """The default build equals the build with agn_oa_deg fixed at the owner's literal."""
    literal = _OWNER_DEFAULT[torus]
    default = _rest_sed(_build(ssp_data_wne, _agn(torus)), {})
    explicit = _rest_sed(_build(ssp_data_wne, _agn(torus, oa_deg=Fixed(literal))), {})
    np.testing.assert_allclose(default, explicit, rtol=1e-12, atol=0.0)


@pytest.mark.parametrize(
    "torus, public, internal, literal",
    [
        ("skirtor", 25.0, "agn_oa_skirtor", 25.0),
        ("fritz", 50.0, "agn_fritz_oa", 40.0),  # Fritz theta_c = 90 - 50
    ],
)
def test_seam_equivalence_public_name_equals_runner_internal_name(
    torus, public, internal, literal
):
    """agn_oa_deg through the build equals the runner entry fed the internal name directly."""
    from tengri.components.agn.blocks.runner import composable_agn_l_nu

    wave = jnp.asarray(np.geomspace(1.0e3, 3.0e4, 300))
    common = {
        "agn_disc_block": "multicolor",
        "agn_torus_block": torus,
        "agn_nlr_block": "none",
        "agn_blr_block": "none",
        "agn_feii_block": "none",
        "agn_attenuation_block": "none",
    }
    via_public = composable_agn_l_nu(wave, 12.0, agn_oa_deg=public, **common)
    via_internal = composable_agn_l_nu(wave, 12.0, **{internal: literal}, **common)
    np.testing.assert_allclose(
        np.asarray(via_public), np.asarray(via_internal), rtol=1e-12, atol=0.0
    )


@pytest.mark.parametrize(
    "key, fragment",
    [
        ("agn_oa_skirtor", "agn_oa_skirtor"),
        ("oa_skirtor", "oa_skirtor"),
        ("agn_oa_nenkova", "agn_oa_nenkova"),
        ("oa_nenkova", "oa_nenkova"),
        ("agn_fritz_oa", "90 - agn_fritz_oa"),
        ("fritz_oa", "90 - fritz_oa"),
        ("agn_theta_torus", "agn_theta_torus"),
        ("theta_torus", "theta_torus"),
    ],
)
def test_retired_opening_spelling_raises_naming_agn_oa_deg(ssp_data_wne, key, fragment):
    """Each retired spelling raises ParameterError naming agn_oa_deg and the conversion."""
    with pytest.raises(ParameterError, match="agn_oa_deg") as info:
        _build(ssp_data_wne, _agn("skirtor", **{key: Fixed(40.0)}))
    assert fragment in str(info.value)
    assert key in RETIRED_OPENING_ANGLE


def test_retired_opening_name_in_predict_params_raises(ssp_data_wne):
    """A retired opening name passed at predict time is refused, not silently ignored."""
    model = _build(ssp_data_wne, _agn("skirtor", oa_deg=tengri.FREE))
    with pytest.raises(ValueError, match="agn_oa_deg"):
        model.predict_rest_sed({"agn_oa_skirtor": 25.0})


@pytest.mark.parametrize("torus", ["skirtor", "fritz"])
def test_free_opening_angle_gradient_is_finite_and_nonzero(ssp_data_wne, torus):
    """d(photometry)/d(agn_oa_deg) is finite and nonzero for SKIRTOR and Fritz."""
    model = _build(ssp_data_wne, _agn(torus, oa_deg=tengri.FREE))
    base = dict(model.spec.sample(jax.random.PRNGKey(0)))

    def total(deg):
        return jnp.sum(model.predict_rest_sed({**base, "agn_oa_deg": deg})[1])

    grad = float(jax.grad(total)(35.0))
    assert np.isfinite(grad)
    assert grad != 0.0


@pytest.mark.parametrize("torus", ["skirtor", "fritz"])
def test_polar_cone_follows_the_torus_own_opening_angle(torus):
    """The polar cone follows the selected torus's opening angle, default and not."""
    for deg in (OPENING_ANGLE[torus].default, 55.0):
        params = internal_opening({"agn_oa_deg": deg}, torus)
        assert polar_follow_opening_angle(torus, params) == pytest.approx(deg, rel=1e-15)
    assert "agn_oa_skirtor" not in polar_follow_parameter("fritz")


def test_spec_carries_the_per_torus_default(ssp_data_wne):
    """The default fill is the torus's own default: 40 for SKIRTOR, 30 for Fritz."""
    skirtor = _build(ssp_data_wne, _agn("skirtor"))
    fritz = _build(ssp_data_wne, _agn("fritz"))
    assert skirtor.spec.get_distribution("agn_oa_deg").default == 40.0
    assert fritz.spec.get_distribution("agn_oa_deg").default == 30.0


def test_declared_public_default_is_the_skirtor_value():
    """The one declaration sits at SKIRTOR's 40 deg, inside [0, 90]."""
    assert declared_default(PARAMS, "agn_oa_deg") == 40.0


def _agn_spec(torus, torus_all=None, **torus_keys):
    """The agn group of a torus with a given wildcard and torus-level keys (no SSP needed)."""
    from tengri.parameters.groups import parse_groups

    torus_dict = {"type": torus, "all_params": torus_all or Fixed(tengri.DEFAULT), **torus_keys}
    agn = {
        "type": "composable",
        "all_params": Fixed(tengri.DEFAULT),
        "disc": {"type": "multicolor", "all_params": Fixed(tengri.DEFAULT)},
        "torus": torus_dict,
        "nlr": {"type": "none", "all_params": Fixed(tengri.DEFAULT)},
        "blr": {"type": "none", "all_params": Fixed(tengri.DEFAULT)},
    }
    return parse_groups(
        sfh={"type": "const", "all_params": Fixed(tengri.DEFAULT)},
        agn=agn,
        redshift=Fixed(0.1),
    )


def test_explicit_opening_angle_on_a_torus_without_one_is_refused():
    """A torus with no opening axis refuses an explicit agn_oa_deg, naming those that take one."""
    with pytest.raises(ValueError, match="'silva04'") as info:
        _agn_spec("silva04", oa_deg=Fixed(30.0))
    assert "skirtor" in str(info.value) and "fritz" in str(info.value)


def test_free_group_leaves_opening_angle_out_of_a_torus_without_one():
    """An all_params FREE on a torus with no axis does not free agn_oa_deg; its own params free."""
    spec = _agn_spec("silva04", torus_all=tengri.FREE)
    assert "agn_oa_deg" not in spec.free_params
    assert "agn_log_nh_silva" in spec.free_params


@pytest.mark.parametrize(
    "torus, value, lo, hi",
    [("skirtor", 85.0, 10, 80), ("fritz", 75.0, 30, 70)],
)
def test_fixed_opening_angle_outside_the_library_range_raises(torus, value, lo, hi):
    """A Fixed agn_oa_deg outside the torus's library range raises, naming the range."""
    with pytest.raises(ValueError, match=rf"\[{lo}, {hi}\]") as info:
        _agn_spec(torus, oa_deg=Fixed(value))
    assert "agn_oa_deg" in str(info.value)


def test_prior_outside_the_library_range_raises():
    """A prior whose support leaves the SKIRTOR library range [10, 80] deg raises."""
    with pytest.raises(ValueError, match="library range"):
        _agn_spec("skirtor", oa_deg=Uniform(0.0, 50.0))


def test_free_skirtor_opening_angle_samples_the_library_range():
    """A FREE skirtor fit samples its library range 10-80 deg, not the declared 0-90."""
    spec = _agn_spec("skirtor", torus_all=tengri.FREE)
    prior = spec.get_distribution("agn_oa_deg")
    assert prior.bounds == (10.0, 80.0)
    assert float(prior.default) == 40.0


def test_flat_parameters_refuses_opening_angle_on_a_torus_without_one():
    """The flat constructor, which the grammar does not front, refuses agn_oa_deg too."""
    from tengri.parameters.parameters import Parameters

    with pytest.raises(ValueError, match="'silva04'"):
        Parameters(
            agn_model="composable",
            agn_torus_block="silva04",
            agn_disc_block="multicolor",
            agn_nlr_block="none",
            agn_blr_block="none",
            agn_feii_block="none",
            agn_attenuation_block="none",
            agn_oa_deg=Fixed(30.0),
        )


def _stalevski(ssp, **agn_keys):
    """The self-contained raw-SKIRTOR AGN model, with no torus block of its own."""
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        return tengri.SEDModel.build(
            ssp,
            sfh=_SFH,
            dust_attenuation=_DUST,
            agn={
                "type": "skirtor_stalevski",
                "log_lbol": 12.0,
                "all_params": Fixed(tengri.DEFAULT),
                **agn_keys,
            },
            redshift=Fixed(0.0),
        )


@pytest.mark.parametrize("oa", [20.0, 60.0])
def test_self_contained_skirtor_reads_agn_oa_deg(ssp_data_wne, oa):
    """``skirtor_stalevski`` evaluated at agn_oa_deg equals its kernel at agn_oa_skirtor."""
    from tengri.components.agn.unified import skirtor_stalevski_agn

    model = _stalevski(ssp_data_wne, agn_oa_deg=Uniform(10.0, 80.0, default=40.0))
    state = model.predict_state({"agn_oa_deg": oa})
    wave = jnp.asarray(state.wave)
    kernel = skirtor_stalevski_agn(
        wave, agn_log_lbol=12.0, agn_oa_skirtor=oa, agn_cos_inc=float(np.cos(np.radians(30.0)))
    )
    np.testing.assert_allclose(
        np.asarray(state.derived["sed_agn"]), np.asarray(kernel), rtol=1e-10, atol=0.0
    )


def test_self_contained_skirtor_takes_the_skirtor_default_and_range(ssp_data_wne):
    """``skirtor_stalevski`` pins agn_oa_deg at SKIRTOR's 40 deg and refuses a prior off 10-80."""
    model = _stalevski(ssp_data_wne)
    assert float(model.spec.get_distribution("agn_oa_deg").value) == 40.0
    with pytest.raises(ValueError, match="library range"):
        _stalevski(ssp_data_wne, agn_oa_deg=Uniform(0.0, 50.0))


def test_torus_without_opening_angle_message_names_the_self_contained_model():
    """The refusal lists the self-contained model that takes agn_oa_deg beside the tori."""
    with pytest.raises(ValueError, match="skirtor_stalevski"):
        _agn_spec("silva04", oa_deg=Fixed(30.0))


def _flat_preset_sed(ssp, **agn):
    """Rest SED of a flat spec naming the ``skirtor`` preset (no ``agn_torus_block``)."""
    import warnings

    from tengri.parameters.parameters import Parameters

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        spec = Parameters(
            mean_sfh_type="const",
            sfh_const_log_total_mass=Fixed(-10.0),
            sfh_const_start_frac=Fixed(1.0),
            met_logzsol=Fixed(0.0),
            dust_tau_bc=Fixed(0.0),
            dust_tau_diff=Fixed(0.0),
            redshift=Fixed(0.0),
            agn_model="skirtor",
            agn_log_lbol=Fixed(12.0),
            agn_ir_frac=Fixed(0.0),
            **agn,
        )
        model = tengri.SEDModel(spec, ssp)
        return _rest_sed(model, {})


def test_preset_name_on_a_flat_spec_reads_agn_oa_deg(ssp_data_wne):
    """``agn_model='skirtor'`` on a flat spec takes agn_oa_deg, and the angle moves the SED."""
    default = _flat_preset_sed(ssp_data_wne)
    explicit = _flat_preset_sed(ssp_data_wne, agn_oa_deg=Fixed(40.0))
    np.testing.assert_allclose(default, explicit, rtol=1e-12, atol=0.0)
    other = _flat_preset_sed(ssp_data_wne, agn_oa_deg=Fixed(70.0))
    assert float(np.max(np.abs(other - default)) / np.max(np.abs(default))) > 1e-3


@pytest.mark.parametrize(
    ("torus", "torus_internal"),
    [("none", None), ("silva04", None), ("skirtor", "agn_oa_skirtor"), ("fritz", "agn_fritz_oa")],
)
def test_a_disc_reading_the_skirtor_library_sees_the_one_opening_angle(torus, torus_internal):
    """``schartmann2005_skirtor_atten`` reads SKIRTOR geometry: it sees the same agn_oa_deg.

    With no torus opening angle the disc owns the angle; beside a torus that has one, both
    blocks read the one public value, each in its own internal name.
    """
    from tengri.parameters.opening_angle import internal_opening, opening_owner

    disc = "schartmann2005_skirtor_atten"
    out = internal_opening({"agn_oa_deg": 55.0}, torus, disc)
    assert out["agn_oa_skirtor"] == 55.0
    if torus_internal == "agn_fritz_oa":
        assert out["agn_fritz_oa"] == 90.0 - 55.0
    expected_owner = torus if torus_internal else disc
    assert opening_owner("composable", torus, disc) == expected_owner

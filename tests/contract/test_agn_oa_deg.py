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
)
from tengri.config.exceptions import ParameterError
from tengri.inference.fitter import Fitter
from tengri.observation import Observation, Photometry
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
        "type": "composable",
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
    return np.asarray(model.predict(params).rest_sed())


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
        model.predict({"agn_oa_skirtor": 25.0}).rest_sed()


@pytest.mark.parametrize("torus", ["skirtor", "fritz"])
def test_free_opening_angle_gradient_is_finite_and_nonzero(ssp_data_wne, torus):
    """d(photometry)/d(agn_oa_deg) is finite and nonzero for SKIRTOR and Fritz."""
    model = _build(ssp_data_wne, _agn(torus, oa_deg=tengri.FREE))
    base = dict(model.spec.sample(jax.random.PRNGKey(0)))

    def total(deg):
        return jnp.sum(model.predict({**base, "agn_oa_deg": deg}).rest_sed())

    grad = float(jax.grad(total)(35.0))
    assert np.isfinite(grad)
    assert grad != 0.0


@pytest.mark.parametrize("torus", ["skirtor", "fritz"])
def test_polar_cone_follows_the_torus_own_opening_angle(torus):
    """The polar cone follows the selected torus's opening angle, default and not."""
    for deg in (OPENING_ANGLE[torus].default, 55.0):
        params = internal_opening({"agn_oa_deg": deg}, torus)
        assert polar_follow_opening_angle(torus, params) == pytest.approx(deg, rel=1e-15)


@pytest.mark.parametrize(
    ("torus", "cone"),
    [
        *((torus, "torus opening angle, agn_oa_deg") for torus in sorted(OPENING_ANGLE)),
        ("silva04", "30 deg, torus has no opening angle"),
    ],
)
def test_summary_names_only_the_public_opening_angle(torus, cone):
    """The polar cone's row of ``summary()`` names a parameter the user can write."""
    agn = {**_agn(torus), "atten": {"type": "polar_dust", "all_params": Fixed(tengri.DEFAULT)}}
    if torus == "silva04":
        agn["torus"].pop("torus_frac")
    spec = tengri.parse_groups(sfh=_SFH, dust_attenuation=_DUST, agn=agn, redshift=Fixed(0.0))
    (row,) = (line for line in spec.summary_str().splitlines() if "polar cone = " in line)
    assert row.endswith(cone)
    assert not any(name in row for name in RETIRED_OPENING_ANGLE)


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
    with pytest.raises(ParameterError, match=rf"\[{lo}, {hi}\]") as info:
        _agn_spec(torus, oa_deg=Fixed(value))
    assert "agn_oa_deg" in str(info.value)


def test_prior_outside_the_library_range_raises():
    """A prior whose support leaves the SKIRTOR library range [10, 80] deg raises."""
    with pytest.raises(ParameterError, match="library range"):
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
            mean_sfh_type=["dpl", "field"],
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
    with pytest.raises(ParameterError, match="library range"):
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
        # The flat spec leaves many AGN values free; predict_state reads their defaults.
        return np.asarray(model.predict_state({}).sed_intrinsic)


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


_ATTEN_DISC = "schartmann2005_skirtor_atten"


def _disc_opening_factor(ssp, torus, **torus_keys):
    """The disc's SKIRTOR attenuation in a full build, read off the ratio to the bare disc."""
    discs = []
    for disc in (_ATTEN_DISC, "schartmann2005"):
        agn = {
            **_agn(torus, **torus_keys),
            "inc_deg": Fixed(50.0),
            "disc": {"type": disc, "all_params": Fixed(tengri.DEFAULT)},
        }
        model = _build(ssp, agn)
        state = model.predict_state({})
        discs.append(np.asarray(state.derived["sed_agn_disc"]))
    wave = np.asarray(state.wave)
    keep = (wave > 1.2e3) & (wave < 2.0e4)
    return wave[keep], discs[0][keep] / discs[1][keep]


def _library_factor(wave, oa):
    from tengri.components.agn.skirtor import skirtor_disc_attenuation

    defaults = {k: declared_default(PARAMS, k) for k in ("agn_tau_skirtor", "agn_p_skirtor")}
    return np.asarray(
        skirtor_disc_attenuation(
            jnp.asarray(wave),
            **defaults,
            agn_q_skirtor=declared_default(PARAMS, "agn_q_skirtor"),
            agn_oa_skirtor=oa,
            agn_cos_inc=np.cos(np.radians(50.0)),
        )
    )


@pytest.mark.parametrize("torus", sorted(OPENING_ANGLE))
def test_a_disc_reading_the_skirtor_library_keeps_its_own_default(ssp_data_wne, torus):
    """With no angle given the disc is at 40 deg beside every torus; a given one reaches it."""
    wave, factor = _disc_opening_factor(ssp_data_wne, torus)
    np.testing.assert_allclose(factor, _library_factor(wave, 40.0), rtol=1e-6)
    _, given = _disc_opening_factor(ssp_data_wne, torus, oa_deg=Fixed(30.0))
    np.testing.assert_allclose(given, _library_factor(wave, 30.0), rtol=1e-6)


@pytest.mark.parametrize("torus", ["cat3d_wind", "fritz"])
def test_the_disc_default_survives_the_round_trip(torus):
    """``to_groups`` leaves an angle nobody gave out, so the disc is at its default again."""
    agn = {**_agn(torus), "disc": {"type": _ATTEN_DISC, "all_params": Fixed(tengri.DEFAULT)}}
    spec = tengri.parse_groups(sfh=_SFH, dust_attenuation=_DUST, agn=agn, redshift=Fixed(0.0))
    assert spec.agn_disc_oa_at_default
    assert tengri.parse_groups(**spec.to_groups()).agn_disc_oa_at_default
    agn["torus"]["oa_deg"] = Fixed(30.0)
    given = tengri.parse_groups(sfh=_SFH, dust_attenuation=_DUST, agn=agn, redshift=Fixed(0.0))
    assert not given.agn_disc_oa_at_default
    assert not tengri.parse_groups(**given.to_groups()).agn_disc_oa_at_default


def test_an_angle_put_on_a_built_spec_reaches_the_disc():
    """Re-pinning the angle on a spec gives it, so the disc leaves its own default."""
    agn = {**_agn("fritz"), "disc": {"type": _ATTEN_DISC, "all_params": Fixed(tengri.DEFAULT)}}
    spec = tengri.parse_groups(sfh=_SFH, dust_attenuation=_DUST, agn=agn, redshift=Fixed(0.0))
    assert spec.with_fixed_value("redshift", 0.5).agn_disc_oa_at_default
    moved = spec.with_fixed_value("agn_oa_deg", 60.0)
    assert not moved.agn_disc_oa_at_default
    assert spec.agn_disc_oa_at_default
    # A constant's value is not in the key, so this difference is the disc's.
    assert moved.cache_key() != spec.cache_key()


@pytest.mark.parametrize("oa", [30.0, 60.0])
def test_a_repinned_angle_reaches_the_disc_and_survives_a_redshift_change(ssp_data_wne, oa):
    """Re-pinning gives the angle, also at the torus's default and also across re-parses."""
    agn = {
        **_agn("fritz"),
        "inc_deg": Fixed(50.0),
        "disc": {"type": _ATTEN_DISC, "all_params": Fixed(tengri.DEFAULT)},
    }
    keys = {"sfh": _SFH, "dust_attenuation": _DUST, "redshift": Fixed(0.0)}
    spec = tengri.parse_groups(agn=agn, **keys)
    agn["torus"]["oa_deg"] = Fixed(oa)
    given = _rest_sed(tengri.SEDModel(tengri.parse_groups(agn=agn, **keys), ssp_data_wne), {})
    default = _rest_sed(tengri.SEDModel(spec, ssp_data_wne), {})
    assert np.max(np.abs(given - default)) > 0.01 * np.max(default)
    direct = spec.with_fixed_value("agn_oa_deg", oa)
    chain = spec.with_fixed_value("agn_oa_deg", 100.0 - oa).with_fixed_value("agn_oa_deg", oa)
    moved = chain.with_fixed_value("redshift", 0.5).with_fixed_value("redshift", 0.0)
    for pinned in (direct, chain, moved):
        assert not pinned.agn_disc_oa_at_default
        sed = _rest_sed(tengri.SEDModel(pinned, ssp_data_wne), {})
        np.testing.assert_allclose(sed, given, rtol=1e-12, atol=0.0)


def test_fixed_default_is_the_angle_nobody_gave(ssp_data_wne):
    """``oa_deg: Fixed(DEFAULT)`` asks for each block's own default, as the wildcard does."""
    _, omitted = _disc_opening_factor(ssp_data_wne, "fritz")
    _, default = _disc_opening_factor(ssp_data_wne, "fritz", oa_deg=Fixed(tengri.DEFAULT))
    np.testing.assert_array_equal(default, omitted)


@pytest.mark.parametrize("torus_keys", [{}, {"oa_deg": Fixed(30.0)}], ids=["default", "given"])
@pytest.mark.parametrize("torus", ["cat3d_wind", "fritz"])
def test_the_fast_photometry_table_puts_the_disc_where_the_exact_model_does(
    ssp_data_wne, torus, torus_keys
):
    """At 51-54 deg a 40 deg disc is behind the torus and a 30 deg one is not."""
    models = [
        tengri.SEDModel.build(
            ssp_data_wne,
            observation=Observation(photometry=Photometry.from_names(("sdss_g", "sdss_z"))),
            sfh=_SFH,
            dust_attenuation=_DUST,
            agn={
                **_agn(torus, **torus_keys),
                "ir_frac": Fixed(0.0),
                "inc_deg": Uniform(51.0, 54.0),
                "disc": {"type": _ATTEN_DISC, "all_params": Fixed(tengri.DEFAULT)},
            },
            redshift=Fixed(0.1),
            approx=approx,
        )
        for approx in (None, tengri.WavePrecomp())
    ]
    declined = models[1].band_table_decline("agn", "band_table")
    assert declined is None, declined.reason
    exact, fast = (np.asarray(m.predict_photometry({"agn_inc_deg": 52.3})) for m in models)
    np.testing.assert_allclose(fast, exact, rtol=1e-3)


@pytest.mark.parametrize("oa", [5.0, 85.0])
def test_a_repinned_angle_outside_the_library_range_is_refused(oa):
    """A built spec takes no angle that the same build would refuse."""
    agn = {
        **_agn("cat3d_wind", oa_deg=Fixed(50.0)),
        "disc": {"type": _ATTEN_DISC, "all_params": Fixed(tengri.DEFAULT)},
    }
    spec = tengri.parse_groups(sfh=_SFH, dust_attenuation=_DUST, agn=agn, redshift=Fixed(0.0))
    with pytest.raises(ParameterError, match=r"\[10, 80\] deg of torus 'cat3d_wind' with disc"):
        spec.with_fixed_value("agn_oa_deg", oa)


def test_a_fit_override_of_an_angle_the_disc_would_not_read_is_refused(ssp_data_wne):
    """A disc built at its own default cannot follow ``params_override``; a given angle can."""

    def fitter(override=60.0, **torus):
        agn = {
            **_agn("cat3d_wind", **torus),
            "disc": {"type": _ATTEN_DISC, "all_params": Fixed(tengri.DEFAULT)},
        }
        model = tengri.SEDModel.build(
            ssp_data_wne,
            observation=Observation(photometry=Photometry.from_names(("sdss_g", "sdss_r"))),
            sfh={**_SFH, "log_total_mass": Uniform(9.0, 11.0)},
            dust_attenuation=_DUST,
            agn=agn,
            redshift=Fixed(0.1),
        )
        flux = np.full(2, 1e-28)
        return Fitter(model, flux, 0.1 * flux, params_override={"agn_oa_deg": override})

    with pytest.raises(ValueError, match=r"agn_oa_deg.*rebuild the model"):
        fitter()
    assert fitter(oa_deg=Fixed(50.0))._fixed_values["agn_oa_deg"] == 60.0
    with pytest.raises(ParameterError, match="library range"):
        fitter(85.0, oa_deg=Fixed(50.0))


@pytest.mark.parametrize("oa", [Fixed(5.0), Fixed(85.0), Uniform(0.0, 90.0)])
def test_an_angle_outside_the_disc_library_is_refused_beside_a_gray_torus(oa):
    """The gray torus takes 0-90 deg, the disc's SKIRTOR library 10-80: the overlap is allowed."""
    agn = {
        **_agn("cat3d_wind", oa_deg=oa),
        "disc": {"type": _ATTEN_DISC, "all_params": Fixed(tengri.DEFAULT)},
    }
    with pytest.raises(ParameterError, match=r"\[10, 80\] deg of torus 'cat3d_wind' with disc"):
        tengri.parse_groups(sfh=_SFH, dust_attenuation=_DUST, agn=agn, redshift=Fixed(0.0))


def test_a_freed_angle_samples_the_range_both_libraries_cover():
    """A wildcard-free angle beside the gray torus and the SKIRTOR-reading disc spans 10-80 deg."""
    agn = {
        **_agn("cat3d_wind"),
        "disc": {"type": _ATTEN_DISC, "all_params": Fixed(tengri.DEFAULT)},
        "torus": {"type": "cat3d_wind", "all_params": tengri.FREE},
    }
    spec = tengri.parse_groups(sfh=_SFH, dust_attenuation=_DUST, agn=agn, redshift=Fixed(0.0))
    assert tuple(spec.get_distribution("agn_oa_deg").bounds) == (10.0, 80.0)
    assert not spec.agn_disc_oa_at_default

# SPDX-License-Identifier: BSD-3-Clause
"""The viewing angle is ``agn_inc_deg`` (owner ruling D16-a), converted once to ``cos i``.

``agn_inc_deg`` is degrees from the polar axis (0 = face-on, 90 = edge-on), declared
isotropic (:class:`IsotropicInclination`, default 30 deg). The internal ``agn_cos_inc``
is ``cos(radians(agn_inc_deg))``, computed at the translation seam and never through
``arccos``. Every retired inclination spelling raises a :class:`ParameterError` that
names ``agn_inc_deg``.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import tengri
from tengri.components.agn._params import PARAMS
from tengri.config.exceptions import ParameterError
from tengri.parameters import translate
from tengri.parameters.priors import Fixed, IsotropicInclination
from tengri.protocols.component import declared_default, declared_prior

pytestmark = pytest.mark.contract

#: The internal ``agn_cos_inc`` default before D16-a, the float64 literal of cos(30 deg).
MAIN_COS_INC_DEFAULT = 0.86602540378443864

_SFH = {"type": "const", "all_params": Fixed(tengri.DEFAULT), "log_total_mass": -10.0}
_DUST = {
    "law": "power_law",
    "type": "two_component",
    "all_params": Fixed(tengri.DEFAULT),
    "tau_diff": 0.0,
    "tau_bc": 0.0,
}


def _agn(torus, **extra):
    """A composable AGN with a torus of the given type and the given agn-level keys."""
    return {
        "all_params": Fixed(tengri.DEFAULT),
        "log_lbol": 12.0,
        "lum_ratio": 1.0,
        "disc": {"type": "multicolor", "all_params": Fixed(tengri.DEFAULT)},
        "torus": {"type": torus, "all_params": Fixed(tengri.DEFAULT), "torus_frac": 0.4},
        "nlr": {"type": "none", "all_params": Fixed(tengri.DEFAULT)},
        "blr": {"type": "analytic", "all_params": Fixed(tengri.DEFAULT)},
        **extra,
    }


def _build(ssp, agn):
    return tengri.SEDModel.build(
        ssp, sfh=_SFH, dust_attenuation=_DUST, agn=agn, redshift=Fixed(0.0)
    )


def _rest_sed(model, params):
    return np.asarray(model.predict(params).rest_sed())


@pytest.fixture
def cos_from_literal(monkeypatch):
    """Route the public ``agn_inc_deg`` through a fixed internal cosine, for comparison."""

    def _force(value):
        monkeypatch.setitem(
            translate._PUBLIC_TO_INTERNAL_FN, "agn_inc_deg", ("agn_cos_inc", lambda _: value)
        )

    return _force


@pytest.mark.parametrize("torus", ["skirtor", "fritz"])
def test_default_photometry_matches_main_cos_inc_default(ssp_data_wne, cos_from_literal, torus):
    """The default build (30 deg) equals the old internal cos(30 deg) literal, to 1e-12."""
    model = _build(ssp_data_wne, _agn(torus, inc_deg=Fixed(tengri.DEFAULT)))
    new = _rest_sed(model, {})
    cos_from_literal(MAIN_COS_INC_DEFAULT)
    old = _rest_sed(model, {})
    np.testing.assert_allclose(new, old, rtol=1e-12, atol=0.0)


@pytest.mark.parametrize("torus", ["skirtor", "fritz"])
def test_60_deg_equals_internal_cos_half(ssp_data_wne, cos_from_literal, torus):
    """``agn_inc_deg = 60`` gives the photometry of the internal ``agn_cos_inc = 0.5``."""
    model = _build(ssp_data_wne, _agn(torus, inc_deg=tengri.FREE))
    base = dict(model.spec.sample(jax.random.PRNGKey(0)))
    new = _rest_sed(model, {**base, "agn_inc_deg": 60.0})
    cos_from_literal(0.5)
    old = _rest_sed(model, {**base, "agn_inc_deg": 60.0})
    np.testing.assert_allclose(new, old, rtol=1e-12, atol=0.0)


def test_gradient_wrt_free_viewing_angle_is_finite_at_both_ends(ssp_data_wne):
    """d(photometry)/d(agn_inc_deg) is finite at face-on (0 deg) and edge-on (90 deg)."""
    model = _build(ssp_data_wne, _agn("skirtor", inc_deg=tengri.FREE))
    base = dict(model.spec.sample(jax.random.PRNGKey(0)))

    def total(deg):
        # Traced by jax.grad, so the private forward route (no Prediction
        # wrapper) carries the gradient.
        return jnp.sum(model._predict_rest_sed({**base, "agn_inc_deg": deg}).sed)

    for deg in (0.0, 90.0):
        assert np.isfinite(float(jax.grad(total)(deg))), deg


@pytest.mark.parametrize(
    "key, fragment",
    [
        ("agn_cos_inc", "degrees(arccos(agn_cos_inc))"),
        ("cos_inc", "degrees(arccos(cos_inc))"),
        ("agn_incl_skirtor", "agn_incl_skirtor"),
        ("incl_skirtor", "incl_skirtor"),
        ("agn_fritz_psy", "90 - agn_fritz_psy"),
        ("fritz_psy", "90 - fritz_psy"),
    ],
)
def test_retired_inclination_names_raise_naming_agn_inc_deg(ssp_data_wne, key, fragment):
    """Each retired spelling raises ParameterError naming agn_inc_deg and the conversion."""
    with pytest.raises(ParameterError, match="agn_inc_deg") as info:
        _build(ssp_data_wne, _agn("skirtor", **{key: Fixed(0.5)}))
    assert fragment in str(info.value)


def test_retired_name_in_predict_params_raises(ssp_data_wne):
    """A retired name passed at predict time is refused, not silently ignored."""
    model = _build(ssp_data_wne, _agn("skirtor", inc_deg=tengri.FREE))
    with pytest.raises(ValueError, match="agn_inc_deg"):
        model.predict({"agn_cos_inc": 0.5}).rest_sed()


def test_declared_prior_is_isotropic_inclination():
    """agn_inc_deg is declared IsotropicInclination on [0, 90] deg, default 30 deg."""
    prior = declared_prior(PARAMS, "agn_inc_deg")
    assert isinstance(prior, IsotropicInclination)
    assert prior.bounds == (0.0, 90.0)
    assert declared_default(PARAMS, "agn_inc_deg") == 30.0


def test_internal_conversion_is_cosine_not_arccos():
    """The seam returns cos(radians(deg)) exactly, at a float and through a traced value."""
    assert translate._cos_of_deg(60.0) == pytest.approx(0.5, rel=1e-15)
    traced = jax.jit(translate._cos_of_deg)(jnp.asarray(60.0))
    assert float(traced) == pytest.approx(0.5, rel=1e-15)


@pytest.mark.parametrize("x64", [False, True], ids=["float32", "float64"])
def test_edge_on_cosine_is_positive_and_keeps_its_slope(x64):
    """At 90 deg the cosine is positive (float32 rounds it to -4e-8) with slope -pi/180.

    Below the last 0.0006 deg the conversion is the plain cosine, bit for bit.
    """
    with jax.enable_x64(x64):
        edge = jnp.asarray(90.0)
        assert float(translate._cos_of_deg(edge)) > 0.0
        assert float(translate._cos_of_deg(90.0)) > 0.0
        for grad in (jax.grad, jax.jacfwd):
            slope = float(grad(translate._cos_of_deg)(edge))
            assert slope == pytest.approx(-np.pi / 180.0, rel=1e-6)
        deg = jnp.linspace(0.0, 89.999, 1001)
        np.testing.assert_array_equal(translate._cos_of_deg(deg), jnp.cos(jnp.deg2rad(deg)))


def _log_sed_sum(model):
    """Sum of ln L_nu over 0.3-20 micron as a function of the viewing angle [deg]."""
    wave = jnp.geomspace(3.0e3, 2.0e5, 40)

    def total(deg):
        return jnp.sum(jnp.log(model.predict({"agn_inc_deg": deg}).rest_sed(wave)))

    return total


def test_edge_on_float32_matches_float64(ssp_data_wne):
    """Exactly edge-on, the float32 SED and its angle gradient are finite and match float64."""
    out = {}
    for x64 in (True, False):
        with jax.enable_x64(x64):
            model = _build(ssp_data_wne, _agn("skirtor", inc_deg=tengri.FREE))
            value, slope = jax.value_and_grad(_log_sed_sum(model))(jnp.asarray(90.0))
            out[x64] = (float(value), float(slope))
    assert out[False][0] == pytest.approx(out[True][0], rel=1e-6)
    assert out[False][1] == pytest.approx(out[True][1], rel=1e-3)

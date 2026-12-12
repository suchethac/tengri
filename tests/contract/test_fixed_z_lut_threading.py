# SPDX-License-Identifier: BSD-3-Clause
"""Fixed-z stellar LUTs ride ``template_data`` as runtime inputs (#2812).

With ``redshift=Fixed(z)`` and ``approx=WavePrecomp()`` / ``SpectrumPrecomp()``
the per-redshift SSP x filter / SSP x pixel tables used to be read off the
component closure, so they were baked into the compiled HLO as constants and
every distinct z compiled from scratch. They are now threaded through the
``"stellar"`` namespace of ``_template_data_for_jit()``. The contract pinned here:

* the traced program of a fixed-z model holds no stellar LUT leaf as a constant
  (checked on the jaxpr, with a positive control that bakes one);
* the threaded LUT gives bit-identical outputs to the closure path;
* all redshift dependence flows through the jit arguments (a z=0.3 kernel fed
  z=0.7 arguments reproduces the z=0.7 model).
"""

from __future__ import annotations

import pathlib
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri import Parameters, SEDModel, SpectrumPrecomp, WavePrecomp
from tengri.components.stellar.sps.dsps_wrapper import load_ssp_data
from tengri.observation import Observation, Photometry, Spectroscopy
from tengri.parameters.priors import Fixed, Uniform
from tests.contract._jaxpr_consts import iter_baked_arrays

pytestmark = pytest.mark.contract

_SSP_WNEREF = pathlib.Path("data/ssp_prsc_miles_chabrier_wNE_logGasU-3.0_logGasZ0.0.h5").resolve()


@pytest.fixture(scope="module")
def ssp_wneref():
    if not _SSP_WNEREF.exists():
        pytest.skip(f"wNE SSP not available at {_SSP_WNEREF}")
    return load_ssp_data(str(_SSP_WNEREF))


@pytest.fixture(scope="module")
def phot_obs():
    return Observation(
        photometry=Photometry.from_names(["sdss_u", "sdss_g", "sdss_r", "sdss_i", "sdss_z"])
    )


def _spec(z: float) -> Parameters:
    return Parameters(
        mean_sfh_type="dpl",
        sfh_dpl_alpha=Fixed(2.0),
        sfh_dpl_beta=Fixed(1.0),
        sfh_dpl_tau_gyr=Fixed(5.0),
        sfh_dpl_age_gyr=Fixed(5.0),
        sfh_dpl_log_total_mass=Uniform(8.0, 12.0),
        met_logzsol=Uniform(-2.0, 0.2),
        dust_tau_bc=Uniform(0.0, 2.0),
        dust_tau_diff=Uniform(0.0, 1.5),
        redshift=Fixed(z),
    )


def _silent_build(spec, ssp, obs, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return SEDModel(spec, ssp, observation=obs, **kwargs)


def _lut_constants(model, field, *, bake=False):
    """Shapes of the stellar LUT leaves that the traced ``field`` program holds as constants.

    The LUT is threaded as a jit argument, so the traced program closes over none of its
    leaves. ``bake=True`` closes over them on purpose: the control that shows this check
    sees a baked LUT. Read from the jaxpr, not the lowered text: JAX 0.12.1 passes a large
    closed-over array to the executable as an argument and does not print it, so a text
    comparison across redshifts cannot tell a baked LUT from a threaded one.

    Parameters
    ----------
    model : SEDModel
        Fixed-redshift model built with ``WavePrecomp`` or ``SpectrumPrecomp``.
    field : str
        Observable the loss sums, ``"phot_fnu"`` or ``"spec_fnu"``.
    bake : bool, optional
        Close the stellar LUT over the traced function instead of passing it in.

    Returns
    -------
    list of tuple
        Shapes of the LUT leaves found among the program's constants. Empty when none is
        baked. Scalar leaves are not counted: ``iter_baked_arrays`` skips rank 0.
    """
    jit_fn = model._get_or_build_predict_observables_jit()
    fv = model.spec.get_fixed_values()
    ssp, tmpl, zt = model._resolve_threaded_data(None, None, None)
    p = model.spec.sample(jax.random.PRNGKey(0))
    stellar = tmpl["stellar"]
    rest = {k: v for k, v in tmpl.items() if k != "stellar"}

    def loss(q, fv_, ssp_, rest_, zt_, stellar_):
        out = jit_fn(q, fv_, ssp_, {**rest_, "stellar": stellar_}, zt_)
        return jnp.sum(jnp.abs(getattr(out, field)))

    if bake:

        def traced(q, fv_, ssp_, rest_, zt_):
            return loss(q, fv_, ssp_, rest_, zt_, stellar)

        closed = jax.make_jaxpr(jax.value_and_grad(traced))(p, fv, ssp, rest, zt)
    else:
        closed = jax.make_jaxpr(jax.value_and_grad(loss))(p, fv, ssp, rest, zt, stellar)
    constants = list(iter_baked_arrays(closed))
    return [
        leaf.shape
        for leaf in jax.tree_util.tree_leaves(stellar)
        for arr in constants
        if arr.shape == leaf.shape and np.array_equal(arr, np.asarray(leaf))
    ]


def _spectrum_model(ssp, z):
    obs = Observation(
        spectroscopy=Spectroscopy(wave_obs=np.linspace(3800.0, 9000.0, 400), resample="point")
    )
    # sigma_v_kms=150 keeps the spectrum table serving these point-sampled pixels (#3500).
    spec = _spec(z).merge_observation_params(sigma_v_kms=Fixed(150.0))
    model = _silent_build(spec, ssp, obs, approx=SpectrumPrecomp())
    assert model._approx.get("spectrum_precomp")
    return model


def test_fixed_z_photometry_lut_is_an_argument_not_a_constant(ssp_wneref, phot_obs):
    """At two fixed redshifts with WavePrecomp, the traced photometry bakes no LUT leaf."""
    for z in (0.3, 0.7):
        model = _silent_build(_spec(z), ssp_wneref, phot_obs, approx=WavePrecomp())
        baked = _lut_constants(model, "phot_fnu")
        assert baked == [], f"z={z}: stellar fixed-z LUT baked in as constants: {baked}"


def test_fixed_z_spectrum_lut_is_an_argument_not_a_constant(ssp_wneref):
    """At two fixed redshifts with SpectrumPrecomp, the traced spectrum bakes no LUT leaf."""
    for z in (0.3, 0.7):
        baked = _lut_constants(_spectrum_model(ssp_wneref, z), "spec_fnu")
        assert baked == [], f"z={z}: stellar fixed-z LUT baked in as constants: {baked}"


def test_the_lut_constant_check_sees_a_baked_lut(ssp_wneref, phot_obs):
    """Positive control: a LUT closed over the traced program is found, for both observables."""
    phot = _silent_build(_spec(0.3), ssp_wneref, phot_obs, approx=WavePrecomp())
    assert _lut_constants(phot, "phot_fnu", bake=True)
    assert _lut_constants(_spectrum_model(ssp_wneref, 0.3), "spec_fnu", bake=True)


def test_threaded_lut_gives_the_closure_values_bit_for_bit(ssp_wneref, phot_obs):
    """Threaded LUT == closure LUT bit-for-bit; a foreign-z kernel reproduces its own z."""
    model = _silent_build(_spec(0.3), ssp_wneref, phot_obs, approx=WavePrecomp())
    ssp, tmpl, zt = model._resolve_threaded_data(None, None, None)
    assert "stellar" in tmpl, "fixed-z stellar LUT must be threaded under 'stellar'"

    jit_fn = model._get_or_build_predict_observables_jit()
    fv = model.spec.get_fixed_values()
    p = model.spec.sample(jax.random.PRNGKey(0))

    out_threaded = jit_fn(p, fv, ssp, tmpl, zt).phot_fnu
    tmpl_closure = {k: v for k, v in tmpl.items() if k != "stellar"}
    out_closure = jit_fn(p, fv, ssp, tmpl_closure, zt).phot_fnu
    np.testing.assert_array_equal(np.asarray(out_threaded), np.asarray(out_closure))

    # Guard: z dependence must flow through the arguments. A z=0.3 kernel fed the
    # z=0.7 model's template data and fixed values must reproduce the z=0.7 model.
    model_b = _silent_build(_spec(0.7), ssp_wneref, phot_obs, approx=WavePrecomp())
    ssp_b, tmpl_b, zt_b = model_b._resolve_threaded_data(None, None, None)
    fv_b = model_b.spec.get_fixed_values()
    own_b = model_b._get_or_build_predict_observables_jit()(p, fv_b, ssp_b, tmpl_b, zt_b).phot_fnu
    foreign = jit_fn(p, fv_b, ssp_b, tmpl_b, zt_b).phot_fnu
    np.testing.assert_allclose(np.asarray(foreign), np.asarray(own_b), rtol=1e-12, atol=0)

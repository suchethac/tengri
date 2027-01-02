# SPDX-License-Identifier: BSD-3-Clause
"""The three CGM keys of ``igm={'type': 'asada25'}`` reach the prediction (#3547).

``log_nhi``, ``z_mid`` and ``dz`` were declared but read by nothing: a prior on them
returned itself. Given together they replace the published N_HI(z) by a logistic one.
"""

from __future__ import annotations

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri import (
    DEFAULT,
    Fixed,
    Observation,
    Parameters,
    Photometry,
    SEDModel,
    Uniform,
    WavePrecomp,
    builders,
    load_ssp_data,
)
from tengri.components.igm.igm import _cgm_damping_wing_tau, igm_transmission
from tengri.config.exceptions import ParameterError
from tengri.parameters.groups import parameters_to_groups

pytestmark = pytest.mark.regression_bug

_SSP = load_ssp_data("data/ssp_prsc_miles_chabrier_wNE_logGasU-3.0_logGasZ0.0.h5")
Z = 7.0
LOGISTIC = {"log_nhi": Fixed(21.5), "z_mid": Fixed(7.2), "dz": Fixed(0.4)}


def _build(igm, *, redshift=Z, approx=None):
    return SEDModel.build(
        _SSP,
        sfh={"type": "dpl", "all_params": Fixed(DEFAULT)},
        neb={"type": "none"},
        igm=igm,
        redshift=redshift,
        observation=Observation(
            photometry=Photometry.from_names(["jwst_f090w", "jwst_f115w", "jwst_f150w"])
        ),
        approx=approx,
    )


def _transmission(igm):
    """Model transmission: the observed SED over the same model's without an IGM."""
    seen, bare = (_build(i).predict({}) for i in (igm, {"type": "none"}))
    wave = np.asarray(seen.wave_obs)
    use = (wave > 1218.0 * (1 + Z)) & (wave < 1500.0 * (1 + Z))
    return wave[use], np.asarray(seen.obs_sed())[use] / np.asarray(bare.obs_sed())[use]


@pytest.mark.parametrize("extra", [{}, {"all_params": Fixed(DEFAULT)}])
def test_no_key_keeps_the_published_column_density(extra):
    wave, got = _transmission({"type": "asada25", **extra})
    want = np.asarray(igm_transmission(jnp.asarray(wave), Z, add_cgm=True))
    np.testing.assert_allclose(got, want, rtol=1e-10)
    assert want.min() < 0.9


def test_three_keys_replace_it_by_the_logistic_one():
    wave, got = _transmission({"type": "asada25", **LOGISTIC})
    tau = _cgm_damping_wing_tau(jnp.asarray(wave), Z, 7.2, 0.4, 21.5)
    mean = igm_transmission(jnp.asarray(wave), Z, add_cgm=False)
    np.testing.assert_allclose(got, np.asarray(mean * jnp.exp(-tau)), rtol=1e-10)
    published = np.asarray(igm_transmission(jnp.asarray(wave), Z, add_cgm=True))
    assert np.abs(got / published - 1).max() > 1e-2


@pytest.mark.parametrize("given", [("log_nhi",), ("z_mid", "dz")])
def test_a_subset_is_refused_naming_the_missing_keys(given):
    absent = [k for k in LOGISTIC if k not in given]
    with pytest.raises(ParameterError, match=f"missing {', '.join(absent)}"):
        _build({"type": "asada25", **{k: LOGISTIC[k] for k in given}})


def test_other_igm_types_refuse_the_keys():
    with pytest.raises(ValueError, match="log_nhi"):
        _build({"type": "inoue14", **LOGISTIC})


@pytest.mark.parametrize("redshift", [Z, Uniform(6.5, 7.5)])
def test_free_column_density_moves_photometry_the_same_exact_and_precomputed(redshift):
    igm = {"type": "asada25", **LOGISTIC, "log_nhi": Uniform(17.0, 22.0)}
    exact = _build(igm, redshift=redshift)
    fast = _build(igm, redshift=redshift, approx=WavePrecomp())
    at = {} if redshift == Z else {"redshift": 6.98}

    def band(model, approx, value):
        params = {**at, "igm_log_nhi": value}
        return model.predict(params).photometry(approx=approx)[0]

    for value in (19.0, 21.8):
        np.testing.assert_allclose(band(fast, True, value), band(exact, False, value), rtol=3e-3)
    slope = float(jax.grad(lambda v: band(fast, True, v))(21.8))
    step = float(band(fast, True, 21.81) - band(fast, True, 21.79)) / 0.02
    assert slope < 0
    np.testing.assert_allclose(slope, step, rtol=1e-3)
    assert float(band(fast, True, 21.8) / band(fast, True, 19.0)) < 0.99


def test_free_column_density_photometry_is_exact_wherever_a_sub_band_edge_cuts_the_step():
    """The fast photometry shares the cell of the Ly-alpha step as its build-time table does.

    The redshift moves a sub-band edge through that cell. Averaging the absorber over whole
    node cells was wrong by up to 1.3 % in F090W there (#4433).
    """
    igm = {"type": "asada25", **LOGISTIC, "log_nhi": Uniform(17.0, 22.0)}
    exact = _build(igm, redshift=Uniform(6.5, 7.5))
    fast = _build(igm, redshift=Uniform(6.5, 7.5), approx=WavePrecomp())
    for redshift in (6.9, 6.95, 6.97, 7.05):
        params = {"redshift": redshift, "igm_log_nhi": 21.8}
        got = fast.predict(params).photometry(approx=True)
        want = exact.predict(params).photometry(approx=False)
        np.testing.assert_allclose(got, want, rtol=1e-3, err_msg=f"z = {redshift}")


def test_round_trip_through_groups_keeps_the_keys():
    spec = _build({"type": "asada25", **LOGISTIC}).spec
    igm = parameters_to_groups(spec)["igm"]
    assert {k: igm[k].value for k in LOGISTIC} == {k: v.value for k, v in LOGISTIC.items()}


def test_gradient_is_finite_in_float32_far_below_the_midpoint():
    """There exp(-(z - z_mid)/dz) overflows float32, and its gradient was NaN."""
    with jax.enable_x64(False):
        wave = jnp.asarray([1217.0, 1250.0], dtype=jnp.float32)

        def total(z, z_mid, dz):
            return _cgm_damping_wing_tau(wave * (1.0 + z), z, z_mid, dz, 21.0).sum()

        for point in ((3.0, 12.0, 0.1), (5.5, 12.0, 0.05), (7.0, 8.0, 0.5)):
            args = [jnp.float32(v) for v in point]
            value, slopes = jax.value_and_grad(total, argnums=(0, 1, 2))(*args)
            assert value.dtype == jnp.float32
            # grad-assert: finite-only — 90 widths below the midpoint the column is zero
            assert np.isfinite(slopes).all(), (point, slopes)
        assert np.all(np.asarray(slopes) != 0.0) and float(value) > 0


@pytest.mark.parametrize("dz", [Fixed(0.0), Uniform(-0.5, 0.5)])
def test_a_width_that_is_not_positive_is_refused(dz):
    with pytest.raises(ValueError, match=r"igm_dz.*must be positive"):
        _build({"type": "asada25", **LOGISTIC, "dz": dz})


@pytest.mark.parametrize("redshift, warns", [(4.5, True), (Uniform(3.0, 5.0), True), (Z, False)])
def test_keys_that_cannot_act_warn_at_build(redshift, warns):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _build({"type": "asada25", **LOGISTIC}, redshift=redshift)
    assert any("damping wing is zero" in str(w.message) for w in caught) is warns


def test_builder_factory_takes_the_three_keys():
    group = builders.igm.asada25(**LOGISTIC)
    assert {k: group[k] for k in ("type", *LOGISTIC)} == {"type": "asada25", **LOGISTIC}
    assert _build(group).spec.igm_cgm_logistic


@pytest.mark.parametrize("full", [("log_nhi",), ("log_nhi", "z_mid", "dz")])
def test_full_parameter_names_count_as_given(full):
    igm = {(f"igm_{k}" if k in full else k): v for k, v in LOGISTIC.items()}
    spec = _build({"type": "asada25", **igm}).spec
    assert {k: spec.get_distribution(f"igm_{k}").value for k in LOGISTIC} == {
        k: v.value for k, v in LOGISTIC.items()
    }


def _flat(approx=None, **overrides):
    """The flat form, the only one that can tie a parameter to another."""
    keys = {f"igm_{k}": v for k, v in LOGISTIC.items()}
    spec = Parameters(
        mean_sfh_type="const",
        apply_igm=True,
        igm_model="asada25",
        igm_cgm_logistic=True,
        **{"redshift": Fixed(Z), **keys, **overrides},
    )
    bands = Photometry.from_names(["jwst_f090w", "jwst_f115w"])
    model = SEDModel(spec, _SSP, observation=Observation(photometry=bands), approx=approx)
    free = model.spec.free_params
    return model, {n: float(model.spec.get_distribution(n).unstandardize(0.0)) for n in free}


_MASS = {"sfh_const_log_total_mass": Fixed(21.5)}


@pytest.mark.parametrize("approx", [None, WavePrecomp()])
@pytest.mark.parametrize(
    "target, source, value, other, extra",
    [
        ("igm_z_mid", "redshift", Z, 8.0, {}),
        ("igm_dz", "igm_z_mid", 7.2, 0.4, {}),
        ("redshift", "igm_z_mid", 7.2, Z, {}),
        ("igm_log_nhi", "sfh_const_log_total_mass", 21.5, 20.0, _MASS),
    ],
)
def test_a_tied_key_takes_its_source_value(target, source, value, other, extra, approx):
    """A tie is stored as Fixed(0.0); the model pinned at another value is the control."""
    tied, at = _flat(approx, **extra, **{target: source})
    pinned, _ = _flat(approx, **extra, **{target: Fixed(value)})
    control, _ = _flat(approx, **extra, **{target: Fixed(other)})
    got, want, moved = (np.asarray(m.predict_photometry(at)) for m in (tied, pinned, control))
    np.testing.assert_allclose(got, want, rtol=1e-12)
    assert abs(moved[0] / want[0] - 1.0) > 1e-3
    seen, expected = (m.predict(at).obs_sed() for m in (tied, pinned))
    np.testing.assert_allclose(seen, expected, rtol=1e-12)


@pytest.mark.parametrize("z_mid, warns", [(7.2, False), (4.5, True)])
def test_the_warning_reads_the_source_of_a_tied_redshift(z_mid, warns):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _flat(redshift="igm_z_mid", igm_z_mid=Fixed(z_mid))
    assert any("damping wing is zero" in str(w.message) for w in caught) is warns

# SPDX-License-Identifier: BSD-3-Clause
"""An absent spectrum pixel (``spec_presence``) is scored exactly as a deleted pixel.

``spec_presence`` carries one exact 0/1 per spectrum pixel; a 0 marks the pixel absent. An
absent pixel contributes nothing to the value, the normalization or the gradient, even when
its flux is NaN and its error 0; when the key is missing, nothing changes.

The oracle: the score with interior pixels marked absent equals the score with those pixels
deleted from wavelength, prediction, data, noise and design. The first and last pixels stay,
so the Chebyshev coordinate of the calibration keeps its range on both arms. The arms are
compared on the log density itself (the normalization of :func:`log_normalization` included)
and on its gradient with respect to one scale factor on the prediction, in float64 (the
suite default) at rtol 1e-10. One arm carries garbage 1e6 at the absent entries, another
NaN flux with zero error, so a residual that is merely zeroed instead of removed fails.

Surface protected: the optional ``spec_presence`` data key of the per-galaxy scorer
(:func:`tengri.inference.channels.score`) and the ``pix_mask`` keyword it forwards to the
marginal terms, on the Gaussian, Student-t, calibration-marginal, line-marginal and joint
structures, plus the three refusals of an inapplicable ``spec_presence`` entry.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri.inference.channels import (
    CalibrationSpec,
    LineSpec,
    NoiseSpec,
    Predictions,
    log_normalization,
    score,
)

pytestmark = pytest.mark.contract

N_PIX = 40
N_BANDS = 3
N_LINES = 3
WAVE = np.linspace(4000.0, 8000.0, N_PIX)
#: Interior pixels marked absent in one arm and deleted in the other; pixel 0 and pixel 39
#: stay present.
ABSENT = np.array([7, 23])
ABSENT_BAND = 1
GARBAGE = 1e6
RTOL = 1e-10
DOF = 4.0
F_CAL = 0.07

PIX = np.arange(N_PIX)
SPEC_PRED = 0.5 + 0.4 * np.abs(np.sin(0.35 * PIX))
SPEC_ERR = 0.1 * SPEC_PRED
SPEC_OBS = SPEC_PRED * (1.0 + 0.2 * np.sin(0.7 * PIX))
PHOT_PRED = 0.6 + 0.15 * np.arange(N_BANDS)
PHOT_ERR = 0.1 * PHOT_PRED
PHOT_OBS = PHOT_PRED * (1.0 + 0.2 * np.arange(N_BANDS))
#: Peak-one line profiles about three pixels wide, one line per distinct center.
LINE_CENTERS = np.array([10.0, 20.0, 30.0])
LINE_AMPLITUDES = np.array([0.3, -0.2, 0.5])
DESIGN_SPEC = np.exp(-0.5 * ((PIX[:, None] - LINE_CENTERS) / 1.5) ** 2)
DESIGN_PHOT = 0.5 * np.abs(np.sin(LINE_CENTERS[None, :] + np.arange(N_BANDS)[:, None]))
SPEC_OBS_LINES = SPEC_OBS + DESIGN_SPEC @ LINE_AMPLITUDES
PHOT_OBS_LINES = PHOT_OBS + DESIGN_PHOT @ LINE_AMPLITUDES
#: H-beta, [OIII] 5007 and H-alpha, vacuum wavelengths of the shipped line catalog.
LINE_WAVES = np.array([4862.68, 5008.24, 6564.61])
#: With the luminosity distance below, the model-line prior means land at O(1) on this
#: synthetic flux scale; the pair is chosen for the algebra, not for physical realism.
MODEL_LOG_LUMS = np.array([65.9, 66.0, 65.8])
MODEL_PRIOR_INPUTS = (0.1, 1e27, 1.0, None, 0.0)

LINE_CASES = ("flat_lines", "cloudy_lines", "model_lines", "calibration_lines")
CASES = (
    "gaussian",
    "student_t",
    "calibration",
    "student_t_calibration",
    *LINE_CASES,
    "joint",
    "joint_calibration",
    "joint_calibration_lines",
)
JOINT_CASES = ("joint", "joint_calibration", "joint_calibration_lines")


def _obs(name: str) -> np.ndarray:
    """The observed spectrum of one case: with the line contribution when lines are scored."""
    return SPEC_OBS_LINES if name in LINE_CASES else SPEC_OBS


def _noise(name: str, wavelength: jnp.ndarray) -> NoiseSpec:
    """The noise model of one spectroscopy case; calibration cases read the wavelengths."""
    if name == "gaussian":
        return NoiseSpec(data_type="spectroscopy")
    if name == "student_t":
        return NoiseSpec(
            data_type="spectroscopy",
            student_t=True,
            dof=DOF,
            f_cal_param="noise_frac_cal",
            floor_scale="observed",
        )
    if name == "calibration":
        return NoiseSpec(
            data_type="spectroscopy", calibration=CalibrationSpec(wavelength=wavelength)
        )
    if name == "student_t_calibration":
        return NoiseSpec(
            data_type="spectroscopy",
            student_t=True,
            dof=DOF,
            f_cal_param="noise_frac_cal",
            calibration=CalibrationSpec(wavelength=wavelength),
        )
    if name == "flat_lines":
        return NoiseSpec(
            data_type="spectroscopy",
            lines=LineSpec(mode="marginalized", prior_type="flat", prior_sigma=1.0),
        )
    if name == "cloudy_lines":
        return NoiseSpec(
            data_type="spectroscopy",
            lines=LineSpec(
                mode="marginalized",
                prior_type="cloudy",
                line_wavelengths=LINE_WAVES,
                prior_width_dex=0.3,
            ),
        )
    if name == "model_lines":
        return NoiseSpec(
            data_type="spectroscopy",
            lines=LineSpec(
                mode="marginalized",
                prior_type="model",
                line_wavelengths=LINE_WAVES,
                prior_width_dex=0.3,
                match_index=np.arange(N_LINES),
                matched=np.ones(N_LINES, dtype=bool),
            ),
        )
    if name == "calibration_lines":
        return NoiseSpec(
            data_type="spectroscopy",
            calibration=CalibrationSpec(wavelength=wavelength),
            lines=LineSpec(mode="marginalized", prior_type="flat", prior_sigma=1.0),
        )
    raise KeyError(name)


def _corrupted(name: str, variant: str):
    """The full-size arrays with the absent entries carrying the variant's corruption."""
    spec_pred, spec_obs, spec_err = SPEC_PRED.copy(), _obs(name).copy(), SPEC_ERR.copy()
    phot_pred, phot_obs, phot_err = PHOT_PRED.copy(), PHOT_OBS_LINES.copy(), PHOT_ERR.copy()
    if variant == "garbage":
        spec_pred[ABSENT] = GARBAGE
        spec_obs[ABSENT] = GARBAGE
        phot_pred[ABSENT_BAND] = GARBAGE
        phot_obs[ABSENT_BAND] = GARBAGE
    else:
        spec_obs[ABSENT] = np.nan
        spec_err[ABSENT] = 0.0
        phot_obs[ABSENT_BAND] = np.nan
        phot_err[ABSENT_BAND] = 0.0
    return spec_pred, spec_obs, spec_err, phot_pred, phot_obs, phot_err


class _Arm(NamedTuple):
    """One arm of the oracle: a prediction builder, the data bundle and the noise model."""

    preds: Callable
    data: dict
    noise: NoiseSpec


def _arm(name: str, variant: str, deleted: bool) -> _Arm:
    """The case at full size with the absent entries marked, or with those entries removed."""
    keep = np.ones(N_PIX, dtype=bool)
    keep[ABSENT] = False
    if deleted:
        spec_pred, spec_obs, spec_err = SPEC_PRED[keep], _obs(name)[keep], SPEC_ERR[keep]
        phot_pred, phot_obs, phot_err = PHOT_PRED, PHOT_OBS_LINES, PHOT_ERR
        wavelength, design_spec = WAVE[keep], DESIGN_SPEC[keep]
        presence = spec_presence = None
    else:
        (
            spec_pred,
            spec_obs,
            spec_err,
            phot_pred,
            phot_obs,
            phot_err,
        ) = _corrupted(name, variant)
        wavelength, design_spec = WAVE, DESIGN_SPEC
        spec_presence = np.ones(N_PIX)
        spec_presence[ABSENT] = 0.0
        presence = None
    design_phot = DESIGN_PHOT
    if name in JOINT_CASES:
        phot_keep = np.ones(N_BANDS, dtype=bool)
        phot_keep[ABSENT_BAND] = False
        if deleted:
            phot_pred, phot_obs, phot_err = (
                PHOT_PRED[phot_keep],
                PHOT_OBS_LINES[phot_keep],
                PHOT_ERR[phot_keep],
            )
            design_phot = DESIGN_PHOT[phot_keep]
        else:
            presence = np.ones(N_BANDS)
            presence[ABSENT_BAND] = 0.0
        bands_see_lines = name == "joint"
        noise = NoiseSpec(
            data_type="joint",
            n_phot=len(phot_obs),
            calibration=(
                None if bands_see_lines else CalibrationSpec(wavelength=jnp.asarray(wavelength))
            ),
            lines=(
                None
                if name == "joint_calibration"
                else LineSpec(
                    mode="marginalized",
                    prior_type="flat",
                    prior_sigma=1.0,
                    band_columns=bands_see_lines,
                )
            ),
        )
        data = {
            "data": jnp.asarray(np.concatenate([phot_obs, spec_obs])),
            "noise": jnp.asarray(np.concatenate([phot_err, spec_err])),
        }
        design = np.vstack([design_phot, design_spec]) if bands_see_lines else design_spec
    else:
        noise = _noise(name, jnp.asarray(wavelength))
        data = {"data": jnp.asarray(spec_obs), "noise": jnp.asarray(spec_err)}
        design = design_spec if name in LINE_CASES else None
    if presence is not None:
        data["presence"] = jnp.asarray(presence)
    if spec_presence is not None:
        data["spec_presence"] = jnp.asarray(spec_presence)
    params: dict = {}
    if name in ("student_t", "student_t_calibration"):
        params = {"noise_frac_cal": F_CAL}
    if name == "cloudy_lines":
        params = {"met_logzsol": -0.2, "neb_logU": -3.1}

    def preds(scale):
        return Predictions(
            phot_fnu=None if name not in JOINT_CASES else scale * jnp.asarray(phot_pred),
            spec_fnu=scale * jnp.asarray(spec_pred),
            eline_design=None if design is None else jnp.asarray(design),
            params=params,
            log_line_lums_attenuated=MODEL_LOG_LUMS if name == "model_lines" else None,
            eline_prior_inputs=MODEL_PRIOR_INPUTS if name == "model_lines" else None,
        )

    return _Arm(preds, data, noise)


def _log_density(arm: _Arm, scale) -> jnp.ndarray:
    """The exact log density of one arm at one prediction scale: score plus normalization."""
    value = score(arm.preds(scale), arm.data, arm.noise)
    return value + log_normalization(arm.data, arm.noise)


def _scale_gradient(arm: _Arm) -> jnp.ndarray:
    """The gradient of the log density with respect to one scale factor on the prediction."""

    def value(scale):
        return _log_density(arm, scale)

    return jax.grad(value)(jnp.asarray(1.0))


@pytest.mark.parametrize("variant", ("garbage", "nan"))
@pytest.mark.parametrize("name", CASES)
def test_an_absent_pixel_is_scored_exactly_as_a_deleted_pixel(name, variant):
    full, cut = _arm(name, variant, deleted=False), _arm(name, variant, deleted=True)
    value_full, value_cut = _log_density(full, 1.0), _log_density(cut, 1.0)
    assert np.isfinite(float(value_full))
    np.testing.assert_allclose(float(value_full), float(value_cut), rtol=RTOL)
    grad_full, grad_cut = _scale_gradient(full), _scale_gradient(cut)
    assert np.isfinite(float(grad_full)) and float(grad_full) != 0.0
    assert np.isfinite(float(grad_cut)) and float(grad_cut) != 0.0
    np.testing.assert_allclose(float(grad_full), float(grad_cut), rtol=RTOL)


def test_an_all_present_spec_presence_equals_no_key():
    """Marking every pixel present must leave the value and the gradient of the keyless fit."""
    noise = NoiseSpec(data_type="spectroscopy")
    plain = {"data": jnp.asarray(SPEC_OBS), "noise": jnp.asarray(SPEC_ERR)}
    ones = {**plain, "spec_presence": jnp.ones(N_PIX)}
    arm = _Arm(lambda scale: Predictions(spec_fnu=scale * jnp.asarray(SPEC_PRED)), plain, noise)
    arm_ones = _Arm(arm.preds, ones, noise)
    np.testing.assert_allclose(
        float(_log_density(arm_ones, 1.0)), float(_log_density(arm, 1.0)), rtol=RTOL
    )
    np.testing.assert_allclose(
        float(_scale_gradient(arm_ones)), float(_scale_gradient(arm)), rtol=RTOL
    )


def test_a_spec_presence_without_a_spectrum_is_refused():
    data = {"data": jnp.ones(3), "noise": jnp.ones(3), "spec_presence": jnp.ones(2)}
    with pytest.raises(
        ValueError, match="spec_presence entry masks spectrum pixels, and this data has none"
    ):
        score(Predictions(phot_fnu=jnp.ones(3)), data, NoiseSpec(data_type="photometry"))


@pytest.mark.parametrize("data_type,n_phot", [("spectroscopy", 0), ("joint", 3)])
def test_a_spec_presence_of_the_wrong_length_is_refused(data_type, n_phot):
    n_pix = 6
    data = {
        "data": jnp.ones(n_pix + n_phot),
        "noise": jnp.ones(n_pix + n_phot),
        "spec_presence": jnp.ones(5),
    }
    preds = Predictions(phot_fnu=jnp.ones(n_phot), spec_fnu=jnp.ones(n_pix))
    with pytest.raises(
        ValueError, match=r"spec_presence has 5 entries; the spectral block has 6 pixels"
    ):
        score(preds, data, NoiseSpec(data_type=data_type, n_phot=n_phot))


def test_a_spec_presence_under_a_correlated_covariance_is_refused():
    data = {"data": jnp.ones(6), "noise": jnp.ones(6), "spec_presence": jnp.ones(6)}
    with pytest.raises(
        ValueError, match="pixels cannot be marked absent under a correlated covariance"
    ):
        score(
            Predictions(spec_fnu=jnp.ones(6)),
            data,
            NoiseSpec(data_type="spectroscopy", covariance="dense"),
        )

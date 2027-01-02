# SPDX-License-Identifier: BSD-3-Clause
"""Contract: point resampling warns when it aliases narrow emission lines (#3693).

When the spectrum channel is point-sampled and the narrowest rendered emission
line's effective sigma (line width and instrument kernel in quadrature;
the stellar velocity dispersion does not broaden emission lines) is below one pixel
width, the build emits one
:class:`~tengri.config.exceptions.AdvisoryWarning` naming
``Spectroscopy(resample='conserving')`` and the ~1.2 % line-flux error scale.
The warning is issued once at model build, not at every predict call.

Point resampling stays explicit: this is an advisory, not an automatic switch
of mode.
"""

from __future__ import annotations

import math
import warnings
from pathlib import Path

import numpy as np
import pytest

from tengri import DEFAULT, Fixed, Observation, SEDModel, Spectroscopy, Uniform, load_ssp_data
from tengri.config.exceptions import AdvisoryWarning

pytestmark = pytest.mark.contract

_BARE = "data/fsps_prsc_miles_chabrier.h5"
_DUST = {
    "type": "single_component",
    "law": "calzetti",
    "all_params": Fixed(DEFAULT),
}


def _require():
    for f in (_BARE, "data/cue_weights.npz"):
        if not Path(f).is_file():
            pytest.skip(f"missing {f}")


def _build(ssp, *, wave, resolution, resample, eline_sigma_kms, sigma_v_kms=None):
    """Cue single-screen model (the test_single_screen_republishes_nebular fixture).

    The base build is performed with warnings ignored (its default line width is
    resolved, so it is silent); the returned model is rebuilt with the requested
    line width, where the advisory fires once at construction.
    """
    obs = Observation(
        spectroscopy=Spectroscopy(wave_obs=wave, resolution=resolution, resample=resample)
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        base = SEDModel.build(
            ssp_data=ssp,
            observation=obs,
            redshift=Fixed(1.0),
            sfh={
                "type": "dpl",
                "all_params": Fixed(DEFAULT),
                "age_frac": Uniform(0.00362663, 0.145065),
                "log_total_mass": Uniform(8, 12),
            },
            dust_attenuation=_DUST,
            neb={
                "type": "cue",
                "ionizing_combine": "per_age",
                "all_params": Fixed(DEFAULT),
                "neb_logU": Uniform(-3.5, -2.0),
            },
            approx=None,
            met={"type": "delta", "logzsol": Fixed(0.0)},
        )
    extra = {} if sigma_v_kms is None else {"sigma_v_kms": Fixed(sigma_v_kms)}
    merged = base.spec.merge_observation_params(eline_sigma_kms=Fixed(eline_sigma_kms), **extra)
    return SEDModel(merged, ssp, observation=obs)


@pytest.fixture(scope="module")
def ssp():
    _require()
    return load_ssp_data(_BARE)


def test_point_resampling_alias_warning_pure():
    """point_resampling_alias_warning: resolved, unresolved, and the boundary (#3693)."""
    from tengri.observation.line_aliasing import point_resampling_alias_warning

    assert point_resampling_alias_warning(30.0, 100.0, 100.0) is None
    msg = point_resampling_alias_warning(100.0, 20.0, 30.0)
    assert isinstance(msg, str) and "conserving" in msg and "1.2%" in msg, msg
    # Boundary exactly equal: effective sigma == pixel width -> resolved -> None.
    boundary = math.hypot(20.0, 30.0)
    assert point_resampling_alias_warning(boundary, 20.0, 30.0) is None


def _conserving_warnings(ssp, *, wave, resolution, resample, eline_sigma_kms, sigma_v_kms=None):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _build(
            ssp,
            wave=wave,
            resolution=resolution,
            resample=resample,
            eline_sigma_kms=eline_sigma_kms,
            sigma_v_kms=sigma_v_kms,
        )
    return [w for w in caught if "conserving" in str(w.message)]


def test_point_resampling_aliases_narrow_line_warns_once(ssp):
    """A 20 km/s line on a coarse grid is unresolved by the pixel: one advisory."""
    wave = np.linspace(4800, 5100, 300)
    hits = _conserving_warnings(
        ssp, wave=wave, resolution=20000.0, resample="point", eline_sigma_kms=20.0
    )
    assert len(hits) == 1, hits
    assert issubclass(hits[0].category, AdvisoryWarning)
    msg = str(hits[0].message)
    assert "conserving" in msg and "1.2%" in msg, msg


def test_point_resampling_conserving_is_silent(ssp):
    """resample='conserving' integrates over the pixel: no advisory."""
    wave = np.linspace(4800, 5100, 300)
    hits = _conserving_warnings(
        ssp, wave=wave, resolution=20000.0, resample="conserving", eline_sigma_kms=20.0
    )
    assert not hits, [str(w.message) for w in hits]


def test_point_resampling_wide_line_is_silent(ssp):
    """A 300 km/s line at R = 2000 is resolved by the pixel: no advisory."""
    wave = np.linspace(4800, 5100, 300)
    hits = _conserving_warnings(
        ssp, wave=wave, resolution=2000.0, resample="point", eline_sigma_kms=300.0
    )
    assert not hits, [str(w.message) for w in hits]


def test_large_stellar_sigma_v_does_not_hide_the_warning(ssp):
    """A 20 km/s emission line still warns when the stellar sigma_v is 500 km/s (#3693).

    Emission lines take the instrument-only kernel, so sigma_v must not enter the width.
    """
    wave = np.linspace(4800, 5100, 300)
    hits = _conserving_warnings(
        ssp,
        wave=wave,
        resolution=20000.0,
        resample="point",
        eline_sigma_kms=20.0,
        sigma_v_kms=500.0,
    )
    assert len(hits) == 1, [str(w.message) for w in hits]

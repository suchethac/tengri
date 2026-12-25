# SPDX-License-Identifier: BSD-3-Clause
r"""Every registered AGN type predicts the same values in float32 as in float64 (#4449).

A float32 AGN template can be finite and still wrong: a disc or an emission line whose shape
depends on the bolometric luminosity keeps the right normalization when its shape is taken at
the wrong luminosity. So this file compares values, for each name in the registry, over
log10(L_bol / L_sun) = 8 to 14. A type registered later is covered without an edit here.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import tengri
from tengri import DEFAULT, Fixed, Observation, Photometry, SEDModel, Uniform
from tengri.components.agn.unified import AGN_MODELS, monolithic_agn_model_names

pytestmark = pytest.mark.regression_bug

_SSP = "data/ssp_prsc_miles_chabrier_wNE_logGasU-3.0_logGasZ0.0.h5"
_AGN_TYPES = sorted(monolithic_agn_model_names() | set(AGN_MODELS))
_BANDS = ("galex_fuv", "sdss_r", "wise_w4")
_LOG_LBOL = (8.0, 10.0, 13.0, 14.0)

#: Without blocks ``composable`` emits no AGN light and the comparison would see only stars.
_BLOCKS = {
    "composable": {
        "disc": {"type": "multicolor", "all_params": Fixed(DEFAULT)},
        "nlr": {"type": "analytic", "all_params": Fixed(DEFAULT)},
        "blr": {"type": "analytic", "all_params": Fixed(DEFAULT)},
        "torus": {"type": "silva04", "all_params": Fixed(DEFAULT)},
    }
}

#: The types that agree reach 2.4e-5 at worst (a grahsp line, log L_bol = 8), about 200 float32
#: roundings (6e-8 each) added up over the template sums and the log10 rescaling; composable
#: reaches 1e-5 in the bands. The limit is four times that worst case.
_RTOL = 1e-4

#: The rest SED is compared where nu L_nu is above this fraction of its peak. Below it a value
#: carries no weight in a band, and float32 cancellation there is not a defect.
_PEAK_FRACTION = 1e-4

#: A float32 model holds its wavelength grid and its line centers in float32, each within half a
#: rounding step (2^-24 relative) of the float64 value. To first order that changes F(lambda) by
#: 2 * 2^-24 * |d ln F / d ln lambda| relative, however exact the arithmetic is: about 3e-4 at 4
#: sigma from the center of a 500 km/s line. The cap keeps an unresolved edge under test.
_WAVE_ROUNDING = 2 * 2.0**-24
_MAX_SHAPE_LIMIT = 1e-3


def _shape_limit(wave, sed):
    """Allowed relative SED difference: ``_RTOL`` plus the wavelength rounding, capped.

    The slope is that of the float64 SED, the steeper of the two sides of each node.
    """
    log_sed = np.log(np.maximum(sed, sed.max() * 1e-30))
    slope = np.abs(np.diff(log_sed) / np.diff(np.log(wave)))
    steepest = np.maximum(np.append(slope, 0.0), np.insert(slope, 0, 0.0))
    return np.minimum(_RTOL + _WAVE_ROUNDING * steepest, _MAX_SHAPE_LIMIT)


#: Types whose spectral shape was once evaluated at the float32 reference luminosity. A fixed
#: ``agn_log_lbol`` reaches the template by its own route, so they are also checked fixed.
_LUMINOSITY_SHAPED = (
    "adaf",
    "kubota_done",
    "kubota_done_full",
    "multicolor_agn",
    "qsogen",
    "unified_nlr_blr",
)


def _predict(agn_type, dtype, *, fixed=(), **groups):
    """``{log_lbol: (photometry, rest_sed, wave_rest, lean)}`` of one AGN type in one precision.

    ``lean`` is ``predict_photometry``, the surface a fit calls. In float32 it carries the SED in
    the internal unit (#1388); ``predict`` returns a physical SED and never does.

    ``agn_log_lbol`` is free and evaluated at ``_LOG_LBOL``, or, with ``fixed``, pinned at each
    of those values in a model of its own. ``groups`` adds model groups such as ``radio``.
    """
    out = {}
    with jax.enable_x64(dtype is jnp.float64):
        for prior in [Fixed(value) for value in fixed] or [Uniform(7.0, 15.0)]:
            model = SEDModel.build(
                ssp_data=tengri.load_ssp_data(_SSP),
                observation=Observation(photometry=Photometry.from_names(list(_BANDS))),
                # 10^4 Msun of stars, so that starlight cannot hide the AGN at log L_bol = 8.
                sfh={
                    "type": "delayed",
                    "all_params": Fixed(DEFAULT),
                    "log_total_mass": Fixed(4.0),
                },
                agn={
                    "type": agn_type,
                    "all_params": Fixed(DEFAULT),
                    "log_lbol": prior,
                    **_BLOCKS.get(agn_type, {}),
                },
                redshift=Fixed(0.1),
                **groups,
            )
            for log_lbol in (prior.value,) if fixed else _LOG_LBOL:
                params = {} if fixed else {"agn_log_lbol": jnp.asarray(log_lbol, dtype=dtype)}
                pred = model.predict(params)
                photometry, rest_sed = pred.photometry(), pred.rest_sed()
                lean = model.predict_photometry(params)
                assert photometry.dtype == rest_sed.dtype == lean.dtype == dtype
                out[log_lbol] = tuple(
                    np.asarray(x, dtype=np.float64)
                    for x in (photometry, rest_sed, pred.wave_rest, lean)
                )
    return out


def _assert_same(label, reference, single):
    """Fail with every luminosity where bands or rest SED leave the limits, or are not finite."""
    faint, bright = reference[min(reference)][0], reference[max(reference)][0]
    assert np.all(bright > 10.0 * faint), f"{label}: the bands do not follow agn_log_lbol"

    problems = []
    for log_lbol, (phot, sed, wave, lean) in reference.items():
        phot32, sed32, _, lean32 = single[log_lbol]
        assert np.all(np.isfinite(phot)) and np.all(np.isfinite(sed))
        assert np.all(phot != 0.0) and np.any(sed != 0.0)
        band = np.abs(phot32 / phot - 1.0)
        if not band.max() <= _RTOL:
            problems.append(f"log L_bol {log_lbol}: {_BANDS} off by {band}")
        lean_band = np.abs(lean32 / lean - 1.0)
        if not lean_band.max() <= _RTOL:
            problems.append(f"log L_bol {log_lbol}: predict_photometry off by {lean_band}")
        n_bad = np.sum(~np.isfinite(sed32))
        if n_bad:
            problems.append(f"log L_bol {log_lbol}: {n_bad} SED values are inf or NaN")
            continue
        nu_l_nu = sed / wave
        seen = nu_l_nu > _PEAK_FRACTION * nu_l_nu.max()
        shape = np.abs(sed32[seen] / sed[seen] - 1.0)
        limit = _shape_limit(wave, sed)[seen]
        excess = shape / limit
        print(  # shown by ``pytest -rP``
            f"{label} log L_bol {log_lbol}: bands {band.max():.1e}, "
            f"predict_photometry {lean_band.max():.1e}, SED {shape.max():.1e}; "
            f"limit above {2 * _RTOL:.0e} at {np.sum(limit > 2 * _RTOL)} of {limit.size} "
            f"wavelengths, largest {limit.max():.1e}"
        )
        if excess.max() > 1.0:
            where = wave[seen][np.argmax(excess)]
            problems.append(f"log L_bol {log_lbol}: SED off by {shape.max():.1e} at {where:.0f} A")
    assert not problems, f"{label}, float32 against float64:\n" + "\n".join(problems)


@pytest.mark.parametrize("agn_type", _AGN_TYPES)
def test_float32_values_match_float64(agn_type):
    """Bands and rest SED agree with float64 at every luminosity, and nothing is inf or NaN."""
    try:
        reference = _predict(agn_type, jnp.float64)
    except FileNotFoundError as err:
        pytest.skip(f"agn type {agn_type!r} needs a data file that is not installed: {err}")
    _assert_same(agn_type, reference, _predict(agn_type, jnp.float32))


@pytest.mark.parametrize("agn_type", _LUMINOSITY_SHAPED)
def test_fixed_luminosity_matches_float64(agn_type):
    """The same agreement with ``agn_log_lbol`` fixed instead of free."""
    fixed = (10.0, 13.0)
    _assert_same(
        f"{agn_type}, fixed",
        _predict(agn_type, jnp.float64, fixed=fixed),
        _predict(agn_type, jnp.float32, fixed=fixed),
    )


def test_qsogen_is_finite_on_a_radio_grid():
    """A radio component extends the grid to 30 m, where hc/(lambda k T) is below 1e-7."""
    radio = {
        "sf": {"type": "none"},
        "agn": {"type": "powerlaw"},
        "all_params": Fixed(DEFAULT),
    }
    reference = _predict("qsogen", jnp.float64, radio=dict(radio))
    assert reference[_LOG_LBOL[0]][2].max() > 2e11
    _assert_same("qsogen with radio", reference, _predict("qsogen", jnp.float32, radio=radio))

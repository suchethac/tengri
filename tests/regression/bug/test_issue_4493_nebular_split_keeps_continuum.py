# SPDX-License-Identifier: BSD-3-Clause
"""#4493: the fast nebular table keeps every backend's continuum.

The table is built from ``NebularSEDComponent.split_sed`` (continuum plus line list). A
backend that has a continuum but inherits the line-only split loses it on the fast path
only: Gutkin+2016 photometry was up to 5% faint while the exact path was right.
"""

from __future__ import annotations

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri import (
    DEFAULT,
    FeaturePrecomp,
    Fixed,
    Observation,
    Photometry,
    SEDModel,
    Uniform,
    WavePrecomp,
    load_ssp_data,
)
from tengri.components.nebular._models import NEBULAR_MODELS, nebular_backend_classes
from tengri.components.nebular._shared import render_nebular_lines
from tengri.components.nebular.component import NebularSEDComponent
from tengri.forward.orchestrator import slice_params_for_component
from tests._data_skip import CLOUDY_GRID_MIST, CUE_WEIGHTS, DATA_DIR

pytestmark = pytest.mark.regression_bug

#: Bare-stellar grids: the real one, else the synthetic one tests/conftest.py writes.
_SSP_FILES = ("fsps_prsc_miles_chabrier.h5", "ssp_prsc_bc03_chabrier.h5")
_BANDS = ["sdss_u", "hsc_g", "hsc_r", "hsc_i", "hsc_z", "hsc_y"]
_CALZETTI = {"type": "two_component", "law": "calzetti", "all_params": Fixed(DEFAULT)}

#: Fast against exact band flux; measured worst 1.1e-4, the missing continuum was 3e-3 to 5e-2.
_BAND_RTOL = 5e-4


def _withheld(name: str) -> bool:
    """Whether builds refuse this backend (MAPPINGS, until its grid is rebuilt)."""
    return name in NEBULAR_MODELS and bool(NEBULAR_MODELS[name].withheld)


_SPLIT_BACKENDS = sorted(
    name
    for name, cls in nebular_backend_classes().items()
    if cls.supports_split_sed and not _withheld(name)
)
#: Build options where the grammar needs more than the class's ``config_name``.
_NEB_GROUP = {
    "cue": {"type": "cue", "ionizing_combine": "per_age"},
    "cloudy_grid": {"type": "cloudy"},
}
_DATA_FILE = {"cue": CUE_WEIGHTS, "cloudy_grid": CLOUDY_GRID_MIST}


@pytest.fixture(scope="module")
def ssp():
    for name in _SSP_FILES:
        if (DATA_DIR / name).is_file():
            return load_ssp_data(str(DATA_DIR / name))
    pytest.skip(f"no bare-stellar SSP grid in {DATA_DIR}")


def _build(ssp, neb, *, z=0.05, dust=None, approx=None):
    groups = {} if dust is None else {"dust_attenuation": dust}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return SEDModel.build(
            ssp_data=ssp,
            observation=Observation(photometry=Photometry.from_names(_BANDS)),
            sfh={
                "type": "delayed",
                "all_params": Fixed(DEFAULT),
                "log_total_mass": Uniform(8, 12),
            },
            redshift=Fixed(z),
            neb={"all_params": Fixed(DEFAULT), **neb},
            approx=approx,
            **groups,
        )


def _split_and_sed(model):
    """``(continuum, rendered lines, sed_nebular)`` of one model [erg/s/Hz]."""
    params = {k: 10.0 for k in model.spec.free_params}
    state = model.predict_state(params)
    comp = next(c for c in model._build_component_chain() if isinstance(c, NebularSEDComponent))
    resolved = {**model.spec.get_fixed_values(), **params}
    sliced = slice_params_for_component(comp, resolved)
    cont, line_wave, log_lum = comp.split_sed(state, sliced)
    # Rendered in units of 1e40 erg/s so the float32 case stays in range.
    lines = render_nebular_lines(
        line_wave, 10.0 ** (log_lum - 40.0), state.wave, comp._line_kinematics(sliced)
    )
    return (
        np.asarray(cont, dtype=float),
        np.asarray(lines, dtype=float) * 1e40,
        np.asarray(state.derived["sed_nebular"], dtype=float),
    )


@pytest.mark.parametrize("name", _SPLIT_BACKENDS)
def test_split_continuum_plus_lines_is_the_nebular_sed(ssp, name):
    """Every splittable backend a build accepts: continuum + rendered lines = ``sed_nebular``."""
    needed = _DATA_FILE.get(name)
    if needed is not None and not needed.is_file():
        pytest.skip(f"needs {needed.name}")
    cont, lines, sed = _split_and_sed(_build(ssp, _NEB_GROUP.get(name, {"type": name})))
    assert sed.max() > 0.0
    # atol is far below any backend's continuum (1e-4 of the peak would already hide one).
    np.testing.assert_allclose(cont + lines, sed, rtol=1e-6, atol=1e-10 * sed.max())


def test_gutkin16_split_has_a_continuum_unless_switched_off(ssp):
    cont, _, _ = _split_and_sed(_build(ssp, {"type": "gutkin16"}))
    assert (cont > 0).any()
    cont, lines, sed = _split_and_sed(_build(ssp, {"type": "gutkin16", "continuum": "none"}))
    np.testing.assert_array_equal(cont, 0.0)
    np.testing.assert_allclose(lines, sed, rtol=1e-6, atol=1e-10 * sed.max())


@pytest.mark.parametrize("x64", [True, False], ids=["float64", "float32"])
@pytest.mark.parametrize("dust", [None, _CALZETTI], ids=["no_dust", "calzetti"])
@pytest.mark.parametrize("z", [0.05, 0.8])
def test_gutkin16_fast_photometry_matches_exact(ssp, z, dust, x64):
    neb = {"type": "gutkin16"}
    exact = _build(ssp, neb, z=z, dust=dust)
    params = {k: 10.0 for k in exact.spec.free_params}
    reference = np.asarray(exact.predict_photometry(params))
    with jax.enable_x64(x64):
        fast = _build(ssp, neb, z=z, dust=dust, approx=(WavePrecomp(), FeaturePrecomp()))
        flux = fast.predict_photometry({k: jnp.asarray(v) for k, v in params.items()})
    assert flux.dtype == (np.float64 if x64 else np.float32)
    np.testing.assert_allclose(np.asarray(flux, dtype=float), reference, rtol=_BAND_RTOL)

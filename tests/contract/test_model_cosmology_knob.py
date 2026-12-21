# SPDX-License-Identifier: BSD-3-Clause
"""U3 slice 1: ``SEDModel.build(cosmology=)``, default Planck18.

A model carries one flat w0waCDM cosmology and uses it for every distance it computes; two
models that differ only in it must predict different photometry, on the exact path and under
the LUT path, in one process (no table cached under Planck18 may be reused). The default is
bit-identical to a model built before the knob existed.
"""

from __future__ import annotations

import numpy as np
import pytest

import tengri
from tengri import DEFAULT, Fixed, Observation, Photometry, WavePrecomp
from tengri.cosmology import PLANCK18, CosmoParams

pytestmark = pytest.mark.contract

OTHER = CosmoParams(
    Om0=0.25, w0=-1.0, wa=0.0, h=0.72, Tcmb0=2.7255, Neff=3.046, m_nu_eV=(0.0, 0.0, 0.06)
)
_SFH = {
    "type": "const",
    "all_params": Fixed(DEFAULT),
    "start_gyr": Fixed(1.0),
    "end_gyr": Fixed(0.0),
}


@pytest.fixture(scope="module")
def ssp():
    return tengri.load_ssp("fsps_prsc_miles_chabrier", download=False)


def _build(ssp, approx=None, **kw):
    obs = Observation(photometry=Photometry.from_names(["sdss_g", "sdss_r", "sdss_i"]))
    return tengri.SEDModel.build(
        ssp_data=ssp,
        observation=obs,
        sfh=_SFH,
        redshift=Fixed(0.3),
        neb={"type": "none"},
        approx=approx,
        **kw,
    )


@pytest.mark.parametrize("approx", [None, WavePrecomp()], ids=["exact", "wave_lut"])
def test_two_cosmologies_in_one_process_predict_different_photometry(ssp, approx):
    base = _build(ssp, approx)
    other = _build(ssp, approx, cosmology=OTHER)
    f0 = np.asarray(base.predict_photometry({}))
    f1 = np.asarray(other.predict_photometry({}))
    assert not np.allclose(f0, f1, rtol=1e-3, atol=0.0)
    # Built after the Planck18 model, the other model still answers for ITS distance:
    # the flux ratio is the squared distance ratio (same SED, same redshift).
    from tengri.cosmology import luminosity_distance

    ratio = (
        float(luminosity_distance(0.3, cosmo=PLANCK18))
        / float(luminosity_distance(0.3, cosmo=OTHER))
    ) ** 2
    np.testing.assert_allclose(f1 / f0, ratio, rtol=2e-3)


@pytest.mark.parametrize("approx", [None, WavePrecomp()], ids=["exact", "wave_lut"])
def test_default_is_bit_identical_to_explicit_planck18(ssp, approx):
    a = np.asarray(_build(ssp, approx).predict_photometry({}))
    b = np.asarray(_build(ssp, approx, cosmology=PLANCK18).predict_photometry({}))
    np.testing.assert_array_equal(a, b)


def test_cosmology_is_part_of_the_compile_signature_only_when_not_default(ssp):
    default = _build(ssp)
    assert default.compile_signature() == _build(ssp, cosmology=PLANCK18).compile_signature()
    assert default.compile_signature() != _build(ssp, cosmology=OTHER).compile_signature()


def test_summary_states_the_cosmology_and_the_observation_nuisances(ssp):
    text = _build(ssp).summary()
    assert "Cosmology:   Planck18" in text
    assert "lsf_scale=1 (fixed)" in text and "line_flux_scaling=1 (fixed)" in text
    assert "custom" in _build(ssp, cosmology=OTHER).summary()


def test_a_non_cosmology_value_is_refused(ssp):
    with pytest.raises(TypeError, match="CosmoParams"):
        _build(ssp, cosmology="planck18")


def test_fast_nebular_refuses_a_non_default_cosmology(ssp):
    # The grid bakes Planck18 distances (slice 2); a refusal beats a silently wrong table.
    with pytest.raises(NotImplementedError, match="Planck18"):
        _build(ssp, cosmology=OTHER).enable_fast_nebular([5000.0])

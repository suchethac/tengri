# SPDX-License-Identifier: BSD-3-Clause
"""The line split of the LUT's IGM weighting reduces to the old formula without lines (#4255).

``spectral_igm_correction`` weights a component's band flux by its own transmission
:math:`T_{c,b}`. With a ``LineSplit`` the continuum keeps the node weighting and the lines enter
analytically; with no line luminosity the two must agree, and the correction must be non-zero so
the comparison is not vacuous.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from tengri.observation._igm_weighting import spectral_igm_correction
from tengri.observation.line_projection import LineSplit
from tengri.utils.band_projection import BandSpec
from tengri.utils.filter_convention import FilterConvention

pytestmark = pytest.mark.contract


def _inputs(z: float = 0.0):
    wave = jnp.linspace(900.0, 1500.0, 601)
    fw = np.linspace(1000.0, 1400.0, 41)
    ft = np.sin(np.linspace(0.0, np.pi, 41))
    bands = BandSpec(
        filters=([fw], [ft]), convention=FilterConvention.BESSELL, n_subbands=None, lyc_gate=False
    )
    step = jnp.where(wave < 1215.67, 0.02, 1.0)  # an IGM-like step across the band
    sed = 1.0 + 40.0 * jnp.exp(-0.5 * ((wave - 1215.67) / 3.0) ** 2)
    return wave, bands, step, sed


def _split(sed, wave, log_lum):
    deposit = jnp.where(jnp.abs(wave - 1215.67) < 8.0, sed - 1.0, 0.0)
    return LineSplit(
        nodes=deposit,
        waves=jnp.array([1215.67]),
        sigma_kms=jnp.array([100.0]),
        log_lums=jnp.array([log_lum]),
        igm=jnp.array([0.5]),
    )


def test_zero_luminosity_split_equals_the_unsplit_weighting():
    wave, bands, step, sed = _inputs()
    reach = jnp.arange(1)
    band_flux = jnp.ones(1)
    t_avg = jnp.full(1, 0.4)
    old = spectral_igm_correction([(band_flux, sed, None)], step, reach, wave, bands, 0.0, t_avg)
    # The deposit is zero luminosity: the continuum is the whole spectrum less the spike, and the
    # spike is the part of ``sed`` the split removes, so use a split whose nodes are all zero.
    split = LineSplit(
        nodes=jnp.zeros_like(sed),
        waves=jnp.array([1215.67]),
        sigma_kms=jnp.array([100.0]),
        log_lums=jnp.array([-300.0]),
        igm=jnp.array([0.5]),
    )
    new = spectral_igm_correction([(band_flux, sed, split)], step, reach, wave, bands, 0.0, t_avg)
    assert float(jnp.abs(old[0])) > 1e-3, "the probe has no IGM-weighting correction to compare"
    np.testing.assert_allclose(np.asarray(new), np.asarray(old), rtol=1e-12, atol=0.0)


def test_a_line_on_the_step_reads_the_profile_average_not_the_node():
    """With the line's luminosity carried analytically, its weight is its profile average."""
    wave, bands, step, sed = _inputs()
    reach = jnp.arange(1)
    band_flux = jnp.ones(1)
    t_avg = jnp.full(1, 0.4)
    split = _split(sed, wave, log_lum=40.0)
    split_node = split._replace(igm=jnp.array([0.02]))
    on_average = spectral_igm_correction(
        [(band_flux, sed, split)], step, reach, wave, bands, 0.0, t_avg
    )
    on_node = spectral_igm_correction(
        [(band_flux, sed, split_node)], step, reach, wave, bands, 0.0, t_avg
    )
    assert float(on_average[0]) > float(on_node[0]), "a larger line transmission must raise T_own"

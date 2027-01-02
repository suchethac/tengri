# SPDX-License-Identifier: BSD-3-Clause
"""Issue #3789: ``xray_aird`` never received the AGN corona's UV anchor.

``XRayAirdSEDComponent`` fed the corona from ``L_2500_30deg`` (the SKIRTOR key). The
composable AGN publishes ``L_2500_intrinsic`` instead, so with a composable AGN the
anchor was always zero and ``gamma_agn`` / ``log_nh`` could not move the X-ray band.
The fix reads the same intrinsic -> SKIRTOR -> bolometric chain as the ``simple`` mode
(:func:`tengri.components.xray.xray.corona_l_2500`).
"""

import warnings

import jax
import numpy as np
import pytest

import tengri
from tengri import DEFAULT, FREE, Fixed, SEDModel, Uniform
from tengri.components.agn.component import AGNSEDComponent
from tengri.components.xray.xray_model import XRayAirdSEDComponent

pytestmark = pytest.mark.regression_bug

#: AGN UV luminosity keys a component can read for the X-ray corona.
_AGN_UV_KEYS = frozenset({"L_2500_intrinsic", "L_2500_30deg"})

#: Rest-frame 0.5-10 keV band [Angstrom].
_XRAY_BAND_AA = (1.24, 24.8)


def test_aird_reads_the_uv_anchor_the_composable_agn_publishes():
    """xray_aird must read the intrinsic L_2500 that the composable AGN publishes.

    ``L_2500_30deg`` stays a valid fallback for monolithic SKIRTOR, so only the primary
    (intrinsic) key is required here.
    """
    aird_reads = {k.name for k in XRayAirdSEDComponent().optional_inputs()} & _AGN_UV_KEYS
    agn_publishes = {k.name for k in AGNSEDComponent().outputs()} & _AGN_UV_KEYS
    assert "L_2500_intrinsic" in aird_reads, (
        f"xray_aird reads {sorted(aird_reads)} and not the composable AGN's intrinsic "
        f"L_2500 (published: {sorted(agn_publishes)}); the AGN corona is zero."
    )
    assert "L_2500_intrinsic" in agn_publishes


@pytest.fixture(scope="module")
def obs():
    """Minimal photometry fixture."""
    return tengri.Photometry.from_names(("sdss_g", "sdss_r", "sdss_i"))


def test_aird_corona_responds_to_gamma_agn_with_composable_agn(ssp_data_wne, obs):
    """With a composable AGN, the aird X-ray band moves when ``gamma_agn`` moves.

    Plain ``predict(params).rest_sed()`` path, no spies. Before #3789 the corona was
    zero, so the band flux was exactly independent of ``gamma_agn``.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = SEDModel.build(
            ssp_data=ssp_data_wne,
            observation=obs,
            sfh={"type": "dpl", "all_params": FREE},
            dust_attenuation={
                "type": "two_component",
                "law": "power_law",
                "all_params": Fixed(DEFAULT),
            },
            xray={
                "type": "xray_aird",
                "all_params": FREE,
                "gamma_agn": Uniform(1.0, 3.0),
            },
            agn={
                "type": "composable",
                "all_params": FREE,
                "log_lbol": Uniform(12.5, 13.5),
                "disc": {"type": "multicolor"},
                "torus": {"type": "skirtor"},
            },
            redshift=Fixed(0.1),
        )
    params = model.spec.sample(jax.random.PRNGKey(0))

    def band_flux(gamma):
        pred = model.predict({**params, "xray_gamma_agn": np.asarray(gamma)})
        wave = np.asarray(pred.wave_rest)
        sed = np.asarray(pred.rest_sed())
        lo, hi = _XRAY_BAND_AA
        return float(np.sum(sed[(wave >= lo) & (wave <= hi)]))

    flux_soft = band_flux(1.0)
    flux_hard = band_flux(3.0)
    assert np.isfinite(flux_soft) and np.isfinite(flux_hard)
    rel_change = abs(flux_soft - flux_hard) / abs(flux_soft)
    assert rel_change > 0.01, (
        f"aird 0.5-10 keV band changed by {rel_change:.3e} for gamma_agn 1 -> 3; the AGN "
        "corona is not reaching the X-ray band (regression of #3789)."
    )

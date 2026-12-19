# SPDX-License-Identifier: BSD-3-Clause
"""#U5 — Catalog.predict with a composable AGN torus and an X-ray block.

Bug (fixed in HEAD): ``Catalog.predict`` on a model with an AGN torus and an
X-ray block raised ``jax.errors.TracerArrayConversionError`` from
``src/tengri/components/agn/blocks/torus_library_transmission.py``,
function ``below_library_index`` (``np.asarray`` of a jit output traced inside
the catalog's vmap). The fix wraps the ``jax.jit(wabs_cross_section)`` call in
``jax.ensure_compile_time_eval()`` so the build-time cross-section table stays
concrete when ``predict()`` re-enters the chain under the catalog's vmap.

Regression: build the reported configuration (synthetic SSP, composable AGN
with a multicolor disc and a skirtor torus, simple X-ray, delayed SFH with a
free log total mass and a free redshift), a 3-band photometry catalog
(``sdss_g``, ``sdss_r``, ``wise_w1`` plus ``_err`` columns, no redshift_col),
and call ``cat.predict``. The output must be a finite, strictly positive
``(2, 3)`` array.

Cite: HEAD commit adding ``jax.ensure_compile_time_eval()`` to
``below_library_index`` (fix for #U5).
"""

import tengri  # noqa: F401  # isort: skip (tengri must be imported before jax)

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri import (
    DEFAULT,
    Catalog,
    Fixed,
    ForwardModel,
    Observation,
    Photometry,
    SEDModel,
    Uniform,
)
from tengri.components.stellar.sps.dsps_wrapper import SSPData
from tengri.utils.physics_constants import LOG10_ZSUN

pytestmark = pytest.mark.regression_bug

_BANDS = ("sdss_g", "sdss_r", "wise_w1")


def _ssp():
    """The synthetic SSP from the bug report, max flux scaled to 1e-12."""
    wave = jnp.linspace(3000.0, 10000.0, 100)
    ages = jnp.linspace(-1.0, 1.14, 20)
    flux = jnp.abs(jax.random.normal(jax.random.PRNGKey(123), (3, 20, 100))) * 1e-3 + 1e-5
    flux = flux * (1e-12 / float(jnp.max(flux)))
    lgmet = jnp.array([-1.5, -0.5, 0.0]) + LOG10_ZSUN
    return SSPData(
        ssp_wave=wave,
        ssp_flux=flux,
        ssp_lg_age_gyr=ages,
        ssp_lgmet=lgmet,
    )


def _forward_model(ssp):
    obs = Observation(photometry=Photometry.from_names(list(_BANDS)))
    agn = {
        "type": "composable",
        "all_params": Fixed(DEFAULT),
        "disc": {"type": "multicolor", "all_params": Fixed(DEFAULT)},
        "torus": {"type": "skirtor", "all_params": Fixed(DEFAULT)},
    }
    sed = SEDModel.build(
        ssp_data=ssp,
        observation=obs,
        agn=agn,
        xray={"type": "simple", "all_params": Fixed(DEFAULT)},
        sfh={
            "type": "delayed",
            "all_params": Fixed(DEFAULT),
            "log_total_mass": Uniform(9.0, 11.0),
            "tau_gyr": 1.0,
            "age_gyr": 5.0,
        },
        redshift=Uniform(0.1, 0.5),
    )
    return ForwardModel.build(sed=sed, observation=obs)


def _table():
    """Dummy 2-row table binding the three bands positionally (no redshift_col)."""
    return {
        "sdss_g": np.array([1.0e-29, 1.0e-29]),
        "sdss_g_err": np.array([1.0e-30, 1.0e-30]),
        "sdss_r": np.array([1.0e-29, 1.0e-29]),
        "sdss_r_err": np.array([1.0e-30, 1.0e-30]),
        "wise_w1": np.array([1.0e-29, 1.0e-29]),
        "wise_w1_err": np.array([1.0e-30, 1.0e-30]),
    }


def test_catalog_predict_agn_torus_xray():
    """Catalog.predict over a torus + xray model: finite, positive (2, 3)."""
    print("jax.device_count() =", jax.device_count())
    ssp = _ssp()
    fwd = _forward_model(ssp)
    cat = Catalog(fwd, _table(), flux_unit="cgs_fnu")
    params = {
        "sfh_delayed_log_total_mass": np.array([9.5, 10.0]),
        "redshift": np.array([0.2, 0.3]),
    }
    out = np.asarray(cat.predict(params))
    assert out.shape == (2, 3), f"expected (2, 3) photometry, got {out.shape}"
    assert np.all(np.isfinite(out)), "catalog photometry is not finite"
    assert np.all(out > 0.0), "catalog photometry is not strictly positive"


_Z_GRID = np.array([0.05, 0.5, 2.0])
_MASS_GRID = np.array([9.5, 10.0, 10.5])


def test_catalog_predict_matches_single_galaxy_at_each_redshift():
    """Catalog.predict equals each galaxy's own single-galaxy prediction.

    Three galaxies at different redshifts. If the torus below-library index were
    taken at one shared value, or the fix froze a traced quantity, the rows at
    z=0.05 and z=2.0 would disagree with their own single-galaxy predictions.
    """
    ssp = _ssp()
    fwd = _forward_model(ssp)
    cat = Catalog(fwd, _table_n(len(_Z_GRID)), flux_unit="cgs_fnu")
    params = {
        "sfh_delayed_log_total_mass": _MASS_GRID,
        "redshift": _Z_GRID,
    }
    batch = np.asarray(cat.predict(params))
    assert batch.shape == (3, 3)
    for i in range(3):
        single = np.asarray(
            fwd.predict_photometry(
                {
                    "sfh_delayed_log_total_mass": float(_MASS_GRID[i]),
                    "redshift": float(_Z_GRID[i]),
                }
            )
        ).reshape(-1)
        np.testing.assert_allclose(batch[i], single, rtol=1e-10, atol=0.0)


def _table_n(n):
    return {
        k: np.full(n, 1.0e-29) if not k.endswith("_err") else np.full(n, 1.0e-30)
        for k in ("sdss_g", "sdss_g_err", "sdss_r", "sdss_r_err", "wise_w1", "wise_w1_err")
    }

# SPDX-License-Identifier: BSD-3-Clause
"""Per-age Cue holds the DIG and HII queries inside the trained logU range (#3683).

The per-age sibling of ``test_dig_trained_range_clamp.py``. The default combine is
``per_age``, so these tests run the path users get: the exact per-age assembly, and the
per-age grid read through ``enable_fast_nebular``. The clamp is the owner ruling of
2026-12-10: a query outside ``CUE_TRAINED_LOG_U`` = (-4, -1) is held at the edge.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri import (
    DEFAULT,
    FREE,
    Fixed,
    Observation,
    Photometry,
    SEDModel,
    Uniform,
    load_ssp_data,
)
from tengri.components.nebular.cue import CueBackend

pytestmark = pytest.mark.regression_bug

_DATA = Path(__file__).resolve().parents[3] / "data"
_SSP_PATH = _DATA / "fsps_prsc_miles_chabrier.h5"
_BANDS = ["galex_nuv", "des_g", "wise_w1"]
#: Line wavelengths the per-age grid is built on [Angstrom].
_LW = np.array([4861.0, 5007.0, 6563.0])


def _require_data():
    if not _SSP_PATH.is_file() or not (_DATA / "cue_weights.npz").is_file():
        pytest.skip("Cue weights or SSP fixture missing")


def _per_age_model(*, logu=None):
    """Per-age Cue with ``neb_logU`` (a prior, default Uniform(-4, -1)) and the DIG fraction
    and offset free, on the fixed-redshift path the per-age table serves."""
    _require_data()
    neb = {
        "type": "cue",
        "ionizing_combine": "per_age",
        "all_params": Fixed(DEFAULT),
        "logU": logu if logu is not None else Uniform(-4.0, -1.0),
        "dig_frac": FREE,
        "dig_delta_logU": Uniform(-4.0, 0.0),
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return SEDModel.build(
            ssp_data=load_ssp_data(str(_SSP_PATH)),
            observation=Observation(photometry=Photometry.from_names(_BANDS)),
            sfh={"type": "dpl", "all_params": Fixed(DEFAULT)},
            dust_attenuation=None,
            neb=neb,
            redshift=Fixed(0.05),
        )


@pytest.fixture(scope="module")
def per_age_model():
    return _per_age_model()


def _point(model, frac, logu, delta):
    p = dict(model.spec.sample(jax.random.PRNGKey(0)))
    p["neb_dig_frac"] = jnp.float64(frac)
    p["neb_logU"] = jnp.float64(logu)
    p["neb_dig_delta_logU"] = jnp.float64(delta)
    return p


def _sed_sum(model, frac, logu, delta):
    state = model.predict_state(_point(model, frac, logu, delta))
    return float(np.sum(np.asarray(state.derived["sed_nebular"])))


def test_per_age_dig_query_below_range_is_finite_and_held_to_the_edge(per_age_model):
    """DIG-only at query -6.5 is the per-age backend at the trained edge -4, exactly."""
    clamped = _sed_sum(per_age_model, 1.0, -3.5, -3.0)  # DIG query -6.5, held to -4
    edge = _sed_sum(per_age_model, 1.0, -4.0, 0.0)  # DIG query exactly -4
    assert np.isfinite(clamped)
    assert clamped == pytest.approx(edge, rel=1e-12, abs=0.0)


def _grid_photometry(model, logu):
    """Photometry of a grid-attached model at HII ``logu`` (other params at their sample)."""
    p = dict(model.spec.sample(jax.random.PRNGKey(0)))
    p["neb_logU"] = jnp.float64(logu)
    return np.asarray(model.predict_photometry(p))


def test_per_age_grid_read_holds_hii_below_the_edge_to_the_edge(monkeypatch):
    """With the per-age grid attached, HII logU -5 reads exactly the -4 node.

    The prior reaches -5 so the grid's logU axis is the thing being tested. The raw
    contrast (``CueBackend.trained_log_u`` patched to None, grid rebuilt) must read
    differently at -5 and -4: the hold, not the axis, is what makes them equal.
    """
    _require_data()
    prior = Uniform(-5.0, -1.0)
    model = _per_age_model(logu=prior)
    model.enable_fast_nebular(_LW, n_grid=3)
    assert model._nebular_grid_table is not None, "the per-age grid did not attach"

    below, edge = _grid_photometry(model, -5.0), _grid_photometry(model, -4.0)
    assert np.all(np.isfinite(below))
    assert np.allclose(below, edge, rtol=1e-12, atol=0.0)

    with monkeypatch.context() as mp:
        mp.setattr(CueBackend, "trained_log_u", None)
        raw = _per_age_model(logu=prior)
        raw.enable_fast_nebular(_LW, n_grid=3)
        raw_below, raw_edge = _grid_photometry(raw, -5.0), _grid_photometry(raw, -4.0)
    assert not np.allclose(raw_below, raw_edge, rtol=1e-12, atol=0.0)

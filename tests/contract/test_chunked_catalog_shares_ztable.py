# SPDX-License-Identifier: BSD-3-Clause
"""A catalog fitted in chunks shares one photometry redshift table (#4094)."""

import jax
import numpy as np
import pytest

from tengri import Fixed, SEDModel, WavePrecomp
from tengri.inference.fitter import promote_to_runtime_redshift

pytestmark = pytest.mark.contract

CHUNKS = ([3.05, 3.12], [3.31, 3.55])
CATALOG_RANGE = (3.0, 3.6)


@pytest.fixture
def predict_chunk(synthetic_ssp, simple_observation, monkeypatch, tmp_path):
    """Build a new model for one chunk, as a separate job would, and predict with it."""
    monkeypatch.setenv("TENGRI_PRECOMP_CACHE_DIR", str(tmp_path))
    monkeypatch.delenv("TENGRI_DISABLE_PRECOMP_CACHE", raising=False)

    def run(approx, chunk, z):
        model = SEDModel.build(
            ssp_data=synthetic_ssp,
            observation=simple_observation,
            sfh={"type": "dpl"},
            redshift=Fixed(0.1),
            approx=approx,
        )
        params = {**model.spec.sample(jax.random.PRNGKey(0)), "redshift": z}
        flux = promote_to_runtime_redshift(model, chunk).predict_photometry(params)
        return np.asarray(flux), {f.name for f in tmp_path.glob("ztable_*.npz")}

    return run


def test_declared_range_is_shared_by_every_chunk(predict_chunk):
    """With ``catalog_z_range`` the second chunk writes no table and reads the same one."""
    approx = WavePrecomp(catalog_z_range=CATALOG_RANGE)
    flux_a, tables_a = predict_chunk(approx, CHUNKS[0], 3.12)
    flux_b, tables_b = predict_chunk(approx, CHUNKS[1], 3.12)
    assert tables_a, "the first chunk should have written a redshift table"
    assert tables_b == tables_a
    np.testing.assert_array_equal(flux_a, flux_b)


def test_undeclared_range_builds_one_table_per_chunk(predict_chunk):
    """Without it each chunk's own range keys a new table: the cost the guide describes."""
    _, tables_a = predict_chunk(WavePrecomp(), CHUNKS[0], CHUNKS[0][0])
    _, tables_b = predict_chunk(WavePrecomp(), CHUNKS[1], CHUNKS[1][0])
    assert tables_a and tables_b > tables_a

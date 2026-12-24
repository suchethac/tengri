# SPDX-License-Identifier: BSD-3-Clause
"""The batched MAP driver compiles once per bucket and reuses the program (#3247).

``fit_spectra_map_vmap`` used to run its optimizer eagerly and to build a fresh
negative log-posterior on every call, so a repeated call re-traced and recompiled the
L-BFGS loop even for a batch of the same spec. The driver now caches one jitted chunk
program per (model, bucket spec, options) and passes the batch, the initial latents
and the template tables as arguments, so a second call with new data of the same
spec compiles nothing.

The reference is a plain loop over the galaxies, one L-BFGS fit at a time, run in the
same process (``_batched_map_reference.per_galaxy_map``). The driver must reproduce it
to rtol 1e-10 at 6 iterations.

Why 6 iterations: on this fixture the L-BFGS path is rounding-sensitive, and the
last-digit difference between a batched and a single-galaxy evaluation grows with every
step. The comparison is taken where the trajectory is still determined by the data.

Runs on the synthetic narrow SSP (no ``data/ssp_*.h5`` needed).
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest
from jax._src import test_util as jtu

from tengri import FREE, Observation, SEDModel, Spectroscopy, Uniform
from tengri.inference.batched_spectro import fit_spectra_map_vmap
from tengri.observation.batched import GalaxySpectrum, build_spectro_batches
from tests.contract._batched_map_reference import per_galaxy_map
from tests.contract.test_batched_spectro_loglik import _MASS, _mock_catalog, _record
from tests.contract.test_batched_spectrum_forward import _banded

pytestmark = pytest.mark.contract

_N_STEPS = 6
#: Flux offset of the second batch, in units of each galaxy's sigma.
_SHIFT = 0.3
_RTOL = 1e-10
_NLP_RTOL = 1e-9


def _dpl_template(ssp, wave, resolution):
    """Spectroscopic model with every DPL shape parameter and the mass free, z free."""
    spectroscopy = Spectroscopy(wave_obs=jnp.asarray(wave), resample="conserving", **resolution)
    return SEDModel.build(
        ssp_data=ssp,
        observation=Observation(spectroscopy=spectroscopy),
        sfh={"type": "dpl", "all_params": FREE, _MASS: Uniform(8.0, 12.0)},
        neb={"type": "none"},
        redshift=Uniform(0.0, 0.5),
    )


def _shifted(record: GalaxySpectrum, shift_in_sigma: float, sigma) -> GalaxySpectrum:
    """The same galaxy with its flux moved by ``shift_in_sigma`` noise standard deviations."""
    return GalaxySpectrum(
        wave=record.wave,
        flux=record.flux + shift_in_sigma * sigma,
        ivar=record.ivar,
        resolution=record.resolution,
        z=record.z,
    )


@pytest.fixture(scope="module")
def mock(synthetic_ssp):
    return _mock_catalog(synthetic_ssp)


@pytest.fixture(scope="module")
def template(synthetic_ssp, mock):
    return _dpl_template(synthetic_ssp, mock[0]["wave"], _banded(mock[0]["wave"]))


@pytest.fixture(scope="module")
def batch_a(mock, template):
    records = [_record(g) for g in mock]
    return build_spectro_batches(records, quantum=420, model=template)


@pytest.fixture(scope="module")
def batch_b(mock, template):
    records = [_shifted(_record(g), _SHIFT, g["sigma"]) for g in mock]
    return build_spectro_batches(records, quantum=420, model=template)


def test_second_call_with_same_spec_compiles_nothing(template, batch_a, batch_b):
    """A repeated MAP call on a new batch of the same spec adds no compilation-cache miss."""
    [(spec_a, _, _)] = batch_a
    [(spec_b, _, _)] = batch_b
    assert spec_a == spec_b, "the two batches must share one bucket spec"

    fit_spectra_map_vmap(template, batch_a, n_steps=_N_STEPS)
    with jtu.count_jit_compilation_cache_miss() as misses:
        fit_spectra_map_vmap(template, batch_b, n_steps=_N_STEPS)
    assert misses() == 0, f"second call recompiled {misses()} programs"


def test_map_values_match_a_per_galaxy_loop(template, batch_a, batch_b):
    """The batched driver reproduces a per-galaxy loop's MAP and final objective."""
    for batch in (batch_a, batch_b):
        ref, ref_nlp = per_galaxy_map(template, batch, optimizer="lbfgs", n_steps=_N_STEPS)
        result = fit_spectra_map_vmap(template, batch, n_steps=_N_STEPS)
        assert set(result["params"]) == set(ref)
        for name, values in ref.items():
            np.testing.assert_allclose(
                np.asarray(result["params"][name]), values, rtol=_RTOL, atol=0.0, err_msg=name
            )
        # The objective is a sum of order 1e5 to 1e6 nats, so its rounding is larger than
        # the parameters' and its bar is 1e-9, not 1e-10.
        np.testing.assert_allclose(np.asarray(result["nlp"]), ref_nlp, rtol=_NLP_RTOL, atol=0.0)

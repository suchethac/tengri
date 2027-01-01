# SPDX-License-Identifier: BSD-3-Clause
"""The batched spectroscopy drivers pass the template tables as jit arguments (#3212).

``batched_log_likelihood`` threads the SSP grid, the template data and the z-table
(``model.threaded_template_inputs()``) into the per-galaxy forward. Closing over
them embeds the arrays in the compiled program: on a DESI-scale SSP cube the
executable is 2 GB and the persistent compile cache cannot store it (#3212). These
tests pin the seam:

1. The catalog bucket program holds no constant as large as the SSP flux cube.
2. The MAP driver's program holds no constant as large as the SSP flux cube.
3. The batched log-likelihood, traced with the tables as arguments, holds no copy of
   a threaded table as a constant and takes the tables as inputs. The
   closure form of the same program is checked by the same detector as a positive
   control, so a regression that captures the tables as constants fails here.
4. The float64 jitted log-likelihood with the tables as an argument agrees with the
   jitted closure to round-off in the model spectrum, at several masses.

The programs are recorded from the drivers themselves and traced with their
per-galaxy inputs as arguments, so a table that a driver closes over shows up as a
constant of the trace.
"""

from __future__ import annotations

from collections import Counter

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri.inference import batched_spectro
from tengri.observation.batched import build_spectro_batches
from tests.contract._jaxpr_consts import iter_baked_arrays
from tests.contract.test_batched_spectro_loglik import _MASS, _TRUE_MASS, _mock_catalog, _record
from tests.contract.test_batched_spectrum_forward import _banded, _free_z_model

pytestmark = pytest.mark.contract

#: Limit on the round-off between the argument and closure programs, in float64 eps of
#: the model spectrum. Measured on linux-x86_64 (jax 0.12.1, CPU) at 60 masses and three
#: galaxies: at most 58. A relative error of 1e-12 in the template tables gives about 4500.
_MAX_MODEL_EPS = 128

#: Mass offsets from the true masses [dex] at which the two programs are compared.
_MASS_OFFSETS = (-0.3, -0.17, -0.04, 0.05, 0.13, 0.22, 0.3)


def _table_findings(closed, tables: list[np.ndarray]) -> dict[str, list[tuple[int, ...]]]:
    """Table copies held as constants, and table shapes the program takes no input for.

    Read from the traced jaxpr, not the lowered text. JAX 0.12.1 passes a large
    closed-over array to the executable as an argument and prints neither form, so
    a text scan cannot tell a baked table from a passed one. A constant counts as a
    table copy when its shape and values equal a table. ``missing`` lists table
    shapes that no float64 input of the program has, counted with multiplicity.
    """
    baked = list(iter_baked_arrays(closed))
    constants = [
        table.shape
        for table in tables
        for arr in baked
        if arr.shape == table.shape and np.array_equal(arr, table)
    ]
    inputs = Counter(tuple(a.shape) for a in closed.in_avals if a.dtype == np.float64)
    missing = sorted((Counter(table.shape for table in tables) - inputs).elements())
    return {"constants": constants, "missing": missing}


def _threaded_tables(tables, ssp) -> list[np.ndarray]:
    """The template table leaves the batched program is meant to take as arguments.

    The SSP wavelength grid is left out. The argument program holds it as a constant
    too, because the grid is read from the model rather than from the threaded tuple:
    the grid is not a parameter of that program. The flux cube and the age and
    metallicity grids are the tables the seam passes, and those are what is checked.
    """
    wave = np.asarray(ssp.ssp_wave)
    leaves = [np.asarray(leaf) for leaf in jax.tree_util.tree_leaves(tables)]
    return [leaf for leaf in leaves if leaf.shape != wave.shape or not np.array_equal(leaf, wave)]


def _ssp_nbytes(ssp) -> int:
    return int(np.asarray(ssp.ssp_flux).nbytes)


def _big_constants(closed, threshold: int) -> list[int]:
    return [int(arr.nbytes) for arr in iter_baked_arrays(closed) if arr.nbytes >= threshold]


@pytest.fixture(scope="module")
def mock(synthetic_ssp_raw):
    return _mock_catalog(synthetic_ssp_raw)


@pytest.fixture(scope="module")
def template(synthetic_ssp_raw, mock):
    return _free_z_model(synthetic_ssp_raw, mock[0]["wave"], _banded(mock[0]["wave"]))


@pytest.fixture(scope="module")
def bucket(mock, template):
    [(spec, batch, index)] = build_spectro_batches(
        [_record(g) for g in mock], quantum=420, model=template
    )
    np.testing.assert_array_equal(index, [0, 1, 2])
    return spec, batch


def test_catalog_bucket_program_holds_no_table_as_a_constant(
    synthetic_ssp_raw, template, bucket, monkeypatch
):
    """The program the bucket path hands to the sampler embeds no SSP-sized table.

    The catalog driver maps its per-galaxy sampler with ``map_with_shared``; that
    call is recorded and its program traced with the per-galaxy inputs and the
    shared pytree as arguments. A template table closed over by the log-density
    is an SSP-sized constant of that trace.
    """
    recorded = {}
    real_map = batched_spectro.map_with_shared

    def recording_map(fn, xs, shared, *, batch_size):
        recorded.update(fn=fn, xs=xs, shared=shared, batch_size=batch_size)
        return real_map(fn, xs, shared, batch_size=batch_size)

    monkeypatch.setattr(batched_spectro, "map_with_shared", recording_map)
    spec, batch = bucket
    batched_spectro.fit_spectra_catalog_mcmc(
        template,
        [(spec, batch, np.arange(3))],
        sampler="nuts",
        n_warmup=2,
        n_burnin=0,
        n_samples=2,
        init="prior",
        batch_size=None,
    )
    fn, xs, shared, batch_size = (
        recorded["fn"],
        recorded["xs"],
        recorded["shared"],
        recorded["batch_size"],
    )
    program = jax.make_jaxpr(lambda x, s: real_map(fn, x, s, batch_size=batch_size))(xs, shared)
    ssp_nbytes = _ssp_nbytes(synthetic_ssp_raw)
    big = _big_constants(program, ssp_nbytes)
    assert big == [], f"constants at or above the SSP cube size ({ssp_nbytes} B): {big}"


def test_map_program_holds_no_table_as_a_constant(
    synthetic_ssp_raw, template, bucket, monkeypatch
):
    """The program of the MAP driver's chunk embeds no SSP-sized table.

    ``_run_chunk`` is recorded with its nlp (the first argument) and its array
    arguments, which are traced as inputs. A template table closed over by the
    negative log-posterior becomes an SSP-sized constant of the trace.
    """
    recorded = {}
    real_chunk = batched_spectro._run_chunk

    def recording_chunk(nlp, *arrays, **kwargs):
        recorded.update(nlp=nlp, arrays=arrays, kwargs=kwargs)
        return real_chunk(nlp, *arrays, **kwargs)

    monkeypatch.setattr(batched_spectro, "_run_chunk", recording_chunk)
    spec, batch = bucket
    batched_spectro.fit_spectra_map_vmap(template, [(spec, batch, np.arange(3))], n_steps=2)
    nlp, arrays, kwargs = recorded["nlp"], recorded["arrays"], recorded["kwargs"]
    program = jax.make_jaxpr(lambda *a: real_chunk(nlp, *a, **kwargs))(*arrays)
    ssp_nbytes = _ssp_nbytes(synthetic_ssp_raw)
    big = _big_constants(program, ssp_nbytes)
    assert big == [], f"constants at or above the SSP cube size ({ssp_nbytes} B): {big}"


def test_batched_log_likelihood_traced_program_takes_tables_as_arguments(
    synthetic_ssp_raw, template, bucket
):
    """The traced batched log-likelihood takes the tables as inputs, not constants.

    The argument form is traced with the tables as its third argument. The closure
    form, which captures the same tables, is traced through the same helper and read
    by the same detector: it must show table copies as constants, which proves the
    detector would catch a regression to closure capture.
    """
    spec, batch = bucket
    tables = template.threaded_template_inputs()
    threaded = _threaded_tables(tables, synthetic_ssp_raw)
    params = {_MASS: jnp.asarray([m + 0.05 for m in _TRUE_MASS])}
    argument_fn = jax.vmap(
        batched_spectro.batched_log_likelihood(template, spec), in_axes=(0, 0, None)
    )
    closure_fn = jax.vmap(batched_spectro.batched_log_likelihood(template, spec, threaded=tables))
    argument = _table_findings(jax.make_jaxpr(argument_fn)(params, batch, tables), threaded)
    closure = _table_findings(jax.make_jaxpr(closure_fn)(params, batch), threaded)
    assert closure["constants"], "positive control: the closure program shows no table constant"
    assert argument["constants"] == [], f"table copies held as constants: {argument['constants']}"
    missing = argument["missing"]
    assert missing == [], f"table shapes not among the parameters: {missing}"


def test_table_findings_sees_a_large_closed_over_table_and_not_an_argument():
    """A 4 MiB table closed over a traced program is a constant; passed in, it is not.

    4 MiB is well above the size at which JAX 0.12.1 stops printing a closed-over array
    (measured there: 128 float64 printed, 256 not), so a lowered-text scan is blind to
    this case on that version. The control reads the jaxpr, so it sees the table on
    both JAX versions.
    """
    big = np.arange(1 << 19, dtype=np.float64) + 0.5
    closure = _table_findings(jax.make_jaxpr(lambda x: x * jnp.sum(big))(1.0), [big])
    argument = _table_findings(jax.make_jaxpr(lambda x, t: x * jnp.sum(t))(1.0, big), [big])
    assert closure == {"constants": [big.shape], "missing": [big.shape]}
    assert argument == {"constants": [], "missing": []}


def _model_round_off(argument, closure, zero_model, offset) -> np.ndarray:
    """Log-likelihood difference of two programs as a relative model error, in eps.

    With ``L = -|r|^2 / 2`` for whitened residuals ``r``, a relative model error ``e``
    moves ``L`` by at most ``e |r| |m|``, where ``|r| = sqrt(-2 L)`` and the whitened
    model norm ``|m|`` is that of the data times ``10**offset``. Dividing by it leaves
    ``e``, whatever the mass. The raw difference in ulp of ``L`` does not: it grows
    without bound as ``L`` approaches zero.

    Parameters
    ----------
    argument, closure : ndarray, shape (n_galaxy,)
        Log-likelihoods of the two programs.
    zero_model : ndarray, shape (n_galaxy,)
        Log-likelihood of a galaxy with no mass, ``-|data / sigma|^2 / 2``.
    offset : float
        Mass offset from the true mass [dex].

    Returns
    -------
    ndarray, shape (n_galaxy,)
        Relative model error in units of the float64 eps.
    """
    scale = np.sqrt(-2.0 * closure) * np.sqrt(-2.0 * zero_model) * 10.0**offset
    return np.abs(argument - closure) / scale / np.finfo(np.float64).eps


def test_batched_log_likelihood_jitted_argument_and_closure_agree_to_round_off(template, bucket):
    """The jitted float64 value with the tables as an argument matches the jitted closure.

    The tables are the ``threaded`` tuple of ``model.threaded_template_inputs()``. Both
    sides are compiled with ``jax.jit``, because the constant embedding this seam
    removes happens only in a compiled program. The closure form embeds the tables as
    compile-time constants, and XLA folds them in a different order from the argument
    form, so the two differ by round-off (see :func:`_model_round_off`). The last
    assertion is the control: tables wrong by 1e-12 must exceed the limit.
    """
    spec, batch = bucket
    tables = template.threaded_template_inputs()
    jit_argument = jax.jit(
        jax.vmap(batched_spectro.batched_log_likelihood(template, spec), in_axes=(0, 0, None))
    )
    jit_closure = jax.jit(
        jax.vmap(batched_spectro.batched_log_likelihood(template, spec, threaded=tables))
    )
    perturbed = jax.tree_util.tree_map(
        lambda leaf: leaf * (1.0 + 1e-12) if jnp.ndim(leaf) >= 3 else leaf, tables
    )
    no_mass = {_MASS: jnp.full(len(_TRUE_MASS), -300.0)}
    zero_model = np.asarray(jit_argument(no_mass, batch, tables))
    round_off, control = [], []
    for offset in _MASS_OFFSETS:
        params = {_MASS: jnp.asarray([m + offset for m in _TRUE_MASS])}
        closure = np.asarray(jit_closure(params, batch))
        for values, threaded in ((round_off, tables), (control, perturbed)):
            argument = np.asarray(jit_argument(params, batch, threaded))
            assert argument.dtype == np.float64
            values.append(_model_round_off(argument, closure, zero_model, offset))
    assert np.max(round_off) <= _MAX_MODEL_EPS, np.round(round_off, 1)
    assert np.min(control) > _MAX_MODEL_EPS, np.round(control, 1)

# SPDX-License-Identifier: BSD-3-Clause
"""Save a catalog fit galaxy by galaxy, and resume it: ``Catalog.fit(output_dir=...)``."""

from __future__ import annotations

import hashlib
import json
import os
import time

import jax
import jax.numpy as jnp
import numpy as np

#: Galaxies fitted between two saves. A killed run loses at most this many. Fixed, not an
#: option: the random keys derive from the block, so another size gives other draws.
CHECKPOINT_BLOCK = 64

#: Diagnostics entry of a saved posterior that records the inputs it was made from.
INPUT_KEY = "catalog_input_key"

#: Diagnostics entry holding the block's refused rows ``{row: why}`` as JSON. A refused row has
#: no file of its own, so its neighbors carry the record that it was tried.
REFUSED = "catalog_block_refusals"


def stable_repr(value) -> str:
    """Return a repr that is the same in every process (arrays by bytes, PRNG keys by data)."""
    if isinstance(value, jax.Array) and jnp.issubdtype(value.dtype, jax.dtypes.prng_key):
        value = jax.random.key_data(value)
    if isinstance(value, (np.ndarray, jax.Array)):
        arr = np.asarray(value)
        return f"array{arr.shape}{arr.dtype}{arr.tobytes().hex()}"
    if isinstance(value, dict):
        return repr(sorted((repr(name), stable_repr(val)) for name, val in value.items()))
    if isinstance(value, (list, tuple)):
        return repr([stable_repr(val) for val in value])
    if hasattr(value, "params") and hasattr(value, "samples"):  # a posterior as a start
        return stable_repr((value.params, value.samples or {}))
    return repr(value)


def _model_id(fitter):
    """The compile signature of the model with this catalog's kind of data attached."""
    from tengri.inference.catalog_fitter import _all_absent

    present = [g for g in fitter.galaxies if not _all_absent(g.get("presence"))]
    if not present:  # every row is refused, so no file is written
        return None
    return fitter._sub_catalog(present[:1])._get_dummy_fitter().compile_signature()


def _block_input_key(model_id, block, method, options) -> str:
    """Hash everything that decides a block's fit.

    One hash per block, not per galaxy: a sampler may pool its adaptation over the
    galaxies it runs together, so a galaxy's draws can depend on its neighbors. The tengri
    version is part of it: another release may predict other fluxes for the same model.
    """
    from tengri import __version__

    payload = (
        __version__,
        model_id,
        method,
        block.approx,
        block.data_type,
        block.galaxies,
        options,
    )
    return hashlib.sha256(stable_repr(payload).encode()).hexdigest()


def _load_block(paths, input_key, model):
    """Return the block's saved posteriors and refused rows, or ``None`` when some are missing.

    Raises
    ------
    ValueError
        If a file has no record of its inputs, or was made from other inputs.
    """
    from tengri.inference.posterior import Posterior

    loaded, refused = [], {}
    for path in filter(os.path.exists, paths):
        posterior = Posterior.load(str(path), model=model)
        recorded = posterior.diagnostics.pop(INPUT_KEY, None)
        refused_json = posterior.diagnostics.pop(REFUSED, "{}")
        if recorded is None:
            raise ValueError(
                f"{path} has no record of its inputs, so it cannot be verified "
                "against this call. Delete it or pass a different output_dir to refit."
            )
        if recorded != input_key:
            raise ValueError(
                f"{path} was made from different inputs (data, redshift, method, "
                "run options, key, model or tengri version) than this call. Delete it or pass a "
                "different output_dir to refit."
            )
        refused = {int(row): why for row, why in json.loads(refused_json).items()}
        loaded.append(posterior)
    complete = loaded and len(loaded) + len(refused) == len(paths)
    return (loaded, refused) if complete else None


def _save_posterior(posterior, path, input_key, refused) -> None:
    """Write one galaxy's file with its block's record (:meth:`Posterior.save` is atomic)."""
    diagnostics = posterior.diagnostics
    posterior.diagnostics = {
        **(diagnostics or {}),
        INPUT_KEY: input_key,
        REFUSED: json.dumps(refused),
    }
    try:
        posterior.save(path)
    finally:
        posterior.diagnostics = diagnostics


def _slice_init_from(init_from, block, n_galaxies):
    """The block's part of a per-galaxy ``init_from``; a shared start is passed through."""
    if isinstance(init_from, (list, tuple, np.ndarray, jax.Array)):
        if len(init_from) != n_galaxies:
            raise ValueError(f"init_from has {len(init_from)} entries for {n_galaxies} galaxies.")
        return init_from[block]
    return init_from


def run_checkpointed(
    fitter, method, output_dir, *, key, store, percentiles, reducers, properties, run_args, options
):
    """Fit ``fitter``'s galaxies block by block, saving each galaxy as it is finished.

    Parameters
    ----------
    fitter : CatalogFitter
        The catalog fitter, its model already resolved for the whole catalog.
    method : str
        Inference method.
    output_dir : str
        Directory of the per-galaxy files ``{row:06d}.h5``; created if missing.
    key : jax.random.PRNGKey
        Base key; a block starting at row ``s`` uses ``fold_in(key, s)``.
    store, percentiles, reducers, properties
        As in :meth:`tengri.Catalog.fit`. Files always hold the full samples, so these may
        change between a run and its resumption.
    run_args : dict
        Arguments of ``CatalogFitter.run`` that change how the fit is computed, not what
        (chunking, devices, progress output); not part of a file's recorded inputs.
    options : dict
        The remaining arguments of ``CatalogFitter.run``; recorded.

    Returns
    -------
    CatalogPosterior
        ``diagnostics["checkpoint"]`` counts the galaxies loaded and fitted;
        ``diagnostics["blocks"]`` holds each fitted block's own diagnostics by first row.
    """
    from tengri.inference.catalog_fitter import (
        CatalogPosterior,
        _attach_summaries,
        _shift_refusals,
        _stack_summaries,
    )

    t0 = time.time()
    os.makedirs(output_dir, exist_ok=True)
    n_gal, model_id = fitter.n_galaxies, _model_id(fitter)
    posteriors, refusals, blocks, n_loaded = [], {}, {}, 0
    for start in range(0, n_gal, CHECKPOINT_BLOCK):
        rows = slice(start, min(start + CHECKPOINT_BLOCK, n_gal))
        block = fitter._sub_catalog(fitter.galaxies[rows])
        opts = dict(options)
        if "init_from" in opts:
            opts["init_from"] = _slice_init_from(opts["init_from"], rows, n_gal)
        block_key = jax.random.fold_in(key, start)
        input_key = _block_input_key(model_id, block, method, {**opts, "key": block_key})
        paths = [os.path.join(output_dir, f"{i:06d}.h5") for i in range(rows.start, rows.stop)]

        saved = _load_block(paths, input_key, fitter.model)
        if saved is None:
            result = block.run(method, key=block_key, store="full", **run_args, **opts)
            done = result.posteriors
            refused = _shift_refusals(result.refusals or {}, start)
            kept = [path for row, path in enumerate(paths, start) if row not in refused]
            for posterior, path in zip(done, kept, strict=True):
                _save_posterior(posterior, path, input_key, refused)
            blocks[start] = result.diagnostics
        else:
            done, refused = saved
            n_loaded += len(done)
        refusals.update(refused)
        for posterior in done:
            _attach_summaries(posterior, store, percentiles, reducers, properties)
        posteriors.extend(done)

    cat_percentiles, cat_summary, cat_levels, store = _stack_summaries(
        posteriors, store, method, percentiles
    )
    return CatalogPosterior(
        posteriors=posteriors,
        method=method,
        wall_time_s=time.time() - t0,
        n_galaxies=n_gal,
        diagnostics={
            "checkpoint": {
                "output_dir": str(output_dir),
                "n_loaded": n_loaded,
                "n_fitted": len(posteriors) - n_loaded,
            },
            "blocks": blocks,
        },
        percentiles=cat_percentiles,
        summary=cat_summary,
        store=store,
        percentile_levels=cat_levels,
        refusals=refusals,
    )

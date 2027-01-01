# SPDX-License-Identifier: BSD-3-Clause
"""``Catalog.fit(output_dir=...)`` saves finished galaxies and resumes from them."""

from __future__ import annotations

import os
import subprocess
import sys
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri import DEFAULT, Catalog, Fixed, ForwardModel, SEDModel, Uniform, WavePrecomp
from tengri.inference import catalog_checkpoint, catalog_fitter
from tengri.inference.catalog_fitter import CatalogFitter, CatalogPosterior

pytestmark = pytest.mark.contract

N_GALAXIES = 5
KEY = jax.random.PRNGKey(3)
MASS = "sfh_dpl_log_total_mass"


@pytest.fixture(autouse=True)
def blocks_of_two(monkeypatch):
    """Five galaxies in blocks of two: two full blocks and a short one."""
    monkeypatch.setattr(catalog_checkpoint, "CHECKPOINT_BLOCK", 2)


def _forward(ssp, obs, *, tau_diff=0.3):
    sed = SEDModel.build(
        ssp_data=ssp,
        observation=obs,
        sfh={
            "type": "dpl",
            "log_total_mass": Uniform(8.0, 12.0),
            "age_frac": Uniform(0.1, 0.8),
            "all_params": Fixed(DEFAULT),
        },
        dust_attenuation={
            "type": "two_component",
            "law": "calzetti",
            "tau_diff": Fixed(tau_diff),
            "all_params": Fixed(DEFAULT),
        },
        neb={"type": "none"},
        redshift=Fixed(0.1),
    )
    return ForwardModel.build(sed=sed)


@pytest.fixture(scope="module")
def forward(synthetic_ssp_wide, synthetic_tophat_obs):
    return _forward(synthetic_ssp_wide, synthetic_tophat_obs)


@pytest.fixture(scope="module")
def table(forward):
    params = {MASS: jnp.linspace(9.5, 11.0, N_GALAXIES), "sfh_dpl_age_frac": jnp.full(5, 0.5)}
    flux = np.stack(
        [
            np.asarray(
                forward.populations[0].sed.predict_photometry({k: v[i] for k, v in params.items()})
            )
            for i in range(N_GALAXIES)
        ]
    )
    names = [curve.name for curve in forward.observation.photometry.filters]
    columns = {name: flux[:, j] for j, name in enumerate(names)}
    return columns | {f"{name}_err": 0.05 * flux[:, j] for j, name in enumerate(names)}


def _fit(forward, table, out=None, *, method="map", **kwargs):
    kwargs = {"key": KEY, "verbose": False} | kwargs
    if method == "map":
        kwargs.setdefault("n_steps", 30)
    return Catalog(forward, table, flux_unit="cgs_fnu").fit(method, output_dir=out, **kwargs)


def _assert_same(a, b):
    ta, tb = a.to_table(), b.to_table()
    assert list(ta) == list(tb)
    for name in ta:
        np.testing.assert_array_equal(np.asarray(ta[name]), np.asarray(tb[name]), err_msg=name)


@pytest.fixture
def sizes_fitted(monkeypatch):
    """The size of every catalog the engine runs, in order."""
    sizes = []
    base = CatalogFitter.__mro__[1]
    original = base._run_sequential

    def counting(self, *args, **kwargs):
        sizes.append(self.n_galaxies)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(base, "_run_sequential", counting)
    return sizes


def test_resume_fits_only_the_unfinished_blocks(forward, table, tmp_path, sizes_fitted):
    """A run killed inside the second block refits that block and the one after it."""
    whole = _fit(forward, table, tmp_path)
    files = sorted(p.name for p in tmp_path.iterdir())
    assert files == [f"{i:06d}.h5" for i in range(N_GALAXIES)]
    assert sizes_fitted == [2, 2, 1]
    assert whole.diagnostics["checkpoint"]["n_fitted"] == N_GALAXIES

    for i in (3, 4):
        (tmp_path / f"{i:06d}.h5").unlink()
    sizes_fitted.clear()
    resumed = _fit(forward, table, tmp_path)
    assert sizes_fitted == [2, 1]
    assert resumed.diagnostics["checkpoint"]["n_loaded"] == 2
    assert resumed.diagnostics["checkpoint"]["n_fitted"] == 3
    _assert_same(resumed, whole)


def test_rows_keep_their_order(forward, table, tmp_path):
    mass = np.asarray(_fit(forward, table, tmp_path)["stellar_mass"])
    assert mass.shape == (N_GALAXIES,)
    assert np.all(np.diff(mass) > 0)


def test_sampler_resume_gives_the_same_draws_and_summaries(forward, table, tmp_path):
    options = {"method": "mcmc_nuts", "n_warmup": 20, "n_samples": 10, "n_chains": 1}
    whole = _fit(forward, table, tmp_path, store="summary", properties=(), **options)
    assert whole.store == "summary" and whole.percentiles[MASS].shape == (N_GALAXIES, 3)
    (tmp_path / "000004.h5").unlink()
    resumed = _fit(forward, table, tmp_path, store="summary", properties=(), **options)
    assert resumed.diagnostics["checkpoint"]["n_loaded"] == 4
    np.testing.assert_array_equal(resumed.percentiles[MASS], whole.percentiles[MASS])
    # The files hold the samples, so the same files also serve store="full".
    full = _fit(forward, table, tmp_path, store="full", **options)
    assert full.diagnostics["checkpoint"]["n_fitted"] == 0
    assert np.asarray(full[0].samples[MASS]).size == 10


def test_each_block_draws_its_own_random_numbers(forward, table, tmp_path):
    """Identical galaxies in different blocks must not share one sampler noise."""
    same = {name: np.repeat(column[:1], 4) for name, column in table.items()}
    fit = _fit(forward, same, tmp_path, method="mcmc_nuts", n_warmup=20, n_samples=10, n_chains=1)
    first, second = (np.asarray(fit[i].samples[MASS]) for i in (0, 2))
    assert not np.array_equal(first, second)


@pytest.mark.parametrize("change", ["flux", "option", "key", "fixed value", "version"])
def test_a_file_from_other_inputs_is_refused(
    forward, table, tmp_path, change, synthetic_ssp_wide, synthetic_tophat_obs, monkeypatch
):
    _fit(forward, table, tmp_path)
    kwargs = {}
    if change == "flux":
        name = next(iter(table))
        table = table | {name: table[name] * np.array([1.0, 1.0, 1.0, 1.0, 1.1])}
    elif change == "option":
        kwargs["n_steps"] = 31
    elif change == "key":
        kwargs["key"] = jax.random.PRNGKey(4)
    elif change == "version":
        monkeypatch.setattr("tengri.__version__", "0.0.0")
    else:
        forward = _forward(synthetic_ssp_wide, synthetic_tophat_obs, tau_diff=0.4)
    with pytest.raises(ValueError, match="made from different inputs"):
        _fit(forward, table, tmp_path, **kwargs)


def test_a_file_without_a_record_is_refused(forward, table, tmp_path):
    _fit(forward, table)[0].save(str(tmp_path / "000000.h5"))
    with pytest.raises(ValueError, match="no record of its inputs"):
        _fit(forward, table, tmp_path)


def test_a_per_galaxy_start_of_the_wrong_length_is_refused(forward, table, tmp_path):
    start = [{MASS: 10.0, "sfh_dpl_age_frac": 0.5}] * 3
    with pytest.raises(ValueError, match="3 entries for 5 galaxies"):
        _fit(forward, table, tmp_path, init_from=start)


def test_a_refused_row_keeps_its_catalog_index(forward, table, tmp_path):
    """An all-absent row in the second block is reported by its own row number."""
    masked = {
        name: np.where(np.arange(N_GALAXIES) == 3, np.nan, col) for name, col in table.items()
    }
    catalog = Catalog(forward, masked, flux_unit="cgs_fnu", missing="mask")
    options = {"key": KEY, "verbose": False, "n_steps": 5, "output_dir": tmp_path}
    with pytest.raises(ValueError, match="catalog row 3:"):
        catalog.fit("map", **options)
    result = catalog.fit("map", record_refusals=True, **options)
    assert list(result.refusals) == [3] and "catalog row 3:" in result.refusals[3]
    assert len(result.posteriors) == 4 and not (tmp_path / "000003.h5").exists()
    resumed = catalog.fit("map", record_refusals=True, **options)
    assert resumed.diagnostics["checkpoint"]["n_fitted"] == 0
    assert resumed.refusals == result.refusals


def test_a_catalog_with_no_data_reports_every_row(forward, table, tmp_path):
    empty = {name: np.full(N_GALAXIES, np.nan) for name in table}
    catalog = Catalog(forward, empty, flux_unit="cgs_fnu", missing="mask")
    options = {"key": KEY, "verbose": False, "n_steps": 5, "record_refusals": True}
    plain = catalog.fit("map", **options)
    result = catalog.fit("map", output_dir=tmp_path, **options)
    assert result.refusals == plain.refusals and list(result.refusals) == list(range(N_GALAXIES))
    assert len(result.posteriors) == 0 and not list(tmp_path.iterdir())


def test_without_output_dir_nothing_is_written(forward, table, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = _fit(forward, table)
    assert isinstance(result, CatalogPosterior) and "checkpoint" not in result.diagnostics
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("approx", ["auto", WavePrecomp(), None])
def test_approx_reaches_the_engine(forward, table, monkeypatch, approx):
    """``Catalog.fit(approx=)`` hands its value to the engine unchanged."""
    seen = []
    base = CatalogFitter.__mro__[1]
    original = base.__init__

    def recording(self, *args, **kwargs):
        seen.append(kwargs["approx"])
        original(self, *args, **kwargs)

    monkeypatch.setattr(base, "__init__", recording)
    _fit(forward, table, approx=approx, n_steps=2)
    assert seen == [approx]


def test_verbose_false_prints_nothing(forward, table, capsys):
    """The per-galaxy progress lines appear by default and not under ``verbose=False``."""
    _fit(forward, table, n_steps=2, verbose=True)
    assert f"Galaxy {N_GALAXIES}/{N_GALAXIES}" in capsys.readouterr().out
    _fit(forward, table, n_steps=2, verbose=False)
    assert "Galaxy" not in capsys.readouterr().out


def test_the_recorded_key_is_the_same_in_every_process():
    """A resume happens in a new process, so no hash seed or address may enter the key."""
    code = (
        "import jax, jax.numpy as jnp\n"
        "from tengri.inference.catalog_checkpoint import _block_input_key\n"
        "from types import SimpleNamespace as N\n"
        "b = N(approx='auto', data_type='photometry', galaxies=[{'flux_obs': jnp.ones(3)}])\n"
        "print(_block_input_key(('m',), b, 'map', {'key': jax.random.key(1), 'b': 1, 'a': 2}))\n"
    )
    keys = {
        subprocess.run(
            [sys.executable, "-c", code],
            env={**os.environ, "PYTHONHASHSEED": seed, "JAX_PLATFORMS": "cpu"},
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        for seed in ("1", "2")
    }
    assert len(keys) == 1 and len(keys.pop()) == 64


@pytest.mark.parametrize("path", ["batched", "one_by_one", "checkpointed"])
def test_a_catalog_reports_the_quality_bar_once(
    forward, table, tmp_path, monkeypatch, sizes_fitted, path
):
    """300 draws cannot reach an ESS of 400: one message for five galaxies, on every path."""
    options = {"method": "mcmc_nuts", "n_warmup": 150, "n_samples": 300, "n_chains": 1}
    if path == "one_by_one":
        monkeypatch.setattr(catalog_fitter, "_vmapped_mcmc_tags", dict)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = tmp_path if path == "checkpointed" else None
        posteriors = _fit(forward, table, out, **options).posteriors

    messages = [str(w.message) for w in caught if "quality bar" in str(w.message)]
    assert len(messages) == 1, messages
    assert f"{N_GALAXIES} of {N_GALAXIES} galaxies" in messages[0]
    # A clear failure (ESS below 10 % of the draws) is recorded as one instead of as a note.
    records = [p.diagnostics for p in posteriors]
    texts = [
        r.get("convergence_note") or r.get("convergence_warning") or str(r["convergence_problems"])
        for r in records
    ]
    assert all("ESS" in text for text in texts), texts
    assert any(r.get("convergence_note") for r in records)
    assert bool(sizes_fitted) == (path == "one_by_one")
    if path == "checkpointed":
        assert not [w for w in caught if "could not be written" in str(w.message)]


def test_a_bare_sed_model_is_refused_with_the_fix(forward, table):
    """``Catalog`` reads a ForwardModel; an SEDModel is named and the wrapper shown."""
    with pytest.raises(TypeError, match=r"ForwardModel\.build\(sed=model\)"):
        Catalog(forward.populations[0].sed, table, flux_unit="cgs_fnu", redshift_col="z")

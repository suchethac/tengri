# SPDX-License-Identifier: BSD-3-Clause
"""Disk cache of the per-age Cue table (#4598).

A saved table must be the one the build would make: bit-identical when nothing changed, and
never found when anything the build reads did. The key tests change one input at a time.

Data-gated on the bare FSPS SSP and ``cue_weights.npz`` (skips where absent).
"""

from __future__ import annotations

import dataclasses
import hashlib
import logging
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri import (
    DEFAULT,
    Fixed,
    Observation,
    Photometry,
    SEDModel,
    Uniform,
    WavePrecomp,
    load_ssp_data,
)
from tengri.components.nebular import (
    nebular_grid_per_age as build_module,
    nebular_grid_per_age_cache as cache,
)
from tengri.components.nebular.nebular_grid_per_age import PerAgeSetup
from tengri.components.stellar.sps.dsps_wrapper import with_flux

pytestmark = pytest.mark.contract

_BARE = "data/fsps_prsc_miles_chabrier.h5"
_CUE = "data/cue_weights.npz"
_WL = jnp.asarray([4862.68, 5008.24, 6564.61])


def _model(ssp, age=0.5, logz_gas=-0.3):
    """A small dusty per-age Cue model with one free nebular axis."""
    return SEDModel.build(
        ssp_data=ssp,
        observation=Observation(photometry=Photometry.from_names(["des_g", "des_r"])),
        approx=WavePrecomp(n_subbands=3),
        redshift=Fixed(0.15),
        sfh={
            "type": "delayed_bq",
            "all_params": Fixed(DEFAULT),
            "age_main_frac": age,
            "log_total_mass": Uniform(8, 12),
        },
        dust_attenuation={
            "type": "two_component",
            "law": "calzetti",
            "all_params": Fixed(DEFAULT),
            "tau_bc": Uniform(0.0, 2.0),
        },
        dust_emission={"type": "dale2014", "all_params": Fixed(DEFAULT)},
        neb={
            "type": "cue",
            "ionizing_combine": "per_age",
            "all_params": Fixed(DEFAULT),
            "neb_logU": Uniform(-3.5, -2.0),
            "neb_logZ_gas": Fixed(logz_gas),
        },
    )


def _table(ssp, **kw):
    model = _model(ssp, **kw)
    model.enable_fast_nebular(_WL, n_grid=2)
    return model._nebular_grid_table


def _leaves(table):
    """Every field of the table, arrays as (dtype, shape, bytes)."""

    def plain(v):
        if hasattr(v, "dtype"):
            a = np.asarray(v)
            return (str(a.dtype), a.shape, a.tobytes())
        if isinstance(v, (tuple, list)):
            return tuple(plain(x) for x in v)
        return v

    return {f.name: plain(getattr(table, f.name)) for f in dataclasses.fields(table)}


def _digest(table):
    return hashlib.sha256(repr(sorted(_leaves(table).items())).encode()).hexdigest()


@pytest.fixture(scope="module")
def ssp():
    for f in (_BARE, _CUE):
        if not Path(f).is_file():
            pytest.skip(f"missing {f}")
    return load_ssp_data(_BARE)


@pytest.fixture(scope="module")
def built(ssp, tmp_path_factory):
    """One table built into an empty cache: (table, directory)."""
    where = tmp_path_factory.mktemp("precomp")
    with pytest.MonkeyPatch.context() as mp:
        mp.delenv("TENGRI_DISABLE_PRECOMP_CACHE", raising=False)
        mp.setenv("TENGRI_PRECOMP_CACHE_DIR", str(where))
        table = _table(ssp)
    return table, where


@pytest.fixture
def cache_at(monkeypatch):
    def use(directory):
        monkeypatch.delenv("TENGRI_DISABLE_PRECOMP_CACHE", raising=False)
        monkeypatch.setenv("TENGRI_PRECOMP_CACHE_DIR", str(directory))

    return use


class _Built(Exception):
    """Raised in place of evaluating the nodes."""


@pytest.fixture
def no_build(monkeypatch):
    def refuse(*args, **kwargs):
        raise _Built

    monkeypatch.setattr(build_module, "_tabulate_factors", refuse)


def _files(directory):
    return sorted(Path(directory).glob("nebular_per_age_*.npz"))


# --- the saved table ------------------------------------------------------------------------


def test_second_build_reads_the_same_table(built, ssp, cache_at, no_build):
    """The nodes are not evaluated again and every field comes back bit for bit."""
    table, where = built
    assert len(_files(where)) == 1
    cache_at(where)
    os.utime(_files(where)[0], (0, 0))
    again = _table(ssp)
    want, got = _leaves(table), _leaves(again)
    assert [k for k in want if want[k] != got[k]] == []
    assert _files(where)[0].stat().st_mtime > 0, "a read must mark the file as used"


_CHILD = """
import sys
sys.path.insert(0, sys.argv[1])
import test_nebular_grid_per_age_cache as t
from tengri import load_ssp_data
def refuse(*a, **k):
    raise SystemExit("the table was built again")
t.build_module._tabulate_factors = refuse
print("DIGEST", t._digest(t._table(load_ssp_data(t._BARE))))
"""


def test_another_process_reads_the_same_table(built):
    """A fresh interpreter with another hash seed and device count finds the same file."""
    table, where = built
    env = {k: v for k, v in os.environ.items() if k != "TENGRI_DISABLE_PRECOMP_CACHE"}
    env.update(
        TENGRI_PRECOMP_CACHE_DIR=str(where),
        PYTHONHASHSEED="12345",
        TENGRI_HOST_DEVICES="1",
        JAX_PLATFORMS="cpu",
        PYTHONPATH=os.pathsep.join(p for p in sys.path if p),
    )
    env.pop("XLA_FLAGS", None)
    out = subprocess.run(
        [sys.executable, "-c", _CHILD, str(Path(__file__).parent)],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert out.returncode == 0, out.stderr[-2000:]
    assert f"DIGEST {_digest(table)}" in out.stdout


@pytest.mark.parametrize("change", ["gas_metallicity", "ssp"])
def test_another_model_is_built(built, ssp, cache_at, no_build, change):
    """A different fixed gas metallicity or stellar grid does not find the saved table."""
    cache_at(built[1])
    with pytest.raises(_Built):
        if change == "gas_metallicity":
            _table(ssp, logz_gas=-0.5)
        else:
            _table(with_flux(ssp, ssp.ssp_flux * 1.001))


def test_another_star_formation_history_shares_the_table(built, ssp, cache_at, no_build):
    """The table holds one value per stellar age, so the model's own history is not in it."""
    cache_at(built[1])
    assert _leaves(_table(ssp, age=0.7)) == _leaves(built[0])


@pytest.mark.parametrize("damage", ["truncated", "empty", "text", "u", "line_waves"])
def test_a_damaged_file_is_rebuilt_with_a_warning(
    built, ssp, cache_at, no_build, tmp_path, caplog, damage
):
    source = _files(built[1])[0]
    target = tmp_path / source.name
    raw = source.read_bytes()
    if damage in ("u", "line_waves"):  # one array too short
        with np.load(source) as data:
            arrays = dict(data)
        arrays[damage] = arrays[damage][:-1]
        np.savez(target, **arrays)
    else:
        target.write_bytes(
            {"truncated": raw[: len(raw) // 2], "empty": b"", "text": b"not a table"}[damage]
        )
    cache_at(tmp_path)
    with caplog.at_level(logging.WARNING), pytest.raises(_Built):
        _table(ssp)
    assert "rebuilding" in caplog.text


# --- the key --------------------------------------------------------------------------------


def _setup(**changes):
    fields = dict(
        model=None,
        twin=None,
        params={"a": 1.0},
        axis_names=("neb_logU",),
        wavelengths=np.array([4862.68]),
        log10_div=np.array([50.0]),
        probe_sfr={"quenched": np.ones(3)},
        probe_weights={"quenched": np.ones(3)},
        t_univ_gyr=11.0,
        ref_z=0.15,
        wave_rest=np.linspace(1e3, 1e4, 5),
        filters=((np.arange(3.0), np.ones(3)),),
        convention="photon",
        dust_component=None,
        eb_tau_grids=(np.arange(2.0), np.arange(2.0)),
        n_subbands=3,
        eb_weights=np.ones((5, 2)),
        has_bands=True,
    )
    return PerAgeSetup(**{**fields, **changes})


_OTHER = {
    "params": {"a": 1.0000001},
    "axis_names": ("neb_logZ_gas",),
    "wavelengths": np.array([5008.24]),
    "log10_div": np.array([50.1]),
    "probe_sfr": {"quenched": np.zeros(3)},
    "probe_weights": {"quenched": np.zeros(3)},
    "t_univ_gyr": 11.1,
    "ref_z": 0.16,
    "wave_rest": np.linspace(1e3, 1.1e4, 5),
    "filters": ((np.arange(3.0), 2 * np.ones(3)),),
    "convention": "energy",
    "eb_tau_grids": (np.arange(2.0), np.arange(2.0) + 1),
    "n_subbands": 4,
    "eb_weights": np.zeros((5, 2)),
    "has_bands": False,
}
_BUILD = {"rank_floor": 20, "rank_cap": 40, "bound": 1e-3, "layout": (("eb", 0, 2),)}
_PTS = np.linspace(-3.5, -2.0, 4)[:, None]


def _core(scale=2.0, combine=jnp.multiply):
    """A stand-in node evaluation whose constant is hoisted out of the program text."""
    table = jnp.linspace(0.0, scale, 4096)
    return jax.jit(jax.vmap(lambda row: combine(table, row[0])))


def _key(setup=None, pts=_PTS, chunk=2, core=None, **build):
    return cache.factors_key(core or _core(), setup or _setup(), pts, chunk, **{**_BUILD, **build})


@pytest.fixture
def key_cache(cache_at, tmp_path):
    cache_at(tmp_path)


def test_the_key_repeats(key_cache):
    assert _key() is not None
    assert _key() == _key()


def test_every_setup_field_is_tested_or_left_out_by_name():
    names = {f.name for f in dataclasses.fields(PerAgeSetup)}
    assert names == set(_OTHER) | set(cache._SETUP_NOT_KEYED)


@pytest.mark.parametrize("field", sorted(_OTHER))
def test_each_setup_field_changes_the_key(key_cache, field):
    assert _key(_setup(**{field: _OTHER[field]})) != _key()


@pytest.mark.parametrize(
    "change",
    [
        {"pts": _PTS + 1e-9},
        {"chunk": 1},
        {"rank_floor": 21},
        {"rank_cap": 41},
        {"bound": 2e-3},
        {"layout": (("eb", 0, 3),)},
    ],
    ids=lambda c: next(iter(c)),
)
def test_each_build_setting_changes_the_key(key_cache, monkeypatch, change):
    monkeypatch.setattr(cache, "_program_digest", lambda lowered: "same")
    assert _key(**change) != _key()


def test_the_program_constants_change_the_key(key_cache):
    """The program text is the same for both; only the constant beside it differs."""
    a, b = (_core(s).lower(_PTS[:2]) for s in (2.0, 3.0))
    assert a.as_text(debug_info=False) == b.as_text(debug_info=False)
    assert _key(core=_core(3.0)) != _key(core=_core(2.0))


def test_the_program_changes_the_key(key_cache):
    """Another formula over the same constants."""
    assert _key(core=_core(combine=jnp.add)) != _key()


@pytest.mark.parametrize(
    ("owner", "name", "value"),
    [
        (cache, "TABLE_VERSION", -1),
        (cache, "_host_code_digest", lambda: "other"),
        (np, "__version__", "0"),
        (jax, "__version__", "0"),
        (cache.jaxlib, "__version__", "0"),
        (jax, "default_backend", lambda: "gpu"),
    ],
    ids=["table_version", "host_code", "numpy", "jax", "jaxlib", "backend"],
)
def test_each_code_version_changes_the_key(key_cache, monkeypatch, owner, name, value):
    monkeypatch.setattr(cache, "_program_digest", lambda lowered: "same")
    before = _key()
    monkeypatch.setattr(owner, name, value)
    assert _key() != before


def test_the_key_covers_every_module_the_numpy_half_calls(ssp, monkeypatch, tmp_path, cache_at):
    """Source outside the key could change a stored value and still find the old table."""
    called = set()
    chunk_factors = build_module._chunk_factors

    def record(frame, event, arg):
        if event == "call":
            called.add(frame.f_globals.get("__name__", ""))

    def profiled(*args):
        sys.setprofile(record)
        try:
            return chunk_factors(*args)
        finally:
            sys.setprofile(None)

    monkeypatch.setattr(build_module, "_chunk_factors", profiled)
    cache_at(tmp_path)
    _table(ssp)
    called = {name for name in called if name.startswith("tengri.")}
    assert "tengri.utils.grid_interp" in called  # the profile saw the band integrals
    assert called <= {m.__name__ for m in cache._host_modules()}


def test_the_precision_changes_the_key(key_cache, monkeypatch):
    monkeypatch.setattr(cache, "_program_digest", lambda lowered: "same")
    before = _key()
    with jax.enable_x64(False):
        assert _key() != before


def test_no_key_without_the_program_constants(key_cache):
    """A JAX that hides the constants gives no key, never a key that ignores them."""
    assert cache._program_digest(_core().lower(_PTS[:2])) is not None
    hidden = SimpleNamespace(as_text=lambda debug_info: "module")
    assert cache._program_digest(hidden) is None


# --- switching it off, and saying so --------------------------------------------------------


def test_the_cache_can_be_switched_off(tmp_path, cache_at, monkeypatch):
    cache_at(tmp_path)
    monkeypatch.setenv("TENGRI_DISABLE_PRECOMP_CACHE", "1")
    assert _key() is None
    factors = cache.PerAgeFactors(*[np.ones((1, 1, 1))] * 3, *[np.ones(1)] * 2, 0.0, "")
    cache.store_factors("k", factors)
    assert list(tmp_path.iterdir()) == []


def test_the_build_is_announced_with_its_size(key_cache, caplog):
    with caplog.at_level(logging.WARNING):
        cache.announce_build("k", 5632)
        cache.announce_build(None, 21)
    saved, unsaved = (r.getMessage() for r in caplog.records)
    assert "5632 grid nodes" in saved and "saved in" in saved
    assert "21 grid nodes" in unsaved and "not saved" in unsaved

# SPDX-License-Identifier: BSD-3-Clause
"""Regression tests for #1209 — the data bootstrap must be one story.

The two documented first steps did not connect. ``tengri.download_ssp()`` wrote
one file; ``tengri.load_ssp()`` looked for another. Around them, five separate
answers to "where is my data?" had drifted apart:

* ``$TENGRI_DATA_DIR`` governed *writes*, ``$TENGRI_DATA`` governed *finds*, and
  they never met — setting either alone left the other half pointed elsewhere.
* Two ``download_ssp`` functions with incompatible signatures, both hitting the
  same URL, only one honoring the environment.
* ``doctor()`` and ``bench._find_ssp`` globbed ``ssp_*.h5``, which cannot match
  the ``fsps_*.h5`` files ``download_ssp()`` actually writes, so a correctly
  populated install reported "no SSP data found".

* ``download_ssp()`` and ``load_ssp()`` each hardcoded their own default
  filename, so nothing forced agreement — the fetched grid and the loaded grid
  were different files, and the loaded one was not obtainable at all.

These pin the invariants that make those states unrepresentable.

Design: docs/internal/specs/2026-07-17-consolidate-approx-and-bootstrap-design.md
"""

import warnings

import pytest

from tengri._data_setup import (
    KNOWN_SSP_FILENAMES,
    TENGRI_DATA_ENV,
    data_dirs,
    download_dir,
    find_ssp_files,
)

pytestmark = pytest.mark.regression_bug


@pytest.fixture
def clean_env(monkeypatch):
    """Neither data environment variable set."""
    monkeypatch.delenv("TENGRI_DATA_DIR", raising=False)
    monkeypatch.delenv("TENGRI_DATA", raising=False)


# ── one environment variable, both halves ────────────────────────────────


def test_downloads_land_where_loaders_look(clean_env, monkeypatch, tmp_path):
    """The core invariant: writes go to a directory reads search first.

    The bug: ``$TENGRI_DATA_DIR`` moved downloads while ``doctor()`` kept
    looking at ``$TENGRI_DATA``, so a user who set one saw the other half of the
    library disagree about where the data was.
    """
    monkeypatch.setenv(TENGRI_DATA_ENV, str(tmp_path))
    assert download_dir() == tmp_path
    assert data_dirs()[0] == tmp_path, (
        "downloads are written to a directory the loaders do not search first"
    )


def test_default_download_dir_is_searched(clean_env, tmp_path, monkeypatch):
    """With no environment set, downloads still land on the search path.

    This is a contract of the DEFAULT locator, so the suite-wide hermeticity
    pin (#2329, set in tests/conftest.py) is lifted for this test: pinned mode
    deliberately drops the home download dir along with the ancestor walk, and
    tests/unit/test_data_locator_pin.py owns that side of the contract.
    """
    monkeypatch.delenv("TENGRI_DATA_NO_ANCESTOR_WALK", raising=False)
    monkeypatch.chdir(tmp_path)
    assert download_dir() in data_dirs(), (
        "the default download directory is not one the loaders search"
    )


def test_legacy_env_var_is_honored_with_a_warning(clean_env, monkeypatch, tmp_path):
    """$TENGRI_DATA keeps working, warns, and now governs writes too.

    It previously governed only ``doctor()``'s search, so honoring it for writes
    as well is what makes the single variable sufficient.
    """
    monkeypatch.setenv("TENGRI_DATA", str(tmp_path))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        resolved = download_dir()
    assert resolved == tmp_path
    deprecations = [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert deprecations, "the deprecated $TENGRI_DATA spelling was honored silently"
    assert TENGRI_DATA_ENV in str(deprecations[0].message), (
        "the deprecation warning does not name its replacement"
    )


def test_canonical_env_var_wins_over_legacy(clean_env, monkeypatch, tmp_path):
    """With both set, the canonical spelling wins and no warning fires."""
    canonical = tmp_path / "canonical"
    legacy = tmp_path / "legacy"
    monkeypatch.setenv(TENGRI_DATA_ENV, str(canonical))
    monkeypatch.setenv("TENGRI_DATA", str(legacy))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        resolved = download_dir()
    assert resolved == canonical
    assert not [w for w in caught if issubclass(w.category, DeprecationWarning)], (
        "warned about the deprecated variable while using the canonical one"
    )


# ── one SSP finder, and it can see what download_ssp writes ──────────────


def test_find_ssp_files_sees_catalog_filenames(clean_env, monkeypatch, tmp_path):
    """The glob bug, pinned: a downloaded grid must be discoverable.

    ``doctor()`` globbed ``ssp_*.h5``, which matches no catalog filename, so a
    correctly populated install reported "no SSP data found".
    """
    monkeypatch.setenv(TENGRI_DATA_ENV, str(tmp_path))
    catalog_name = next(iter(sorted(KNOWN_SSP_FILENAMES)))
    (tmp_path / catalog_name).write_bytes(b"")

    found = [p.name for p in find_ssp_files()]
    assert catalog_name in found, (
        f"{catalog_name} — a filename download_ssp() writes — is invisible to the SSP finder"
    )


def test_find_ssp_files_sees_locally_generated_grids(clean_env, monkeypatch, tmp_path):
    """Locally generated ``ssp_*`` grids (incl. wNE) stay discoverable."""
    monkeypatch.setenv(TENGRI_DATA_ENV, str(tmp_path))
    (tmp_path / "ssp_prsc_miles_chabrier_wNE_logGasU-3.0_logGasZ0.0.h5").write_bytes(b"")
    assert any(p.name.startswith("ssp_") for p in find_ssp_files())


def test_find_ssp_files_ignores_component_templates(clean_env, monkeypatch, tmp_path):
    """Template libraries are not SSP grids.

    Guards the obvious over-correction: globbing ``*.h5`` would report
    ``dl07_templates.h5`` as an SSP and make ``doctor()`` claim a usable install
    where there is none.

    Scoped to ``tmp_path`` rather than asserting an empty result: ``data_dirs``
    also walks ancestors by design, so a developer running from a populated
    checkout legitimately sees real grids alongside.
    """
    monkeypatch.setenv(TENGRI_DATA_ENV, str(tmp_path))
    for name in ("dl07_templates.h5", "skirtor_templates_v3.h5", "cue_weights.npz"):
        (tmp_path / name).write_bytes(b"")

    from_tmp = [p.name for p in find_ssp_files() if p.parent == tmp_path]
    assert from_tmp == [], f"component templates reported as SSP grids: {from_tmp}"


def test_doctor_and_bench_share_one_answer(clean_env, monkeypatch, tmp_path):
    """The diagnostic and the benchmark must not disagree about the install."""
    monkeypatch.setenv(TENGRI_DATA_ENV, str(tmp_path))
    catalog_name = next(iter(sorted(KNOWN_SSP_FILENAMES)))
    (tmp_path / catalog_name).write_bytes(b"")

    from tengri.bench import _find_ssp

    assert _find_ssp() == find_ssp_files()[0]


# ── one download_ssp ─────────────────────────────────────────────────────


def test_data_has_one_download_ssp_and_one_catalog_url():
    """There is one download implementation and one catalog URL.

    The deprecated ``tengri.data`` copies were deleted rather than kept as
    shims, so the only ``download_ssp`` is ``tengri.download_ssp`` and the only
    catalog URL is ``tengri._data_setup.SSP_BASE_URL``.
    """
    import tengri
    import tengri._data_setup as ds
    import tengri.data as td

    assert not hasattr(td, "download_ssp"), "tengri.data still exposes download_ssp"
    assert not hasattr(td, "SSP_CATALOG_URL"), "tengri.data still exposes SSP_CATALOG_URL"
    assert tengri.download_ssp is ds.download_ssp


def test_download_ssp_progress_is_not_silently_dropped():
    """``progress`` reaches the downloader rather than vanishing in the shim.

    A kwarg accepted and ignored is the shape of several shipped no-ops in this
    codebase; the delegation must forward it, not swallow it.
    """
    import inspect

    from tengri._data_setup import _download_file, download_ssp

    assert "progress" in inspect.signature(download_ssp).parameters
    assert "progress" in inspect.signature(_download_file).parameters


@pytest.mark.parametrize(
    "name,expected",
    [
        ("fsps_prsc_miles_chabrier", "fsps_prsc_miles_chabrier.h5"),  # short identifier
        ("fsps_prsc_miles_chabrier.h5", "fsps_prsc_miles_chabrier.h5"),  # catalog filename
        ("some_new_grid.h5", "some_new_grid.h5"),  # live-catalog filename
    ],
)
def test_download_ssp_accepts_both_spellings(name, expected):
    """One function serves short identifiers and catalog filenames alike.

    The twin took filenames, the canonical one took short names; users met
    whichever their docs mentioned. Accepting both is what lets the twin retire
    without dropping capability.
    """
    from tengri._data_setup import _resolve_ssp_filename

    assert _resolve_ssp_filename(name) == expected


def test_download_ssp_rejects_typos_and_paths():
    """A bare unknown word is a typo; a path is never a catalog name."""
    from tengri._data_setup import _resolve_ssp_filename

    with pytest.raises(KeyError, match="Unknown SSP name"):
        _resolve_ssp_filename("fsps_prsc_miles_chabier")  # typo, no .h5
    with pytest.raises(ValueError, match="not a path"):
        _resolve_ssp_filename("../../etc/passwd.h5")


# ── the documented grid: fetchable, and usable with every backend ────────


def test_documented_grid_and_its_bare_twin_are_fetchable():
    """The grid the docs name, and the twin a Cue, CLOUDY or CB_19 model uses, are hosted.

    #1209 was ``load_ssp()`` looking for a file ``download_ssp()`` could not fetch. Both
    need a name, so the name the docs give must be in the catalog with a checksum. The
    twin must be bare: a wNE twin would double-count the emission those backends add.
    """
    from tengri._data_setup import _BARE_TWIN_OF_WNE, _KNOWN_SSPS

    grid = "mist_c3k_hr_chabrier_wNE"
    twin = _BARE_TWIN_OF_WNE[grid]
    assert "wNE" not in twin
    for name in (grid, twin):
        assert _KNOWN_SSPS[name].sha256 is not None, f"{name} has no pinned checksum"


@pytest.mark.parametrize(
    "recipe_name",
    ["star_forming_photometry", "quiescent_z0", "stochastic_sfh_jwst", "agn_panchromatic"],
)
def test_documented_grid_builds_the_cue_recipes(recipe_name):
    """The documented ``load_ssp(name)`` + ``recipes.*`` pattern must actually build.

    These four recipes use the Cue nebular backend, which *rejects* wNE grids
    (``CueWNESSPError``). Under the old wNE default this exact pattern — the one
    ``docs/internal/recipes/jwst_nirspec_spectroscopy.md`` prints — raised on the first
    line a new user would type. Five of ten recipes were unbuildable that way.
    """
    tengri = pytest.importorskip("tengri")
    from tengri.observation.observation import Observation
    from tengri.observation.photometry_config import Photometry

    try:
        ssp = tengri.load_ssp("mist_c3k_hr_chabrier_wNE")
    except FileNotFoundError:
        pytest.skip("SSP grid not available")

    obs = Observation(photometry=Photometry.from_names(["sdss_g", "sdss_r"]))
    cfg = getattr(tengri.recipes, recipe_name)()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tengri.SEDModel.build(ssp_data=ssp, observation=obs, **cfg)

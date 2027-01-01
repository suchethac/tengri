# SPDX-License-Identifier: BSD-3-Clause
"""Convenience helpers for downloading pre-computed SSP grids.

Every "where is my data?" question in tengri resolves through :func:`data_dirs`
(reads) and :func:`download_dir` (writes), so a user who sets one environment
variable is found by the loaders, the downloaders, and ``tengri.doctor()``
alike.
"""

import hashlib
import os
import urllib.error
import urllib.parse
import urllib.request
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

from tengri.utils.atomic_io import atomic_path

if TYPE_CHECKING:
    from tengri.registry import _RegistryTable

__all__ = [
    "KNOWN_SSP_FILENAMES",
    "TENGRI_DATA_ENV",
    "data_dirs",
    "data_path",
    "download_dir",
    "download_ssp",
    "find_data_str",
    "find_ssp_files",
    "list_available_ssps",
    "list_known_ssps",
    "source_tree_root",
]

#: Environment variable naming tengri's data directory. Governs both where
#: downloads are written and where loaders look, so pointing it at a scratch
#: filesystem moves the whole data story at once.
TENGRI_DATA_ENV = "TENGRI_DATA_DIR"

#: Deprecated spelling. Honored with a warning so existing setups keep working.
_TENGRI_DATA_ENV_LEGACY = "TENGRI_DATA"


def _env_data_dir() -> Path | None:
    """The user's configured data directory, or ``None`` if unset.

    Prefers ``$TENGRI_DATA_DIR``; falls back to the deprecated ``$TENGRI_DATA``
    with a warning. The two spellings previously governed *different* halves of
    the data story: ``TENGRI_DATA_DIR`` where downloads were written,
    ``TENGRI_DATA`` where ``doctor()`` looked, so setting either one alone left
    the other half pointed somewhere else.
    """
    value = os.environ.get(TENGRI_DATA_ENV)
    if value:
        return Path(value).expanduser()
    legacy = os.environ.get(_TENGRI_DATA_ENV_LEGACY)
    if legacy:
        warnings.warn(
            f"${_TENGRI_DATA_ENV_LEGACY} is deprecated and will stop being read; "
            f"use ${TENGRI_DATA_ENV} instead. It is now honored for both reads "
            f"and writes, so the single variable is enough.",
            DeprecationWarning,
            stacklevel=3,
        )
        return Path(legacy).expanduser()
    return None


def _display_path(path: str | os.PathLike) -> str:
    """Render a path for a user-facing message, without naming the machine.

    Every ``_display`` line in this module that says where a file is goes
    through here. The absolute form is never shown: a rendered notebook
    captures these lines verbatim, so a download run from anywhere but the
    repository root wrote a contributor's absolute path into
    ``docs/reproduction/*.ipynb`` (R73, and ``tools/check_no_local_paths.py``
    in the lint job). The information a reader wants is which file, and where
    it is relative to where they are standing.

    Parameters
    ----------
    path : path-like
        The file or directory the message is about.

    Returns
    -------
    str
        The path relative to the current working directory when it lies under
        it, otherwise the final component alone. Never absolute.

    Notes
    -----
    **JIT-compatible**: not applicable -- I/O helper.

    Both sides are resolved before comparing, so a symlinked working directory
    (macOS ``/tmp`` -> ``/private/tmp``) still reads as "under" it. If either
    resolution fails, or the file is elsewhere, the name alone is the answer.

    Examples
    --------
    >>> import os, tempfile
    >>> from pathlib import Path
    >>> tmp = Path(tempfile.mkdtemp())
    >>> _ = (tmp / "data").mkdir()
    >>> cwd = Path.cwd()
    >>> os.chdir(tmp)
    >>> try:
    ...     result = _display_path(tmp / "data" / "ssp.h5") == os.path.join("data", "ssp.h5")
    ... finally:
    ...     os.chdir(cwd)
    >>> result
    True
    >>> _display_path(Path("/somewhere/else/ssp.h5"))
    'ssp.h5'
    """
    p = Path(path)
    try:
        return str(p.resolve().relative_to(Path.cwd().resolve()))
    except (ValueError, OSError):
        return p.name


def data_dirs() -> list[Path]:
    """Every directory tengri looks in for data files, most specific first.

    Returns
    -------
    list of pathlib.Path
        In order: ``$TENGRI_DATA_DIR`` (or the deprecated ``$TENGRI_DATA``) if
        set; each ancestor of the working directory with a ``data/``
        subdirectory; ``~/tengri/data``; the working directory itself; and the
        source tree beside the installed package. Directories are returned
        whether or not they exist; callers test the file they want.

    Notes
    -----
    The ancestor walk exists because sphinx-gallery ``chdir``s into each
    script's directory before exec, so a hand-written ``"data/foo.h5"`` would
    otherwise resolve under ``examples/<section>/``. It can be disabled by
    setting ``$TENGRI_DATA_NO_ANCESTOR_WALK=1``, which pins discovery to the
    repository under test (the package's own repo root + its data/) and disables
    the ancestor walk. This is used by the pytest suite to ensure test
    hermeticity (#2329): tests run in nested worktrees cannot find data files
    from ancestor directories, matching the CI environment where such files are
    absent.

    The last two groups exist so this function is a superset of the per-module
    grid locators it replaces (#1431). Those searched
    ``Path(__file__).resolve().parents[4] / "data/<name>.h5"`` and the bare
    ``<root>/<name>.h5``, plus the same two relative to the working directory,
    so the working directory *itself* and the package's own source root are both
    needed here, not only their ``data/`` subdirectories.

    Package-relative resolution is anchored on this module's location rather
    than counted in ``parents[N]`` hops. Depth counting has to be re-derived
    every time a file moves between directory levels: ``dust/emission/`` still
    carries a legacy ``parents[4]`` alongside its real ``parents[5]`` for
    exactly that reason. Anchoring here means callers at any depth get the same
    answer.
    """
    out: list[Path] = []
    env = _env_data_dir()
    if env is not None:
        out.append(env)

    # Tier 3: Disable ancestor walk if pinned for test hermeticity (#2329).
    if not os.environ.get("TENGRI_DATA_NO_ANCESTOR_WALK"):
        out.extend(parent / "data" for parent in [Path.cwd(), *Path.cwd().parents])
        out.append(Path.home() / "tengri" / "data")
        # Bare working directory: covers a grid file sitting next to the script.
        out.append(Path.cwd())

    out.extend(package_data_dirs())
    # Deduplicate, first occurrence wins so $TENGRI_DATA_DIR keeps precedence.
    # Running from the repo root makes cwd and the package root coincide, and
    # the FileNotFoundError from data_path() lists what was searched.
    seen: set[Path] = set()
    return [d for d in out if not (d in seen or seen.add(d))]


def source_tree_root() -> Path:
    """The repository root computed from this module's location.

    Returns
    -------
    pathlib.Path
        The repository root (two levels up from ``src/tengri``). When
        ``pyproject.toml`` exists there, tengri is running from a source
        checkout. For installed wheels, the path exists above ``site-packages``
        and simply will not contain the files.

    Notes
    -----
    **This is the ONE sanctioned package anchor for non-data module-level
    initialization** (#1431, #2103). It is anchored on ``__file__`` of this
    module (``src/tengri/_data_setup.py``), so the path is fixed no matter
    which component calls it. Never use ``.parents[N]`` subscripts elsewhere
    in the codebase — always route through this function.

    Use this to find ``pyproject.toml`` or other repository-relative files
    when the source tree is uninstalled. Check for file existence (e.g.
    ``if (source_tree_root() / "pyproject.toml").exists()``) to detect
    source tree vs. installed wheel.

    Examples
    --------
    >>> from tengri._data_setup import source_tree_root
    >>> root = source_tree_root()
    >>> (root / "pyproject.toml").exists()  # True when running from source
    True
    """
    pkg_root = Path(__file__).resolve().parent  # <src>/tengri
    source_root = pkg_root.parent.parent  # <src>/tengri -> <src> -> <root>
    return source_root


def package_data_dirs() -> list[Path]:
    """Data directories beside the installed package, independent of the cwd.

    Returns
    -------
    list of pathlib.Path
        ``<source-root>/data`` and the bare ``<source-root>``, where the source
        root is resolved from this module's own location. For a ``src/`` layout
        checkout that is the repository root; for an installed wheel it is
        whatever sits above ``site-packages/tengri`` and simply will not
        contain the files, which is harmless; callers test the file they want.

    Notes
    -----
    This is the cwd-independent half of :func:`data_dirs`. It matters when the
    process runs from an unrelated working directory: the ancestor walk finds
    nothing, but a source checkout still has its ``data/`` beside the package.

    Anchored via :func:`source_tree_root` (the one sanctioned package anchor),
    so the path is fixed no matter which component calls it. That is the
    property the per-module ``parents[N]`` locators lacked.
    """
    # Obtain source root via source_tree_root(), which holds the one anchor.
    # Whether or not pyproject.toml exists, we return the path (callers test
    # file existence to detect source tree vs. installed wheel).
    root = source_tree_root()
    return [root / "data", root]


def download_dir() -> Path:
    """The directory :func:`download_ssp` and :func:`download_template` write to.

    Returns
    -------
    pathlib.Path
        ``$TENGRI_DATA_DIR`` (or the deprecated ``$TENGRI_DATA``) if set, else
        ``<cwd>/data``. Always identical to ``data_dirs()[0]``, so a downloaded
        file is always found by the loaders afterwards.

    Notes
    -----
    Returns an absolute path so it compares equal to the corresponding
    :func:`data_dirs` entry. A bare relative ``Path("data")`` names the same
    directory but is a different value, which is exactly the kind of drift that
    let the write path and the read path disagree in the first place.
    """
    return _env_data_dir() or (Path.cwd() / "data")


def data_path(filename: str) -> Path:
    """Locate a bundled data file in any directory tengri reads data from.

    Searches :func:`data_dirs`: ``$TENGRI_DATA_DIR`` first if set, then each
    ancestor of the working directory with a ``data/`` subdirectory, then
    ``~/tengri/data``.

    Parameters
    ----------
    filename : str
        Basename of the data file, e.g. ``"bosa_templates.h5"``.

    Returns
    -------
    pathlib.Path
        Path to the file.

    Raises
    ------
    FileNotFoundError
        If ``filename`` exists in none of :func:`data_dirs`. The message names
        the directories searched.

    Examples
    --------
    >>> from tengri import data_path
    >>> templates = data_path("bosa_templates.h5")  # doctest: +SKIP
    >>> import h5py  # doctest: +SKIP
    >>> h5py.File(templates).keys()  # doctest: +SKIP
    """
    for directory in data_dirs():
        candidate = directory / filename
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"Data file {filename!r} not found. Looked in: "
        f"{', '.join(str(d) for d in data_dirs()[:4])} (and further ancestors). "
        f"Place it under <project_root>/data/, or set ${TENGRI_DATA_ENV} to the "
        f"directory holding it."
    )


def find_data(*filenames: str) -> Path | None:
    """First of ``filenames`` present in any data directory, or ``None``.

    The non-raising companion to :func:`data_path`, for the component grid
    locators that have their own not-found message or a legitimate ``None``
    result. Directory *names* are ignored: a caller may pass either a bare
    ``"grid.h5"`` or the historical ``"data/grid.h5"``.

    Parameters
    ----------
    *filenames : str
        Candidate files in preference order.

    Returns
    -------
    pathlib.Path or None
        The first candidate that exists, searching every :func:`data_dirs`
        entry for each name in turn. ``None`` if none of them exist anywhere.

    Notes
    -----
    Preference is name-major, not directory-major: the first *filename* that
    exists anywhere wins. The locators this replaces ranked their candidates by
    scientific fidelity (SKIRTOR ``_v3`` over ``_v2`` over ``.npz``), so a
    directory-major search would silently downgrade the grid whenever an older
    file happened to sit earlier on the path.
    """
    dirs = data_dirs()
    for filename in filenames:
        name = Path(filename).name
        for directory in dirs:
            candidate = directory / name
            if candidate.is_file():
                return candidate
    return None


def find_data_str(*filenames: str) -> str | None:
    """:func:`find_data` as a ``str`` path, or ``None``.

    Parameters
    ----------
    *filenames : str
        Candidate files in preference order, as for :func:`find_data`.

    Returns
    -------
    str or None
        ``str`` of the first candidate that exists, or ``None``.

    Notes
    -----
    The template loaders want a string -- they interpolate it into messages and
    hand it to readers typed for ``str``. Three modules each carried their own
    ``_find_data_file`` doing this one conversion (#1431); they delegated
    to this function, so the three cannot drift apart.
    """
    found = find_data(*filenames)
    return str(found) if found is not None else None


def require_data(filename: str, not_found_msg: str) -> str:
    """Locate ``filename``, or raise ``FileNotFoundError`` with a curated message.

    The raising companion to :func:`find_data`, for the component grid locators
    whose absence is a hard error and whose message names the build or download
    step. Hoisted from six byte-identical bodies (#1431).

    Parameters
    ----------
    filename : str
        Basename of the grid file, e.g. ``"cat3d_wind_torus_grid.h5"``.
    not_found_msg : str
        Message to raise when the file is absent. Replaces :func:`data_path`'s
        generic text *entirely* rather than wrapping it.

    Returns
    -------
    str
        Path to the file, as a string; the shape the loaders take.

    Raises
    ------
    FileNotFoundError
        With exactly ``not_found_msg`` when the file exists in no data directory.

    Notes
    -----
    ``data_path`` names the directories it searched, which is the more useful
    message for a *misconfigured* install; ``not_found_msg`` names the grid to
    fetch, which is the more useful one for a *missing* grid. The locators are
    the missing-grid case, so the curated text wins outright; pinned by
    ``tests/contract/test_data_file_resolution.py``. The generic text is
    deliberately not appended: an astronomer who sees a build command should not
    have to read past a directory listing to find it.
    """
    try:
        return str(data_path(filename))
    except FileNotFoundError:
        raise FileNotFoundError(not_found_msg) from None


def package_or_env_data_path(filename: str) -> Path:
    """Locate ``filename`` without consulting the working directory.

    For module-level defaults, which are evaluated at import: :func:`data_path`
    raises, and :func:`data_dirs` is cwd-dependent, so neither is safe to bind
    to a constant or a default argument.

    Parameters
    ----------
    filename : str
        Basename of the data file, e.g. ``"cue_weights.npz"``.

    Returns
    -------
    pathlib.Path
        The file under ``$TENGRI_DATA_DIR`` if it is there, else under
        :func:`package_data_dirs`. Falls back to the package-anchored path when
        the file exists nowhere, so a missing grid stays a *load*-time error
        naming a sensible path rather than an import-time failure.

    Notes
    -----
    Deliberately excludes the cwd ancestor walk that :func:`data_dirs` performs.
    An import-time constant would otherwise bind to whatever directory the
    process happened to start in, making the resolved path depend on the caller's
    cwd at import; the ``parents[N]`` anchoring this replaces was at least
    cwd-independent, and that property is worth keeping.
    """
    env = _env_data_dir()
    search = ([env] if env is not None else []) + package_data_dirs()
    for directory in search:
        candidate = directory / filename
        if candidate.is_file():
            return candidate
    return package_data_dirs()[0] / filename


SSP_BASE_URL = "https://halos.as.arizona.edu/suchethacooray/ssp-spectra/"

#: Public host of the nebular-baked (``_wNE_``) grids that the quickstart and the
#: benchmark harness load. It is a separate path from :data:`SSP_BASE_URL`, and
#: its ``SHA256SUMS`` file lists every grid in it.
DSPS_SSP_BASE_URL = "https://halos.as.arizona.edu/suchethacooray/dsps_ssp/"

#: GitHub Release mirror for the two default nebular-baked SSP grids.
GITHUB_SSP_BASE_URL = "https://github.com/suchethac/tengri/releases/download/ssp-data-v1/"


class _SSPEntry(NamedTuple):
    """One downloadable SSP grid: its file, its host, and its checksum when published."""

    filename: str
    base_url: str = SSP_BASE_URL
    sha256: str | None = None  # verified after download when set
    nbytes: int | None = None
    mirror_url: str | None = None


#: Bare-stellar twin of each nebular-baked grid. Same wavelength, metallicity and
#: age axes and the same surviving-mass table; only the nebular emission differs.
#: A model that asks for a nebular backend other than baked-in is built on the
#: twin, so the backend is not stacked on emission the grid already contains.
#: Keys are the wNE short names; values are the bare short names.
_BARE_TWIN_OF_WNE: dict[str, str] = {
    "mist_c3k_hr_chabrier_wNE": "mist_c3k_hr_chabrier_noNE",
}

#: Starting points named by :func:`_ssp_name_required_message`. Each is a key of
#: :data:`_KNOWN_SSPS`; the catalog itself carries about 200 grids.
_SSP_NAME_EXAMPLES = (
    "mist_c3k_hr_chabrier_wNE",
    "mist_c3k_hr_chabrier_noNE",
    "fsps_prsc_miles_chabrier",
    "bc03_pdva_stelib_chabrier",
)

# Data literal for the registry below: short alias → filename on SSP_BASE_URL. It
# matches the live public catalog, which ships *bare-stellar* SSPs. The ``_wNE_*``
# variants in local ``data/`` trees are post-processed (FSPS+nebular), and the
# catalog's own nebular-baked grids are the entries added to _KNOWN_SSPS below.
# Cue / CloudyGrid backends require bare SSPs and will silently under-predict if
# fed wNE.
_CATALOG_SSP_FILENAMES: dict[str, str] = {
    "fsps_prsc_miles_chabrier": "fsps_prsc_miles_chabrier.h5",
    "fsps_mist_c3k_a_chabrier": "fsps_mist_c3k_a_chabrier.h5",
    "fsps_mist_miles_chabrier": "fsps_mist_miles_chabrier.h5",
    "fsps_pdva_miles_chabrier": "fsps_pdva_miles_chabrier.h5",
    "fsps_pdva_c3k_a_chabrier": "fsps_pdva_c3k_a_chabrier.h5",
    "fsps_bsti_miles_chabrier": "fsps_bsti_miles_chabrier.h5",
    "fsps_bsti_c3k_a_chabrier": "fsps_bsti_c3k_a_chabrier.h5",
    "fsps_bsti_basel_chabrier": "fsps_bsti_basel_chabrier.h5",
    "fsps_mist_basel_chabrier": "fsps_mist_basel_chabrier.h5",
    "fsps_pdva_basel_chabrier": "fsps_pdva_basel_chabrier.h5",
    "fsps_prsc_basel_chabrier": "fsps_prsc_basel_chabrier.h5",
    "fsps_prsc_c3k_a_chabrier": "fsps_prsc_c3k_a_chabrier.h5",
    "bc03_pdva_stelib_chabrier": "bc03_pdva_stelib_chabrier.h5",
    "bpss_stars_c3k_a_chabrier": "bpss_stars_c3k_a_chabrier.h5",
    "pgny_mist_c3k_chabrier": "pgny_mist_c3k_chabrier.h5",
    # Alternative IMFs. The catalog carries a Kroupa and a Salpeter variant for
    # every isochrone x spectral-library pair it ships in Chabrier; this list is
    # the full set, checked against the live index by
    # tests/contract/test_ssp_catalog_registry.py.
    "fsps_bsti_basel_kroupa": "fsps_bsti_basel_kroupa.h5",
    "fsps_bsti_basel_salpeter": "fsps_bsti_basel_salpeter.h5",
    "fsps_bsti_c3k_a_kroupa": "fsps_bsti_c3k_a_kroupa.h5",
    "fsps_bsti_c3k_a_salpeter": "fsps_bsti_c3k_a_salpeter.h5",
    "fsps_bsti_miles_kroupa": "fsps_bsti_miles_kroupa.h5",
    "fsps_bsti_miles_salpeter": "fsps_bsti_miles_salpeter.h5",
    "fsps_mist_basel_kroupa": "fsps_mist_basel_kroupa.h5",
    "fsps_mist_basel_salpeter": "fsps_mist_basel_salpeter.h5",
    "fsps_mist_c3k_a_kroupa": "fsps_mist_c3k_a_kroupa.h5",
    "fsps_mist_c3k_a_salpeter": "fsps_mist_c3k_a_salpeter.h5",
    "fsps_mist_miles_kroupa": "fsps_mist_miles_kroupa.h5",
    "fsps_mist_miles_salpeter": "fsps_mist_miles_salpeter.h5",
    "fsps_pdva_basel_kroupa": "fsps_pdva_basel_kroupa.h5",
    "fsps_pdva_basel_salpeter": "fsps_pdva_basel_salpeter.h5",
    "fsps_pdva_c3k_a_kroupa": "fsps_pdva_c3k_a_kroupa.h5",
    "fsps_pdva_miles_kroupa": "fsps_pdva_miles_kroupa.h5",
    "fsps_pdva_miles_salpeter": "fsps_pdva_miles_salpeter.h5",
    "fsps_prsc_basel_kroupa": "fsps_prsc_basel_kroupa.h5",
    "fsps_prsc_basel_salpeter": "fsps_prsc_basel_salpeter.h5",
    "fsps_prsc_c3k_a_kroupa": "fsps_prsc_c3k_a_kroupa.h5",
    "fsps_prsc_c3k_a_salpeter": "fsps_prsc_c3k_a_salpeter.h5",
    "fsps_prsc_miles_kroupa": "fsps_prsc_miles_kroupa.h5",
    "fsps_prsc_miles_salpeter": "fsps_prsc_miles_salpeter.h5",
    # Hosted grids registered by stem (catalog index, 2026-11-13): BPASS v2.2.1 / v2.3,
    # E-MILES, MILES and sMILES IMF-slope families, alpha-enhanced MIST, Maraston 2005, MaStar.
    "amist_c3k_hr_kroupa_afe": "amist_c3k_hr_kroupa_afe.h5",
    "amist_c3k_hr_kroupa_afe_totalz": "amist_c3k_hr_kroupa_afe_totalz.h5",
    "bpss_v221_bin_imf100_100": "bpss_v221_bin_imf100_100.h5",
    "bpss_v221_bin_imf100_300": "bpss_v221_bin_imf100_300.h5",
    "bpss_v221_bin_imf135_100": "bpss_v221_bin_imf135_100.h5",
    "bpss_v221_bin_imf135_300": "bpss_v221_bin_imf135_300.h5",
    "bpss_v221_bin_imf135all_100": "bpss_v221_bin_imf135all_100.h5",
    "bpss_v221_bin_imf170_100": "bpss_v221_bin_imf170_100.h5",
    "bpss_v221_bin_imf170_300": "bpss_v221_bin_imf170_300.h5",
    "bpss_v221_bin_imf_chab100": "bpss_v221_bin_imf_chab100.h5",
    "bpss_v221_bin_imf_chab300": "bpss_v221_bin_imf_chab300.h5",
    "bpss_v221_sin_imf100_100": "bpss_v221_sin_imf100_100.h5",
    "bpss_v221_sin_imf100_300": "bpss_v221_sin_imf100_300.h5",
    "bpss_v221_sin_imf135_100": "bpss_v221_sin_imf135_100.h5",
    "bpss_v221_sin_imf135_300": "bpss_v221_sin_imf135_300.h5",
    "bpss_v221_sin_imf135all_100": "bpss_v221_sin_imf135all_100.h5",
    "bpss_v221_sin_imf170_100": "bpss_v221_sin_imf170_100.h5",
    "bpss_v221_sin_imf170_300": "bpss_v221_sin_imf170_300.h5",
    "bpss_v221_sin_imf_chab100": "bpss_v221_sin_imf_chab100.h5",
    "bpss_v221_sin_imf_chab300": "bpss_v221_sin_imf_chab300.h5",
    "bpss_v231_bin_basel_imf135_300": "bpss_v231_bin_basel_imf135_300.h5",
    "bpss_v231_sin_basel_imf135_300": "bpss_v231_sin_basel_imf135_300.h5",
    "bpss_v23_bin_imf135_300_afe": "bpss_v23_bin_imf135_300_afe.h5",
    "bpss_v23_sin_imf135_300_afe": "bpss_v23_sin_imf135_300_afe.h5",
    "emiles_bsti_bimodal0.30": "emiles_bsti_bimodal0.30.h5",
    "emiles_bsti_bimodal0.50": "emiles_bsti_bimodal0.50.h5",
    "emiles_bsti_bimodal0.80": "emiles_bsti_bimodal0.80.h5",
    "emiles_bsti_bimodal1.00": "emiles_bsti_bimodal1.00.h5",
    "emiles_bsti_bimodal1.30": "emiles_bsti_bimodal1.30.h5",
    "emiles_bsti_bimodal1.50": "emiles_bsti_bimodal1.50.h5",
    "emiles_bsti_bimodal1.80": "emiles_bsti_bimodal1.80.h5",
    "emiles_bsti_bimodal2.00": "emiles_bsti_bimodal2.00.h5",
    "emiles_bsti_bimodal2.30": "emiles_bsti_bimodal2.30.h5",
    "emiles_bsti_bimodal2.50": "emiles_bsti_bimodal2.50.h5",
    "emiles_bsti_bimodal2.80": "emiles_bsti_bimodal2.80.h5",
    "emiles_bsti_bimodal3.00": "emiles_bsti_bimodal3.00.h5",
    "emiles_bsti_bimodal3.30": "emiles_bsti_bimodal3.30.h5",
    "emiles_bsti_bimodal3.50": "emiles_bsti_bimodal3.50.h5",
    "emiles_bsti_chabrier": "emiles_bsti_chabrier.h5",
    "emiles_bsti_kroupa_revised": "emiles_bsti_kroupa_revised.h5",
    "emiles_bsti_unimodal0.30": "emiles_bsti_unimodal0.30.h5",
    "emiles_bsti_unimodal0.50": "emiles_bsti_unimodal0.50.h5",
    "emiles_bsti_unimodal0.80": "emiles_bsti_unimodal0.80.h5",
    "emiles_bsti_unimodal1.00": "emiles_bsti_unimodal1.00.h5",
    "emiles_bsti_unimodal1.30": "emiles_bsti_unimodal1.30.h5",
    "emiles_bsti_unimodal1.50": "emiles_bsti_unimodal1.50.h5",
    "emiles_bsti_unimodal1.80": "emiles_bsti_unimodal1.80.h5",
    "emiles_bsti_unimodal2.00": "emiles_bsti_unimodal2.00.h5",
    "emiles_bsti_unimodal2.30": "emiles_bsti_unimodal2.30.h5",
    "emiles_bsti_unimodal2.50": "emiles_bsti_unimodal2.50.h5",
    "emiles_bsti_unimodal2.80": "emiles_bsti_unimodal2.80.h5",
    "emiles_bsti_unimodal3.00": "emiles_bsti_unimodal3.00.h5",
    "emiles_bsti_unimodal3.30": "emiles_bsti_unimodal3.30.h5",
    "emiles_bsti_unimodal3.50": "emiles_bsti_unimodal3.50.h5",
    "emiles_pdva_bimodal0.30": "emiles_pdva_bimodal0.30.h5",
    "emiles_pdva_bimodal0.50": "emiles_pdva_bimodal0.50.h5",
    "emiles_pdva_bimodal0.80": "emiles_pdva_bimodal0.80.h5",
    "emiles_pdva_bimodal1.00": "emiles_pdva_bimodal1.00.h5",
    "emiles_pdva_bimodal1.30": "emiles_pdva_bimodal1.30.h5",
    "emiles_pdva_bimodal1.50": "emiles_pdva_bimodal1.50.h5",
    "emiles_pdva_bimodal1.80": "emiles_pdva_bimodal1.80.h5",
    "emiles_pdva_bimodal2.00": "emiles_pdva_bimodal2.00.h5",
    "emiles_pdva_bimodal2.30": "emiles_pdva_bimodal2.30.h5",
    "emiles_pdva_bimodal2.50": "emiles_pdva_bimodal2.50.h5",
    "emiles_pdva_bimodal2.80": "emiles_pdva_bimodal2.80.h5",
    "emiles_pdva_bimodal3.00": "emiles_pdva_bimodal3.00.h5",
    "emiles_pdva_bimodal3.30": "emiles_pdva_bimodal3.30.h5",
    "emiles_pdva_bimodal3.50": "emiles_pdva_bimodal3.50.h5",
    "emiles_pdva_chabrier": "emiles_pdva_chabrier.h5",
    "emiles_pdva_kroupa": "emiles_pdva_kroupa.h5",
    "emiles_pdva_kroupa_revised": "emiles_pdva_kroupa_revised.h5",
    "emiles_pdva_unimodal0.30": "emiles_pdva_unimodal0.30.h5",
    "emiles_pdva_unimodal0.50": "emiles_pdva_unimodal0.50.h5",
    "emiles_pdva_unimodal0.80": "emiles_pdva_unimodal0.80.h5",
    "emiles_pdva_unimodal1.00": "emiles_pdva_unimodal1.00.h5",
    "emiles_pdva_unimodal1.30": "emiles_pdva_unimodal1.30.h5",
    "emiles_pdva_unimodal1.50": "emiles_pdva_unimodal1.50.h5",
    "emiles_pdva_unimodal1.80": "emiles_pdva_unimodal1.80.h5",
    "emiles_pdva_unimodal2.00": "emiles_pdva_unimodal2.00.h5",
    "emiles_pdva_unimodal2.30": "emiles_pdva_unimodal2.30.h5",
    "emiles_pdva_unimodal2.50": "emiles_pdva_unimodal2.50.h5",
    "emiles_pdva_unimodal2.80": "emiles_pdva_unimodal2.80.h5",
    "emiles_pdva_unimodal3.00": "emiles_pdva_unimodal3.00.h5",
    "emiles_pdva_unimodal3.30": "emiles_pdva_unimodal3.30.h5",
    "emiles_pdva_unimodal3.50": "emiles_pdva_unimodal3.50.h5",
    "fsps_amist_c3k_lr_afe_chabrier": "fsps_amist_c3k_lr_afe_chabrier.h5",
    "fsps_amist_c3k_lr_afe_chabrier_totalz": "fsps_amist_c3k_lr_afe_chabrier_totalz.h5",
    "fsps_amist_c3k_lr_afe_kroupa": "fsps_amist_c3k_lr_afe_kroupa.h5",
    "fsps_amist_c3k_lr_afe_kroupa_totalz": "fsps_amist_c3k_lr_afe_kroupa_totalz.h5",
    "fsps_amist_c3k_lr_afe_salpeter": "fsps_amist_c3k_lr_afe_salpeter.h5",
    "fsps_amist_c3k_lr_afe_salpeter_totalz": "fsps_amist_c3k_lr_afe_salpeter_totalz.h5",
    "m05_rhb_kroupa": "m05_rhb_kroupa.h5",
    "m05_rhb_salpeter": "m05_rhb_salpeter.h5",
    "mastar_v27_salpeter": "mastar_v27_salpeter.h5",
    "miles_bsti_bimodal0.30_afe": "miles_bsti_bimodal0.30_afe.h5",
    "miles_bsti_bimodal0.50_afe": "miles_bsti_bimodal0.50_afe.h5",
    "miles_bsti_bimodal0.80_afe": "miles_bsti_bimodal0.80_afe.h5",
    "miles_bsti_bimodal1.00_afe": "miles_bsti_bimodal1.00_afe.h5",
    "miles_bsti_bimodal1.30_afe": "miles_bsti_bimodal1.30_afe.h5",
    "miles_bsti_bimodal1.50_afe": "miles_bsti_bimodal1.50_afe.h5",
    "miles_bsti_bimodal1.80_afe": "miles_bsti_bimodal1.80_afe.h5",
    "miles_bsti_bimodal2.00_afe": "miles_bsti_bimodal2.00_afe.h5",
    "miles_bsti_bimodal2.30_afe": "miles_bsti_bimodal2.30_afe.h5",
    "miles_bsti_bimodal2.50_afe": "miles_bsti_bimodal2.50_afe.h5",
    "miles_bsti_bimodal2.80_afe": "miles_bsti_bimodal2.80_afe.h5",
    "miles_bsti_bimodal3.00_afe": "miles_bsti_bimodal3.00_afe.h5",
    "miles_bsti_bimodal3.30_afe": "miles_bsti_bimodal3.30_afe.h5",
    "miles_bsti_bimodal3.50_afe": "miles_bsti_bimodal3.50_afe.h5",
    "miles_bsti_chabrier_afe": "miles_bsti_chabrier_afe.h5",
    "miles_bsti_kroupa_afe": "miles_bsti_kroupa_afe.h5",
    "miles_bsti_kroupa_revised_afe": "miles_bsti_kroupa_revised_afe.h5",
    "miles_bsti_unimodal0.30_afe": "miles_bsti_unimodal0.30_afe.h5",
    "miles_bsti_unimodal0.50_afe": "miles_bsti_unimodal0.50_afe.h5",
    "miles_bsti_unimodal0.80_afe": "miles_bsti_unimodal0.80_afe.h5",
    "miles_bsti_unimodal1.00_afe": "miles_bsti_unimodal1.00_afe.h5",
    "miles_bsti_unimodal1.30_afe": "miles_bsti_unimodal1.30_afe.h5",
    "miles_bsti_unimodal1.50_afe": "miles_bsti_unimodal1.50_afe.h5",
    "miles_bsti_unimodal1.80_afe": "miles_bsti_unimodal1.80_afe.h5",
    "miles_bsti_unimodal2.00_afe": "miles_bsti_unimodal2.00_afe.h5",
    "miles_bsti_unimodal2.30_afe": "miles_bsti_unimodal2.30_afe.h5",
    "miles_bsti_unimodal2.50_afe": "miles_bsti_unimodal2.50_afe.h5",
    "miles_bsti_unimodal2.80_afe": "miles_bsti_unimodal2.80_afe.h5",
    "miles_bsti_unimodal3.00_afe": "miles_bsti_unimodal3.00_afe.h5",
    "miles_bsti_unimodal3.30_afe": "miles_bsti_unimodal3.30_afe.h5",
    "miles_bsti_unimodal3.50_afe": "miles_bsti_unimodal3.50_afe.h5",
    "smiles_bsti_bimodal0.30_afe": "smiles_bsti_bimodal0.30_afe.h5",
    "smiles_bsti_bimodal0.50_afe": "smiles_bsti_bimodal0.50_afe.h5",
    "smiles_bsti_bimodal0.80_afe": "smiles_bsti_bimodal0.80_afe.h5",
    "smiles_bsti_bimodal1.30_afe": "smiles_bsti_bimodal1.30_afe.h5",
    "smiles_bsti_bimodal1.50_afe": "smiles_bsti_bimodal1.50_afe.h5",
    "smiles_bsti_bimodal1.80_afe": "smiles_bsti_bimodal1.80_afe.h5",
    "smiles_bsti_bimodal2.00_afe": "smiles_bsti_bimodal2.00_afe.h5",
    "smiles_bsti_bimodal2.30_afe": "smiles_bsti_bimodal2.30_afe.h5",
    "smiles_bsti_bimodal2.50_afe": "smiles_bsti_bimodal2.50_afe.h5",
    "smiles_bsti_bimodal2.80_afe": "smiles_bsti_bimodal2.80_afe.h5",
    "smiles_bsti_bimodal3.00_afe": "smiles_bsti_bimodal3.00_afe.h5",
    "smiles_bsti_bimodal3.30_afe": "smiles_bsti_bimodal3.30_afe.h5",
    "smiles_bsti_bimodal3.50_afe": "smiles_bsti_bimodal3.50_afe.h5",
    "smiles_bsti_chabrier_afe": "smiles_bsti_chabrier_afe.h5",
    "smiles_bsti_kroupa_afe": "smiles_bsti_kroupa_afe.h5",
    "smiles_bsti_kroupa_revised_afe": "smiles_bsti_kroupa_revised_afe.h5",
    "smiles_bsti_unimodal0.30_afe": "smiles_bsti_unimodal0.30_afe.h5",
    "smiles_bsti_unimodal0.50_afe": "smiles_bsti_unimodal0.50_afe.h5",
    "smiles_bsti_unimodal0.80_afe": "smiles_bsti_unimodal0.80_afe.h5",
    "smiles_bsti_unimodal1.30_afe": "smiles_bsti_unimodal1.30_afe.h5",
    "smiles_bsti_unimodal1.50_afe": "smiles_bsti_unimodal1.50_afe.h5",
    "smiles_bsti_unimodal1.80_afe": "smiles_bsti_unimodal1.80_afe.h5",
    "smiles_bsti_unimodal2.00_afe": "smiles_bsti_unimodal2.00_afe.h5",
    "smiles_bsti_unimodal2.30_afe": "smiles_bsti_unimodal2.30_afe.h5",
    "smiles_bsti_unimodal2.50_afe": "smiles_bsti_unimodal2.50_afe.h5",
    "smiles_bsti_unimodal2.80_afe": "smiles_bsti_unimodal2.80_afe.h5",
    "smiles_bsti_unimodal3.00_afe": "smiles_bsti_unimodal3.00_afe.h5",
    "smiles_bsti_unimodal3.30_afe": "smiles_bsti_unimodal3.30_afe.h5",
    "smiles_bsti_unimodal3.50_afe": "smiles_bsti_unimodal3.50_afe.h5",
}


#: THE SSP registry: every grid :func:`download_ssp` can fetch, by short name. Each
#: entry says where its file is hosted. The catalog literal above is on
#: :data:`SSP_BASE_URL`. The two nebular-baked grids are on
#: :data:`DSPS_SSP_BASE_URL`, whose ``SHA256SUMS`` file lists every grid in it, and
#: they carry a checksum, verified after every download. The ``hr`` grid (C3K HR,
#: lambda/dlambda about 6000 over 3000-9000 A) is the quickstart grid; the file is
#: named after the grid's logU/logZ gas point (-3.0, 0.0).
def _catalog_digests() -> dict[str, tuple[str, int]]:
    """``filename -> (sha256, nbytes)`` for the grids on :data:`SSP_BASE_URL`.

    Read from the packaged ``tengri/data/ssp_sha256sums.txt``, which copies the host's
    ``SHA256SUMS`` and its ``Content-Length`` per file.
    """
    # By path, not importlib.resources: tengri.data imports this module.
    text = (Path(__file__).parent / "data" / "ssp_sha256sums.txt").read_text(encoding="utf-8")
    digests = {}
    for line in text.splitlines():
        if line.strip() and not line.startswith("#"):
            sha256, nbytes, filename = line.split()
            digests[filename] = (sha256, int(nbytes))
    return digests


_CATALOG_DIGESTS = _catalog_digests()

_KNOWN_SSPS: dict[str, _SSPEntry] = {
    **{
        name: _SSPEntry(filename, SSP_BASE_URL, *_CATALOG_DIGESTS.get(filename, (None, None)))
        for name, filename in _CATALOG_SSP_FILENAMES.items()
    },
    "mist_c3k_hr_chabrier_wNE": _SSPEntry(
        filename="ssp_mist_c3k_hr_chabrier_wNE_logGasU-3.0_logGasZ0.0.h5",
        base_url=DSPS_SSP_BASE_URL,
        sha256="6df07d9375cf25af9e4574d9e954213cf3ad589a451f0042103ecdd7f29dac3a",
        nbytes=95872755,
        mirror_url=GITHUB_SSP_BASE_URL,
    ),
    "mist_c3k_hr_chabrier_noNE": _SSPEntry(
        filename="ssp_mist_c3k_hr_chabrier_noNE.h5",
        base_url=DSPS_SSP_BASE_URL,
        sha256="275f282da934f82235add974c15881747d39e46e9bc3fce762bc1db65b0b0699",
        nbytes=96065690,
        mirror_url=GITHUB_SSP_BASE_URL,
    ),
}

# Reverse lookup used by ``load_ssp_data`` to fetch a missing local file when
# the basename matches a known catalog entry *and* the caller passed
# ``download=True``.  It also selects which of the two FileNotFoundError
# messages that function raises: a name in here is recoverable by fetching, a
# name outside it must already be on disk.  The fetch is opt-in because the
# match is on the basename only, so an unconditional one answers a mistyped
# directory by writing the grid into it (#1553).
KNOWN_SSP_FILENAMES = frozenset(e.filename for e in _KNOWN_SSPS.values())


def find_ssp_files() -> list[Path]:
    """Every SSP grid visible to tengri, across :func:`data_dirs`.

    Returns
    -------
    list of pathlib.Path
        Paths to SSP grids, in :func:`data_dirs` order. Empty if none are
        installed.

    Notes
    -----
    Recognizes a grid two ways: a basename in :data:`KNOWN_SSP_FILENAMES` (what
    :func:`download_ssp` writes, e.g. ``fsps_prsc_miles_chabrier.h5``), or an
    ``ssp_``-prefixed filename (locally generated grids, including the ``_wNE_``
    nebular-baked variants the catalog does not ship).

    Matching on ``*.h5`` alone would report ``dl07_templates.h5`` and other
    component libraries as SSP grids; matching only ``ssp_*.h5``, as the
    callers previously did, cannot see a single file ``download_ssp()``
    produces. Both callers share this one answer so they cannot disagree about
    whether an install has data.
    """
    out: list[Path] = []
    for directory in data_dirs():
        if not directory.is_dir():
            continue
        for path in sorted(directory.glob("*.h5")):
            if path.name in KNOWN_SSP_FILENAMES or path.name.startswith("ssp_"):
                out.append(path)
    return out


def list_known_ssps():
    """Return the known SSP names and their filenames.

    Returns
    -------
    _RegistryTable
        One row per SSP: ``{"name": ..., "kind": "ssp", "filename": ...}``.
        Renders as a table in a notebook.

        Use ``.to_dict("filename")`` for a name-to-filename mapping, or
        ``.names()`` for just the identifiers. Test membership with
        ``"name" in ....names()``, since ``in`` on the table itself checks
        rows.

    Examples
    --------
    >>> import tengri
    >>> "fsps_prsc_miles_chabrier" in tengri.list_known_ssps().names()
    True
    """
    from tengri.registry import _RegistryTable

    rows = [
        {"name": name, "kind": "ssp", "filename": entry.filename}
        for name, entry in _KNOWN_SSPS.items()
    ]
    return _RegistryTable(sorted(rows, key=lambda r: r["name"]))


def list_available_ssps() -> "_RegistryTable":
    """Structured view of the SSP catalog grouped by family and IMF.

    Returns
    -------
    _RegistryTable
        One row per registered SSP. Keys per row::

            {
                "name": "fsps_prsc_miles_chabrier",
                "family": "fsps_prsc_miles",
                "imf": "chabrier",
                "filename": "fsps_prsc_miles_chabrier.h5",
                "downloaded": True or False,
            }

        ``family`` is the SSP name with the IMF suffix stripped (e.g.
        ``"fsps_prsc_miles"`` from ``"fsps_prsc_miles_chabrier"``).
        ``downloaded`` is ``True`` iff the file is present under any
        ``data/`` directory walked upward from ``Path.cwd()``, the same
        discovery rule :func:`tengri.load_ssp` uses.

    Examples
    --------
    Find every IMF available for the FSPS+MIST+MILES family::

        >>> import tengri
        >>> rows = tengri.list_available_ssps()
        >>> sorted({r["imf"] for r in rows if r["family"] == "fsps_mist_c3k_a"})
        ['chabrier', 'kroupa', 'salpeter']

    See also
    --------
    list_known_ssps : The flat ``name → filename`` mapping that this
        view groups and enriches.
    """
    from tengri.components.stellar.sps.dsps_wrapper import _detect_imf

    out: list[dict] = []
    for name, entry in _KNOWN_SSPS.items():
        filename = entry.filename
        # The IMF is the last IMF token of the name (the loader's own rule, which also
        # reads "mist_c3k_hr_chabrier_wNE"); the family is the name without it.
        imf = _detect_imf(None, name)
        family = name
        if imf != "unknown":
            tokens = name.split("_")
            del tokens[len(tokens) - 1 - tokens[::-1].index(imf)]
            family = "_".join(tokens)
        out.append(
            {
                "name": name,
                "family": family,
                "imf": imf,
                "filename": filename,
                "downloaded": _ssp_file_present(filename),
            }
        )
    from tengri.registry import _RegistryTable

    # Already list[dict]; wrapping only adds the table repr, so every existing
    # caller keeps working unchanged (#1285).
    return _RegistryTable(sorted(out, key=lambda r: (r["family"], r["imf"])))


def _ssp_file_present(filename: str) -> bool:
    """True iff ``filename`` is present in any directory :func:`data_dirs` searches."""
    return any((d / filename).is_file() for d in data_dirs())


def catalog_short_name(filename: str) -> str | None:
    """The short name a fetchable grid's basename is downloaded under, else ``None``.

    Covers every entry of :data:`_KNOWN_SSPS`, bare and nebular-baked alike.
    """
    for short, entry in _KNOWN_SSPS.items():
        if entry.filename == filename:
            return short
    return None


def _sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    """Hex SHA-256 of a file, read in chunks so a large grid is never held whole."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _verified_marker(path: Path) -> Path:
    """The marker beside ``path`` that records a completed SHA-256 check."""
    return path.with_name(path.name + ".sha256-verified")


def _marker_text(path: Path, sha256: str) -> str:
    """Marker contents: the digest with the file's size and modification time [ns]."""
    st = path.stat()
    return f"{sha256} {st.st_size} {st.st_mtime_ns}\n"


def _write_verified_marker(path: Path, sha256: str) -> None:
    """Record that ``path`` matched ``sha256``, so a later cache hit need not hash it again."""
    try:
        _verified_marker(path).write_text(_marker_text(path, sha256), encoding="utf-8")
    except OSError:
        # A read-only data directory keeps no marker: each cache hit then hashes the file,
        # which is slower but checks the same thing.
        return


def _verify_cached(path: Path, *, sha256: str | None, nbytes: int | None) -> None:
    """Check a cached file before it is used: its size on every hit, its SHA-256 once.

    The hash is recomputed only when no marker records a successful check for this
    digest at the file's current size and modification time.

    Raises
    ------
    RuntimeError
        If the size differs from ``nbytes`` or the SHA-256 differs from ``sha256``.
    """
    if nbytes is not None and path.stat().st_size != nbytes:
        raise RuntimeError(
            f"Cached file {path} has {path.stat().st_size} bytes, expected {nbytes}: it is "
            f"truncated or a different file. Re-download with force=True."
        )
    if sha256 is None:
        return
    marker = _verified_marker(path)
    if marker.is_file() and marker.read_text(encoding="utf-8") == _marker_text(path, sha256):
        return
    actual = _sha256_file(path)
    if actual != sha256:
        raise RuntimeError(
            f"Cached file {path} has SHA-256 {actual}, expected {sha256}: it is not the "
            f"published grid. Re-download with force=True."
        )
    _write_verified_marker(path, sha256)


def _ssp_name_required_message(caller: str) -> str:
    """Message for a call that omitted the SSP library name.

    Shared by :func:`download_ssp` and :func:`~tengri.load_ssp`, so the two answer
    an unnamed call with the same grids. tengri names no grid of its own.
    """
    return (
        f"{caller} needs an SSP library name: tengri has no default grid. "
        f"Common names: {', '.join(repr(n) for n in _SSP_NAME_EXAMPLES)}. "
        "A wNE grid has nebular emission baked in at logU = -3; its noNE twin is "
        "starlight only. tengri.list_known_ssps() lists every name."
    )


def _resolve_ssp_filename(name: str) -> str:
    """Map a short SSP identifier or a catalog filename to a catalog filename.

    Accepts either spelling so that one function serves both the curated
    ``list_known_ssps()`` names and a filename read off the live catalog via
    ``tengri.data.list_remote_ssps()``.

    Raises
    ------
    KeyError
        If ``name`` is neither a known identifier nor a ``.h5`` filename. A bare
        unknown word is a typo, not a catalog entry, so it fails loudly rather
        than becoming an HTTP 404 later.
    ValueError
        If ``name`` is a path rather than a bare filename.
    """
    if "/" in name or "\\" in name or name.startswith("."):
        raise ValueError(
            f"download_ssp(name={name!r}): name must be a bare filename or a "
            f"short identifier (see tengri.list_known_ssps()), not a path, so "
            f"it cannot write outside the destination directory."
        )
    if name in _KNOWN_SSPS:
        return _KNOWN_SSPS[name].filename
    if name.endswith(".h5"):
        # A filename the curated table does not carry may still be live in the
        # catalog (tengri.data.list_remote_ssps reads it directly); let the HTTP
        # layer decide rather than refusing something that exists.
        return name
    raise KeyError(
        f"Unknown SSP name: {name!r}. Known names: {list_known_ssps().names()}. "
        f"Pass a bare catalog filename ending in '.h5' to fetch something the "
        f"curated table does not list."
    )


def _fetch_file(
    url: str,
    filepath: Path,
    *,
    exists_label: str,
    done_label: str,
    force: bool,
    progress: bool = True,
    sha256: str | None = None,
    nbytes: int | None = None,
) -> Path:
    """Download ``url`` to ``filepath`` through :func:`~tengri.utils.atomic_io.atomic_path`.

    The bytes go to a temporary file named for the process and thread, so
    parallel fetches of one file never truncate each other. The file appears
    at ``filepath`` only after the download and the optional SHA-256 check
    succeed; any failure, ``KeyboardInterrupt`` included, removes the
    temporary file. An ``OSError`` that is not a network error, such as a
    full disk, propagates with its own message.

    Raises
    ------
    RuntimeError
        If the HTTP download fails, the size differs from ``nbytes`` or the response's
        ``Content-Length``, or the SHA-256 differs from ``sha256``.
    """
    from tengri._display import _display

    if filepath.exists() and filepath.stat().st_size > 0 and not force:
        _verify_cached(filepath, sha256=sha256, nbytes=nbytes)
        _display(f"{exists_label} already exists at {_display_path(filepath)}; skipping download.")
        return filepath

    try:
        with atomic_path(filepath) as tmp:
            _download_file(url, Path(tmp), progress=progress)
            received = Path(tmp).stat().st_size
            if nbytes is not None and received != nbytes:
                raise RuntimeError(
                    f"Size mismatch for {url}: expected {nbytes} bytes, received {received}. "
                    f"The download was discarded; retry, or check the host's SHA256SUMS."
                )
            if sha256 is not None:
                # A wrong or truncated grid would load and predict without error, so the
                # hash gates the rename: a mismatch leaves nothing behind.
                actual = _sha256_file(Path(tmp))
                if actual != sha256:
                    raise RuntimeError(
                        f"SHA-256 mismatch for {url}: expected {sha256}, got {actual}. "
                        f"The download was discarded; retry, or check the host's SHA256SUMS."
                    )
    except (urllib.error.HTTPError, urllib.error.URLError) as e:
        raise RuntimeError(f"Failed to download {url}: {e}") from e

    if sha256 is not None:
        _write_verified_marker(filepath, sha256)
    _display(f"Downloaded {done_label} to {_display_path(filepath)}")
    return filepath


def _fetch_ssp_file(
    entry: _SSPEntry,
    filepath: Path,
    *,
    force: bool,
    progress: bool,
) -> Path:
    """Download an SSP entry from its mirror, then its primary host."""
    base_url = entry.base_url + entry.filename
    cached = filepath.exists() and filepath.stat().st_size > 0 and not force
    # A cached file is verified, not fetched, so its failure is not a source failure.
    if entry.mirror_url is None or cached:
        return _fetch_file(
            base_url,
            filepath,
            exists_label="SSP file",
            done_label="SSP",
            force=force,
            progress=progress,
            sha256=entry.sha256,
            nbytes=entry.nbytes,
        )

    mirror_url = entry.mirror_url + entry.filename
    urls = [mirror_url, base_url]
    errors: list[tuple[str, str]] = []
    last_error: RuntimeError | None = None
    for index, url in enumerate(urls):
        try:
            return _fetch_file(
                url,
                filepath,
                exists_label="SSP file",
                done_label="SSP",
                force=force,
                progress=progress,
                sha256=entry.sha256,
                nbytes=entry.nbytes,
            )
        except RuntimeError as error:
            errors.append((url, str(error)))
            last_error = error
            if index == 0:
                from tengri._display import _display

                _display(
                    f"First SSP source failed; trying {base_url}. Failed source: {url}: {error}"
                )

    details = "; ".join(f"{url}: {error}" for url, error in errors)
    raise RuntimeError(f"Failed to download SSP from every source ({details})") from last_error


def download_ssp(
    name: str | None = None,
    dest: str | os.PathLike | None = None,
    force: bool = False,
    progress: bool = True,
) -> Path:
    """Download a pre-formatted SSP HDF5 file used by tengri's stellar component.

    Parameters
    ----------
    name : str
        Short SSP identifier (see ``list_known_ssps()``) or a bare catalog
        filename ending in ``.h5``. Required: tengri has no default grid, so
        ``None`` raises before anything is fetched.
    dest : path-like, optional
        Target directory. Defaults to :func:`download_dir`, ``$TENGRI_DATA_DIR``
        if set, else ``data/`` relative to the working directory. Either way it
        is a directory :func:`data_dirs` searches, so the loaders find the file
        afterwards.
    force : bool, optional
        Re-download even if the file already exists. Default ``False``.
    progress : bool, optional
        Print download progress. Default ``True``; pass ``False`` for clean log
        output.

    Returns
    -------
    pathlib.Path
        Path to the downloaded file.

    Raises
    ------
    ParameterError
        If ``name`` is ``None``. The message names a few grids and points to
        ``list_known_ssps()``.
    KeyError
        If ``name`` is neither in ``list_known_ssps()`` nor a ``.h5`` filename.
    RuntimeError
        If the HTTP download fails (network error or non-200 status).

    Examples
    --------
    >>> import tengri
    >>> tengri.download_ssp("mist_c3k_hr_chabrier_wNE")  # → data/  # doctest: +SKIP
    >>> tengri.download_ssp("bc03_pdva_stelib_chabrier", dest="/scratch/ssp")  # doctest: +SKIP
    """
    if name is None:
        from tengri.config.exceptions import ParameterError

        raise ParameterError(_ssp_name_required_message("download_ssp()"))

    # Resolve target directory
    if dest is None:
        dest = download_dir()
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)

    short = name if name in _KNOWN_SSPS else catalog_short_name(name)
    entry = _KNOWN_SSPS.get(short) if short is not None else None
    filename = entry.filename if entry is not None else _resolve_ssp_filename(name)
    filepath = dest / filename

    if entry is not None:
        return _fetch_ssp_file(entry, filepath, force=force, progress=progress)

    url = SSP_BASE_URL + filename
    return _fetch_file(
        url,
        filepath,
        exists_label="SSP file",
        done_label="SSP",
        force=force,
        progress=progress,
    )


# Pre-converted component templates (HDF5) are served from the repository's
# data/ folder at a fixed commit, so a released version always gets the same
# bytes.
TEMPLATE_BASE_URL = "https://raw.githubusercontent.com/suchethac/tengri/a77e2f66d79002192be8153ada3e48a168dac871/data/"

#: ``filename -> (sha256, bytes)``; a file not listed here is downloaded unchecked.
_TEMPLATE_DIGESTS: dict[str, tuple[str, int]] = {
    "fritz2006_torus_grid.h5": (
        "bd13fffd74b3be310402ca4c8b8d1744b67944abc74d028daabee67e267b09ca",
        29443760,
    ),
}


def download_template(
    filename: str,
    dest: str | os.PathLike | None = None,
    force: bool = False,
) -> Path:
    """Download a pre-converted component-template HDF5 file.

    Mirrors :func:`download_ssp` but for component templates (AGN torus grids,
    dust IR libraries, …) hosted under :data:`TEMPLATE_BASE_URL`. The end-user
    never needs CIGALE installed; the converted ``.h5`` is fetched directly.

    Parameters
    ----------
    filename : str
        Basename of the hosted file, e.g. ``"fritz2006_torus_grid.h5"``.
    dest : path-like, optional
        Target directory. Defaults to ``$TENGRI_DATA_DIR`` if set, else ``data/``
        relative to the current working directory.
    force : bool, optional
        Re-download even if the file already exists. Default ``False``.

    Returns
    -------
    pathlib.Path
        Path to the downloaded file.

    Raises
    ------
    RuntimeError
        If the HTTP download fails (network error or non-200 status), or if the
        SHA-256 checksum or file size does not match the expected value.
    """
    if dest is None:
        dest = download_dir()
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)

    sha256, nbytes = _TEMPLATE_DIGESTS.get(filename, (None, None))
    return _fetch_file(
        TEMPLATE_BASE_URL + filename,
        dest / filename,
        exists_label="Template",
        done_label="template",
        force=force,
        sha256=sha256,
        nbytes=nbytes,
    )


def require_remote_url(url: str) -> str:
    """Return ``url`` if it is an ordinary remote URL, else raise.

    ``urllib.request.urlopen`` accepts ``file://``, and on most builds
    ``ftp://`` and other handlers too. A download helper that forwards an
    unchecked string therefore doubles as a local-file reader: a config or
    catalog entry naming ``file:///etc/passwd`` gets opened and written to
    the destination path as though it had been fetched.

    Every URL tengri fetches is an https one from the public data mirror, so
    the restriction costs nothing and closes the confusion (bandit B310).

    Parameters
    ----------
    url : str
        URL about to be passed to :func:`urllib.request.urlopen`.

    Returns
    -------
    str
        The same URL, unchanged.

    Raises
    ------
    ValueError
        If the scheme is anything other than ``http`` or ``https``.
    """
    scheme = urllib.parse.urlparse(url).scheme.lower()
    if scheme not in ("http", "https"):
        raise ValueError(
            f"refusing to fetch {url!r}: only http and https URLs are "
            f"downloaded, got scheme {scheme!r}. Pass a local path directly "
            f"instead of a file:// URL."
        )
    return url


def _download_file(url: str, dest: Path, chunk_size: int = 8192, progress: bool = True) -> None:
    """Download a file from a URL to a destination path with simple progress.

    Parameters
    ----------
    url : str
        URL to download from.
    dest : Path
        Destination file path (callers pass the temporary path from ``atomic_path``).
    chunk_size : int, optional
        Size of each download chunk in bytes. Default 8192.
    progress : bool, optional
        Show a progress bar when ``tqdm`` is installed. Default ``True``;
        ``False`` downloads silently.

    Raises
    ------
    urllib.error.HTTPError
        If the HTTP response status is not 200.
    urllib.error.URLError
        If the network request fails.
    """
    # Try to use tqdm for progress bar if available, otherwise silent
    try:
        import tqdm

        use_progress = progress
    except ImportError:
        use_progress = False

    require_remote_url(url)

    # Perform HEAD request to get total size
    try:
        head_request = urllib.request.Request(url, method="HEAD")
        # B310: scheme restricted to http/https by require_remote_url above.
        with urllib.request.urlopen(head_request, timeout=10) as response:  # nosec B310
            length = response.headers.get("Content-Length")
            total_size = int(length) if length is not None else None
    except (OSError, ValueError, TypeError):
        # A failed HEAD (OSError, URLError and HTTPError included) or a malformed length: the
        # size is unknown, not zero, and the short-read check uses the GET's length if any.
        total_size = None

    # Download with progress
    downloaded = 0
    # B310: scheme restricted to http/https by require_remote_url above.
    with open(dest, "wb") as f, urllib.request.urlopen(url, timeout=30) as response:  # nosec B310
        if response.status != 200:
            raise urllib.error.HTTPError(
                url, response.status, f"HTTP {response.status}", response.headers, None
            )

        length = response.headers.get("Content-Length")
        if length is not None:
            total_size = int(length)
        if use_progress and total_size:
            pbar = tqdm.tqdm(total=total_size, unit="B", unit_scale=True)
            while True:
                chunk = response.read(chunk_size)
                if not chunk:
                    pbar.close()
                    break
                f.write(chunk)
                downloaded += len(chunk)
                pbar.update(len(chunk))
        else:
            # Silent download with simple progress messages
            while True:
                chunk = response.read(chunk_size)
                if not chunk:
                    break
                f.write(chunk)
                downloaded += len(chunk)
                if downloaded % (1024 * 1024) == 0:  # Log every 1 MB
                    from tengri._display import _display

                    _display(f"Downloaded {downloaded / (1024 * 1024):.1f} MB...")

    if total_size is not None and downloaded != total_size:
        raise RuntimeError(
            f"Short read from {url}: the server announced {total_size} bytes and sent "
            f"{downloaded}. Retry the download."
        )

# SPDX-License-Identifier: BSD-3-Clause
"""Load default model configuration from defaults.toml.

Two layers, merged key by key (the user value wins):

1. ``<package root>/defaults.toml``: package defaults shipped with tengri
2. ``~/.tengri/defaults.toml``: optional user override

A user file need only name the keys it changes; every other packaged value
still applies. Nested tables merge recursively.

Usage
-----
::

    from tengri.parameters.defaults import get_from_config_defaults

    # High-level API defaults (the [from_config] section)
    fc = get_from_config_defaults()
    sfh_type = fc["sfh"]  # "dense_basis" unless overridden
"""

from __future__ import annotations

import tomllib
import warnings
from pathlib import Path
from typing import Any

# ── Sentinel ─────────────────────────────────────────────────────────────────


class _UnsetType:
    """Singleton sentinel distinguishing 'not provided' from any real value."""

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __repr__(self) -> str:
        return "<UNSET>"


UNSET = _UnsetType()
"""Sentinel for 'caller did not supply this argument'.

Use as a default in function signatures where ``None`` is a valid user value
and you still need to detect "not provided"::

    def foo(x=UNSET):
        if x is UNSET:
            x = get_from_config_defaults()["x"]
"""

# ── Paths ─────────────────────────────────────────────────────────────────────

_PACKAGE_DEFAULTS: Path = Path(__file__).parent.parent / "defaults.toml"
_USER_DEFAULTS: Path = Path.home() / ".tengri" / "defaults.toml"

# Fields whose empty-string TOML value should become Python None
_NULLABLE: dict[str, tuple[str, ...]] = {
    "from_config": ("nebular", "agn"),
    "dust": ("law_diff", "emission"),
}

# Used only when tomllib cannot be imported or the packaged TOML cannot be
# read. Must equal the packaged ``[from_config]`` values;
# ``tests/contract/test_silent_fallbacks_surfaced.py`` pins that agreement.
_FALLBACK_FROM_CONFIG: dict[str, Any] = {
    "sfh": "dense_basis",
    "dust_attenuation_law": "charlot_fall",
    "nebular": None,
    "agn": None,
    "redshift": 0.1,
}


# ── Internal helpers ──────────────────────────────────────────────────────────


def _read_toml(path: Path) -> dict[str, Any]:
    """Parse one TOML file into a nested dict."""
    with open(path, "rb") as fh:
        return tomllib.load(fh)


def _active_path() -> Path:
    """Return the user defaults path if it exists, else the packaged path."""
    return _USER_DEFAULTS if _USER_DEFAULTS.exists() else _PACKAGE_DEFAULTS


def _merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    """Return ``base`` with ``over`` applied key by key; nested tables recurse."""
    out = dict(base)
    for key, value in over.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            out[key] = _merge(base[key], value)
        else:
            out[key] = value
    return out


def _resolve_nulls(raw: dict[str, Any]) -> dict[str, Any]:
    """Convert "" sentinel values to None in known optional string fields."""
    for section, keys in _NULLABLE.items():
        if section in raw:
            for key in keys:
                if key in raw[section] and raw[section][key] == "":
                    raw[section][key] = None
    return raw


# ── Public API ────────────────────────────────────────────────────────────────


def load_defaults() -> dict[str, Any]:
    """Load the active defaults.toml as a nested dict.

    The packaged file is read first and the user file (if any) is merged over
    it, so a user file with only some keys keeps the other packaged values.

    Resolves ``""`` sentinel values to ``None`` for optional string fields
    (e.g. ``dust.emission``, ``from_config.nebular``).

    Returns
    -------
    dict
        Nested dict matching the TOML section structure.

    Raises
    ------
    ImportError
        If neither ``tomllib`` (stdlib, Python ≥ 3.11) nor ``tomli`` is
        available.
    FileNotFoundError
        If the package defaults file is missing (should never happen in a
        correctly installed package).
    """
    if tomllib is None:
        raise ImportError(
            "TOML parsing is unavailable.  Install tomli for Python < 3.11:\n    pip install tomli"
        )

    raw: dict[str, Any] = _read_toml(_PACKAGE_DEFAULTS)
    if _USER_DEFAULTS.exists():
        try:
            raw = _merge(raw, _read_toml(_USER_DEFAULTS))
        except (OSError, tomllib.TOMLDecodeError) as exc:
            warnings.warn(
                f"Ignoring unreadable user defaults file {_USER_DEFAULTS}: {exc}. "
                f"Using the packaged defaults at {_PACKAGE_DEFAULTS} instead.",
                UserWarning,
                stacklevel=2,
            )

    return _resolve_nulls(raw)


def get_from_config_defaults() -> dict[str, Any]:
    """Return the ``[from_config]`` section with safe hardcoded fallbacks.

    Never raises. A malformed user file falls back to the packaged defaults
    (see :func:`load_defaults`). If the packaged file itself cannot be read,
    a ``UserWarning`` is emitted and the hardcoded copy is returned.

    Returns
    -------
    dict with keys: sfh, dust_attenuation_law, nebular, agn, redshift
    """
    try:
        data = load_defaults()
    except ImportError:
        return dict(_FALLBACK_FROM_CONFIG)
    except (OSError, tomllib.TOMLDecodeError) as exc:  # type: ignore[attr-defined]
        warnings.warn(
            f"Packaged defaults.toml is unreadable ({exc}); using the hardcoded "
            "[from_config] fallback.",
            UserWarning,
            stacklevel=2,
        )
        return dict(_FALLBACK_FROM_CONFIG)
    return dict(data.get("from_config", _FALLBACK_FROM_CONFIG))


def get_inference_defaults(method: str | None = None) -> dict[str, Any]:
    """Return inference defaults from the ``[inference]`` section.

    Parameters
    ----------
    method : str or None
        If given, return only the sub-section for that method (e.g. ``"vi"``,
        ``"mcmc_raytrace"``).  If None, return the full ``[inference]`` dict.

    Returns
    -------
    dict
        Empty dict if the section or method is absent.
    """
    try:
        data = load_defaults()
    except (ImportError, FileNotFoundError, OSError, tomllib.TOMLDecodeError):  # type: ignore[attr-defined]
        # ImportError: tomllib unavailable
        # FileNotFoundError: defaults.toml missing
        # OSError: permission denied or other I/O failure
        # TOMLDecodeError: malformed TOML syntax
        return {}
    section = data.get("inference", {})
    if method is None:
        return section
    return section.get(method, {})


def get_mcmc_auto_d() -> int:
    """Return ``[inference] mcmc_auto_d``, the auto-method dimensionality threshold.

    This is the single source for the D cut between NUTS and the high-D
    sampler used by ``method="auto"`` and ``method="mcmc"``. It is read
    strictly from the active defaults file (the user override if present, else
    the packaged one). Unlike :func:`get_inference_defaults`, it never
    substitutes a value.

    Returns
    -------
    int
        The configured threshold.

    Raises
    ------
    ConfigError
        If the active defaults file cannot be read, or if ``mcmc_auto_d`` is
        absent or not an integer.
    """
    from tengri.config.exceptions import ConfigError

    path = _active_path()
    try:
        raw = _merge(_read_toml(_PACKAGE_DEFAULTS), _read_toml(path))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ConfigError(
            f"cannot read defaults file {path} to read [inference] mcmc_auto_d "
            f"(the auto-method threshold): {exc}"
        ) from exc
    if "mcmc_auto_d" not in raw.get("inference", {}):
        raise ConfigError(f"[inference] mcmc_auto_d is missing from defaults file {path}")
    value = raw["inference"]["mcmc_auto_d"]
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"[inference] mcmc_auto_d in {path} must be an integer, got {value!r}")
    return value

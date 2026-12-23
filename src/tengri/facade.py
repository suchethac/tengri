# SPDX-License-Identifier: BSD-3-Clause
"""Environment health check, and the removed ``Galaxy`` facade (#3547 D2).

``tengri.Galaxy`` bundled a model, an observation and a fitter behind one object. It duplicated
:class:`tengri.ForwardModel` (one way to fit, one result type), so it was deleted before v0.1.0
with no alias bridge: constructing it, or calling its two former constructors, raises with the
migration below (any other attribute is an ordinary ``AttributeError``).
"""

from __future__ import annotations

import os
import platform
import sys

import jax

from tengri._display import _display
from tengri._logo import logo_str

_GALAXY_REMOVED = (
    "tengri.Galaxy was removed (#3547 D2): there is one way to fit, ForwardModel.fit. Migrate:\n"
    "    forward = tengri.ForwardModel.build(sed=SEDModel.build(**recipe), "
    "observation=observation)\n"
    "    result = forward.fit(flux, noise, method='map')   # result is a Posterior\n"
    "    result.summary(); result.plot()   # were Galaxy.explain() and Galaxy.plot()\n"
    "See docs/model_configuration.md for building the model."
)


class Galaxy:
    """Removed: use :meth:`tengri.ForwardModel.fit` (#3547 D2); every entry point raises.

    A plain class: constructing it, or calling the two former constructors ``from_arrays`` and
    ``from_observation``, raises with the migration. Any other attribute is an ordinary
    ``AttributeError``, so introspection (``inspect``, autodoc, pickle) is unaffected.
    """

    def __init__(self, *args, **kwargs):
        _raise_removed()

    @classmethod
    def from_arrays(cls, *args, **kwargs):
        """Removed (#3547 D2); always raises ``ConfigError``."""
        _raise_removed()

    @classmethod
    def from_observation(cls, *args, **kwargs):
        """Removed (#3547 D2); always raises ``ConfigError``."""
        _raise_removed()


def _raise_removed():
    from tengri.config.exceptions import ConfigError

    raise ConfigError(_GALAXY_REMOVED)


def doctor() -> str:
    """Run an environment health check and return a human-readable report.

    Checks:

    - JAX version and backend
    - 64-bit (x64) enabled
    - XLA compilation cache directory
    - tengri version
    - SSP data discoverability
    - Python version
    - Platform

    All checks are non-fatal; failures are reported as "WARNING: ..." rather
    than raising.

    Returns
    -------
    str
        Health check report (also printed).
    """
    lines = []

    # Logo (respects TENGRI_NO_LOGO env var)
    logo_output = logo_str(compact=False)
    if logo_output:
        lines.append(logo_output)
        lines.append("")

    # Header
    lines.append("=" * 60)
    lines.append("tengri Environment Health Check")
    lines.append("=" * 60)
    lines.append("")

    # Python version
    py_version = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    lines.append(f"Python: {py_version}")

    # Platform
    lines.append(f"Platform: {platform.system()} {platform.release()}")

    # tengri version
    try:
        import tengri

        lines.append(f"tengri: {tengri.__version__}")
    except (ImportError, AttributeError) as e:
        lines.append(f"WARNING: Could not determine tengri version: {e}")

    lines.append("")

    # JAX version and backend
    try:
        lines.append(f"JAX: {jax.__version__}")
        backend = jax.default_backend()
        lines.append(f"JAX backend: {backend}")
    except Exception as e:
        lines.append(f"WARNING: Could not determine JAX backend: {e}")

    # x64 enabled
    try:
        x64_enabled = jax.config.jax_enable_x64
        status = "OK" if x64_enabled else "DISABLED"
        lines.append(f"JAX x64 (float64): {status}")
        if not x64_enabled:
            lines.append("  → Required for cosmological distance calculations at z>0.01")
    except Exception as e:
        lines.append(f"WARNING: Could not check x64: {e}")

    # XLA cache directory
    try:
        cache_dir = jax.config.jax_compilation_cache_dir
        if cache_dir:
            if os.path.isdir(cache_dir):
                writable = os.access(cache_dir, os.W_OK)
                status = "writable" if writable else "READ-ONLY"
                lines.append(f"XLA cache: {cache_dir} ({status})")

                # Directory permissions are not the same question as "can JAX
                # write to this cache". One entry missing its -atime companion
                # makes every put() raise, while reads keep working -- so the
                # cache serves hits and silently refuses to grow, and os.access
                # reports "writable" throughout (#1661).
                from tengri.utils.jax_cache import orphaned_entries

                orphans = orphaned_entries(cache_dir)
                if orphans:
                    lines.append(
                        f"WARNING: {len(orphans)} cache entr"
                        f"{'y is' if len(orphans) == 1 else 'ies are'} missing an "
                        f"-atime marker; ALL cache writes are failing"
                    )
                    lines.append(
                        "  → import tengri repairs this at startup; to fix now: "
                        "tengri.utils.jax_cache.repair_orphaned_atimes()"
                    )
            else:
                lines.append(f"WARNING: XLA cache dir does not exist: {cache_dir}")
        else:
            lines.append("XLA cache: not configured")
    except Exception as e:
        lines.append(f"WARNING: Could not check XLA cache: {e}")

    lines.append("")

    # SSP data availability. Search exactly where the loaders search
    # (data_dirs), and glob what download_ssp actually writes: the old
    # "ssp_*.h5" pattern could not match "fsps_prsc_miles_chabrier.h5", so
    # doctor reported "no SSP data" for a correctly populated install.
    lines.append("SSP Data:")
    from tengri._data_setup import TENGRI_DATA_ENV, find_ssp_files

    found = find_ssp_files()
    if found:
        lines.append(f"  ✓ Found: {found[0]}")
        if len(found) > 1:
            lines.append(f"    ({len(found)} SSP grids visible)")
        from tengri.components.stellar.sps.mass_remaining_tables import describe_source

        lines.append("  Surviving-mass source per grid:")
        for path in found:
            lines.append(f"    {path.name}: {describe_source(path.stem)}")

    if not found:
        lines.append("  WARNING: No SSP data found in common locations.")
        lines.append("    Run tengri.download_ssp() to fetch the default grid")
        lines.append("    (tengri.list_known_ssps() shows alternatives), or point")
        lines.append(f"    ${TENGRI_DATA_ENV} at an existing SSP directory.")

    lines.append("")

    # Summary
    lines.append("=" * 60)
    lines.append("For issues, see: https://github.com/suchethac/tengri")
    lines.append("=" * 60)

    report = "\n".join(lines)
    _display(report)
    return report

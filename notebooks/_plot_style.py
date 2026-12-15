"""Notebook-specific plotting setup and convenience shim.

This module re-exports the public plotting API from tengri.analysis.plotting
and provides notebook-specific matplotlib configuration overrides.

The primary API lives in :mod:`tengri.analysis.plotting` — this file is just
a convenience shim for notebook workflows that keeps the namespace familiar.

Usage in notebooks:
    from _plot_style import setup_style, plot_sfh, COLORS
    setup_style()  # call once at start of notebook
"""

import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"  # suppress XLA/PjRt C++ INFO+WARNING logs

from tengri.analysis.plotting import (
    COLORS,
    CONVERGENCE_THRESHOLDS,
    GALAXY_ANNOTATIONS,
    REFERENCE_STYLE,
    SAMPLER_STYLE,
    SDSS_BAND_COLORS,
    SDSS_BAND_NAMES,
    SDSS_BANDS,
    SDSS_WAVE_EFF,
    SED_XLABEL,
    SED_XLIM,
    SED_XSCALE,
    SED_YLABEL,
    SFH_XLABEL,
    SFH_YLABEL,
    SPECTRAL_FEATURES,
    SWEEP_CMAPS,
    add_sfh_inset,
    compare_filter_sets,
    convergence_check,
    convergence_table,
    diagnostics_table,
    mock_plot,
    parameter_gallery,
    plot_autocorrelation,
    plot_corner_comparison,
    plot_filter_coverage,
    plot_filter_curves,
    plot_sed_fit,
    plot_sfh,
    plot_sfh_comparison,
    plot_spectrum_fit,
    posterior_plot_sed,
    posterior_plot_sfh,
    safe_corner,
    setup_style as _setup_style_base,
    sfh_sed_comparison,
    sweep_parameter,
)

# Re-export all symbols
__all__ = [
    "COLORS",
    "CONVERGENCE_THRESHOLDS",
    "GALAXY_ANNOTATIONS",
    "REFERENCE_STYLE",
    "SAMPLER_STYLE",
    "SDSS_BANDS",
    "SDSS_BAND_COLORS",
    "SDSS_BAND_NAMES",
    "SDSS_WAVE_EFF",
    "SED_XLABEL",
    "SED_XLIM",
    "SED_XSCALE",
    "SED_YLABEL",
    "SFH_XLABEL",
    "SFH_YLABEL",
    "SPECTRAL_FEATURES",
    "SWEEP_CMAPS",
    "add_sfh_inset",
    "compare_filter_sets",
    "convergence_check",
    "convergence_table",
    "diagnostics_table",
    "mock_plot",
    "parameter_gallery",
    "plot_autocorrelation",
    "plot_corner_comparison",
    "plot_filter_coverage",
    "plot_filter_curves",
    "plot_sed_fit",
    "plot_sfh",
    "plot_sfh_comparison",
    "plot_spectrum_fit",
    "posterior_plot_sed",
    "posterior_plot_sfh",
    "safe_corner",
    "setup_style",
    "sfh_sed_comparison",
    "sweep_parameter",
    "C_POST",
    "C_TRUTH",
    "C_DATA",
    "COMPONENT_COLORS",
    "FIG_W_SINGLE",
    "FIG_W_WIDE",
    "readable_log",
    "machine_label",
]


def setup_style():
    """Configure matplotlib for publication-quality astronomy figures.

    This is a convenience wrapper around :func:`tengri.analysis.plotting.setup_style`
    with optional notebook-specific overrides.

    Call once at the start of a notebook::

        from _plot_style import setup_style

        setup_style()

    See Also
    --------
    tengri.analysis.plotting.setup_style : The underlying function from the package.
    """
    import matplotlib.pyplot as plt

    # Apply base style from the package
    _setup_style_base()

    # Optional: notebook-specific overrides (e.g., larger DPI for screen previews)
    # For now, just use package defaults


# House palette shared by every spine notebook: one color per meaning.
C_POST = "#3a76d9"  # posterior draws, bands and medians
C_TRUTH = "0.15"  # injected truth and reference relations
C_DATA = "#c3372a"  # observed or mock data points
COMPONENT_COLORS = {
    "stellar": "#4f6d8a",
    "nebular": "#2a9d8f",
    "dust_emission": "#d17a22",
    "agn": "#8e44ad",
    "radio": "#5a9e3a",
    "xray": "#7f7f7f",
    "total": "0.1",
}

# Figure widths [inch]: one-panel figures and multi-panel rows.
FIG_W_SINGLE = 7.2
FIG_W_WIDE = 11.0


def readable_log(ax, axis="y"):
    """Label every major tick of a log axis with a plain number (1, 2, 5 per decade)."""
    from matplotlib.ticker import LogLocator, NullFormatter, ScalarFormatter

    target = ax.yaxis if axis == "y" else ax.xaxis
    target.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    fmt = ScalarFormatter()
    fmt.set_scientific(False)
    target.set_major_formatter(fmt)
    target.set_minor_formatter(NullFormatter())


def machine_label():
    """CPU model, logical core count and JAX backend, for figure captions."""
    import platform

    import jax

    cpu = platform.processor() or platform.machine()
    if os.path.exists("/proc/cpuinfo"):
        with open("/proc/cpuinfo") as fh:
            cpu = next((ln.split(":", 1)[1].strip() for ln in fh if ln.startswith("model name")), cpu)
    return f"{cpu}, {os.cpu_count()} logical cores, JAX {jax.devices()[0].platform.upper()}"

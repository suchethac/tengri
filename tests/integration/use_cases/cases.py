# SPDX-License-Identifier: BSD-3-Clause
"""The use-case table: one row per use case. Budgets come from each row's baseline."""

from __future__ import annotations

from dataclasses import dataclass, field

#: Marks a free parameter inside ``overrides``; the child swaps in the tengri sentinel FREE.
FREE = "FREE"

PROVENANCE = (
    "baselined 2026-12-10 on tengri origin/main 4946e158a (includes #3715 and #3718, the "
    "importance batch fix), jax 0.11.1, Apple M4 Pro, 14 cores, shared and loaded. "
    "photoz_hst_irac not baselined: killed by the machine memory guard twice at 6.2 to 6.7 GB"
)

SDSS = ("sdss_u", "sdss_g", "sdss_r", "sdss_i", "sdss_z")
UV_TO_MIR = (
    "galex_fuv",
    "galex_nuv",
    *SDSS,
    "2mass_j",
    "2mass_h",
    "2mass_ks",
    "wise_w1",
    "wise_w2",
)
JWST_NIRCAM = ("jwst_f090w", "jwst_f150w", "jwst_f200w", "jwst_f277w", "jwst_f356w", "jwst_f444w")


@dataclass(frozen=True)
class Baseline:
    """Measured values of one row; ceilings and floors are derived from them in ``check_fit``."""

    cpu_seconds: float
    peak_rss_gb: float
    map_iters: int


@dataclass(frozen=True)
class Spectrum:
    """Rest-frame wavelength range [Angstrom], resolving power, SNR per pixel, pixel count."""

    rest_min: float
    rest_max: float
    resolving_power: float
    snr: float
    n_pixels: int = 500


@dataclass(frozen=True)
class UseCase:
    """One use case. ``redshift`` is a float (fixed) or ``"free"``; ``true_redshift`` is truth."""

    name: str
    recipe: str
    bands: tuple[str, ...]
    redshift: float | str
    true_redshift: float | None = None
    overrides: dict = field(default_factory=dict)
    spectrum: Spectrum | None = None
    approx: str | None = "auto"
    seeds: tuple[int, ...] = (0,)
    posterior: str = "laplace"
    baseline: Baseline | None = None
    require_engaged: tuple[str, ...] = ()
    fit_xfail_issue: int | None = None
    posterior_xfail_issue: int | None = None
    extra: tuple[str, ...] = ()


CASES = (
    UseCase(
        "quickstart_sdss",
        "star_forming_photometry",
        SDSS,
        0.05,
        posterior="mcmc_hmc",
        baseline=Baseline(cpu_seconds=685.1, peak_rss_gb=3.31, map_iters=37),
        posterior_xfail_issue=3714,
    ),
    UseCase(
        "uv_to_mir",
        "star_forming_photometry",
        UV_TO_MIR,
        0.05,
        seeds=(0, 1, 2),
        baseline=Baseline(cpu_seconds=3339.7, peak_rss_gb=3.56, map_iters=76),
        fit_xfail_issue=3720,
        posterior_xfail_issue=3719,
    ),
    UseCase(
        "quiescent",
        "quiescent_z0",
        SDSS,
        0.05,
        baseline=Baseline(cpu_seconds=377.5, peak_rss_gb=2.38, map_iters=34),
        posterior_xfail_issue=3719,
    ),
    UseCase(
        "high_z_nircam",
        "high_z",
        JWST_NIRCAM,
        7.0,
        baseline=Baseline(cpu_seconds=82.9, peak_rss_gb=1.89, map_iters=31),
    ),
)

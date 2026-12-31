# SPDX-License-Identifier: BSD-3-Clause
"""The use-case table: one row per use case. Budgets come from each row's baseline."""

from __future__ import annotations

from dataclasses import dataclass, field

#: Marks a free parameter inside ``overrides``; the child swaps in the tengri sentinel FREE.
FREE = "FREE"

PROVENANCE = (
    "baselined 2026-12-10 on tengri origin/main 4946e158a (includes #3715 and #3718, the "
    "importance batch fix); quickstart_sdss re-baselined on origin/main 77cb5d5fb (includes "
    "#3745 mcmc_hmc defaults, which fix #3714), jax 0.11.1, Apple M4 Pro, 14 cores, shared and "
    "loaded. "
    "Identical runs varied by up to 1.6x in peak RSS on this machine; baselines are the maximum "
    "of the measured runs. "
    "cpu_seconds of quickstart_sdss and nonparametric_continuity are the larger of two GitHub "
    "Linux runner measurements on origin/main 027b0e4ec (runs 50792249593 and 51042848462: "
    "476/490 and 353/352 s). "
    "cpu_seconds of metallicity_history is the largest of three (runs 52299181508, 52517640189 "
    "and 52960810555: 1970, 1900 and 2200 s), on the exact nebular path (#4417, #4580). "
    "photoz_hst_irac not baselined: child killed by the machine memory guard at 6.2-6.7 GB on "
    "main 4946e158a (free-redshift model)."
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
    ssp: str | None = None
    truth: dict[str, float] | None = None
    max_edge_fraction: float | None = None


CASES = (
    UseCase(
        "quickstart_sdss",
        "star_forming_photometry",
        SDSS,
        0.05,
        posterior="mcmc_hmc",
        baseline=Baseline(cpu_seconds=490.0, peak_rss_gb=3.73, map_iters=37),
    ),
    UseCase(
        "uv_to_mir",
        "star_forming_photometry",
        UV_TO_MIR,
        0.05,
        seeds=(0, 1),
        baseline=Baseline(cpu_seconds=716.3, peak_rss_gb=4.41, map_iters=79),
        posterior_xfail_issue=3719,
    ),
    UseCase(
        "hmc_multiband",
        "star_forming_photometry",
        UV_TO_MIR,
        0.05,
        posterior="mcmc_hmc",
        posterior_xfail_issue=4164,
    ),
    UseCase(
        "quiescent",
        "quiescent_z0",
        SDSS,
        0.05,
        baseline=Baseline(cpu_seconds=607.0, peak_rss_gb=3.83, map_iters=34),
        posterior_xfail_issue=3719,
    ),
    UseCase(
        "high_z_nircam",
        "high_z",
        JWST_NIRCAM,
        7.0,
        baseline=Baseline(cpu_seconds=108.4, peak_rss_gb=2.43, map_iters=31),
        posterior_xfail_issue=3719,
    ),
    UseCase(
        "nonparametric_continuity",
        "star_forming_photometry",
        UV_TO_MIR,
        0.1,
        overrides={"sfh": {"type": "continuity", "all_params": FREE}},
        baseline=Baseline(cpu_seconds=353.0, peak_rss_gb=4.60, map_iters=122),
        posterior_xfail_issue=3719,
    ),
    UseCase(
        "spectrum_optical",
        "nb06_spectrum",
        (),
        0.1,
        spectrum=Spectrum(
            rest_min=3600.0, rest_max=7000.0, resolving_power=2000.0, snr=20.0, n_pixels=500
        ),
        ssp="prsc_miles_chabrier_wNE",
        baseline=Baseline(cpu_seconds=184.0, peak_rss_gb=4.76, map_iters=48),
        posterior_xfail_issue=3719,
    ),
    UseCase(
        "joint_fast",
        "nb07_joint",
        (*SDSS, "2mass_j", "2mass_h", "2mass_ks"),
        0.05,
        spectrum=Spectrum(
            rest_min=3800.0 / 1.05,
            rest_max=9200.0 / 1.05,
            resolving_power=2000.0,
            snr=30.0,
            n_pixels=260,
        ),
        extra=("fast_vs_exact",),
        require_engaged=("dust_band_response",),
        ssp="prsc_miles_chabrier_wNE",
        baseline=Baseline(cpu_seconds=275.5, peak_rss_gb=4.90, map_iters=47),
        posterior_xfail_issue=3719,
    ),
    UseCase(
        "nebular_lines",
        "star_forming_photometry",
        SDSS,
        0.1,
        overrides={"neb": {"type": "cloudy", "logZ_gas": FREE, "logU": FREE}},
        extra=("balmer_ratio",),
        # CPU re-measured on the corrected CLOUDY grid (#3368): 2860 s on a GitHub runner, the
        # slow tier of scheduled run 50275736275; RSS and iterations stay within their old bars.
        baseline=Baseline(cpu_seconds=2860.0, peak_rss_gb=7.93, map_iters=56),
        posterior_xfail_issue=3719,
    ),
    UseCase(
        "metallicity_history",
        "met_ramp",
        UV_TO_MIR,
        0.1,
        extra=("inert:met_",),
        baseline=Baseline(cpu_seconds=2200.0, peak_rss_gb=3.90, map_iters=55),
        posterior_xfail_issue=3719,
    ),
    UseCase(
        "radio_star_forming",
        "radio_sf",
        (*SDSS, "herschel_100", "herschel_250", "vla_l_1p4ghz", "vla_s_3ghz"),
        0.1,
        extra=("inert:radio_", "radio_tau_1p4ghz"),
        baseline=Baseline(cpu_seconds=1382.7, peak_rss_gb=4.86, map_iters=93),
        posterior_xfail_issue=3719,
    ),
    UseCase(
        "xray_star_forming",
        "xray_sf",
        (*SDSS, "xray_soft", "xray_hard"),
        0.1,
        extra=("inert:xray_", "xray_sfr_response"),
        baseline=Baseline(cpu_seconds=874.3, peak_rss_gb=2.99, map_iters=98),
        posterior_xfail_issue=3719,
    ),
    UseCase(
        "free_redshift",
        "high_z",
        JWST_NIRCAM,
        "free",
        true_redshift=7.0,
        posterior_xfail_issue=3719,
    ),
)

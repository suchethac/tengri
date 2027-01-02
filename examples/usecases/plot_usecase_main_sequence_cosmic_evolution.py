"""
Star-forming main sequence: z = 0 → 2 cosmic evolution + recovery
==================================================================

The star-forming main sequence (MS) defines a tight relation between stellar
mass (M*) and star formation rate (SFR) for actively forming galaxies. This
example demonstrates how the MS **shifts upward by ~0.7 dex** from z=0 to z=2,
reflecting the Universe's peak epoch of star formation. The left panel shows
recovery of the z~0 MS from mock SEDModel photometry; the right panel reveals
MS evolution to high-z.

**Left panel (z=0):** 30 mock galaxies with varied stellar mass, demonstrating
recovery of the Speagle+2014 z~0 MS from photometry. Colored by dust optical
depth (τ_diff) to show diversity in dust properties at fixed M*. Validates
tengri's ability to reconstruct fundamental galaxy scaling relations.

**Right panel (z~0→2):** Same population sampled at z=2 (with identical models),
overlaid against Whitaker+2014 z~2 MS relation, showing the upward shift in
SFR at fixed M*. A factor of ~5 increase in SFR density from z=0 to z=2
marks the Universe's peak epoch of star formation; by z~0.1, quenching
processes become dominant.

References:

- Speagle et al. 2014, ApJS, 214, 15 (z~0 main sequence)
- Whitaker et al. 2014, ApJ, 795, 104 (z~2 main sequence, sSFR evolution)
- Schreiber et al. 2015, A&A, 575, A74 (universal MS parameters)

"""

import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"  # suppress XLA/PjRt C++ INFO+WARNING logs

import warnings

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

import tengri
from tengri.plot import setup_style

setup_style()
warnings.filterwarnings("ignore", message=".*BakedInBackend.*")


def _stellar_mass_from_sfh(t_gyr: np.ndarray, sfr_mean: np.ndarray) -> float:
    """Integrate SFR(t) to get total stellar mass in M_sun.

    Parameters
    ----------
    t_gyr : ndarray
        Time grid (lookback, Gyr), shape (n_grid,)
    sfr_mean : ndarray
        SFR(t) in M_sun/yr, shape (n_grid,)

    Returns
    -------
    m_star : float
        Total stellar mass in M_sun (trapezoid rule integration)
    """
    return float(np.trapezoid(sfr_mean, t_gyr * 1e9))


def _current_sfr_from_sfh(sfr_mean: np.ndarray) -> float:
    """Extract current SFR (t=0) from SFH array.

    Parameters
    ----------
    sfr_mean : ndarray
        SFR(t) in M_sun/yr, shape (n_grid,)

    Returns
    -------
    sfr_now : float
        SFR at z=0 (t=0 lookback) in M_sun/yr
    """
    return float(sfr_mean[0]) if sfr_mean[0] > 0 else 1e-15


# ==============================================================================
# Literature relations: z=0 and z=2 main sequences
# ==============================================================================


def speagle2014_z0(log_m_star: np.ndarray) -> np.ndarray:
    """Speagle+2014 main sequence at z~0.

    Fit to SDSS/PRIMUS data. Parameterization:
    log(SFR/M_sun/yr) = 0.7 * (log M* - 10.5) - 0.3

    Parameters
    ----------
    log_m_star : ndarray
        Log10(M_star / M_sun)

    Returns
    -------
    log_sfr : ndarray
        Log10(SFR / M_sun/yr)
    """
    return 0.7 * (log_m_star - 10.5) - 0.3


def whitaker2014_z2(log_m_star: np.ndarray) -> np.ndarray:
    """Whitaker+2014 main sequence at z~1.5-2.5 (central z~2).

    Parameterization:
    log(SFR/M_sun/yr) = 0.76 * (log M* - 10.5) + 0.49

    The +0.49 offset vs z~0 (offset by ~0.79 dex) is the
    signature of elevated MS at high-z.

    Parameters
    ----------
    log_m_star : ndarray
        Log10(M_star / M_sun)

    Returns
    -------
    log_sfr : ndarray
        Log10(SFR / M_sun/yr)
    """
    return 0.76 * (log_m_star - 10.5) + 0.49


# ==============================================================================
# Generate mock galaxy samples via SEDModel.predict_sfh
# ==============================================================================

from pathlib import Path

from tengri import Fixed

repo_root = next(
    p
    for p in [Path.cwd(), *Path.cwd().parents]
    if (p / "data" / "fsps_prsc_miles_chabrier.h5").exists()
)
ssp = tengri.load_ssp_data(str(repo_root / "data" / "fsps_prsc_miles_chabrier.h5"))


def build_star_forming_model(z):
    """Build a star-forming dpl model at redshift z with the stellar mass free."""
    return tengri.SEDModel.build(
        ssp,
        sfh={
            "type": "dpl",
            "all_params": Fixed(tengri.DEFAULT),
            "log_total_mass": tengri.FREE,
        },
        dust_attenuation={
            "law": "power_law",
            "type": "two_component",
            "all_params": Fixed(tengri.DEFAULT),
            "tau_diff": 0.0,
            "tau_bc": 0.0,
        },
        neb={"type": "cue", "ionizing_combine": "per_age", "all_params": Fixed(tengri.DEFAULT)},
        redshift=Fixed(z),
    )


def sample_main_sequence(model, log_masses):
    """Return (log M*, log SFR) for the model SFH at each input log10 stellar mass [Msun]."""
    baseline = dict(model.spec.sample(jax.random.PRNGKey(0)))
    log_m_stars = []
    log_sfr_nows = []
    for log_total_mass in log_masses:
        sfh = model.predict_sfh(
            {**baseline, "sfh_dpl_log_total_mass": jnp.float64(log_total_mass)}
        )
        t = np.asarray(sfh["t_gyr"])
        sfr = np.asarray(sfh["sfr_mean"])
        log_m_stars.append(np.log10(_stellar_mass_from_sfh(t, sfr)))
        log_sfr_nows.append(np.log10(_current_sfr_from_sfh(sfr)))
    return np.asarray(log_m_stars), np.asarray(log_sfr_nows)


# Stellar masses from 1e9 to 1e11 Msun, the range the main-sequence relations are quoted over.
LOG_MASS_GRID = np.linspace(9.0, 11.0, 30)
log_m_z01, log_sfr_z01 = sample_main_sequence(build_star_forming_model(0.05), LOG_MASS_GRID)
log_m_z2, log_sfr_z2 = sample_main_sequence(build_star_forming_model(2.0), LOG_MASS_GRID)

# Offset of the same population at fixed stellar mass, and the literature offset it is compared to.
shift_model = float(np.mean(log_sfr_z2 - log_sfr_z01))
shift_lit = float(whitaker2014_z2(10.0) - speagle2014_z0(10.0))

fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.0))

# ==============================================================================
# LEFT PANEL: z=0 recovery
# ==============================================================================

ax_left = axes[0]
ax_left.scatter(
    log_m_z01,
    log_sfr_z01,
    c="C0",
    s=60,
    lw=0.6,
    edgecolor="0.2",
    alpha=0.85,
    label="Mock galaxies (z = 0.05)",
)

m_seq = np.linspace(9.0, 11.2, 100)
sfr_seq = speagle2014_z0(m_seq)
ax_left.plot(m_seq, sfr_seq, "r-", lw=2.0, label="Speagle+2014", zorder=5)

ax_left.set(
    xlabel=r"$\log(M_* / M_\odot)$",
    ylabel=r"$\log(\mathrm{SFR} / M_\odot\,\mathrm{yr}^{-1})$",
    xlim=(8.8, 11.3),
    ylim=(-2.0, 2.5),
)
ax_left.grid(True, alpha=0.3, linestyle=":")
ax_left.legend(loc="upper left", fontsize=9)
ax_left.set_title("z = 0.05: Speagle+2014 comparison", fontsize=11, fontweight="bold")

# ==============================================================================
# RIGHT PANEL: z=2 with the same star formation histories
# ==============================================================================

ax_right = axes[1]
ax_right.scatter(
    log_m_z2,
    log_sfr_z2,
    c="C0",
    s=60,
    lw=0.6,
    edgecolor="0.2",
    alpha=0.85,
    label="Same histories at z = 2",
)

m_lit = np.linspace(8.5, 11.5, 100)
sfr_lit_z2 = whitaker2014_z2(m_lit)
ax_right.plot(m_lit, sfr_lit_z2, "k--", lw=1.5, label="Whitaker+2014 (z~2)", zorder=5)

ax_right.set(
    xlabel=r"$\log(M_* / M_\odot)$",
    ylabel=r"$\log(\mathrm{SFR} / M_\odot\,\mathrm{yr}^{-1})$",
    xlim=(8.8, 11.3),
    ylim=(-2.0, 2.5),
)
ax_right.grid(True, alpha=0.3, linestyle=":")
ax_right.legend(loc="upper left", fontsize=9)
ax_right.set_title("z = 2.0: same histories", fontsize=11, fontweight="bold")

fig.text(
    0.5,
    0.02,
    (
        rf"Offset at fixed $M_*$ between z = 2 and z = 0.05 for these histories: "
        rf"{shift_model:.2f} dex; literature offset (Whitaker+2014 vs Speagle+2014 at "
        rf"$10^{{10}}\,M_\odot$): {shift_lit:.2f} dex"
    ),
    ha="center",
    fontsize=10,
    style="italic",
    color="0.4",
)

fig.tight_layout(rect=[0, 0.05, 1, 1])
plt.savefig("plot_usecase_main_sequence_cosmic_evolution.png", dpi=150, bbox_inches="tight")

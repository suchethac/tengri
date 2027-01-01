"""
Balmer break (4000 Å) position in observed-frame filters vs redshift
====================================================================

The 4000 Å break is a step in the stellar continuum of an old-to-intermediate
population, caused by the accumulation of absorption lines (mainly metals and
the Balmer series) in stellar atmospheres. In the rest frame it sits at
4000 Å for all galaxies. In the observed frame it moves to 4000 (1 + z) Å, so
different photometric bands probe the break at different redshifts. This is
the basic principle behind photo-z estimation and the age/dust degeneracies.

A single stellar population, whose star formation peaked 0.8 Gyr before the
observed epoch, is shown at z = 0.5, 1.0, 2.0, 3.0 and 4.0. Its star formation
must stay after the Big Bang, which limits the peak and width at z = 4, where
only 1.5 Gyr of cosmic time remain. Each spectrum is normalized to its
rest-frame 6000 Å continuum. The top panel shows the full spectrum with the
HST and JWST filter responses behind it. The bottom panel zooms to the break
region and marks where it lands in each filter set.

Where the break lands (observed frame, 4000 (1 + z) Å):

- z = 0.5: 6000 Å, between the optical filters and HST/WFC3 F105W
- z = 1.0: 8000 Å, at the red edge of the optical bands
- z = 2.0: 12000 Å, inside HST/WFC3 F105W
- z = 3.0: 16000 Å, inside HST/WFC3 F160W and JWST/NIRCam F150W
- z = 4.0: 20000 Å, inside JWST/NIRCam F200W

Reference: Calzetti et al. 2000 (ApJ, 533, 682) for dust attenuation, and
Bruzual & Charlot 2003 (MNRAS, 344, 1000) for the SSP synthesis.
"""

import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"  # suppress XLA/PjRt C++ INFO+WARNING logs

import warnings

import jax
import matplotlib.pyplot as plt
import numpy as np

import tengri
from tengri import load_filter_set
from tengri.plot import setup_style

setup_style()
warnings.filterwarnings("ignore", message=".*BakedInBackend.*")

# Physical constants
C_AA_PER_S = 2.998e18  # Speed of light in Angstrom/second
BALMER_BREAK_REST = 4000.0  # Angstrom, rest-frame 4000 Å break

# Redshifts to display
REDSHIFTS = [0.5, 1.0, 2.0, 3.0, 4.0]
COLORS = plt.cm.viridis(np.linspace(0.1, 0.9, len(REDSHIFTS)))

# Load filters: HST/WFC3 and JWST/NIRCam covering the break across z
FILTER_NAMES = [
    "hst_f105w",
    "hst_f160w",
    "jwst_f150w",
    "jwst_f200w",
    "jwst_f277w",
    "jwst_f356w",
    "jwst_f444w",
]

waves_raw, trans_raw, curves = load_filter_set(FILTER_NAMES)
REST_NORM_AA = 6000.0  # rest-frame wavelength each spectrum is normalized to

# Build model: 2-Gyr-old stellar population, no dust
ssp = tengri.load_ssp("mist_c3k_hr_chabrier_wNE")

model = tengri.SEDModel.build(
    ssp,
    sfh={
        "type": "tsnorm",
        "all_params": tengri.Fixed(tengri.DEFAULT),
        "peak_lbt_gyr": 0.8,
        "width_gyr": 0.25,
        "log_total_mass": 10.0,
        "skew": 0.0,
        "trunc": 13.0,
    },
    dust_attenuation={
        "law": "power_law",
        "type": "two_component",
        "all_params": tengri.Fixed(tengri.DEFAULT),
        "tau_diff": 0.0,
        "tau_bc": 0.0,
    },
    redshift=tengri.Uniform(0.05, 4.5),
)

# Sample parameters once
p_base = dict(model.spec.sample(jax.random.PRNGKey(0)))

# Observed-frame nu L_nu at each redshift, normalized to the rest-frame 6000 Å continuum.
seds_obs = {}
for z in REDSHIFTS:
    pred = model.predict({**p_base, "redshift": float(z)})
    wave_obs = np.asarray(pred.wave_obs)
    nu_l_nu = C_AA_PER_S / wave_obs * np.asarray(pred.obs_sed())
    i_norm = np.argmin(np.abs(wave_obs - REST_NORM_AA * (1.0 + z)))
    seds_obs[z] = (wave_obs, nu_l_nu / nu_l_nu[i_norm])

# Create two-panel figure
fig, (ax_top, ax_bot) = plt.subplots(
    2, 1, figsize=(8.0, 6.5), gridspec_kw={"height_ratios": [1.2, 1.0]}
)

# ============================================================================
# TOP PANEL: Full spectrum with filter transmissions
# ============================================================================

for z, color in zip(REDSHIFTS, COLORS):
    wave_obs, nu_l_nu_norm = seds_obs[z]
    break_obs_wave = BALMER_BREAK_REST * (1.0 + z)

    ax_top.loglog(wave_obs, nu_l_nu_norm, color=color, lw=2.0, label=f"$z = {z}$", zorder=4)

    # Plot the break location as a vertical dashed line
    ax_top.axvline(break_obs_wave, color=color, ls="--", alpha=0.4, lw=1.2, zorder=2)

# Overlay filter transmissions at low opacity
for curve in curves:
    wave = np.asarray(curve.wave)
    trans = np.asarray(curve.trans)
    ax_top.fill_between(wave, 0, trans, alpha=0.06, color="gray", zorder=1)

ax_top.set(
    xlim=(5000, 5e4),
    ylim=(1e-3, 10),
    xlabel=r"Observed wavelength [$\mathrm{\AA}$]",
    ylabel=r"$\nu L_\nu$ / ($\nu L_\nu$ at 6000 Å rest)",
)
ax_top.legend(frameon=False, fontsize=9, loc="lower right", ncol=2)
ax_top.grid(True, alpha=0.2, which="both")

# ============================================================================
# BOTTOM PANEL: Zoomed to the 4000 Å break region
# ============================================================================

for z, color in zip(REDSHIFTS, COLORS):
    wave_obs, nu_l_nu_norm = seds_obs[z]
    break_obs_wave = BALMER_BREAK_REST * (1.0 + z)

    ax_bot.plot(wave_obs, nu_l_nu_norm, color=color, lw=2.0, zorder=4)

    # Vertical dashed line at the 4000 Å break
    ax_bot.axvline(break_obs_wave, color=color, ls="--", alpha=0.4, lw=1.2, zorder=2)

# Overlay filters with stronger visibility
colors_filter = ["#1f77b4", "#1f77b4", "#ff7f0e", "#ff7f0e", "#2ca02c", "#2ca02c", "#d62728"]
labels_shown = set()
for curve, col in zip(curves, colors_filter):
    wave = np.asarray(curve.wave)
    trans = np.asarray(curve.trans)
    # Normalize transmission to peak height for visibility
    trans_norm = trans / (np.max(trans) + 1e-10)
    instrument, band = curve.name.split("_", 1)
    label = f"{instrument.upper()} {band.upper()}"
    if label not in labels_shown:
        ax_bot.fill_between(wave, 0, trans_norm, alpha=0.15, color=col, label=label, zorder=1)
        labels_shown.add(label)
    else:
        ax_bot.fill_between(wave, 0, trans_norm, alpha=0.15, color=col, zorder=1)

ax_bot.set(
    xlim=(5000, 2.5e4),
    ylim=(0, 1.75),
    xlabel=r"Observed wavelength [$\mathrm{\AA}$]",
    ylabel=r"Normalized flux + filter response",
)
ax_bot.set_xscale("log")
ax_bot.legend(frameon=False, fontsize=7, loc="upper left", ncol=4)
ax_bot.grid(True, alpha=0.2, which="major")

fig.tight_layout()
plt.savefig("plot_balmer_break_redshift_evolution.png", dpi=150, bbox_inches="tight")

"""
Stellar Population Aging: SSP at Solar Metallicity
==================================================

A single stellar population transitions from UV-dominated (young, hot)
to NIR-dominated (old, red) with age. Peak-normalized νL_ν on log-log axes
makes the shift of the light to the red visible across five representative
ages at solar metallicity. The non-nebular library is used, so the
nebular emission lines of young populations do not appear as spikes.

Reference: DSPS SSP grid (Conroy et al. 2009).
"""

import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"  # suppress XLA/PjRt C++ INFO+WARNING logs

import warnings

import matplotlib.pyplot as plt
import numpy as np

import tengri
from tengri.plot import setup_style
from tengri.utils.physics_constants import LOG10_ZSUN

setup_style()
warnings.filterwarnings("ignore", message=".*BakedInBackend.*")

C_AA_PER_S = 2.998e18
ssp = tengri.load_ssp("fsps_prsc_miles_chabrier")
age_gyr = 10 ** np.array(ssp.ssp_lg_age_gyr)
log_z = np.array(ssp.ssp_lgmet)
wave = np.array(ssp.ssp_wave)
flux = np.array(ssp.ssp_flux)

z_solar = np.argmin(np.abs(log_z - LOG10_ZSUN))  # solar metallicity grid point
target_ages = [1e-3, 0.01, 0.1, 1.0, 10.0]
age_idx = [np.argmin(np.abs(age_gyr - t)) for t in target_ages]
labels = ["1 Myr", "10 Myr", "100 Myr", "1 Gyr", "10 Gyr"]
colors = plt.cm.viridis(np.linspace(0.0, 0.85, len(target_ages)))

fig, ax = plt.subplots(figsize=(6.5, 4.2))
for i, label, color in zip(age_idx, labels, colors):
    nu_lnu = C_AA_PER_S / wave * flux[z_solar, i, :]
    safe = np.where(nu_lnu > 0, nu_lnu, np.nan)
    ax.loglog(wave / 1e4, safe / np.nanmax(safe), lw=1.4, color=color, label=label)

ax.set_xlim(0.05, 5.0)
ax.set_ylim(1e-3, 2.0)
ax.set_xlabel(r"Rest-frame wavelength $\lambda$ [$\mu$m]")
ax.set_ylabel(r"$\nu L_\nu$ / $(\nu L_\nu)^{\rm max}$ (peak-normalized)")

ax.legend(fontsize=8, frameon=False, loc="lower right")

fig.tight_layout()
plt.savefig("plot_ssp_age_sweep.png", dpi=150, bbox_inches="tight")

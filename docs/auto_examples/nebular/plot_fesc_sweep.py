"""
Escape fraction reshapes the SED from the Lyman continuum to optical lines
==========================================================================

We sweep the ionizing-photon escape fraction f_esc from 0 to 1.0 at
fixed log U and metallicity. The left panel shows the full rest-frame SED
(800–30000 Å); the right panel zooms on the Lyman continuum (800–1350 Å).
Raising f_esc lets more ionizing photons escape, so the flux shortward of
912 Å rises. The optical continuum and lines change little across the sweep.

References:

- Inoue et al. 2014, MNRAS, 442, 1805 (IGM attenuation)
- Steidel et al. 2018, ApJ, 869, 123 (Lyman continuum observations)
- Li et al. 2025, ApJ, 986, 9 (Cue emulator; arXiv:2405.04598)

"""

import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"  # suppress XLA/PjRt C++ INFO+WARNING logs

import warnings

import jax
import jax.numpy as jnp
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

import tengri
from tengri.plot import setup_style

setup_style()
warnings.filterwarnings("ignore", message=".*BakedInBackend.*")
warnings.filterwarnings("ignore", message=".*deprecated.*")

ssp = tengri.load_ssp("fsps_prsc_miles_chabrier")
model = tengri.SEDModel.build(
    ssp,
    sfh={
        "type": "dpl",
        "all_params": tengri.Fixed(tengri.DEFAULT),
        "alpha": 1.0,
        "beta": 2.5,
        "tau_gyr": 0.3,
        "log_total_mass": 10.0,
    },
    dust_attenuation={
        "law": "power_law",
        "type": "two_component",
        "all_params": tengri.Fixed(tengri.DEFAULT),
        "tau_diff": 0.0,
        "tau_bc": 0.0,
    },
    neb={
        "type": "cue",
        "ionizing_combine": "per_age",
        "all_params": tengri.Fixed(tengri.DEFAULT),
        "fesc": tengri.Uniform(0.0, 1.0),
    },
    redshift=tengri.Fixed(0.05),
)
baseline = dict(model.spec.sample(jax.random.PRNGKey(0)))

fesc_values = np.linspace(0.0, 1.0, 6)
norm = mpl.colors.Normalize(vmin=fesc_values.min(), vmax=fesc_values.max())
cmap = plt.get_cmap("Purples")

# Compute SEDs for all fesc values
seds_by_fesc = {}
for fesc in fesc_values:
    params = {**baseline, "neb_fesc": jnp.float64(fesc)}
    out = model.predict(params)
    wave = np.asarray(model.wavelengths)
    sed = np.asarray(out.rest_sed())
    seds_by_fesc[fesc] = (wave, sed)

# Full SED on the left, Lyman-continuum zoom on the right; both share the colormap.
fig, (ax, ax_lyc) = plt.subplots(
    1, 2, figsize=(11.0, 4.6), gridspec_kw={"width_ratios": [1.7, 1.0], "wspace": 0.28}
)
for fesc in fesc_values:
    wave, sed = seds_by_fesc[fesc]
    nu = 2.998e18 / wave
    nu_l_nu = nu * sed
    ax.loglog(wave, nu_l_nu, color=cmap(norm(fesc)), lw=1.5)

ax.set_xlim(800, 3e4)
ax.set_ylim(1e40, 5e43)
ax.set_xlabel(r"Rest-frame wavelength $\lambda$ [$\mathrm{\AA}$]", fontsize=11)
ax.set_ylabel(r"$\nu L_\nu$  [erg s$^{-1}$]", fontsize=11)

cbar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=[ax, ax_lyc], pad=0.02)
cbar.set_label(r"$f_{\mathrm{esc}}$", fontsize=10)

for fesc in fesc_values:
    wave, sed = seds_by_fesc[fesc]
    mask = (wave >= 800) & (wave <= 1350)
    nu = 2.998e18 / wave[mask]
    ax_lyc.loglog(wave[mask], nu * sed[mask], color=cmap(norm(fesc)), lw=1.4)

ax_lyc.axvline(912, color="0.5", linestyle="--", lw=0.8, label="Lyman limit (912 Å)")
ax_lyc.set_xlim(800, 1350)
ax_lyc.set_xticks([800, 912, 1000, 1200, 1350])
ax_lyc.set_xticklabels(["800", "912", "1000", "1200", "1350"])
ax_lyc.minorticks_off()
ax_lyc.set_ylim(1e41, 2e43)
ax_lyc.set_xlabel(r"Rest-frame wavelength $\lambda$ [$\mathrm{\AA}$]", fontsize=11)
ax_lyc.set_ylabel(r"$\nu L_\nu$  [erg s$^{-1}$]", fontsize=11)
ax_lyc.legend(frameon=False, fontsize=9, loc="lower left")
ax_lyc.grid(True, which="both", alpha=0.2, linestyle=":")

plt.savefig("plot_fesc_sweep.png", dpi=150, bbox_inches="tight")

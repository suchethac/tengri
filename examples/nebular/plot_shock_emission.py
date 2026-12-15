"""
MAPPINGS V shocks: velocity, density, and magnetic field effects
==================================================================
Shock emission (MAPPINGS V models) can mimic AGN on the BPT diagram.
We show how shock velocity, gas density, and magnetic field strength
affect line ratios and diagnostic positions. Four-panel layout shows
velocity and density sequences on BPT, line ratios vs velocity, and
magnetic field strength.
"""

import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"  # suppress XLA/PjRt C++ INFO+WARNING logs

import warnings

import matplotlib.pyplot as plt
import numpy as np

from tengri.nebular import shock_line_ratios
from tengri.plot import setup_style

setup_style()
warnings.filterwarnings("ignore", message=".*deprecated.*")


def _bpt_point(**kwargs):
    """Return (log [NII]/Ha, log [OIII]/Hb) for one shock model."""
    ratios = shock_line_ratios(**kwargs)
    log_oiii_hb = np.log10(ratios["O3_5007A"] / ratios["Hb_4861A"])
    log_nii_ha = np.log10(ratios["NII_6583A"] / ratios["HA_6563A"])
    return log_nii_ha, log_oiii_hb


# Kauffmann+2003 SF/composite line, drawn only where it is defined (x < 0.05)
x_bpt = np.linspace(-1.5, 0.04, 200)
y_bpt_kauff = 0.61 / (x_bpt - 0.05) + 1.3

fig, axes = plt.subplots(2, 2, figsize=(11, 9))


def _style_bpt(ax, title):
    """Shared BPT frame: Kauffmann+2003 line, limits, labels."""
    ax.plot(x_bpt, y_bpt_kauff, "k--", lw=1.5, alpha=0.4, label="Kauffmann+2003 (SF/composite)")
    ax.set_xlabel(r"$\log$ [NII] / H$\alpha$")
    ax.set_ylabel(r"$\log$ [OIII] / H$\beta$")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(-1.5, 0.5)
    ax.set_ylim(-1.2, 1.5)


# Panel 1: shock velocity at fixed density and field
ax = axes[0, 0]
v_shock_range = np.linspace(200, 500, 15)
colors = plt.cm.viridis(np.linspace(0, 1, len(v_shock_range)))
for v_shock, color in zip(v_shock_range, colors):
    x, y = _bpt_point(
        shock_velocity=float(v_shock), shock_log_density=2.0, shock_b_over_sqrt_n=1.0
    )
    ax.scatter(x, y, color=color, s=80, alpha=0.7, edgecolors="k", lw=0.3)
_style_bpt(ax, "BPT: shock velocity (200-500 km/s)")
ax.legend(fontsize=9, frameon=False, loc="lower left")

# Panel 2: gas density at fixed velocity and field
ax = axes[0, 1]
# The MAPPINGS grid covers log10(n / cm^-3) in [-2, 3]; sweep inside it
density_range = np.logspace(0, 3, 12)
colors = plt.cm.plasma(np.linspace(0, 1, len(density_range)))
for dens, color in zip(density_range, colors):
    x, y = _bpt_point(
        shock_velocity=200.0, shock_log_density=float(np.log10(dens)), shock_b_over_sqrt_n=1.0
    )
    ax.scatter(x, y, color=color, s=80, alpha=0.7, edgecolors="k", lw=0.3)
_style_bpt(ax, "BPT: density (200 km/s)")

# Panel 3: line ratios against shock velocity
ax = axes[1, 0]
v_shock_dense = np.linspace(200, 500, 20)
line_flux_dict = {"[OIII]/Hβ": [], "[OI]/Hα": [], "[SII]/Hα": []}
for v_shock in v_shock_dense:
    ratios = shock_line_ratios(
        shock_velocity=float(v_shock), shock_log_density=2.0, shock_b_over_sqrt_n=1.0
    )
    line_flux_dict["[OIII]/Hβ"].append(ratios["O3_5007A"] / ratios["Hb_4861A"])
    line_flux_dict["[OI]/Hα"].append(ratios["OI_6300A"] / ratios["HA_6563A"])
    line_flux_dict["[SII]/Hα"].append(
        (ratios["SII_6716A"] + ratios["SII_6731A"]) / ratios["HA_6563A"]
    )
for label, ratios in line_flux_dict.items():
    ax.semilogy(v_shock_dense, ratios, "o-", lw=1.5, label=label, markersize=4)
ax.set_xlabel("Shock velocity [km/s]")
ax.set_ylabel("Line flux ratio")
ax.set_title("Line ratios vs shock velocity (fixed density and field)")
ax.legend(fontsize=10, frameon=False)
ax.grid(True, alpha=0.3, which="both")

# Panel 4: magnetic-field parameter at fixed velocity and density
ax = axes[1, 1]
b_param_range = np.logspace(-3, 1, 12)
colors = plt.cm.cool(np.linspace(0, 1, len(b_param_range)))
for b_param, color in zip(b_param_range, colors):
    x, y = _bpt_point(
        shock_velocity=250.0, shock_log_density=2.0, shock_b_over_sqrt_n=float(b_param)
    )
    ax.scatter(x, y, color=color, s=80, alpha=0.7, edgecolors="k", lw=0.3)
_style_bpt(ax, "BPT: magnetic field (250 km/s)")

fig.tight_layout()
plt.savefig("plot_shock_emission.png", dpi=150, bbox_inches="tight")

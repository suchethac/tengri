r"""
The q_PAH and U_min knobs move PAH amplitude and FIR peak independently
========================================================================

A 3 x 3 grid on the Draine & Li 2007 template library: columns step through
the PAH mass fraction q_PAH (controls the strength of the mid-IR PAH features),
rows through the minimum radiation field U_min (sets the diffuse dust
temperature, i.e. the FIR peak position). Each panel is labeled with its
(q_PAH, U_min) pair. The two axes act nearly orthogonally: moving along a
row changes the PAH features while the FIR peak stays put, and moving down a
column shifts the FIR peak with the PAH features unchanged.

Reference: Draine & Li 2007, ApJ, 657, 810.
"""

import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"  # suppress XLA/PjRt C++ INFO+WARNING logs

import warnings

import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from tengri.dust import draine_li2007
from tengri.plot import setup_style
from tengri.utils.physics_constants import L_SUN

setup_style()
warnings.filterwarnings("ignore", message=".*BakedInBackend.*")
warnings.filterwarnings("ignore", message=".*deprecated.*")

wave_aa = jnp.logspace(np.log10(1e4), np.log10(1e7), 2000)
wave_um = np.array(wave_aa) * 1e-4

L_ABS = 1e10 * L_SUN  # absorbed luminosity [erg/s]
qpah_values = [0.5, 2.5, 4.5]
umin_values = [0.5, 2.0, 10.0]

# Compute every panel first so all share one y-range.
curves = {}
for umin in umin_values:
    for qpah in qpah_values:
        lnu = np.array(
            draine_li2007(wave_aa, L_ABS, dust_umin=umin, dust_gamma_dl=0.01, dust_qpah=qpah)
        )
        curves[(umin, qpah)] = lnu
y_peak = max(float(np.max(lnu)) for lnu in curves.values())

fig, axes = plt.subplots(3, 3, figsize=(15, 13), sharex=True, sharey=True)
colors = plt.cm.viridis(np.linspace(0.0, 0.85, len(qpah_values)))

for i, umin in enumerate(umin_values):
    for j, qpah in enumerate(qpah_values):
        ax = axes[i, j]
        mask = (wave_um > 1) & (curves[(umin, qpah)] > 0)
        ax.loglog(wave_um[mask], curves[(umin, qpah)][mask], color=colors[j], lw=2.0)
        ax.set_title(rf"$q_{{\rm PAH}} = {qpah}$, $U_{{\min}} = {umin}$", fontsize=11)
        ax.set(
            xlim=(1, 1000),
            ylim=(1e-4 * y_peak, 3.0 * y_peak),
        )
        ax.tick_params(labelsize=11)

for ax in axes[-1, :]:
    ax.set_xlabel(r"Wavelength [$\mu$m]")
for ax in axes[:, 0]:
    ax.set_ylabel(r"$L_\nu$ [erg s$^{-1}$ Hz$^{-1}$]")

fig.tight_layout()
plt.savefig("plot_dust_qpah_umin_grid.png", dpi=150, bbox_inches="tight")

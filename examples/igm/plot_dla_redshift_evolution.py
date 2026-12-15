"""
DLA damping wing evolves with absorber redshift at fixed column density
=======================================================================

Damped Lyman-alpha (DLA) systems imprint deep absorption troughs at their
Lyman-alpha line, observed at (1 + z) × 1216 Å. We hold the column density at
the classic DLA threshold log(N_H) = 20.3 cm⁻² and sweep the absorber redshift
over z ∈ {1, 2, 3, 4, 5, 6}. Each trough moves to longer observed wavelengths
with redshift. This complements the fixed-z, variable-N_H pattern by isolating
the redshift dependence.

Reference: Wolfe et al. 2005, ARA&A, 43, 861 (DLA review and cross-sections).
"""

import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"  # suppress XLA/PjRt C++ INFO+WARNING logs

import warnings

import jax.numpy as jnp
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from tengri.igm import dla_transmission_obs
from tengri.plot import setup_style

setup_style()
warnings.filterwarnings("ignore", message=".*BakedInBackend.*")

# Fixed column density at DLA threshold
log_nh = 20.3

# Sweep absorber redshift
z_dla_values = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
norm = mpl.colors.Normalize(vmin=z_dla_values.min(), vmax=z_dla_values.max())
cmap = plt.get_cmap("viridis")

# Observed-frame grid covering the Lyman-alpha line of every absorber (2432–8512 Å);
# fine enough to resolve the narrow damping core.
lya_obs = 1216.0 * (1.0 + z_dla_values)
wavelength_obs = jnp.linspace(2100.0, 8850.0, 8000)

fig, ax = plt.subplots(figsize=(6.5, 4.2))
for z_dla, lya in zip(z_dla_values, lya_obs):
    # dla_transmission_obs returns the transmission exp(-tau) directly.
    transmission = dla_transmission_obs(wavelength_obs, z_dla=z_dla, log_n_hi=log_nh)
    ax.plot(np.array(wavelength_obs), np.array(transmission), color=cmap(norm(z_dla)), lw=1.4)
    ax.axvline(lya, color=cmap(norm(z_dla)), lw=0.6, ls=":", alpha=0.7)

ax.set_xlim(2100, 8850)
ax.set_ylim(-0.02, 1.05)
ax.set_xlabel(r"Observed wavelength [$\mathrm{\AA}$]")
ax.set_ylabel("DLA transmission")

cbar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, pad=0.01)
cbar.set_label(r"Absorber redshift $z_{\mathrm{DLA}}$")

fig.tight_layout()
plt.savefig("plot_dla_redshift_evolution.png", dpi=150, bbox_inches="tight")

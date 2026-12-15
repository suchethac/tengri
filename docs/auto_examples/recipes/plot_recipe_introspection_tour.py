"""
Recipe introspection and SED morphology comparison
===================================================
Call ``tengri.list_recipes()`` to see the shipped menu with SSP requirements
(bare-stellar, wNE, or any) and ``tengri.describe_recipe(name)`` to fetch
a recipe's docstring. Three models show the morphological diversity:
star-forming (DPL+Cue nebular, free z to 6), quiescent at z=0.05 (dexp,
lower dust ceiling), and AGN-panchromatic (full composite, z to 6).

All three require the bare-stellar SSP (Cue backend). Each SED is divided by its
value at 5500 Å in the rest frame, so the plot compares spectral shapes. The
y-axis is logarithmic because the emission-line peaks of the star-forming model
are far above its continuum.
"""

import warnings

import jax
import matplotlib.pyplot as plt
import numpy as np

import tengri
from tengri import recipes
from tengri.plot import setup_style

setup_style()
warnings.filterwarnings("ignore", message=".*BakedInBackend.*")
warnings.filterwarnings("ignore", message=".*wNE.*")

C_AA_PER_S = 2.998e18

# Load the bare-stellar SSP
ssp = tengri.load_ssp("fsps_prsc_miles_chabrier")

# Print the recipe menu to stdout for documentation
print("\n=== Available Recipes ===")
print(tengri.list_recipes())
print("\n")

RECIPE_CONFIGS = [
    ("Star-forming", recipes.star_forming_photometry, "#3377cc"),
    ("Quiescent, z = 0.05", recipes.quiescent_z0, "#cc3333"),
    ("AGN, panchromatic", recipes.agn_panchromatic, "#9933aa"),
]

fig, ax_seds = plt.subplots(figsize=(8, 5.5))
for label, recipe_fn, color in RECIPE_CONFIGS:
    model = tengri.SEDModel.build(ssp_data=ssp, **recipe_fn())
    params = dict(model.spec.sample(jax.random.PRNGKey(0)))
    out = model.predict(params)
    wave = np.asarray(model.wavelengths)
    nu_l_nu = C_AA_PER_S / wave * np.asarray(out.rest_sed())
    i_norm = int(np.argmin(np.abs(wave - 5500.0)))
    ax_seds.loglog(wave, nu_l_nu / nu_l_nu[i_norm], color=color, lw=1.4, label=label)

ax_seds.set(
    xlim=(700, 5e6),
    ylim=(1e-3, 1e3),
    xlabel=r"Rest-frame wavelength $\lambda$ [$\mathrm{\AA}$]",
    ylabel=r"$\nu L_\nu\,/\,\nu L_\nu(5500\,\mathrm{\AA})$",
)
ax_seds.legend(frameon=False, fontsize=10, loc="lower left")
ax_seds.grid(True, alpha=0.2, which="both")
fig.tight_layout()
plt.savefig("plot_recipe_introspection_tour.png", dpi=150, bbox_inches="tight")

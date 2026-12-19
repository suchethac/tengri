"""
Recipes for common science cases
=================================

Five curated recipes, each built on the bare-stellar SSP and evaluated at one
draw from its prior. The curves show the rest-frame SED shape of each science
case in nu L_nu, each normalized to its peak. Use ``tengri.list_recipes()`` for
the full menu.
"""

import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"  # suppress XLA/PjRt C++ INFO+WARNING logs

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

BARE = tengri.load_ssp("fsps_prsc_miles_chabrier")

RECIPES = [
    ("Star-forming, photometry", recipes.star_forming_photometry, "#1f77b4"),
    ("Quiescent, z = 0", recipes.quiescent_z0, "#d62728"),
    ("AGN, panchromatic", recipes.agn_panchromatic, "#9467bd"),
    ("Stochastic SFH, JWST", recipes.stochastic_sfh_jwst, "#2ca02c"),
    ("Mock recovery, minimal", recipes.mock_recovery_minimal, "#ff7f0e"),
]

fig, ax = plt.subplots(figsize=(8, 5.2))
for label, recipe_fn, color in RECIPES:
    model = tengri.SEDModel.build(ssp_data=BARE, **recipe_fn())
    params = dict(model.spec.sample(jax.random.PRNGKey(0)))
    out = model.predict(params)
    wave = np.asarray(model.wavelengths)
    nu_l_nu = C_AA_PER_S / wave * np.asarray(out.rest_sed())
    # Each recipe is drawn from its own prior, so the overall luminosities differ by
    # many decades. Normalize each SED to its peak to compare shapes.
    in_view = (wave >= 500) & (wave <= 1e7)
    ax.loglog(wave, nu_l_nu / np.max(nu_l_nu[in_view]), color=color, lw=1.6, label=label)

ax.set(
    xlim=(500, 1e7),
    ylim=(1e-6, 3),
    xlabel=r"Rest-frame wavelength $\lambda$ [$\mathrm{\AA}$]",
    ylabel=r"$\nu L_\nu$ / peak",
)
ax.legend(frameon=False, fontsize=8.5, loc="lower left")
fig.tight_layout()
plt.savefig("plot_recipes_gallery.png", dpi=150, bbox_inches="tight")

"""
What each shipped tengri recipe produces
==========================================
Six curated recipes span galaxy populations: star-forming at 0–6 (bare-stellar
SSP), quiescent at z ~ 0.05 (bare-stellar, τ_diff-free to trace dust),
AGN panchromatic (bare-stellar, full AGN composite with disc+torus+radio+xray),
stochastic JWST high-z with burstiness (bare-stellar, DPL+field at 0.5–12),
mock-recovery minimal (any SSP, 4–5 free params for benchmarking), and
dust-demo (wNE only, baked nebular emission visualized). All use WavePrecomp()
except photoz (ztable does not cover z > 12). Use ``load_ssp("*.wNE")`` only
for dust_demo; the others under-predict if fed wNE.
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
WNE = tengri.load_ssp()  # dust_demo shows baked nebular emission, so it needs the wNE grid

RECIPE_FNS = [
    ("Star-forming", recipes.star_forming_photometry, BARE, "#3377cc"),
    ("Quiescent, z = 0", recipes.quiescent_z0, BARE, "#cc3333"),
    ("AGN, panchromatic", recipes.agn_panchromatic, BARE, "#9933aa"),
    ("Stochastic SFH, JWST", recipes.stochastic_sfh_jwst, BARE, "#33aa55"),
    ("Mock recovery, minimal", recipes.mock_recovery_minimal, BARE, "#aa8833"),
    ("Dust demo (wNE)", recipes.dust_demo, WNE, "#666666"),
]

fig, ax = plt.subplots(figsize=(7.4, 4.8))
for label, recipe_fn, ssp, color in RECIPE_FNS:
    model = tengri.SEDModel.build(ssp_data=ssp, **recipe_fn())
    params = dict(model.spec.sample(jax.random.PRNGKey(0)))
    out = model.predict(params)
    wave = np.asarray(model.wavelengths)
    nu_l_nu = C_AA_PER_S / wave * np.asarray(out.rest_sed())
    ax.loglog(wave, nu_l_nu, color=color, lw=1.4, label=label)

ax.set(
    xlim=(700, 5e6),
    ylim=(1e38, 1e48),
    xlabel=r"Rest-frame wavelength $\lambda$ [$\mathrm{\AA}$]",
    ylabel=r"$\nu L_\nu$  [erg s$^{-1}$]",
)
ax.legend(frameon=False, fontsize=8, loc="upper right")
fig.tight_layout()
plt.savefig("plot_recipe_compare.png", dpi=150, bbox_inches="tight")

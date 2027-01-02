"""
Polar dust E(B-V) reddens Type 1 & 2 AGN differently
=====================================================

Polar dust disc attenuation applies to Type 1 (face-on) sightlines: the
polar dust screens the disc, so the UV and optical continuum reddens as
E(B-V) rises. For Type 2 (edge-on) sightlines the equatorial torus already
blocks the disc, and the SED changes little with E(B-V).
The polar dust treatment follows X-CIGALE (Yang et al. 2020, Section 2.2.2).

References
----------
.. [1] M. Stalevski et al., "3D radiative transfer modelling of the dusty tori around
   active galactic nuclei as a clumpy two-phase medium," MNRAS, 420, 2756 (2012).
   arXiv:1109.1286. https://doi.org/10.1111/j.1365-2966.2011.19775.x
.. [2] G. Yang et al., "X-CIGALE: fitting AGN/galaxy SEDs from X-ray to infrared,"
   MNRAS, 491, 740 (2020). arXiv:2001.08263.
   https://doi.org/10.1093/mnras/stz3001
"""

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

# Physical constants for unit conversion
C_AA_PER_S = 2.998e18

# Load minimal SSP (constant star formation; AGN dominates).
ssp = tengri.load_ssp("mist_c3k_hr_chabrier_wNE")

# Suppress stellar/nebular component so the AGN SED is unambiguous.
COMMON = dict(
    sfh={"type": "const", "all_params": tengri.Fixed(tengri.DEFAULT), "log_total_mass": -30.0},
    dust_attenuation={
        "law": "power_law",
        "type": "two_component",
        "all_params": tengri.Fixed(tengri.DEFAULT),
        "tau_diff": 0.0,
        "tau_bc": 0.0,
    },
    redshift=tengri.Fixed(0.05),
)

# AGN: multicolor disc + SKIRTOR torus + polar-dust attenuation.
# Make agn_polar_ebv and agn_inc_deg FREE so we can sweep them at predict time.
AGN = {
    "type": "composable",
    "disc": {"type": "multicolor", "all_params": tengri.Fixed(tengri.DEFAULT)},
    "torus": {
        "type": "skirtor",
        "all_params": tengri.Fixed(tengri.DEFAULT),
        "tau_skirtor": 7.0,
        # A per-param entry overrides the wildcard: a Distribution sets your
        # own prior; FREE frees the parameter with its registry default prior.
        # Sub-block params nest under their owner: polar_ebv is an attenuation
        # parameter. The viewing angle inc_deg is shared by the whole AGN, so it
        # sits at the top level.
    },
    "nlr": {"type": "none", "all_params": tengri.Fixed(tengri.DEFAULT)},
    "blr": {"type": "none", "all_params": tengri.Fixed(tengri.DEFAULT)},
    "atten": {
        "type": "polar_dust",
        "all_params": tengri.Fixed(tengri.DEFAULT),
        "polar_ebv": tengri.Uniform(0.0, 0.5),
    },
    "all_params": tengri.Fixed(tengri.DEFAULT),
    "inc_deg": tengri.FREE,
    "log_lbol": 12.0,
    "lum_ratio": 1.0,  # without this the AGN is multiplied by 0 (default)
}

print("Building shared AGN model (polar_ebv and inc_deg FREE)...")
model = tengri.SEDModel.build(ssp, agn=AGN, **COMMON)
params_base = dict(model.spec.sample(jax.random.PRNGKey(42)))

# E(B-V) sweep values
ebv_values = np.array([0.0, 0.05, 0.10, 0.15, 0.20, 0.30])
norm = mpl.colors.Normalize(vmin=ebv_values.min(), vmax=ebv_values.max())
cmap = plt.get_cmap("viridis")

# Shared vertical range: the top of the data, six decades down. The model grid
# contains zeros far from the bands, which would otherwise stretch the axis.
_top_probe = [
    (C_AA_PER_S / np.asarray(model.wavelengths))
    * np.asarray(
        model.predict(
            {**params_base, "agn_polar_ebv": jnp.float64(0.0), "agn_inc_deg": jnp.float64(inc)}
        ).rest_sed()
    )
    for inc in (0.0, 90.0)
]
Y_HIGH = 3.0 * max(np.max(a) for a in _top_probe)
Y_LOW = Y_HIGH * 1.0e-6

# Create side-by-side comparison
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.5), sharey=True, constrained_layout=True)

# Type 1 sweep (inc_deg = 0, face-on; polar dust attenuates observed disc)
for ebv in ebv_values:
    params_t1 = {
        **params_base,
        "agn_polar_ebv": jnp.float64(ebv),
        "agn_inc_deg": jnp.float64(0.0),
    }
    out_t1 = model.predict(params_t1)
    wave_t1 = np.asarray(model.wavelengths)
    sed_t1 = np.asarray(out_t1.rest_sed())
    nu_t1 = C_AA_PER_S / wave_t1
    nu_lnu_t1 = nu_t1 * sed_t1
    ax1.loglog(wave_t1, nu_lnu_t1, color=cmap(norm(ebv)), lw=1.4)

ax1.set_xlim(100, 1e6)
ax1.set_ylim(Y_LOW, Y_HIGH)
ax1.set_xlabel(r"Rest-frame wavelength $\lambda$ [$\mathrm{\AA}$]", fontsize=11)
ax1.set_ylabel(r"$\nu L_\nu$  [erg s$^{-1}$]", fontsize=11)
ax1.set_title("Type 1 (face-on, i = 0°)", fontsize=12, fontweight="bold")
ax1.grid(True, alpha=0.2, which="both")

# Type 2 sweep (inc_deg = 90, edge-on). Disc-attenuation gated off, but polar-dust
# re-emission is bi-conical and isotropic → still grows with E(B-V).
for ebv in ebv_values:
    params_t2 = {
        **params_base,
        "agn_polar_ebv": jnp.float64(ebv),
        "agn_inc_deg": jnp.float64(90.0),
    }
    out_t2 = model.predict(params_t2)
    wave_t2 = np.asarray(model.wavelengths)
    sed_t2 = np.asarray(out_t2.rest_sed())
    nu_t2 = C_AA_PER_S / wave_t2
    nu_lnu_t2 = nu_t2 * sed_t2
    ax2.loglog(wave_t2, nu_lnu_t2, color=cmap(norm(ebv)), lw=1.4)

ax2.set_xlim(100, 1e6)
ax2.set_ylim(Y_LOW, Y_HIGH)
ax2.set_xlabel(r"Rest-frame wavelength $\lambda$ [$\mathrm{\AA}$]", fontsize=11)
ax2.set_title("Type 2 (edge-on, i = 90°)", fontsize=12, fontweight="bold")
ax2.grid(True, alpha=0.2, which="both")

# Colorbar
cbar = fig.colorbar(
    plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=[ax1, ax2], pad=0.01, aspect=20
)
cbar.set_label(r"$E(B-V)$ [mag]", fontsize=11)

plt.savefig("plot_polar_dust_ebv_type12_sweep.png", dpi=150, bbox_inches="tight")
print("Saved: plot_polar_dust_ebv_type12_sweep.png")

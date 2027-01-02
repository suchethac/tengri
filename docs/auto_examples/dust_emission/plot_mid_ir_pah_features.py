"""
Mid-IR PAH features in star-forming, AGN, and composite galaxies
=================================================================

The 5–30 μm rest-frame spectrum showcases distinct infrared tracers:
dust polycyclic aromatic hydrocarbon (PAH) emission peaks at 6.2, 7.7, 8.6,
11.3, and 12.7 μm in star-forming galaxies, while silicate absorption
(9.7 μm Si–O stretch) and AGN heating suppress PAH and introduce continuum
growth in AGN-dominated systems. We model three templates: (a) pure starburst
(no AGN), (b) pure AGN (no star formation), and (c) composite with
AGN fraction = 0.5. Mid-IR spectroscopy is diagnostic: PAH strength probes
star formation rate, while continuum
slope and silicate depth reveal AGN heating and dust temperature.

References:
  Smith et al. 2007, ApJ, 656, 770 (PAH feature identification).
  Hao et al. 2007, ApJL, 655, L77 (silicate absorption in AGN).
"""

import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"  # suppress XLA/PjRt C++ INFO+WARNING logs

import warnings

import jax
import matplotlib.pyplot as plt
import numpy as np

import tengri
from tengri.plot import setup_style

setup_style()
warnings.filterwarnings("ignore", message=".*BakedInBackend.*")

C_AA_PER_S = 2.998e18

# =============================================================================
# Case 1: Star-forming galaxy (no AGN)
# =============================================================================
ssp = tengri.load_ssp("mist_c3k_hr_chabrier_wNE")

model_sf = tengri.SEDModel.build(
    ssp,
    sfh={
        "type": "const",
        "all_params": tengri.Fixed(tengri.DEFAULT),
        "log_total_mass": 10.0,  # ~32 Msun/yr over 0.3 Gyr (moderate starburst)
        "start_gyr": 0.3,
        "end_gyr": 0.0,
    },
    dust_attenuation={
        "law": "power_law",
        "type": "two_component",
        "all_params": tengri.Fixed(tengri.DEFAULT),
        "tau_diff": 0.5,  # diffuse dust: moderate optical depth
        "tau_bc": 1.2,  # birth cloud opacity: birth clouds
    },
    dust_emission={
        "type": "dale2014",  # Dale et al. 2014 dust SED
        "all_params": tengri.Fixed(tengri.DEFAULT),
    },
    agn={
        "type": "composable",
        "torus": {"type": "none"},  # No AGN torus
        "lum_ratio": 0.0,  # No AGN contribution
        "all_params": tengri.Fixed(tengri.DEFAULT),
    },
    redshift=tengri.Fixed(0.05),
)

p_sf = dict(model_sf.spec.sample(jax.random.PRNGKey(42)))
out_sf = model_sf.predict(p_sf)
wave_sf = np.asarray(model_sf.wavelengths)
sed_sf = np.asarray(out_sf.rest_sed())
nu_l_nu_sf = C_AA_PER_S / wave_sf * sed_sf

# =============================================================================
# Case 2: Pure AGN (no star formation)
# =============================================================================
model_agn = tengri.SEDModel.build(
    ssp,
    sfh={
        "type": "const",
        "all_params": tengri.Fixed(tengri.DEFAULT),
        "log_total_mass": 5.0,  # SFR ≈ 0 (quiescent)
        "start_gyr": 10.0,
        "end_gyr": 1.0,
    },
    dust_attenuation={
        "law": "power_law",
        "type": "two_component",
        "all_params": tengri.Fixed(tengri.DEFAULT),
        "tau_diff": 1.5,  # warm dust around AGN
        "tau_bc": 0.0,  # no birth clouds
    },
    dust_emission={
        "type": "draine_li2007",  # Draine & Li 2007 dust SED (warmer)
        "all_params": tengri.Fixed(tengri.DEFAULT),
    },
    agn={
        "type": "composable",
        "disc": {
            "type": "grahsp_sbpl",
            "all_params": tengri.Fixed(tengri.DEFAULT),
        },
        "torus": {
            "type": "skirtor",
            "all_params": tengri.Fixed(tengri.DEFAULT),
        },
        "log_lbol": 12.0,  # AGN bolometric luminosity: ~1e12 Lsun
        "lum_ratio": 1.0,  # 100% AGN (no stellar contribution to near/mid-IR)
        "all_params": tengri.Fixed(tengri.DEFAULT),
    },
    redshift=tengri.Fixed(0.05),
)

p_agn = dict(model_agn.spec.sample(jax.random.PRNGKey(43)))
out_agn = model_agn.predict(p_agn)
wave_agn = np.asarray(model_agn.wavelengths)
sed_agn = np.asarray(out_agn.rest_sed())
nu_l_nu_agn = C_AA_PER_S / wave_agn * sed_agn

# =============================================================================
# Case 3: Composite (AGN fraction = 0.5)
# =============================================================================
model_composite = tengri.SEDModel.build(
    ssp,
    sfh={
        "type": "const",
        "all_params": tengri.Fixed(tengri.DEFAULT),
        "log_total_mass": 10.2,  # ~16 Msun/yr over 1 Gyr
        "start_gyr": 1.0,
        "end_gyr": 0.0,
    },
    dust_attenuation={
        "law": "power_law",
        "type": "two_component",
        "all_params": tengri.Fixed(tengri.DEFAULT),
        "tau_diff": 1.0,
        "tau_bc": 0.8,
    },
    dust_emission={
        "type": "dale2014",
        "all_params": tengri.Fixed(tengri.DEFAULT),
    },
    agn={
        "type": "composable",
        "disc": {
            "type": "grahsp_sbpl",
            "all_params": tengri.Fixed(tengri.DEFAULT),
        },
        "torus": {
            "type": "skirtor",
            "all_params": tengri.Fixed(tengri.DEFAULT),
        },
        "log_lbol": 11.5,  # AGN bolometric luminosity: ~3e11 Lsun
        "lum_ratio": 0.5,  # 50% AGN, 50% stellar
        "all_params": tengri.Fixed(tengri.DEFAULT),
    },
    redshift=tengri.Fixed(0.05),
)

p_composite = dict(model_composite.spec.sample(jax.random.PRNGKey(44)))
out_composite = model_composite.predict(p_composite)
wave_composite = np.asarray(model_composite.wavelengths)
sed_composite = np.asarray(out_composite.rest_sed())
nu_l_nu_composite = C_AA_PER_S / wave_composite * sed_composite

# =============================================================================
# Plotting: Mid-IR (5–30 μm) focus
# =============================================================================
fig, ax = plt.subplots(figsize=(7.5, 5.0))

WAVE_MIN_UM, WAVE_MAX_UM = 5.0, 30.0

spectra = [
    (wave_sf, nu_l_nu_sf, "C2", 2.0, "Star-forming (no AGN)", 3),
    (wave_agn, nu_l_nu_agn, "C3", 2.0, "Pure AGN (no SF)", 2),
    (wave_composite, nu_l_nu_composite, "C1", 2.0, "Composite (AGN fraction 0.5)", 1),
]
window_values = []
for wave_aa, nu_l_nu, color, lw, label, z in spectra:
    wave_um = wave_aa * 1e-4
    mask = (wave_um >= WAVE_MIN_UM) & (wave_um <= WAVE_MAX_UM) & (nu_l_nu > 0)
    window_values.append(nu_l_nu[mask])
    ax.loglog(wave_um[mask], nu_l_nu[mask], color=color, lw=lw, label=label, zorder=z)

# PAH emission features (Smith et al. 2007) and the silicate band (Hao et al. 2007).
for pah_um, label in [(6.2, "6.2"), (7.7, "7.7"), (8.6, "8.6"), (11.3, "11.3"), (12.7, "12.7")]:
    ax.axvline(pah_um, color="0.5", lw=0.6, ls=":", alpha=0.4)
    ax.text(
        pah_um,
        0.97,
        label,
        fontsize=7,
        color="0.4",
        ha="center",
        va="top",
        transform=ax.get_xaxis_transform(),
    )
ax.axvline(9.7, color="0.4", lw=0.8, ls="--", alpha=0.5, label="Silicate 9.7 μm absorption")

y_lo = 10.0 ** np.floor(np.log10(min(float(np.min(v)) for v in window_values)))
y_hi = 10.0 ** np.ceil(np.log10(max(float(np.max(v)) for v in window_values)))
ax.set(
    xlim=(WAVE_MIN_UM, WAVE_MAX_UM),
    ylim=(y_lo, y_hi),
    xlabel=r"Rest-frame wavelength $\lambda$ [$\mu$m]",
    ylabel=r"$\nu L_\nu$ [erg s$^{-1}$]",
)
ax.set_xticks([5, 10, 20, 30])
ax.set_xticklabels(["5", "10", "20", "30"])
ax.xaxis.set_minor_locator(plt.NullLocator())

ax.legend(frameon=False, fontsize=9, loc="upper right")

fig.tight_layout()
plt.savefig("plot_mid_ir_pah_features.png", dpi=150, bbox_inches="tight")

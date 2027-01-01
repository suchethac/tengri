"""
Stellar mass-to-light ratios across bands: age sensitivity
===========================================================

The ``M_★/L_band`` ratio depends on population age, and the sensitivity
varies by band. At short wavelengths (u, g), ``M/L`` is very age-sensitive:
young starbursts are bright, so M/L is small, and old populations are faint
in the blue, so M/L grows rapidly. The near-infrared bands (J, K_s) are
less sensitive, because red giants keep the NIR light up at later ages.
This is the reason near-infrared mass estimators are favored
(Bell & de Jong 2001).

This script sweeps the population age (0.1–10 Gyr) in 4 bands. The
mass is the integral of the star formation history, the same for every
band, and the light comes from the band-integrated photometry. The
printed ratios give the change in M/L over the sweep for each band.

References
----------
.. [1] Bell, E. F., & de Jong, R. S. 2001, ApJ, 550, 212
   "Stellar Mass-to-Light Ratios and the Tully-Fisher
   Relation"
.. [2] Conroy, C. 2013, ARA&A, 51, 393
   "Modeling the Panchromatic Spectral Energy Distributions of Galaxies"
"""

import os

from tengri.components.stellar.sfh.registry import SFH_REGISTRY

_PEAK_FRAC_LO, _PEAK_FRAC_HI = (
    SFH_REGISTRY["tsnorm"].params["sfh_tsnorm_peak_lbt_frac"].default.bounds
)

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"  # suppress XLA/PjRt C++ INFO+WARNING logs

import warnings

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

import tengri
from tengri.plot import setup_style

setup_style()
warnings.filterwarnings("ignore", message=".*BakedInBackend.*")

# Physical constants
L_SUN_ERG_S = 3.839e33  # Solar luminosity in erg/s
D_L_CM = 43.6 * 3.086e24  # Luminosity distance at z=0.01 in cm

# Four bands spanning UV to near-IR: u (optical), V (optical),
# J (NIR), K (NIR). J and K are much more stable vs age.
BANDS = [
    ("sdss_u", "u (SDSS)"),
    ("sdss_g", "g (SDSS)"),
    ("2mass_j", "J (2MASS)"),
    ("2mass_ks", "K_s (2MASS)"),
]
COLORS = plt.cm.viridis(np.linspace(0.05, 0.92, len(BANDS)))

# Build model with narrow-burst SFH parametrized by lookback time.
# Free parameter: peak_lbt_frac (age of burst, as a fraction of the age of the universe).
# Everything else fixed.
obs = tengri.Observation(photometry=tengri.Photometry.from_names([b for b, _ in BANDS]))
nu_eff = 2.998e18 / np.array([float(jnp.mean(w)) for w in obs.photometry.filter_waves])

model = tengri.SEDModel.build(
    tengri.load_ssp("mist_c3k_hr_chabrier_wNE"),
    observation=obs,
    sfh={
        "type": "tsnorm",
        "all_params": tengri.Fixed(tengri.DEFAULT),
        "peak_lbt_frac": tengri.Uniform(_PEAK_FRAC_LO, _PEAK_FRAC_HI),
        "width_gyr": 0.05,
        "log_total_mass": 10.0,
        "skew": 0.0,
        "trunc": 13.0,
    },
    dust_attenuation={
        "law": "power_law",
        "type": "two_component",
        "all_params": tengri.Fixed(tengri.DEFAULT),
        "tau_diff": 0.0,
        "tau_bc": 0.0,
    },
    redshift=tengri.Fixed(0.01),
)
baseline = dict(model.spec.sample(jax.random.PRNGKey(0)))

# Logarithmic age sweep from 0.1 to 10 Gyr, with a narrow burst at each age.
ages = np.logspace(-1, 1, 12)
ml = np.empty((len(BANDS), ages.size))
AGE_Z = float(tengri.cosmology.age_at_z(0.01))  # Gyr

for j, age in enumerate(ages):
    p = {**baseline, "sfh_tsnorm_peak_lbt_frac": jnp.float64(age / AGE_Z)}
    sfh = model.predict_sfh(p)
    # Integrate SFH to get total stellar mass (M_sun).
    m_star = float(np.trapezoid(np.asarray(sfh["sfr_mean"]), np.asarray(sfh["t_gyr"]) * 1e9))
    # Band flux density F_nu [erg/s/cm^2/Hz] from the photometric prediction.
    flux = np.asarray(model.predict_photometry(p))
    # Band luminosity nu*L_nu = 4*pi*d_L^2 * nu * F_nu, in units of L_sun.
    L_band = flux * 4 * np.pi * D_L_CM**2 * nu_eff / L_SUN_ERG_S
    ml[:, j] = m_star / np.maximum(L_band, 1e-12)

print("M/L change from 0.1 to 10 Gyr (factor):")
for (band, _), m_l in zip(BANDS, ml):
    print(f"  {band}: {m_l[-1] / m_l[0]:.0f}")

fig, ax = plt.subplots(figsize=(7.2, 4.6))
for (_, label), color, m_l in zip(BANDS, COLORS, ml):
    ax.loglog(ages, m_l, color=color, lw=1.8, marker="o", markersize=4.5, label=label)

ax.set(
    xlabel=r"Population age [Gyr]",
    ylabel=r"$M_\star / L$ [$M_\odot / L_\odot$]",
    xlim=(0.08, 12),
    ylim=(5e-2, 1e2),
)
ax.legend(frameon=False, fontsize=9, loc="upper left", title="band")
ax.grid(True, which="both", alpha=0.25, linestyle="--", linewidth=0.5)

fig.tight_layout()
plt.savefig("plot_mass_to_light_band_comparison.png", dpi=150, bbox_inches="tight")

"""
Hα SFR calibration: valid once the population reaches ionization equilibrium
=================================================================================

The Murphy+2011 SFR-Hα relation assumes a population that has been forming
stars long enough for its ionizing-photon output to settle. The figure compares
the SFR recovered from the Hα luminosity of constant-SFR models (age 1–300 Myr,
true SFR 10 M☉/yr) with the true value. Below about 3 Myr the
ionizing output is still rising: at 1 Myr the recovered SFR is about 0.4 of the true
value, and by 3 Myr it is within 20%. Above about 10 Myr the ratio is flat.
The three stellar metallicities give nearly the same ratio, so the validity range
is weakly sensitive to Z. The overall offset from unity is a property of the
calibration constant against this model and is not removed here.
"""

import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"  # suppress XLA/PjRt C++ INFO+WARNING logs

import warnings

import jax
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

import tengri
from tengri.plot import setup_style
from tengri.utils.physics_constants import L_SUN

setup_style()
warnings.filterwarnings("ignore", message=".*BakedInBackend.*")
warnings.filterwarnings("ignore", message=".*deprecated.*")

ssp = tengri.load_ssp("fsps_prsc_miles_chabrier")
log_sfr_true, sfr_true = 1.0, 10.0
# Murphy+2011: SFR = murphy_const * L(Halpha) with L(Halpha) in erg/s.
murphy_const = 5.37e-42
ages_myr = np.array([1.0, 3.0, 5.0, 10.0, 30.0, 100.0, 300.0])
met_logzsol = np.array([-0.5, 0.0, 0.3])

fig, ax = plt.subplots(figsize=(7.2, 4.5))
cmap = plt.get_cmap("viridis")
norm = mpl.colors.Normalize(vmin=met_logzsol.min(), vmax=met_logzsol.max())

for met in met_logzsol:
    sfr_inferred, ages_valid = [], []

    for age_myr in ages_myr:
        log_total_mass_true = log_sfr_true + np.log10(age_myr * 1e6)
        model = tengri.SEDModel.build(
            ssp,
            sfh={
                "type": "const",
                "all_params": tengri.Fixed(tengri.DEFAULT),
                "log_total_mass": log_total_mass_true,
                "start_gyr": age_myr / 1e3,
                "end_gyr": 0.0,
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
                "logZ_gas": met,
            },
            redshift=tengri.Fixed(0.0),
        )
        params = dict(model.spec.sample(jax.random.PRNGKey(0)))
        # pred.lines.halpha is in Lsun; the Murphy+2011 calibration above is in
        # erg/s, so convert before applying it.
        l_halpha_erg_s = float(model.predict(params).lines.halpha) * L_SUN
        sfr_inferred.append(murphy_const * l_halpha_erg_s)
        ages_valid.append(age_myr)

    ratio = np.array(sfr_inferred) / sfr_true
    color = cmap(norm(met))
    ax.loglog(ages_valid, ratio, "o-", markersize=6, linewidth=1.4, color=color)

ax.axhline(1.0, color="0.5", linestyle="--", linewidth=1.0, alpha=0.7)
ax.fill_between([0.5, 500], 0.8, 1.2, color="green", alpha=0.1, label=r"$\pm 20\%$")
ax.legend(frameon=False, fontsize=9, loc="upper left")
ax.set(
    xlabel="Constant SFH age [Myr]",
    ylabel=r"$\mathrm{SFR}_{\mathrm{inferred}} / \mathrm{SFR}_{\mathrm{true}}$",
    xlim=(0.5, 500),
    ylim=(0.1, 10),
)
cbar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, pad=0.01)
cbar.set_label(r"$\log Z / Z_{\odot}$")
ax.grid(True, which="both", alpha=0.3, linestyle=":", linewidth=0.5)
plt.savefig("plot_halpha_sfr_calibration_age.png", dpi=150, bbox_inches="tight")

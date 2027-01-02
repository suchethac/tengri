"""
QSOgen emission lines: Baldwin effect across AGN luminosity
===========================================================

The QSOgen model (Temple+2021) includes empirical UV/optical emission-line
forest and broad Balmer continuum. The relative strength of these line
features with respect to the continuum obeys the **Baldwin effect**:
luminous quasars show weaker equivalent-width emission lines (the line
flux grows sublinearly with continuum). The left panel shows the full
template across three decades of bolometric luminosity (log L_bol = 10 to
13 L_sun). The right panel divides each template by its own continuum at
3000 Å, so the weaker lines at high luminosity are visible directly.

References
----------
.. [1] Temple, M. J., Hewett, P. C., & Banerji, M. 2021, MNRAS, 508, 737
   — QSOgen empirical template with Baldwin effect parametrization.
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

setup_style()
warnings.filterwarnings("ignore", message=".*BakedInBackend.*")
warnings.filterwarnings("ignore", message=".*deprecated.*")

C_AA_PER_S = 2.998e18

SFH = {"type": "const", "all_params": tengri.Fixed(tengri.DEFAULT), "log_total_mass": -10.0}
DUST = {
    "law": "power_law",
    "type": "two_component",
    "all_params": tengri.Fixed(tengri.DEFAULT),
    "tau_diff": 0.0,
    "tau_bc": 0.0,
}

ssp = tengri.load_ssp("mist_c3k_hr_chabrier_wNE")

log_lbol_values = np.array([10.0, 11.0, 12.0, 13.0])
norm = mpl.colors.Normalize(vmin=log_lbol_values.min(), vmax=log_lbol_values.max())
cmap = plt.get_cmap("viridis")

curves = []
for lbol in log_lbol_values:
    model = tengri.SEDModel.build(
        ssp,
        sfh=SFH,
        dust_attenuation=DUST,
        agn={
            "type": "composable",
            "disc": {"type": "qsogen", "all_params": tengri.Fixed(tengri.DEFAULT)},
            "nlr": {"type": "none", "all_params": tengri.Fixed(tengri.DEFAULT)},
            "blr": {"type": "qsogen", "all_params": tengri.Fixed(tengri.DEFAULT)},
            "all_params": tengri.Fixed(tengri.DEFAULT),
            "lum_ratio": 1.0,
            "log_lbol": lbol,
        },
        redshift=tengri.Fixed(0.0),
    )
    params = dict(model.spec.sample(jax.random.PRNGKey(0)))
    out = model.predict(params)
    wave = np.asarray(model.wavelengths)
    curves.append((lbol, wave, (C_AA_PER_S / wave) * np.asarray(out.rest_sed())))

fig, (ax, ax_norm) = plt.subplots(1, 2, figsize=(11.5, 4.4), constrained_layout=True)
y_top = max(np.max(nu_lnu[wave > 150.0]) for _, wave, nu_lnu in curves)
for lbol, wave, nu_lnu in curves:
    color = cmap(norm(lbol))
    ax.loglog(wave, nu_lnu, color=color, lw=1.4)
    continuum = np.interp(3000.0, wave, nu_lnu)
    in_band = (wave > 1000.0) & (wave < 7000.0)
    ax_norm.plot(wave[in_band], nu_lnu[in_band] / continuum, color=color, lw=1.2)

ax.set(
    xlim=(150, 1e6),
    ylim=(y_top * 1.0e-6, y_top * 3.0),
    xlabel=r"Rest-frame wavelength $\lambda$ [$\mathrm{\AA}$]",
    ylabel=r"$\nu L_\nu$  [erg s$^{-1}$]",
)
ax_norm.set(
    xlim=(1000, 7000),
    xlabel=r"Rest-frame wavelength $\lambda$ [$\mathrm{\AA}$]",
    ylabel=r"$\nu L_\nu$ / $\nu L_\nu$(3000 $\mathrm{\AA}$)",
)
cbar = fig.colorbar(
    mpl.cm.ScalarMappable(norm=norm, cmap=cmap),
    ax=[ax, ax_norm],
    pad=0.01,
    label=r"$\log L_{\rm bol}$ [$L_\odot$]",
)
plt.savefig("plot_agn_qsogen_emline_sweep.png", dpi=150, bbox_inches="tight")

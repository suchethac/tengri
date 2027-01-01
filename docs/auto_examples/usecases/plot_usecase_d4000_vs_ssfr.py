"""
D_n(4000) and specific SFR: the Kauffmann+2003 sequence
=======================================================

The Kauffmann+2003 separation of star-forming and quiescent SDSS
galaxies plotted as a sample track. Each model is an exponentially
declining star formation history (SFR proportional to exp(-t / tau)) with
the e-folding time tau swept from 0.2 to 10 Gyr. Each model gives one
(``D_n(4000)``, ``sSFR``) pair.

Short timescales quench early: the population is old, has a deep 4000 Å
break, and a low specific SFR. Long timescales keep forming stars: the break
is weak and the specific SFR is high. The Kauffmann+2003 green-valley cut at
``D_n(4000) ≈ 1.5`` is the shaded band.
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


def _d4000(wave, l_nu):
    blue = (wave >= 3850) & (wave <= 3950)
    red = (wave >= 4000) & (wave <= 4100)
    return float(np.mean(l_nu[red]) / np.mean(l_nu[blue]))


ssp = tengri.load_ssp("mist_c3k_hr_chabrier_wNE")
model = tengri.SEDModel.build(
    ssp,
    sfh={
        "type": "dexp",
        "all_params": tengri.Fixed(tengri.DEFAULT),
        "tau_gyr": tengri.Uniform(0.2, 10.0),
        "log_total_mass": 10.0,
    },
    dust_attenuation={
        "law": "power_law",
        "type": "two_component",
        "all_params": tengri.Fixed(tengri.DEFAULT),
        "tau_diff": 0.0,
        "tau_bc": 0.0,
    },
    redshift=tengri.Fixed(0.05),
)
baseline = dict(model.spec.sample(jax.random.PRNGKey(0)))

tau_grid = np.geomspace(0.2, 10.0, 24)
d4000 = np.empty_like(tau_grid)
ssfr = np.empty_like(tau_grid)

for i, tau in enumerate(tau_grid):
    p = {**baseline, "sfh_dexp_tau_gyr": float(tau)}
    out = model.predict(p)
    d4000[i] = _d4000(np.asarray(out.wave_rest), np.asarray(out.rest_sed()))
    sfh = model.predict_sfh(p)
    t = np.asarray(sfh["t_gyr"])
    sfr = np.asarray(sfh["sfr_mean"])
    m_star = float(np.trapezoid(sfr, t * 1e9))
    # Current sSFR: SFR at t = 0 over the integrated stellar mass [yr^-1].
    ssfr[i] = float(sfr[0]) / m_star

log_ssfr = np.log10(ssfr)
fig, ax = plt.subplots(figsize=(6.4, 5.0))
sc = ax.scatter(
    d4000,
    log_ssfr,
    c=tau_grid,
    cmap="viridis",
    s=44,
    lw=0.4,
    edgecolor="0.2",
    norm=plt.matplotlib.colors.LogNorm(),
)

ax.axvspan(1.5, 1.6, color="0.92", alpha=0.6, lw=0)
ax.text(1.62, log_ssfr.max() - 0.3, "Kauffmann+2003\ngreen-valley cut", fontsize=8, color="0.4")

ax.set(
    xlabel=r"$D_n(4000)$",
    ylabel=r"$\log\,\mathrm{sSFR}$  [yr$^{-1}$]",
    xlim=(d4000.min() - 0.05, d4000.max() + 0.05),
    ylim=(log_ssfr.min() - 0.3, log_ssfr.max() + 0.3),
)
cb = fig.colorbar(sc, ax=ax, pad=0.01)
cb.set_label(r"e-folding time $\tau$ [Gyr]")
cb.set_ticks([0.2, 0.5, 1.0, 2.0, 5.0, 10.0])
cb.set_ticklabels(["0.2", "0.5", "1", "2", "5", "10"])
cb.ax.yaxis.set_minor_locator(plt.NullLocator())

fig.tight_layout()
plt.savefig("plot_usecase_d4000_vs_ssfr.png", dpi=150, bbox_inches="tight")

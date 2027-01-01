r"""
Modified blackbody: T_dust × β grid
=====================================

Casey 2012 modified blackbody dust SEDs across the canonical fitter's
two knobs: dust temperature ``T_dust`` and emissivity index ``β``.
Each curve in the top panel is a fixed ``β = 1.8`` MBB swept in T;
the bottom panel fixes T = 30 K and sweeps β. Warmer dust moves the
FIR peak to shorter wavelengths, and a larger β steepens the sub-mm slope
(νL_ν ∝ ν^(3+β) on the Rayleigh-Jeans side).

Useful when interpreting FIR fits as the ``(T, β)`` degeneracy
projected onto a single sub-mm photometric point.
"""

import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"  # suppress XLA/PjRt C++ INFO+WARNING logs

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

C_AA_PER_S = 2.998e18

ssp = tengri.load_ssp("mist_c3k_hr_chabrier_wNE")


def _build(t_dust, beta):
    """Return the model and parameters with the dust temperature and emissivity set."""
    dust = {
        "law": "power_law",
        "type": "two_component",
        "all_params": tengri.Fixed(tengri.DEFAULT),
        "tau_diff": 0.5,
        "tau_bc": 1.0,
    }
    # dust_T and dust_beta_ir are swept below, so both are declared free; bounds pad the grids.
    dust_emission = {
        "type": "modified_blackbody",
        "all_params": tengri.Fixed(tengri.DEFAULT),
        "T": tengri.Uniform(10.0, 80.0),
        "beta_ir": tengri.Uniform(0.5, 3.0),
    }
    model = tengri.SEDModel.build(
        ssp,
        sfh={"type": "const", "all_params": tengri.Fixed(tengri.DEFAULT), "log_total_mass": 11.13},
        dust_attenuation=dust,
        dust_emission=dust_emission,
        redshift=tengri.Fixed(0.05),
    )
    p = dict(model.spec.sample(jax.random.PRNGKey(0)))
    p["dust_T"] = jnp.float64(t_dust)
    p["dust_beta_ir"] = jnp.float64(beta)
    return model, p


def _dust_nu_lnu(t_dust, beta):
    """Return (wave_aa, nu L_nu [erg/s]) of the dust IR emission alone."""
    model, p = _build(t_dust, beta)
    state = model.predict_state(p)
    wave = np.asarray(state.wave)
    return wave, C_AA_PER_S / wave * np.asarray(state.derived["sed_dust_ir"])


def _peak_um(wave, nu_lnu):
    """Return the wavelength of the peak of nu L_nu [um]."""
    return float(wave[np.argmax(nu_lnu)] * 1e-4)


T_grid = np.linspace(20.0, 60.0, 7)
beta_grid = np.linspace(1.0, 2.5, 6)

fig, (ax_T, ax_b) = plt.subplots(
    2, 1, figsize=(7.2, 6.4), sharex=True, gridspec_kw={"hspace": 0.06}
)

norm_T = mpl.colors.Normalize(vmin=T_grid.min(), vmax=T_grid.max())
peaks = {}
for T in T_grid:
    wave, nu_lnu = _dust_nu_lnu(T, 1.8)
    peaks[T] = _peak_um(wave, nu_lnu)
    ax_T.loglog(wave * 1e-4, nu_lnu, color=plt.cm.viridis(norm_T(T)), lw=1.4)

norm_b = mpl.colors.Normalize(vmin=beta_grid.min(), vmax=beta_grid.max())
for beta in beta_grid:
    wave, nu_lnu = _dust_nu_lnu(30.0, beta)
    ax_b.loglog(wave * 1e-4, nu_lnu, color=plt.cm.viridis(norm_b(beta)), lw=1.4)

ax_T.text(
    0.03,
    0.05,
    f"FIR peak {peaks[T_grid[0]]:.0f} μm at {T_grid[0]:.0f} K, "
    f"{peaks[T_grid[-1]]:.0f} μm at {T_grid[-1]:.0f} K",
    transform=ax_T.transAxes,
    fontsize=9,
)

for ax in (ax_T, ax_b):
    ax.set(xlim=(40, 1000), ylim=(1e40, 1e45), ylabel=r"$\nu L_\nu$  [erg s$^{-1}$]")

ax_b.set_xlabel(r"Rest-frame wavelength $\lambda$ [$\mu$m]")
ax_b.set_xticks([40, 60, 100, 200, 400, 1000])
ax_b.set_xticklabels(["40", "60", "100", "200", "400", "1000"])
ax_b.xaxis.set_minor_locator(plt.NullLocator())

cb_T = fig.colorbar(plt.cm.ScalarMappable(norm=norm_T, cmap="viridis"), ax=ax_T, pad=0.01)
cb_T.set_label(r"$T_{\rm dust}$ [K]")
ax_T.set_title(r"$\beta = 1.8$ fixed", fontsize=10)
cb_b = fig.colorbar(plt.cm.ScalarMappable(norm=norm_b, cmap="viridis"), ax=ax_b, pad=0.01)
cb_b.set_label(r"$\beta$")
ax_b.set_title(r"$T_{\rm dust} = 30$ K fixed", fontsize=10)

plt.savefig("plot_mbb_temperature_beta_grid.png", dpi=150, bbox_inches="tight")

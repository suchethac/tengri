"""
UV-IR energy balance: absorbed = re-emitted
=============================================

The Charlot & Fall 2000 two-component dust model conserves energy:
every stellar photon absorbed by the dust must come back out as IR
re-emission. We sweep ``τ_diff`` from 0 to 2 mag and on each step
plot two quantities: the **absorbed stellar power** ``L_abs``, the
difference between the no-dust and the attenuated SED integrated over
all stellar light (λ < 8 μm, so the far-UV, optical and near-IR), and
the **integrated IR luminosity** ``L_IR(8–1000 μm)`` from the IR
re-emission template (Dale+2014 here).

The two agree to a few per cent on the diagonal. Only the UV part of the
absorbed power would not close the budget, because the optical and
near-IR light absorbed at large τ_diff is a large share of the energy.
Deviations from the diagonal indicate either model approximations or
numerical integration error.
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

ssp = tengri.load_ssp("mist_c3k_hr_chabrier_wNE")


def _build(tau_diff):
    return tengri.SEDModel.build(
        ssp,
        sfh={
            "type": "const",
            "all_params": tengri.Fixed(tengri.DEFAULT),
            "log_total_mass": 11.11,
            "start_gyr": 13.0,
            "end_gyr": 0.0,
        },
        dust_attenuation={
            "law": "power_law",
            "type": "two_component",
            "all_params": tengri.Fixed(tengri.DEFAULT),
            "tau_diff": tau_diff,
            "tau_bc": 1.5 * tau_diff,
        },
        dust_emission={"type": "dale2014", "all_params": tengri.Fixed(tengri.DEFAULT)},
        redshift=tengri.Fixed(0.05),
    )


ref_model = _build(0.0)
p_ref = dict(ref_model.spec.sample(jax.random.PRNGKey(0)))
out_ref = ref_model.predict(p_ref)
wave = np.asarray(out_ref.wave_rest)
nu = C_AA_PER_S / wave
sed_ref = np.asarray(out_ref.rest_sed())
stellar_band = wave < 8e4  # all stellar light; dust emission is negligible below 8 μm
ir_band = (wave > 8e4) & (wave < 1e7)


def _power_in_band(sed, band):
    nu_b = nu[band]
    order = np.argsort(nu_b)
    return float(np.trapezoid(sed[band][order], nu_b[order]))


L_stellar_ref = _power_in_band(sed_ref, stellar_band)

tau_grid = np.linspace(0.0, 2.0, 9)
L_abs, L_ir = np.empty_like(tau_grid), np.empty_like(tau_grid)

for i, tau in enumerate(tau_grid):
    model = _build(float(tau))
    p = dict(model.spec.sample(jax.random.PRNGKey(0)))
    out = model.predict(p)
    sed = np.asarray(out.rest_sed())
    L_abs[i] = L_stellar_ref - _power_in_band(sed, stellar_band)
    L_ir[i] = _power_in_band(sed, ir_band)

# Axis limits from the data: the diagonal runs from the lower to the upper limit.
lo = 10 ** np.floor(np.log10(min(L_abs.min(), L_ir.min())))
hi = 10 ** np.ceil(np.log10(max(L_abs.max(), L_ir.max())))
fig, ax = plt.subplots(figsize=(6.0, 5.0))
diag = np.array([lo, hi])
ax.plot(diag, diag, color="0.55", lw=0.7, ls="--", label=r"$L_{\rm IR} = L_{\rm abs}$")
sc = ax.scatter(L_abs, L_ir, c=tau_grid, cmap="viridis", s=44, lw=0.4, edgecolor="0.2", zorder=4)
ax.set(
    xscale="log",
    yscale="log",
    xlim=(lo, hi),
    ylim=(lo, hi),
    xlabel=r"$L_{\rm abs}^{\rm stellar}$  [erg s$^{-1}$]",
    ylabel=r"$L_{\rm IR}^{(8-1000\,\mu\mathrm{m})}$  [erg s$^{-1}$]",
)
ax.legend(frameon=False, fontsize=9, loc="upper left")
cbar = fig.colorbar(sc, ax=ax, pad=0.02)
cbar.set_label(r"$\tau_{\rm diff}$  [mag]")

fig.tight_layout()
plt.savefig("plot_uv_ir_energy_balance.png", dpi=150, bbox_inches="tight")

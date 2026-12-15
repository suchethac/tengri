"""
Birth-cloud vs diffuse-ISM dust: age dependence and parameter degeneracies
===========================================================================

The Charlot & Fall 2000 two-component dust model splits attenuation into a
birth-cloud component (``τ_bc``) that only the youngest stellar ages see, and
a diffuse-ISM component (``τ_diff``) that attenuates all stellar light. The two
are degenerate for an old population but separate cleanly for a young one.

All populations here are constant-SFR bursts of known age, built with the
non-nebular SSP library so that the nebular emission lines do not hide the
continuum attenuation.

Panels:

- Left: τ_bc sweep at fixed τ_diff = 0.2 (10 Myr burst; far-UV suppressed)
- Middle: τ_diff sweep at fixed τ_bc = 0.5 (10 Myr burst; full SED suppressed)
- Right: single-age bursts at 1 Myr to 1 Gyr with τ_bc = 1.0 and τ_diff = 0.3.
  Young stars feel both components; older stars are unaffected by τ_bc.

Reference: Charlot & Fall 2000, ApJ, 539, 718.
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

C_AA_PER_S = 2.998e18
BURST_YR = 0.01  # Gyr: 10 Myr constant-SFR burst in the sweeps

ssp = tengri.load_ssp("fsps_prsc_miles_chabrier")


def _burst(start_gyr, end_gyr):
    return {
        "type": "const",
        "all_params": tengri.Fixed(tengri.DEFAULT),
        "log_total_mass": 10.0,
        "start_gyr": start_gyr,
        "end_gyr": end_gyr,
    }


def _model(sfh, tau_diff, tau_bc):
    return tengri.SEDModel.build(
        ssp,
        sfh=sfh,
        dust_attenuation={
            "law": "power_law",
            "type": "two_component",
            "all_params": tengri.Fixed(tengri.DEFAULT),
            "tau_diff": tau_diff,
            "tau_bc": tau_bc,
            "slope": -0.7,
        },
        redshift=tengri.Fixed(0.05),
    )


def _nu_lnu(model):
    """Return (wave [Angstrom], nu L_nu [erg/s]) of the model at its own parameters."""
    p = dict(model.spec.sample(jax.random.PRNGKey(0)))
    out = model.predict(p)
    wave = np.asarray(out.wave_rest)
    return wave, C_AA_PER_S / wave * np.asarray(out.rest_sed())


def _limits(curves, span_dex=4.0):
    """Log y-limits: the peak of the curves down to ``span_dex`` decades below it."""
    top = max(np.max(c) for c in curves)
    return top * 10 ** (-span_dex), top * 3.0


burst = _burst(BURST_YR, 0.0)
tau_bc_vals = np.linspace(0.0, 2.0, 7)
tau_diff_vals = np.linspace(0.0, 1.5, 7)
norm_bc = mpl.colors.Normalize(vmin=tau_bc_vals.min(), vmax=tau_bc_vals.max())
norm_diff = mpl.colors.Normalize(vmin=tau_diff_vals.min(), vmax=tau_diff_vals.max())

sweep_bc = [(_nu_lnu(_model(burst, 0.2, float(t))), t) for t in tau_bc_vals]
sweep_diff = [(_nu_lnu(_model(burst, float(t), 0.5)), t) for t in tau_diff_vals]

fig, (ax_bc, ax_diff) = plt.subplots(
    1, 2, figsize=(11.5, 4.4), sharey=True, gridspec_kw={"wspace": 0.05}
)
for (wave, nu_lnu), tau in sweep_bc:
    ax_bc.loglog(wave, nu_lnu, color=plt.cm.viridis(norm_bc(tau)), lw=1.4)
for (wave, nu_lnu), tau in sweep_diff:
    ax_diff.loglog(wave, nu_lnu, color=plt.cm.viridis(norm_diff(tau)), lw=1.4)

ylim = _limits([c for (_, c), _ in sweep_bc + sweep_diff])
for ax in (ax_bc, ax_diff):
    ax.set(
        xlim=(900, 3e4),
        ylim=ylim,
        xlabel=r"Rest-frame wavelength $\lambda$ [$\mathrm{\AA}$]",
    )

ax_bc.set_ylabel(r"$\nu L_\nu$  [erg s$^{-1}$]")
for ax, text in (
    (ax_bc, r"sweep $\tau_{\rm bc}$, fixed $\tau_{\rm diff}=0.2$"),
    (ax_diff, r"sweep $\tau_{\rm diff}$, fixed $\tau_{\rm bc}=0.5$"),
):
    ax.text(
        0.05,
        0.93,
        text,
        transform=ax.transAxes,
        fontsize=9,
        color="0.15",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.7", lw=0.5),
    )

cb_bc = fig.colorbar(plt.cm.ScalarMappable(norm=norm_bc, cmap="viridis"), ax=ax_bc, pad=0.01)
cb_bc.set_label(r"$\tau_{\rm bc}$  [mag]")
cb_diff = fig.colorbar(plt.cm.ScalarMappable(norm=norm_diff, cmap="viridis"), ax=ax_diff, pad=0.01)
cb_diff.set_label(r"$\tau_{\rm diff}$  [mag]")

# --- Right panel: single-age bursts ---
TAU_BC = 1.0
TAU_DIFF = 0.3
AGES_GYR = [0.001, 0.01, 0.1, 1.0]
AGE_LABELS = ["1 Myr", "10 Myr", "100 Myr", "1 Gyr"]
colors_age = plt.cm.cool(np.linspace(0.2, 0.9, len(AGES_GYR)))

fig_age, ax_age = plt.subplots(figsize=(6.5, 4.2))
age_curves = []
for age, label, color in zip(AGES_GYR, AGE_LABELS, colors_age):
    # A burst 20% wide centered on the stated age, so the population is effectively single-aged.
    model = _model(_burst(1.1 * age, 0.9 * age), TAU_DIFF, TAU_BC)
    wave, nu_lnu = _nu_lnu(model)
    age_curves.append(nu_lnu)
    ax_age.loglog(wave, nu_lnu, color=color, lw=2.0, label=label)

ax_age.set(
    xlim=(900, 3e4),
    ylim=_limits(age_curves),
    xlabel=r"Rest-frame wavelength $\lambda$ [$\mathrm{\AA}$]",
    ylabel=r"$\nu L_\nu$  [erg s$^{-1}$]",
)
ax_age.legend(fontsize=9, frameon=True, loc="lower right", title="burst age")
ax_age.text(
    0.05,
    0.95,
    rf"Charlot & Fall 2000: $\tau_{{\rm bc}}={TAU_BC:.1f}$, $\tau_{{\rm diff}}={TAU_DIFF:.1f}$",
    transform=ax_age.transAxes,
    fontsize=9,
    verticalalignment="top",
    bbox=dict(boxstyle="round,pad=0.5", fc="white", ec="0.7", lw=0.5),
)
fig_age.tight_layout()

# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.1
#   kernelspec:
#     display_name: .venv
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Anatomy of an SED
#
# ## What you will do
# Build a panchromatic spectral energy distribution (SED) model with every major component enabled: stellar continuum, nebular emission, dust attenuation and re-emission, active galactic nucleus, radio, X-ray, and intergalactic medium absorption. You will then see how each component contributes to the total flux, from hard X-rays to radio wavelengths, and how individual parameters move the SED.
#
# ## What you need
# A bare-stellar stellar population synthesis grid (without nebular or dust emission) and a panchromatic filter set spanning ultraviolet through far-infrared.
#
# ## What you will have
# A framework for understanding which components matter where in the SED, and how to enable or disable each in your own models.
#
# ---
#
# A faithful SED is a composition of stellar continuum, nebular emission, dust attenuation and re-emission, active galactic nucleus, radio, X-ray, and intergalactic medium absorption. Tengri assembles all of these from a single nested-dictionary specification. The method `model.summary()` makes the composition explicit, and `citations.print_citations(model)` produces a bibliography ready for your methods section.

# %%
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"  # silence XLA/PjRt C++ INFO+WARNING logs

import logging
from copy import deepcopy

import jax
import matplotlib.pyplot as plt
import numpy as np


class _DropCacheRepairNotice(logging.Filter):
    """Drop the one-line JAX cache repair notice emitted at import; other records pass."""

    def filter(self, record):
        return not record.getMessage().startswith("Repaired ")


# The repair runs once per process when tengri is imported, and it is a housekeeping
# message rather than a result, so this notebook filters that one record only.
logging.getLogger("tengri.utils.jax_cache").addFilter(_DropCacheRepairNotice())
logging.getLogger("jax").setLevel(logging.ERROR)

from _plot_style import COMPONENT_COLORS, FIG_W_SINGLE, FIG_W_WIDE, readable_log, setup_style
from _setup import FIG_DIR, quiet

quiet()

import tengri
from tengri import (
    builders,
    citations,
    DEFAULT,
    Fixed,
    Observation,
    Photometry,
    recipes,
    SEDModel,
    Uniform,
)
from tengri.analysis.plotting import plot_filter_curves
from tengri.units import erg_per_s_to_lsun, lnu_to_llambda

setup_style()

# %% [markdown]
# ## Setup: bare-stellar SSP and panchromatic filters
#
# The Cue nebular backend requires a bare-stellar stellar population synthesis grid. The filter set spans GALEX through Herschel so every component has wavelengths where it contributes measurably.

# %%
ssp = tengri.load_ssp("fsps_prsc_miles_chabrier", download=True)

filters = [
    "galex_fuv",
    "galex_nuv",
    "sdss_u",
    "sdss_g",
    "sdss_r",
    "sdss_i",
    "sdss_z",
    "ukidss_y",
    "ukidss_j",
    "ukidss_h",
    "ukidss_k",
    "irac_36",
    "irac_45",
    "irac_58",
    "irac_80",
    "wise_w3",
    "wise_w4",
    "mips_24",
    "mips_70",
    "mips_160",
    "herschel_100",
    "herschel_160",
    "herschel_250",
    "herschel_350",
    "herschel_500",
]
obs = Observation(photometry=Photometry.from_names(filters))

# %% [markdown]
# ## The anatomy model
#
# One model at z = 0.1 with every component enabled: a delayed star formation history, two-component dust attenuation with Dale 2014 re-emission, Cue nebular emission, a multicolor disc with a SKIRTOR torus and an analytic narrow-line region, bell 2003 star-formation radio plus an AGN power law, a simple X-ray component, and Inoue intergalactic medium absorption. Every parameter is pinned so the figures are reproducible. The summary lists each block with its provenance.

# %%
anatomy = dict(
    sfh={
        "type": "dpl",
        "all_params": Fixed(DEFAULT),
        "log_total_mass": 10.72,
        "alpha": 0.9,
        "beta": 2.7,
        "tau_gyr": 13.2,
    },
    dust_attenuation={
        "type": "two_component",
        "law": "calzetti",
        "all_params": Fixed(DEFAULT),
        "tau_bc": 0.8,
        "tau_diff": 0.3,
    },
    # The CIGALE variant of the Dale 2014 template. The radio block below supplies the
    # star-forming synchrotron that the plain template also carries, so this avoids
    # counting it twice.
    dust_emission={"type": "dale2014_cigale", "all_params": Fixed(DEFAULT), "alpha_dale": 2.2},
    neb={"type": "cue", "ionizing_combine": "per_age", "all_params": Fixed(DEFAULT)},
    agn={
        "type": "composable",
        "all_params": Fixed(DEFAULT),
        "disc": {"type": "multicolor", "all_params": Fixed(DEFAULT), "log_lbol": 10.5},
        "torus": {
            "type": "skirtor",
            "all_params": Fixed(DEFAULT),
            "tau_skirtor": 5.0,
            "torus_frac": 0.5,
        },
        "nlr": {"type": "analytic", "all_params": Fixed(DEFAULT)},
        "blr": {"type": "none", "all_params": Fixed(DEFAULT)},
    },
    radio={"sf": {"type": "bell2003"}, "agn": {"type": "powerlaw"}, "all_params": Fixed(DEFAULT)},
    xray={"type": "simple", "all_params": Fixed(DEFAULT)},
    igm={"type": "inoue"},
    redshift=Fixed(0.1),
)

model = SEDModel.build(ssp_data=ssp, observation=obs, **anatomy)
print(model.summary())

# %% [markdown]
# ## Citations from the assembled model

# %%
citations.print_citations(model)

# %% [markdown]
# ## Panchromatic anatomy
#
# Every component is drawn on one rest-frame wavelength grid. The stellar components share the stellar color, and each physical component has one color throughout this notebook. The dashed curve is the stellar continuum before dust, and the dash-dot and dotted curves are the X-ray component at two column densities. The title gives the surviving stellar mass as a power of ten, the star formation rate averaged over the last 100 Myr and the AGN bolometric luminosity, all read from the prediction.

# %%
params = model.spec.sample(jax.random.PRNGKey(0))
pred = model.predict(params)
comp = {key: np.asarray(val) for key, val in pred.sed.components.items()}
wave_aa = np.asarray(pred.wave_rest)  # Å
wave_um = wave_aa / 1e4


def nu_lnu(wave, lnu):
    """nu*L_nu [erg/s] on a wavelength grid [Angstrom].

    nu*L_nu and lambda*L_lambda are the same quantity, so the public unit conversion
    gives it without hand-rolling a speed-of-light literal.
    """
    return wave * lnu_to_llambda(lnu, wave)


def nu_lnu_lsun(lnu):
    return erg_per_s_to_lsun(nu_lnu(wave_aa, lnu))


sed_stars = np.asarray(comp["sed_intrinsic"])
sed_total = np.asarray(pred.rest_sed())

# The X-ray component is X-ray binaries plus hot gas plus the AGN corona at the
# default column N_H = 1e20; the obscured curve is the same model at N_H = 1e23.
sed_xray_unobs = comp["sed_xray"]
obscured = deepcopy(anatomy)
obscured["xray"]["log_nh"] = 23.0
pred_obscured = SEDModel.build(ssp_data=ssp, observation=obs, **obscured).predict(params)
sed_xray_obsc = np.asarray(pred_obscured.sed.components["sed_xray"])

CURVES = [
    (sed_stars, "Stars, intrinsic (no dust)", COMPONENT_COLORS["stellar"], "--", 1.1),
    (comp["sed_attenuated"], "Stars, attenuated", COMPONENT_COLORS["stellar"], "-", 1.6),
    (comp["sed_nebular"], "Nebular (Cue: continuum + lines)", COMPONENT_COLORS["nebular"], "-", 1.0),
    (comp["sed_dust_ir"], "Dust emission (Dale 2014)", COMPONENT_COLORS["dust_emission"], "-", 1.4),
    (comp["sed_agn"], "AGN (disc + SKIRTOR torus + NLR)", COMPONENT_COLORS["agn"], "-", 1.4),
    (comp["sed_radio"], "Radio (SF + AGN)", COMPONENT_COLORS["radio"], "-", 1.4),
    (sed_xray_unobs, r"X-ray, $N_{\rm H}=10^{20}\,$cm$^{-2}$", COMPONENT_COLORS["xray"], "-.", 1.4),
    (sed_xray_obsc, r"X-ray, $N_{\rm H}=10^{23}\,$cm$^{-2}$ (obscured)", COMPONENT_COLORS["xray"], ":", 1.8),
]

# Rest-frame regimes [micrometers] with pale alternating tints behind the SED.
BANDS = [
    ("Hard\nX-ray", 1e-4, 1.24e-3),
    ("Soft\nX-ray", 1.24e-3, 1.24e-2),
    ("EUV", 1.24e-2, 0.0912),
    ("FUV", 0.0912, 0.15),
    ("UV", 0.15, 0.30),
    ("Optical", 0.30, 0.75),
    ("NIR", 0.75, 5.0),
    ("MIR", 5.0, 8.0),
    ("Dust\n8-1000 μm", 8.0, 1000.0),
    ("Radio\nto 10 cm", 1000.0, 1e5),
]

fig, ax = plt.subplots(figsize=(FIG_W_WIDE, 6.2))
ax.set_xscale("log")
ax.set_yscale("log")
band_cmap = plt.colormaps["tab20c"]
for i, (name, w0, w1) in enumerate(BANDS):
    ax.axvspan(w0, w1, color=band_cmap(i / len(BANDS)), alpha=0.12, lw=0, zorder=0)
    ax.text(np.sqrt(w0 * w1), 0.97, name, transform=ax.get_xaxis_transform(), ha="center",
            va="top", fontsize=8, color="0.35", style="italic")

for sed, label, color, ls, lw in CURVES:
    y = nu_lnu_lsun(sed)
    if y is None:
        continue
    mask = (np.asarray(sed) > 0) & np.isfinite(y)
    ax.plot(wave_um[mask], y[mask], color=color, ls=ls, lw=lw, label=label, zorder=3)
ax.plot(wave_um, nu_lnu_lsun(sed_total), color="k", lw=2.6, label="Total model", zorder=4)

for lam_aa, txt in [(912.0, "Lyman limit"), (3646.0, "Balmer break")]:
    lam_um = lam_aa / 1e4
    ax.axvline(lam_um, color="0.5", ls=":", lw=0.8, zorder=1)
    ax.text(lam_um, 0.03, txt, transform=ax.get_xaxis_transform(), fontsize=7, color="0.3",
            ha="center", va="bottom", rotation=90,
            bbox=dict(fc="white", ec="none", alpha=0.8, pad=1.0))

ax.set_xlim(1e-4, 1e5)
ymax = float(np.nanmax(nu_lnu_lsun(sed_total)))
ax.set_ylim(ymax * 1e-9, ymax * 30)
ax.set_xlabel(r"rest-frame wavelength $\lambda$  [$\mu$m]")
ax.set_ylabel(r"$\nu L_\nu$  [$L_\odot$]")
secax = ax.secondary_xaxis("top", functions=(lambda w: 2.998e14 / w, lambda f: 2.998e14 / f))
secax.set_xlabel(r"rest-frame frequency $\nu$  [Hz]")

m_star_log = float(np.log10(pred.stellar_mass_surviving))
sfr = float(pred.sfr_100myr)
log_lagn = float(np.log10(pred.properties["L_agn_bol_lsun"]))
ax.set_title(
    rf"$M_\star = 10^{{{m_star_log:.1f}}}\,M_\odot$, "
    rf"SFR $= {sfr:.0f}\,M_\odot\,$yr$^{{-1}}$, "
    rf"$\log L_{{\rm bol}}^{{\rm AGN}} = {log_lagn:.1f}$ (z = 0.1)",
    fontsize=11,
)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=4, frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(FIG_DIR / "02_anatomy_moneyshot.png", dpi=300, bbox_inches="tight")

# %% [markdown]
# ## Which component dominates where
#
# The stacked areas give each component's share of the summed rest-frame $L_\nu$ at every wavelength in the range that carries flux. The strip above shows the observed-frame transmission of six filters, for orientation. The cell prints the wavelengths at which the dominant component changes, and the largest mismatch between the component sum and the total model.

# %%
wave_um_ms = np.asarray(comp["wavelength"]) / 1e4

STACK = [
    ("sed_attenuated", "Stars, attenuated", COMPONENT_COLORS["stellar"]),
    ("sed_nebular", "Nebular (continuum + lines)", COMPONENT_COLORS["nebular"]),
    ("sed_dust_ir", "Dust emission", COMPONENT_COLORS["dust_emission"]),
    ("sed_agn", "AGN", COMPONENT_COLORS["agn"]),
    ("sed_radio", "Radio", COMPONENT_COLORS["radio"]),
    ("sed_xray", "X-ray", COMPONENT_COLORS["xray"]),
]
parts = np.clip(np.stack([np.asarray(comp[key]) for key, _, _ in STACK]), 0.0, None)
denom = parts.sum(axis=0)
frac = parts / np.maximum(denom, 1e-300)
WINDOW = (wave_um_ms >= 1e-4) & (wave_um_ms < 1e5)
keep = (denom > 1e-8 * denom.max()) & WINDOW
dominant = np.argmax(parts, axis=0)

# Dominance over 0.5 dex bins: emission-line structure makes the per-wavelength argmax
# flicker, so the crossovers are read from the summed components in each bin.
BIN_EDGES_LOG = np.arange(-4.0, 5.01, 0.5)  # log10 rest wavelength [um]
sel = np.flatnonzero(keep)
bin_id = np.digitize(np.log10(wave_um_ms[sel]), BIN_EDGES_LOG)
bin_dominant = []
for b in np.unique(bin_id):
    members = sel[bin_id == b]
    sums = parts[:, members].sum(axis=1)
    top = int(np.argmax(sums))
    lo_um = 10.0 ** BIN_EDGES_LOG[b - 1]
    hi_um = 10.0 ** BIN_EDGES_LOG[b] if b < len(BIN_EDGES_LOG) else wave_um_ms[sel].max()
    bin_dominant.append(top)
    print(
        f"{lo_um:9.3g} to {hi_um:9.3g} um: {STACK[top][1]:<30} "
        f"share {sums[top] / sums.sum():5.2f}"
    )
bin_ids = np.unique(bin_id)
for k in np.flatnonzero(np.diff(bin_dominant) != 0):
    edge_um = 10.0 ** BIN_EDGES_LOG[bin_ids[k + 1] - 1]
    print(
        f"crossover near {edge_um:.3g} um: {STACK[bin_dominant[k]][1]} -> {STACK[bin_dominant[k + 1]][1]}"
    )
total_model = np.asarray(comp["sed_total"])
print(
    "max |sum(components) - total| / total:",
    float(np.max(np.abs(denom - total_model) / np.maximum(total_model, 1e-300))),
)

FILTERS_FRAC = ["galex_fuv", "sdss_r", "ukidss_k", "irac_58", "wise_w4", "herschel_250"]
fig, (ax_f, ax) = plt.subplots(
    2, 1, figsize=(FIG_W_SINGLE + 3.3, 7.6), gridspec_kw=dict(height_ratios=[1, 2.6], hspace=0.28)
)
plot_filter_curves(FILTERS_FRAC, ax=ax_f, normalize=True, label_filters=False)
filter_lines = [ln for ln in ax_f.get_lines() if ln.get_linestyle() == "-"]  # dotted: centers
assert len(filter_lines) == len(FILTERS_FRAC)
for name, artist in zip(FILTERS_FRAC, filter_lines):
    artist.set_xdata(np.asarray(artist.get_xdata()) / 1e4)
    artist.set_label(name)
ax_f.set_xscale("log")
ax_f.set_xlim(1e-1, 1e3)
ax_f.set_ylim(0, 1.05)
ax_f.set_xlabel(r"observed-frame wavelength $\lambda$  [$\mu$m]", fontsize=9)
ax_f.set_ylabel("transmission", fontsize=9)
ax_f.legend(ncol=6, frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, 1.28))
ax.stackplot(
    wave_um_ms[keep],
    frac[:, keep],
    colors=[c for _, _, c in STACK],
    labels=[lab for _, lab, _ in STACK],
    alpha=0.85,
    lw=0,
)
ax.set_xscale("log")
ax.set_xlim(1e-4, 1e5)
ax.set_ylim(0, 1)
ax.set_xlabel(r"rest-frame wavelength $\lambda$  [$\mu$m]")
ax.set_ylabel(r"fraction of summed $L_\nu$")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3, frameon=False, fontsize=9)
fig.align_ylabels([ax_f, ax])
fig.savefig(FIG_DIR / "02_anatomy_fractions.png", dpi=300, bbox_inches="tight")

# %% [markdown]
# ## Four sweeps, one knob at a time
#
# Each panel changes one block of the model and holds everything else at the values in the base recipe. The vertical scale of each panel is set by the data in its wavelength window.

# %%
base = recipes.star_forming_photometry()
base["sfh"]["all_params"] = Fixed(DEFAULT)
base["dust_attenuation"]["other_params"] = Fixed(DEFAULT)
base["dust_emission"]["all_params"] = Fixed(DEFAULT)
base["redshift"] = Fixed(0.5)

SWEEP_WINDOW_UM = (0.05, 30.0)


def _ylim_from_data(ax, pairs, pad_dex=0.3):
    """Set the y-range from the positive values of ``(wave, y)`` pairs in the sweep window."""
    vals = []
    for w, y in pairs:
        y = np.asarray(y)
        in_window = (w / 1e4 >= SWEEP_WINDOW_UM[0]) & (w / 1e4 <= SWEEP_WINDOW_UM[1])
        good = in_window & np.isfinite(y) & (y > 0)
        vals.append(y[good])
    v = np.concatenate(vals)
    ax.set_ylim(v.min() * 10**-pad_dex, v.max() * 10**pad_dex)


def _style_sweep_axis(ax, ylabel, title):
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(*SWEEP_WINDOW_UM)
    ax.set_xlabel(r"$\lambda$ [$\mu$m]")
    ax.set_ylabel(ylabel)
    ax.set_title(title)


fig, axes = plt.subplots(2, 2, figsize=(FIG_W_WIDE, 7.6), constrained_layout=True)

# (a) SFH shape: SED per history, with the star formation rate history in an inset.
ax = axes[0, 0]
sfh_pairs = []
sfh_colors = {"exponential": "#d97a3a", "delayed-exp": "#c8377d", "DPL": "#3a76d9"}
sfh_builders = {
    "exponential": builders.sfh.exp,
    "delayed-exp": builders.sfh.dexp,
    "DPL": builders.sfh.dpl,
}
ax_in = ax.inset_axes([0.6, 0.56, 0.37, 0.36])
for label, make in sfh_builders.items():
    cfg = deepcopy(base)
    cfg["sfh"] = make(all_params=Fixed(DEFAULT))
    m = SEDModel.build(ssp_data=ssp, observation=obs, **cfg)
    p = m.spec.sample(jax.random.PRNGKey(0))
    pred_m = m.predict(p)
    w = np.asarray(pred_m.wave_rest)
    sed_nu = nu_lnu(w, np.asarray(pred_m.rest_sed()))
    ax.plot(w / 1e4, sed_nu, label=label, color=sfh_colors[label], lw=1.3)
    sfh_pairs.append((w, sed_nu))
    hist = m.predict_sfh(p)
    t_gyr = np.asarray(hist["t_gyr"])
    sfr_t = np.asarray(hist["sfr_mean"])
    formed = float(m.predict_properties(p, names=("stellar_mass",))["stellar_mass"])
    print(f"{label}: mass formed = {formed:.3e} Msun")
    ax_in.plot(t_gyr, sfr_t, color=sfh_colors[label], lw=1.2)
ax_in.invert_xaxis()
ax_in.set_xlabel("lookback time [Gyr]", fontsize=7)
ax_in.set_ylabel(r"SFR [$M_\odot$ yr$^{-1}$]", fontsize=7)
ax_in.tick_params(labelsize=6)
_style_sweep_axis(ax, r"$\nu L_\nu$ [erg/s]", "SFH shape")
_ylim_from_data(ax, sfh_pairs)
ax.set_ylim(ax.get_ylim()[0], ax.get_ylim()[1] * 10**1.0)  # headroom for the inset
ax.legend(frameon=False, fontsize=8, loc="upper left")

# (b) Birth-cloud optical depth: ratio to the tau = 0 spectrum.
ax = axes[0, 1]
tau_grid = [0.0, 0.5, 1.0, 2.0, 3.0]
cmap = plt.colormaps["viridis"]
cfg = deepcopy(base)
cfg["dust_attenuation"]["tau_bc"] = Uniform(0.0, 3.0)  # tau_bc is a free parameter here
m = SEDModel.build(ssp_data=ssp, observation=obs, **cfg)
p = m.spec.sample(jax.random.PRNGKey(0))
w_ref, sed_ref = None, None
ratio_pairs = []
for tau, col in zip(tau_grid, cmap(np.linspace(0.15, 0.85, len(tau_grid)))):
    pred_m = m.predict({**p, "dust_tau_bc": tau})
    w = np.asarray(pred_m.wave_rest)
    sed = np.asarray(pred_m.rest_sed())
    if sed_ref is None:
        w_ref, sed_ref = w, sed
    ratio = sed / sed_ref
    ax.plot(w / 1e4, ratio, color=col, lw=1.2, label=rf"$\tau_{{\rm BC}}={tau:g}$")
    ratio_pairs.append((w, ratio))
_style_sweep_axis(ax, r"ratio to $\tau_{\rm BC}=0$", r"Birth-cloud optical depth")
_ylim_from_data(ax, ratio_pairs)
ax.legend(frameon=False, fontsize=8, ncol=2, loc="lower left")

# (c) AGN bolometric luminosity: the AGN component alone.
ax = axes[1, 0]
log_lbol_grid = [9.5, 10.0, 10.5, 11.0, 11.5]
cmap = plt.colormaps["plasma"]
cfg = deepcopy(base)
cfg["agn"] = {
    "type": "composable",
    "all_params": Fixed(DEFAULT),  # unprovided sub-blocks (nlr/blr/feii/atten) stay fixed
    "disc": {"type": "multicolor", "all_params": Fixed(DEFAULT), "log_lbol": Uniform(9.0, 12.0)},
    "torus": {"type": "nenkova", "all_params": Fixed(DEFAULT)},
}
m = SEDModel.build(ssp_data=ssp, observation=obs, **cfg)
p = m.spec.sample(jax.random.PRNGKey(0))
agn_pairs = []
for log_lbol, col in zip(log_lbol_grid, cmap(np.linspace(0.15, 0.85, len(log_lbol_grid)))):
    pred_m = m.predict({**p, "agn_log_lbol": log_lbol})
    w = np.asarray(pred_m.wave_rest)
    sed_agn = np.asarray(pred_m.sed.components["sed_agn"])
    l_bol = float(np.log10(pred_m.properties["L_agn_bol_lsun"]))
    print(f"input log L_AGN = {log_lbol:g}: total log L_bol = {l_bol:.2f} Lsun")
    nu_sed = nu_lnu(w, sed_agn)
    ax.plot(w / 1e4, nu_sed, color=col, lw=1.3, label=rf"$\log L_{{\rm AGN}}={log_lbol:g}$")
    agn_pairs.append((w, nu_sed))
_style_sweep_axis(ax, r"$\nu L_\nu$ [erg/s]", "AGN component, varying bolometric luminosity")
_ylim_from_data(ax, agn_pairs)
ax.legend(frameon=False, fontsize=8, ncol=1, loc="lower right")

# (d) Redshift: same intrinsic spectrum, different IGM attenuation and observed wavelengths.
ax = axes[1, 1]
z_grid = [0.0, 1.0, 3.0, 6.0]
cmap = plt.colormaps["cividis"]
z_pairs = []
for z, col in zip(z_grid, cmap(np.linspace(0.15, 0.85, len(z_grid)))):
    cfg = deepcopy(base)
    cfg["redshift"] = Fixed(z)
    cfg["igm"] = {"type": "inoue"} if z > 0 else {"type": "none"}
    m = SEDModel.build(ssp_data=ssp, observation=obs, **cfg)
    p = m.spec.sample(jax.random.PRNGKey(0))
    pred_z = m.predict(p)
    w_obs = np.asarray(pred_z.wave_obs)  # observed-frame wavelength [Å]
    nu_obs = nu_lnu(w_obs, np.asarray(pred_z.obs_sed()))
    ax.plot(w_obs / 1e4, nu_obs, color=col, lw=1.2, label=rf"$z={z:g}$")
    z_pairs.append((w_obs, nu_obs))
_style_sweep_axis(ax, r"$\nu L_\nu$ [erg/s]", "Redshift and IGM")
ax.set_xlabel(r"$\lambda_{\rm obs}$ [$\mu$m]")
_ylim_from_data(ax, z_pairs)
ax.legend(frameon=False, fontsize=8, loc="lower left")

fig.savefig(FIG_DIR / "02_anatomy_sweeps.png", dpi=300, bbox_inches="tight")

# %% [markdown]
# ## Warm molecular hydrogen and the dust mass
#
# The optional `molecular` group adds the eight pure rotational lines of H₂, S(0) at 28.2 μm to S(7) at 5.5 μm. Here it is switched on for the same galaxy with $10^8\,M_\odot$ of H₂ between 100 and 2000 K, which is the warm gas only, not the total molecular mass. The lines have their own silicate screen, set by the optical depth at 9.7 μm, and the lower panel shows them with and without it.
#
# This section also uses the Draine & Li (2007) dust templates in place of Dale 2014. They give the infrared emission per unit dust mass, so the model can report `log_dust_mass`; the Dale 2014 templates have no mass normalization, and asking them for a dust mass raises an error.

# %%
with_h2 = deepcopy(anatomy)
with_h2["dust_emission"] = {"type": "draine_li2007", "all_params": Fixed(DEFAULT)}
with_h2["molecular"] = {
    "h2": {
        "type": "powerlaw",
        "all_params": Fixed(DEFAULT),
        "log_mass": 8.0,
        "tau_si": Uniform(0.0, 5.0),  # varied below
    }
}
model_h2 = SEDModel.build(ssp_data=ssp, observation=obs, **with_h2)
p_h2 = model_h2.spec.sample(jax.random.PRNGKey(0))

H2_LINES = tengri.LineList.from_names([f"H2_S{i}" for i in range(8)])
MIR_UM = (4.8, 32.0)

fig, (ax, ax_h2) = plt.subplots(
    2, 1, figsize=(FIG_W_WIDE, 7.0), sharex=True, gridspec_kw=dict(hspace=0.07)
)
for tau, color, ls in [(0.0, "#b5523b", "-"), (2.0, "#3b6fb5", "--")]:
    pred_h2 = model_h2.predict({**p_h2, "mol_h2_tau_si": tau})
    w_um = np.asarray(pred_h2.wave_rest) / 1e4
    mir = (w_um >= MIR_UM[0]) & (w_um <= MIR_UM[1])
    w_aa = np.asarray(pred_h2.wave_rest)
    lines = erg_per_s_to_lsun(
        nu_lnu(w_aa, np.asarray(pred_h2.sed.components["sed_molecular"]))
    )
    if tau == 0.0:
        total = erg_per_s_to_lsun(nu_lnu(w_aa, np.asarray(pred_h2.rest_sed())))
        ax.plot(w_um[mir], total[mir], color="k", lw=1.4, label="Total model")
        ax.plot(w_um[mir], (total - lines)[mir], color="0.6", lw=1.4, label=r"Total without H$_2$")
        peak = lines[mir].max()
    ax_h2.plot(w_um[mir], lines[mir], color=color, ls=ls, lw=1.3, label=rf"$\tau_{{9.7}}={tau:g}$")
ax_h2.set_ylim(peak * 1e-3, peak * 6)
for name, wave_line in zip(H2_LINES.names, np.asarray(H2_LINES.wavelengths) / 1e4):
    ax_h2.text(wave_line, peak * 2.5, f"S({name[-1]})", ha="center", fontsize=9, color="0.3")
for a in (ax, ax_h2):
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_ylabel(r"$\nu L_\nu$  [$L_\odot$]")
ax.legend(frameon=False, fontsize=9, loc="upper right")
ax_h2.legend(frameon=False, fontsize=9, loc="center", bbox_to_anchor=(0.8, 0.5))
ax_h2.set_xlim(*MIR_UM)
ax_h2.set_xticks([5, 7, 10, 15, 20, 30], labels=["5", "7", "10", "15", "20", "30"])
ax_h2.xaxis.set_minor_formatter(plt.NullFormatter())
ax_h2.set_xlabel(r"rest-frame wavelength $\lambda$  [$\mu$m]")
fig.savefig(FIG_DIR / "02_anatomy_h2.png", dpi=300, bbox_inches="tight")

log_mdust = float(model_h2.predict_properties(p_h2, names=("log_dust_mass",))["log_dust_mass"])
print(f"log10 dust mass = {log_mdust:.2f} [Msun] (Draine & Li 2007)")

# %% [markdown]
# ## Editing a built model: `spec.to_groups()`
#
# Extract the model's configuration, edit a parameter, and rebuild it.

# %%
groups = model.spec.to_groups()
groups["dust_attenuation"]["tau_bc"] = Fixed(1.5)  # double the birth-cloud opacity
model_edited = SEDModel.build(ssp_data=ssp, observation=obs, **groups)
print(model_edited.summary())

# %% [markdown]
# ## What each layer does
#
# - **Stellar continuum.** Differentiable Stellar Population Synthesis integration of an SFH and metallicity history onto an age × wavelength grid, summed to intrinsic L_ν.
# - **Dust attenuation.** Birth-cloud (Calzetti) and diffuse interstellar medium optical depths reshape the ultraviolet to near-infrared. Absorbed energy is tracked as L_ir. The two-component group also routes each emission source through specified screens: nebular_screen (default birth cloud), shock_screen (default diffuse), and agn_screen (default none).
# - **Dust emission.** Dale 2014, Draine–Li, or THEMIS templates re-radiate L_ir from 8 to 1000 micrometers.
# - **Nebular.** Cue, a neural emulator trained on Cloudy 22.00, yields photoionized continuum and emission lines from ionization parameter and conditions.
# - **Molecular gas.** Optional, and off in the anatomy model: H₂ rotational lines S(0) to S(7) from gas with a power-law temperature distribution and non-LTE level populations, behind a silicate screen of their own.
# - **AGN.** Disc (multicolor, Kubota–Done, ADAF, or power-law), torus (SKIRTOR, Nenkova, CAT3D, Silva04, or toy), narrow-line region (Cue), and broad-line region (qsogen).
# - **Radio.** Free-free and synchrotron emission from the infrared to radio correlation, plus an optional AGN power-law.
# - **X-ray.** Lusso & Risaliti 2017 L_2500 to L_2keV conversion with optional ADAF or Comptonization refinements.
# - **IGM.** Inoue 2014 Lyman-alpha forest opacity for z greater than 0.

# %% [markdown]
# ## The same galaxy at several redshifts
#
# Each curve is one galaxy observed at a different redshift, normalized to its own peak so that the shapes can be compared. The dotted line marks Lyman alpha at each redshift, and the IGM transmission below shows how the Lyman forest removes flux blueward of it. At the lowest redshift the IGM removes little flux; at the highest, almost all of the flux shortward of Lyman alpha is absorbed. A band on the blue side of Lyman alpha loses most of its flux, so the filter set determines which redshift range the bluest bands can constrain.

# %%
Z_SHOW = [0.5, 2.0, 4.0, 6.0]
fig, (ax, ax_t) = plt.subplots(
    2, 1, figsize=(FIG_W_SINGLE + 2.3, 7.2), sharex=True, gridspec_kw=dict(height_ratios=[2.2, 1], hspace=0.07)
)
cmap = plt.colormaps["magma"]
for z, col in zip(Z_SHOW, cmap(np.linspace(0.15, 0.75, len(Z_SHOW)))):
    cfg = deepcopy(base)
    cfg["redshift"] = Fixed(z)
    cfg["igm"] = {"type": "inoue"}
    m = SEDModel.build(ssp_data=ssp, observation=obs, **cfg)
    pred_z = m.predict(m.spec.sample(jax.random.PRNGKey(0)))
    w_obs = np.asarray(pred_z.wave_obs)  # observed-frame wavelength [Angstrom]
    nu_lnu_obs = nu_lnu(w_obs, np.asarray(pred_z.obs_sed()))  # erg/s
    from tengri.components.igm.igm import igm_transmission

    trans = np.asarray(igm_transmission(w_obs, z))
    ok = nu_lnu_obs > 1e-12 * nu_lnu_obs.max()
    ax.plot(w_obs[ok] / 1e4, nu_lnu_obs[ok] / nu_lnu_obs[ok].max(), color=col, lw=1.3, label=rf"$z={z:g}$")
    ax_t.plot(w_obs / 1e4, trans, color=col, lw=1.3)
    ax.axvline(1216.0 * (1.0 + z) / 1e4, color=col, ls=":", lw=0.8)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_ylim(10**-4.5, 1.5)
ax.set_ylabel(r"$\nu L_\nu$  (peak = 1)")
ax.set_title("Observed-frame SED of one galaxy (dotted: Ly$\\alpha$ at each $z$)")
ax.legend(frameon=False, fontsize=9, loc="lower right")
ax_t.set_ylim(0, 1.05)
ax_t.set_ylabel("IGM transmission")
ax_t.set_xlabel(r"observed wavelength $\lambda_{\rm obs}$  [$\mu$m]")
ax_t.set_xlim(0.1, 10.0)
fig.savefig(FIG_DIR / "02_anatomy_redshift.png", dpi=300, bbox_inches="tight")

# %% [markdown]
# The next notebook, [`03_discovering_the_menu.py`](03_discovering_the_menu.py), shows how to discover every available component variant from inside Python.

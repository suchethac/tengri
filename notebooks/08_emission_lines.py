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
# # Emission lines and BPT diagnostics
#
# ## What you will do
# Build forward models for a young, an intermediate and an old galaxy, compute their emission-line fluxes, and place them on a BPT diagram. A grid of photoionization models, varying the ionization parameter and the gas-phase metallicity, is drawn on the same plane, so each galaxy's position can be read as a statement about its nebula. You will also compare the model's intrinsic Hα luminosity against the Kennicutt (1998) calibration.
#
# ## What you need
# A bare-stellar SSP grid, a nebular backend with line-emission capability (Cue), and familiarity with ionization diagrams.
#
# ## What you will have
# Line fluxes and SFRs for three galaxies, a BPT diagram with the photoionization grid, and the intrinsic Hα-to-SFR ratio as a function of specific SFR and ionization parameter.
#
# ---
#
# The nebular backend produces both continuum and discrete line fluxes. Cue is a neural emulator of CLOUDY, and it is trained over a bounded range of ionization parameter and gas metallicity. The grids below stay inside that range.

# %%
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"  # suppress XLA/PjRt C++ INFO+WARNING logs
os.environ.setdefault("TENGRI_NO_BACKGROUND_COMPILE", "1")

import jax
import matplotlib.pyplot as plt
import numpy as np

import tengri as tg
from tengri import Fixed, Observation, Parameters, SEDModel, Uniform, cosmology
from tengri.components.nebular.cue import CUE_TRAINED_LOG_U, CUE_TRAINED_LOG_Z_GAS
from tengri.observation import Photometry
from _plot_style import C_DATA, C_POST, C_TRUTH, FIG_W_SINGLE, FIG_W_WIDE, setup_style
from _setup import FIG_DIR

setup_style()
jax.config.update("jax_enable_x64", True)

# Cue needs a bare-stellar SSP (no baked-in nebular emission).
ssp_data = tg.load_ssp("fsps_prsc_miles_chabrier", download=True)
print(f"SSP: {ssp_data.ssp_flux.shape[0]} Z × {ssp_data.ssp_flux.shape[1]} ages × {ssp_data.ssp_flux.shape[-1]} λ")

# The 12 photometric bands of the quickstart; the spectra below need no photometry.
PHOT_BANDS = [
    "galex_fuv",
    "galex_nuv",
    "sdss_u",
    "sdss_g",
    "sdss_r",
    "sdss_i",
    "sdss_z",
    "2mass_j",
    "2mass_h",
    "2mass_ks",
    "wise_w1",
    "wise_w2",
]
obs = Observation(photometry=Photometry.from_names(PHOT_BANDS))

# %% [markdown]
# ## Three galaxies
#
# Each galaxy has a truncated-skew-normal star-formation history and its own nebula. The
# three differ in when star formation peaked and in the ionization parameter and gas
# metallicity of the gas. The SFH is truncated at the age of the universe at the
# redshift of the galaxies, so no stars are assigned to times before the Big Bang.

# %%
Z_REF = 0.1
T_COSMIC = float(cosmology.age_at_z(Z_REF))  # Gyr

COMMON = dict(
    mean_sfh_type="tsnorm",
    sfh_tsnorm_log_total_mass=Fixed(10.0),
    sfh_tsnorm_skew=Fixed(0.1),
    sfh_tsnorm_trunc=Fixed(T_COSMIC),
    dust_slope=Fixed(-0.7),
    nebular_cue=True, cue_ionizing_combine="per_age",
    redshift=Fixed(Z_REF),
)
GALAXY_KW = {
    "young": dict(
        **COMMON,
        sfh_tsnorm_peak_lbt_gyr=Fixed(0.3),
        sfh_tsnorm_width_gyr=Fixed(1.0),
        met_logzsol=Fixed(-0.3),
        dust_tau_bc=Fixed(0.3),
        dust_tau_diff=Fixed(0.2),
        neb_logU=Fixed(-2.0),
        neb_logZ_gas=Fixed(0.0),
    ),
    "intermediate": dict(
        **COMMON,
        sfh_tsnorm_peak_lbt_gyr=Fixed(2.0),
        sfh_tsnorm_width_gyr=Fixed(3.0),
        met_logzsol=Fixed(-0.2),
        dust_tau_bc=Fixed(0.5),
        dust_tau_diff=Fixed(0.3),
        neb_logU=Fixed(-2.5),
        neb_logZ_gas=Fixed(0.0),
    ),
    "old": dict(
        **COMMON,
        sfh_tsnorm_peak_lbt_gyr=Fixed(8.0),
        sfh_tsnorm_width_gyr=Fixed(2.0),
        met_logzsol=Fixed(0.1),
        dust_tau_bc=Fixed(0.8),
        dust_tau_diff=Fixed(0.4),
        neb_logU=Fixed(-3.25),
        neb_logZ_gas=Fixed(0.25),
    ),
}
GALAXY_SPECS = {name: Parameters(**kw) for name, kw in GALAXY_KW.items()}
GALAXY_COLORS = {"young": "#2a9d8f", "intermediate": "#d17a22", "old": "#6a4c93"}
SEEDS = {"young": 100, "intermediate": 101, "old": 102}
MODELS = {}
PARAMS = {}
for name, spec in GALAXY_SPECS.items():
    MODELS[name] = SEDModel(spec, ssp_data, observation=obs)
    PARAMS[name] = spec.sample(jax.random.PRNGKey(SEEDS[name]))

# %% [markdown]
# ## Star formation rates and line fluxes
#
# **Emission line wavelengths are vacuum** (Hα = 6564.61 Å, not the air value). Gas-phase
# metallicity (`neb_logZ_gas`) is a separate parameter from stellar metallicity
# (`met_logzsol`) and does not track it. The table gives the observed fluxes, after dust
# attenuation, in erg s⁻¹ cm⁻².

# %%
LINE_TARGETS = np.array([4861.33, 5007.24, 6564.61, 6584.47])  # Hβ, [O III] 5007, Hα, [N II] 6584
LINE_NAMES = ["Hβ", "[O III] 5007", "Hα", "[N II] 6584"]

rows = []
for name, model in MODELS.items():
    props = model.predict_properties(PARAMS[name], names=("sfr_10myr", "sfr_100myr"))
    fluxes = np.asarray(model.predict_line_fluxes(PARAMS[name], target_wavelengths=LINE_TARGETS))
    rows.append((name, props, fluxes))

header = f"{'galaxy':<14}{'SFR10 [M⊙/yr]':>15}{'SFR100 [M⊙/yr]':>16}" + "".join(
    f"{n:>16}" for n in LINE_NAMES
)
print(header)
print("-" * len(header))
for name, props, fluxes in rows:
    cells = "".join(f"{f:>16.3e}" for f in fluxes)
    print(
        f"{name:<14}{float(props['sfr_10myr']):>15.3f}{float(props['sfr_100myr']):>16.3f}{cells}"
    )

# %% [markdown]
# ## Ionization and gas-metallicity grid
#
# Each panel is a grid of intrinsic (dust-free) line ratios, with the ionization parameter
# $\log_{10} U$ and the gas metallicity on the axes. The stellar population is the
# intermediate galaxy's, so the grid shows how the nebula alone moves the line ratios. The
# BPT plane below builds the same grid for each galaxy's own population.
# Cue was trained on $\log_{10} U$ in [-4, -1] and on gas metallicity in [-2.2, 0.5], both
# in the units of the Cue paper; the grid stops a quarter of a dex inside the top and
# bottom of that range.

# %%
LOGU_GRID = np.linspace(CUE_TRAINED_LOG_U[0] + 0.25, CUE_TRAINED_LOG_U[1] - 0.25, 12)
LOGZ_GRID = np.linspace(CUE_TRAINED_LOG_Z_GAS[0] + 0.3, CUE_TRAINED_LOG_Z_GAS[1] - 0.25, 9)


def bpt_ratios(params, model):
    """Intrinsic log([O III]/Hβ) and log([N II]/Hα) for one parameter set."""
    hb, oiii, ha, nii = np.asarray(
        model.predict_line_fluxes(params, target_wavelengths=LINE_TARGETS, redden=False)
    )
    return np.log10(oiii / hb), np.log10(nii / ha)


def nebular_grid(name):
    """Return (log OIII/Hβ, log NII/Hα) grids for one galaxy's own star formation history."""
    spec = Parameters(
        **{
            **GALAXY_KW[name],
            "neb_logU": Uniform(float(LOGU_GRID[0]), float(LOGU_GRID[-1])),
            "neb_logZ_gas": Uniform(float(LOGZ_GRID[0]), float(LOGZ_GRID[-1])),
        }
    )
    model = SEDModel(spec, ssp_data, observation=obs)
    base = spec.sample(jax.random.PRNGKey(SEEDS[name]))
    ox = np.empty((LOGZ_GRID.size, LOGU_GRID.size))
    nii = np.empty_like(ox)
    for iz, logz in enumerate(LOGZ_GRID):
        for iu, logu in enumerate(LOGU_GRID):
            params = {**base, "neb_logU": float(logu), "neb_logZ_gas": float(logz)}
            ox[iz, iu], nii[iz, iu] = bpt_ratios(params, model)
    return ox, nii


GRIDS = {name: nebular_grid(name) for name in GALAXY_KW}
ox_grid, nii_grid = GRIDS["intermediate"]

fig, axes = plt.subplots(1, 2, figsize=(FIG_W_WIDE, 4.4), constrained_layout=True)
for ax, grid, title, cmap_name in [
    (axes[0], ox_grid, r"[O III] 5007 / H$\beta$", "magma"),
    (axes[1], nii_grid, r"[N II] 6584 / H$\alpha$", "viridis"),
]:
    filled = ax.contourf(LOGU_GRID, LOGZ_GRID, grid, levels=14, cmap=cmap_name)
    ax.contour(LOGU_GRID, LOGZ_GRID, grid, levels=7, colors="0.2", linewidths=0.4)
    cb = fig.colorbar(filled, ax=ax)
    cb.set_label("log ratio")
    ax.set_xlabel(r"ionization parameter $\log_{10} U$")
    ax.set_ylabel(r"gas metallicity $\log_{10}(Z_{\rm gas}/Z_\odot)$")
    ax.set_title(title)
fig.savefig(FIG_DIR / "08_ratios_ionization_metallicity.png", dpi=300, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## BPT diagram
#
# The three galaxies are placed on the BPT plane with intrinsic line ratios. Each galaxy's
# tinted mesh is the nebular grid computed with that galaxy's own star formation history, so
# the points and the mesh come from the same physics. Each line of a mesh is a fixed
# ionization parameter or a fixed gas metallicity. The Kauffmann+03 and Kewley+01 curves separate
# star-forming, composite and AGN-like line ratios. Each curve is drawn only on the side
# of its pole where it is defined.

# %%
fig, ax = plt.subplots(figsize=(FIG_W_SINGLE, 5.4))

for name in GALAXY_KW:
    ox_g, nii_g = GRIDS[name]
    for iz in range(LOGZ_GRID.size):
        ax.plot(nii_g[iz], ox_g[iz], color=GALAXY_COLORS[name], lw=0.5, alpha=0.4, zorder=1)
    for iu in range(LOGU_GRID.size):
        ax.plot(nii_g[:, iu], ox_g[:, iu], color=GALAXY_COLORS[name], lw=0.5, alpha=0.4, zorder=1)

x_kau = np.linspace(-1.5, 0.0, 200)  # Kauffmann+03 pole at 0.05
x_kew = np.linspace(-1.5, 0.3, 200)  # Kewley+01 pole at 0.47
ax.plot(x_kau, 0.61 / (x_kau - 0.05) + 1.3, color="0.30", ls="--", lw=1.0, label="Kauffmann+03")
ax.plot(x_kew, 0.61 / (x_kew - 0.47) + 1.19, color="0.30", ls="-", lw=1.0, label="Kewley+01")

for name in GALAXY_SPECS:
    ox_pt, nii_pt = bpt_ratios(PARAMS[name], MODELS[name])
    x, y = nii_pt, ox_pt  # x is log NII/Hα, y is log OIII/Hβ
    ax.scatter(
        x, y, s=90, color=GALAXY_COLORS[name], edgecolor="white", linewidth=0.8, zorder=10, label=name
    )
    ax.annotate(
        name, (x, y), xytext=(7, 6), textcoords="offset points", fontsize=9, color="0.15", zorder=11
    )

ax.set_xlim(-1.5, 0.5)
ax.set_ylim(-1.0, 1.5)
ax.set_xlabel(r"$\log_{10}([\mathrm{N\,II}]\,6584 / \mathrm{H}\alpha)$")
ax.set_ylabel(r"$\log_{10}([\mathrm{O\,III}]\,5007 / \mathrm{H}\beta)$")
ax.legend(loc="lower right", frameon=False, fontsize=9)
fig.savefig(FIG_DIR / "08_bpt_diagram.png", dpi=300, bbox_inches="tight")
fig.savefig(FIG_DIR / "08_bpt_diagram.pdf", bbox_inches="tight")
plt.show()

# %% [markdown]
# ## Rest-frame line spectrum zoom
#
# The Hα, [N II] and [S II] complex, and the He I 6678 line beside it, in the rest frame of
# a galaxy at z = 0.1. Each spectrum is divided by its line-free continuum, so the figure
# compares line-to-continuum contrast rather than amplitude.

# %%
WAVE_REST = np.linspace(6400.0, 6800.0, 1600)  # rest-frame Å
WAVE_OBS = WAVE_REST * (1.0 + Z_REF)
CONT_WINDOW = (WAVE_REST >= 6420.0) & (WAVE_REST <= 6480.0)  # line-free, blueward of [N II]

fig, ax = plt.subplots(figsize=(FIG_W_WIDE * 0.78, 4.0))
for name, model in MODELS.items():
    sed = np.asarray(model.predict_spectrum(PARAMS[name], WAVE_OBS))
    cont_level = float(np.median(sed[CONT_WINDOW]))
    ax.semilogy(WAVE_OBS, sed / cont_level, lw=1.4, label=name, color=GALAXY_COLORS[name])

# Vacuum rest wavelengths [Å]; the He I 6678 value is the one tengri carries for He I 6678.15 Å (AGN NLR table).
LINES_LABELED = [
    (6549.86, "[N II]"),
    (6564.61, "Hα"),
    (6584.47, "[N II]"),
    (6680.10, "He I 6678"),
    (6717.04, "[S II]"),
    (6731.47, "[S II]"),
]
ymax_line = ax.get_ylim()[1]
for lam, label in LINES_LABELED:
    lam_obs = lam * (1.0 + Z_REF)
    ax.axvline(lam_obs, color="0.6", ls=":", lw=0.5, alpha=0.6)
    ax.text(
        lam_obs + 1.5,
        ymax_line * 0.9,
        label,
        fontsize=8,
        rotation=90,
        va="top",
        ha="left",
        color="0.3",
    )
ax.set_xlim(6450 * (1 + Z_REF), 6850 * (1 + Z_REF))
ax.set_xlabel(r"observed wavelength  [$\mathrm{\AA}$]")
ax.set_ylabel(r"$F_\nu / F_\nu^{\rm cont}$")
ax.legend(loc="upper left", frameon=False, fontsize=9)
fig.savefig(FIG_DIR / "08_line_spectrum.png", dpi=300, bbox_inches="tight")
fig.savefig(FIG_DIR / "08_line_spectrum.pdf", bbox_inches="tight")
plt.show()

# %% [markdown]
# ## Hα luminosity per unit star formation
#
# Star-formation rate and line luminosity both scale with stellar mass, so their ratio does
# not depend on mass. The figure shows the intrinsic $L_{\mathrm{H}\alpha}/\mathrm{SFR}_{10\,\mathrm{Myr}}$
# against specific SFR, for three ionization parameters, which lie on top of one another. The dashed line is the Kennicutt
# (1998) calibration, $\mathrm{SFR} = 7.9\times10^{-42}\,L_{\mathrm{H}\alpha}$, which assumes a
# Salpeter IMF. The model uses a Chabrier IMF, which gives the same SFR a lower mass-to-light
# conversion and so shifts the intrinsic ratio upward by about 0.2 dex. The calibration is
# also tied to a star-formation rate averaged over about 100 Myr, while this ratio uses the
# 10 Myr rate. The printed offsets test that second difference: the same ratio computed
# with the 100 Myr rate is printed beside the 10 Myr one. Any remaining offset above the
# IMF conversion is not explained by either choice.

# %%
# Kennicutt (1998) Hα calibration: SFR [Msun/yr] = K98_COEFF * L_Halpha [erg/s]
K98_COEFF = 7.9e-42
Z_SOLAR_GAS = 0.0  # gas metallicity for the sweeps, log10(Z/Zsun)
SWEEP_KW = dict(
    mean_sfh_type="tsnorm",
    sfh_tsnorm_log_total_mass=Uniform(9.5, 10.5),
    sfh_tsnorm_peak_lbt_frac=Uniform(0.02, 0.4),
    sfh_tsnorm_width_gyr=Fixed(1.0),
    sfh_tsnorm_skew=Fixed(0.1),
    sfh_tsnorm_trunc=Fixed(T_COSMIC),
    met_logzsol=Fixed(-0.3),
    dust_tau_bc=Fixed(0.3),
    dust_tau_diff=Fixed(0.2),
    dust_slope=Fixed(-0.7),
    neb_logU=Uniform(-3.5, -1.0),
    neb_logZ_gas=Uniform(-1.9, 0.25),  # overridden per point below
    nebular_cue=True, cue_ionizing_combine="per_age",
    redshift=Fixed(Z_REF),
)
spec_sweep = Parameters(**SWEEP_KW)
model_sweep = SEDModel(spec_sweep, ssp_data, observation=obs)
p_sweep = spec_sweep.sample(jax.random.PRNGKey(7))

HA_TARGET = np.array([6564.61])  # vacuum Å
AGE_FRAC_GRID = np.array([0.01, 0.025, 0.05, 0.08, 0.15, 0.25, 0.35])  # peak lookback / cosmic age
SWEEP_LOGU = (-3.0, -2.25, -1.5)
DL_CM = float(cosmology.luminosity_distance(Z_REF))


def sweep_point(logu, frac):
    """Return log10(sSFR_10Myr) and log10(L_Halpha / SFR_10Myr) at one grid node, intrinsic."""
    p = {
        **p_sweep,
        "sfh_tsnorm_peak_lbt_frac": float(frac),
        "sfh_tsnorm_log_total_mass": 10.0,
        "neb_logU": float(logu),
        "neb_logZ_gas": Z_SOLAR_GAS,
    }
    props = model_sweep.predict_properties(p, names=("sfr_10myr", "sfr_100myr", "stellar_mass"))
    flux_ha = float(
        np.asarray(model_sweep.predict_line_fluxes(p, target_wavelengths=HA_TARGET, redden=False))[0]
    )
    l_ha = flux_ha * 4.0 * np.pi * DL_CM**2
    sfr = float(props["sfr_10myr"])
    sfr100 = float(props["sfr_100myr"])
    mass = float(props["stellar_mass"])
    return (
        np.log10(sfr / mass),
        np.log10(l_ha / sfr),
        np.log10(l_ha / sfr100),
    )


fig, ax = plt.subplots(figsize=(FIG_W_SINGLE, 5.0))
offsets, offsets_100 = [], []
for color, logu in zip(plt.cm.viridis(np.linspace(0.15, 0.85, len(SWEEP_LOGU))), SWEEP_LOGU):
    pts = np.array([sweep_point(logu, frac) for frac in AGE_FRAC_GRID])
    offsets.append(pts[:, 1] - np.log10(1.0 / K98_COEFF))
    offsets_100.append(pts[:, 2] - np.log10(1.0 / K98_COEFF))
    ax.plot(pts[:, 0], pts[:, 1], "o-", color=color, lw=1.4, ms=5, label=f"log U = {logu:.2f}")
ax.axhline(np.log10(1.0 / K98_COEFF), color=C_TRUTH, ls="--", lw=1.0, label="Kennicutt+98 (Salpeter)")
# Salpeter -> Chabrier: SFR_Chabrier = 0.63 SFR_Salpeter (Madau & Dickinson 2014), so L/SFR rises by 1/0.63.
ax.axhline(np.log10(1.0 / (0.63 * K98_COEFF)), color=C_TRUTH, ls=":", lw=1.0,
           label="Kennicutt+98 converted to Chabrier")
ax.set_xlabel(r"$\log_{10}\,{\rm sSFR}_{\rm 10\,Myr}\ [{\rm yr}^{-1}]$")
ax.set_ylabel(r"$\log_{10}\,(L_{\rm H\alpha}/{\rm SFR}_{\rm 10\,Myr})\ [{\rm erg\,s^{-1}}\,/\,(M_\odot\,{\rm yr}^{-1})]$")
ax.legend(frameon=False, fontsize=9, loc="center right")
fig.savefig(FIG_DIR / "08_line_vs_sfr.png", dpi=300, bbox_inches="tight")
plt.show()

print(f"intrinsic log(L_Hα/SFR) minus the Kennicutt+98 value, median over the grid: {np.median(np.concatenate(offsets)):+.3f} dex")
print(f"largest spread across log U at one sSFR node: {np.max(np.ptp(np.array(offsets), axis=0)):.3f} dex")
print(f"same ratio over SFR averaged on 100 Myr, median offset from K98: {np.median(np.concatenate(offsets_100)):+.3f} dex")

# %% [markdown]
# ## Equivalent width against specific SFR
#
# The Hα equivalent width is the line luminosity over the continuum at the line. The
# continuum is the median of the total rest-frame $L_\nu$ in line-free windows on either
# side of Hα, so it includes the dust-attenuated stellar and nebular continuum and
# excludes the line. The ionization parameter changes the equivalent width by less than the
# marker size, so the curve shown uses the middle value. The spread across the three
# values is printed below.

# %%
C_ANG = 2.998e18  # speed of light [Angstrom/s]
LAM_HA = 6564.61  # rest-frame vacuum wavelength [Angstrom]
EW_LOGU = (-3.0, -2.25, -1.5)

fig, ax = plt.subplots(figsize=(6.8, 5.0))
ew_by_logu = []
for logu in EW_LOGU:
    ssfr, ew = [], []
    for frac in AGE_FRAC_GRID:
        p = {
            **p_sweep,
            "sfh_tsnorm_peak_lbt_frac": float(frac),
            "sfh_tsnorm_log_total_mass": 10.0,
            "neb_logU": float(logu),
            "neb_logZ_gas": Z_SOLAR_GAS,
        }
        props = model_sweep.predict_properties(p, names=("sfr_10myr", "stellar_mass"))
        pred = model_sweep.predict(p)
        flux_ha = float(
            np.asarray(model_sweep.predict_line_fluxes(p, target_wavelengths=HA_TARGET))[0]
        )
        l_ha = flux_ha * 4.0 * np.pi * DL_CM**2
        # Continuum at Hα, L_nu [erg/s/Hz]: median of line-free side bands. The nebular
        # continuum grid carries the Hα line itself in about one pixel, so the line
        # center would return the line, not the continuum.
        wr = np.asarray(pred.wave_rest)
        lnu_rest = np.asarray(pred.rest_sed())
        side = ((wr > 6400.0) & (wr < 6500.0)) | ((wr > 6620.0) & (wr < 6680.0))
        l_nu_cont = float(np.median(lnu_rest[side]))
        # Rest-frame EW [Angstrom] = L_line / L_lambda(continuum), with L_lambda = L_nu c / lambda^2.
        ew.append(l_ha * LAM_HA**2 / (C_ANG * l_nu_cont))
        ssfr.append(float(props["sfr_10myr"]) / float(props["stellar_mass"]))
    ew_by_logu.append(ew)
    if logu == EW_LOGU[1]:
        ax.plot(np.log10(ssfr), ew, "o-", color=C_POST, lw=1.4, ms=5)
ew_arr = np.array(ew_by_logu)
print(f"largest relative change in EW(Hα) across log U: {np.max(np.ptp(ew_arr, axis=0) / ew_arr.mean(axis=0)):.2%}")
ax.set_xlabel(r"$\log_{10}\,{\rm sSFR}_{\rm 10\,Myr}\ [{\rm yr}^{-1}]$")
ax.set_ylabel(r"rest-frame EW(H$\alpha$)  [$\mathrm{\AA}$]")
ax.set_yscale("log")
fig.savefig(FIG_DIR / "08_ew_halpha.png", dpi=300, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## Summary
#
# - The three galaxies differ in the age of their star formation and in their nebular
#   state, and the BPT plane shows where each one falls on the photoionization grid.
# - Line ratios move along the grid with the ionization parameter and the gas metallicity.
#   The demarcation curves are a classification of the line ratios, not a statement about
#   the source of the ionizing photons.
# - The young model falls beyond the Kewley+01 curve, at a [N II]/Hα ratio higher than its
#   star formation alone would suggest. The nebular set-up that produces it is the one to
#   check before reading that position as a classification.
# - Hα per unit SFR is nearly flat in specific SFR and nearly independent of the
#   ionization parameter over the grid. Its offset from the Kennicutt (1998) calibration
#   is larger than the Chabrier–Salpeter conversion alone. Averaging the SFR over 100 Myr
#   instead of 10 Myr changes the offset only slightly, so the averaging window does not
#   account for the excess, which remains unexplained here.
# - Hα equivalent width rises steeply with specific SFR, and the ionization parameter
#   barely changes it.

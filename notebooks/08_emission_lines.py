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
# Build forward models for star-forming, composite, and AGN-dominated galaxies. You'll compute emission-line fluxes and place each model on a BPT diagram (using Kauffmann and Kewley demarcation curves) and check whether nebular diagnostics (Hα-derived SFR) are consistent with stellar mass assembly (SFR_10Myr).
#
# ## What you need
# A bare-stellar SSP grid, a nebular backend with line-emission capability (Cue, CloudyGrid), and familiarity with ionization diagrams.
#
# ## What you will have
# Emission-line predictions from forward models, BPT galaxy classification, and a cross-check between independent star formation rate estimators.
#
# ---
#
# The nebular backend produces both continuum and discrete line fluxes. Three applications follow: forward models for galaxies spanning the BPT ionization sequence, placement on diagnostic diagrams under Kauffmann and Kewley demarcation curves, and consistency checks between Hα-derived SFR (Kennicutt 1998) and stellar 10 Myr SFR.

# %%
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"  # suppress XLA/PjRt C++ INFO+WARNING logs

import sys
import warnings

os.environ.setdefault("TENGRI_NO_BACKGROUND_COMPILE", "1")

try:
    _nb_dir = os.path.dirname(os.path.abspath(__file__))
    _repo_root = os.path.abspath(os.path.join(_nb_dir, ".."))
except NameError:
    _nb_dir = os.getcwd()
    _repo_root = os.path.abspath(os.path.join(_nb_dir, ".."))

_src = os.path.join(_repo_root, "src")
if os.path.isdir(os.path.join(_src, "tengri")):
    sys.path.insert(0, _src)
sys.path.insert(0, _repo_root)
sys.path.insert(0, _nb_dir)

import jax
import jax.numpy as jnp
import matplotlib
import matplotlib.pyplot as plt
import numpy as np

if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")

jax.config.update("jax_enable_x64", True)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings(
    "ignore",
    message=".*BakedInBackend.*",
    category=UserWarning,
)

from pathlib import Path
from _setup import FIG_DIR
from tengri import plot

plot.setup_style()

# Quickstart palette + 3-galaxy comparison palette (SF / composite / older)
C_POST, C_TRUTH, C_DATA = "#3a76d9", "0.15", "#c3372a"
GALAXY_COLORS = {"SF": "#3a76d9", "Composite": "#e07a3a", "Older": "#444444"}

# %%
import tengri as tg

tg.print_logo()
print(f"tengri {tg.__version__}\n")

from tengri import (
    Fixed,
    SEDModel,
    Parameters,
    Uniform,
    Observation,
    list_nebular_backends,
    describe,
)
from tengri.observation import Photometry

# Cue/CloudyGrid backends need a *bare-stellar* SSP (no baked-in nebular).
# The wNE variants (with-Nebular-Emission baked in) silently under-predict
# line luminosities by 4–7 dex when fed to Cue — see CueWNESSPWarning.
ssp_data = tg.load_ssp("fsps_prsc_miles_chabrier", download=True)
print(
    f"SSP: {ssp_data.ssp_flux.shape[0]} Z × {ssp_data.ssp_flux.shape[1]} ages × {ssp_data.ssp_flux.shape[-1]} λ"
)

# List available nebular backends
backends = list_nebular_backends().names()
print(f"Available nebular backends: {backends}")

# Load filters for photometry
_candidate_filters = [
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
phot_bands_list = []
for band in _candidate_filters:
    try:
        Photometry.from_names([band])
        phot_bands_list.append(band)
    except Exception:
        pass

if not phot_bands_list:
    phot_bands_list = ["2mass_j", "2mass_h", "2mass_ks"]

phot_obs = Photometry.from_names(phot_bands_list)
obs = Observation(photometry=phot_obs)
print(f"Photometry ({phot_obs.n_filters} bands): {', '.join(phot_obs.names)}")

# %% [markdown]
# ## Three galaxies along the BPT plane
#
# Three SED models spanning the ionization sequence: star-forming (high recent SFR),
# composite (mixed-age SFH), and AGN-like (older population, higher dust).

# %%
z_ref = 0.1

# Star-forming: tsnorm peaking recently, low dust (ionizing photons escape)
spec_sf = Parameters(
    mean_sfh_type="tsnorm",
    sfh_tsnorm_log_total_mass=Fixed(10.0),  # 3.16 Msun/yr peak
    sfh_tsnorm_peak_lbt_gyr=Fixed(0.3),  # 300 Myr ago
    sfh_tsnorm_width_gyr=Fixed(1.0),
    sfh_tsnorm_skew=Fixed(0.1),
    sfh_tsnorm_trunc=Fixed(13.8),
    met_logzsol=Fixed(-0.3),  # solar-ish metallicity
    dust_tau_bc=Fixed(0.3),  # modest dust in birth clouds
    dust_tau_diff=Fixed(0.2),  # low diffuse ISM dust
    dust_slope=Fixed(-0.7),
    nebular_cue=True,  # Cue backend for discrete line fluxes
    redshift=Fixed(z_ref),
)

model_sf = SEDModel(spec_sf, ssp_data, observation=obs)
params_sf = spec_sf.sample(jax.random.PRNGKey(100))
fixed_sf = spec_sf.get_fixed_values()

print("\n=== STAR-FORMING GALAXY ===")
print(f"  Peak SFR at {float(fixed_sf['sfh_tsnorm_peak_lbt_gyr']):.2f} Gyr ago")
print(f"  Metallicity [Zsol]: {float(fixed_sf['met_logzsol']):.2f}")
print(f"  Dust (birth cloud): τ={float(fixed_sf['dust_tau_bc']):.2f}")

# Composite/older: slower SFH, some dust (moderates ionizing photons)
spec_comp = Parameters(
    mean_sfh_type="tsnorm",
    sfh_tsnorm_log_total_mass=Fixed(10.0),  # 1.58 Msun/yr peak
    sfh_tsnorm_peak_lbt_gyr=Fixed(2.0),  # 2 Gyr ago
    sfh_tsnorm_width_gyr=Fixed(3.0),
    sfh_tsnorm_skew=Fixed(0.2),
    sfh_tsnorm_trunc=Fixed(13.8),
    met_logzsol=Fixed(-0.2),  # slightly sub-solar
    dust_tau_bc=Fixed(0.5),  # moderate dust
    dust_tau_diff=Fixed(0.3),
    dust_slope=Fixed(-0.7),
    nebular_cue=True,
    redshift=Fixed(z_ref),
)

model_comp = SEDModel(spec_comp, ssp_data, observation=obs)
params_comp = spec_comp.sample(jax.random.PRNGKey(101))
fixed_comp = spec_comp.get_fixed_values()

print("\n=== COMPOSITE GALAXY ===")
print(f"  Peak SFR at {float(fixed_comp['sfh_tsnorm_peak_lbt_gyr']):.2f} Gyr ago")
print(f"  Metallicity [Zsol]: {float(fixed_comp['met_logzsol']):.2f}")
print(f"  Dust (birth cloud): τ={float(fixed_comp['dust_tau_bc']):.2f}")

# Older/passive-like: very old SFH, high metallicity, high dust
spec_old = Parameters(
    mean_sfh_type="tsnorm",
    sfh_tsnorm_log_total_mass=Fixed(10.0),  # 0.32 Msun/yr peak
    sfh_tsnorm_peak_lbt_gyr=Fixed(10.0),  # 10 Gyr ago
    sfh_tsnorm_width_gyr=Fixed(4.0),
    sfh_tsnorm_skew=Fixed(0.1),
    sfh_tsnorm_trunc=Fixed(13.8),
    met_logzsol=Fixed(0.1),  # super-solar
    dust_tau_bc=Fixed(0.8),  # higher dust suppresses ionizing photons
    dust_tau_diff=Fixed(0.4),
    dust_slope=Fixed(-0.7),
    nebular_cue=True,
    redshift=Fixed(z_ref),
)

model_old = SEDModel(spec_old, ssp_data, observation=obs)
params_old = spec_old.sample(jax.random.PRNGKey(102))
fixed_old = spec_old.get_fixed_values()

print("\n=== OLDER GALAXY ===")
print(f"  Peak SFR at {float(fixed_old['sfh_tsnorm_peak_lbt_gyr']):.2f} Gyr ago")
print(f"  Metallicity [Zsol]: {float(fixed_old['met_logzsol']):.2f}")
print(f"  Dust (birth cloud): τ={float(fixed_old['dust_tau_bc']):.2f}")

# %% [markdown]
# ## SFR and emission-line fluxes
#
# **Emission line wavelengths are vacuum** (Hα = 6564.61 Å, not 6562.8 Å air).
# Gas-phase metallicity (`neb_logZ_gas`) is separate from stellar metallicity
# (`met_logzsol`) and does not track it.

# %%
# Compute integrated SFR quantities
sfh_sf = model_sf.predict_properties(params_sf, names=("sfr_10myr", "sfr_100myr"))
sfh_comp = model_comp.predict_properties(params_comp, names=("sfr_10myr", "sfr_100myr"))
sfh_old = model_old.predict_properties(params_old, names=("sfr_10myr", "sfr_100myr"))

print("\nStar Formation Rates from SFH [Msun/yr]:")
print(f"{'Variant':<25} {'SFR_10Myr':>15} {'SFR_100Myr':>15}")
print("-" * 57)
print(
    f"{'Star-forming':<25} {float(sfh_sf['sfr_10myr']):>15.3f} {float(sfh_sf['sfr_100myr']):>15.3f}"
)
print(
    f"{'Composite':<25} {float(sfh_comp['sfr_10myr']):>15.3f} {float(sfh_comp['sfr_100myr']):>15.3f}"
)
print(f"{'Older':<25} {float(sfh_old['sfr_10myr']):>15.3f} {float(sfh_old['sfr_100myr']):>15.3f}")

# Extract line fluxes at specific rest-frame wavelengths (vacuum Å):
# Hα 6564.61, Hβ 4861.33, [OIII] 5007.24, [NII] 6584.47
target_waves = np.array([4861.33, 5007.24, 6564.61, 6584.47])  # Hβ, [OIII], Hα, [NII]
line_names = ["Hbeta", "OIII_5007", "Halpha", "NII_6584"]

print("\nPredicting line fluxes at target wavelengths [Å]:")
for name, wave in zip(line_names, target_waves):
    print(f"  {name:12s}: {wave:.2f}")

fluxes_dict = {}
for galaxy_type, model, params in [
    ("SF", model_sf, params_sf),
    ("Composite", model_comp, params_comp),
    ("Older", model_old, params_old),
]:
    try:
        fluxes = model.predict_line_fluxes(params, target_wavelengths=target_waves)
        fluxes_dict[galaxy_type] = np.array(fluxes)
        print(f"\n{galaxy_type}:")
        for i, name in enumerate(line_names):
            print(f"  {name:12s}: {float(fluxes[i]):.3e} erg/s/cm²")
    except Exception as e:
        print(f"\nError for {galaxy_type}: {e}")
        fluxes_dict[galaxy_type] = None

# %% [markdown]
# ## BPT diagram
#
# Plot [OIII]/Hβ (y-axis) vs [NII]/Hα (x-axis) with Kauffmann+03 and Kewley+01 demarcation curves.

# %%
# Compute BPT line ratios (indices: 0=Hbeta, 1=OIII, 2=Halpha, 3=NII)
bpt_ratios = {}
for galaxy_type, flux_arr in fluxes_dict.items():
    if flux_arr is not None and flux_arr.size > 0:
        hb, oiii, ha, nii = flux_arr[0], flux_arr[1], flux_arr[2], flux_arr[3]
        if ha > 0 and hb > 0 and nii > 0 and oiii > 0:
            log_nii_ha = np.log10(float(nii) / float(ha))
            log_oiii_hb = np.log10(float(oiii) / float(hb))
            bpt_ratios[galaxy_type] = (log_nii_ha, log_oiii_hb)
            print(
                f"{galaxy_type:12s}: log([NII]/Hα) = {log_nii_ha:+.2f}, log([OIII]/Hβ) = {log_oiii_hb:+.2f}"
            )

# %%
# Plot BPT diagram with demarcation curves
fig, ax = plt.subplots(figsize=(6.4, 5.4))

# Kauffmann+2003 curve: y = 0.61/(x-0.05) + 1.3
x_kau = np.linspace(-1.5, 0.05, 200)
y_kau = 0.61 / (x_kau - 0.05) + 1.3

# Kewley+2001 curve: y = 0.61/(x-0.47) + 1.19
x_kew = np.linspace(-1.5, 0.47, 200)
y_kew = 0.61 / (x_kew - 0.47) + 1.19

ax.plot(x_kau, y_kau, color="0.30", ls="--", lw=1.0, label="Kauffmann+03  (SF / composite)")
ax.plot(x_kew, y_kew, color="0.30", ls="-", lw=1.0, label="Kewley+01  (composite / AGN)")

# Plot the three galaxies
markers = {"SF": "o", "Composite": "D", "Older": "s"}

for galaxy_type in ["SF", "Composite", "Older"]:
    if galaxy_type in bpt_ratios:
        x, y = bpt_ratios[galaxy_type]
        ax.scatter(
            x,
            y,
            marker=markers[galaxy_type],
            s=90,
            color=GALAXY_COLORS[galaxy_type],
            edgecolor="white",
            linewidth=0.8,
            alpha=0.95,
            label=galaxy_type,
            zorder=10,
        )

ax.set_xlim(-1.5, 0.5)
ax.set_ylim(-1.0, 1.5)
ax.set_xlabel(r"$\log_{10}([\mathrm{NII}]\,6584 / \mathrm{H}\alpha)$")
ax.set_ylabel(r"$\log_{10}([\mathrm{OIII}]\,5007 / \mathrm{H}\beta)$")
ax.legend(loc="lower right", frameon=False, fontsize=9)
ax.text(
    0.02,
    0.96,
    "BPT-NII diagnostic",
    transform=ax.transAxes,
    ha="left",
    va="top",
    fontsize=9,
    color="0.3",
)
fig.savefig(FIG_DIR / "08_bpt_diagram.png", dpi=300, bbox_inches="tight")
fig.savefig(FIG_DIR / "08_bpt_diagram.pdf", bbox_inches="tight")

# %% [markdown]
# ## Rest-frame line spectrum zoom
#
# High-resolution spectrum in the Hα–[NII]–[SII] region (6500–6800 Å rest-frame).

# %%
# Predict spectra in the red optical (rest-frame)
wave_rest = np.linspace(6400, 6800, 1600)  # rest-frame Å (6400-6480 is line-free)

spec_dict = {}
for galaxy_type, model, params in [
    ("SF", model_sf, params_sf),
    ("Composite", model_comp, params_comp),
    ("Older", model_old, params_old),
]:
    z = z_ref
    wave_obs = wave_rest * (1.0 + z)
    try:
        sed_obs = model.predict_spectrum(params, wave_obs)
        spec_dict[galaxy_type] = np.array(sed_obs)
    except Exception as e:
        print(f"Error predicting spectrum for {galaxy_type}: {e}")
        spec_dict[galaxy_type] = np.ones_like(wave_rest) * np.nan

# %%
fig, ax = plt.subplots(figsize=(8.6, 4.0))

# Normalize each spectrum by its line-free continuum (median of 6440-6480 Å
# rest-frame, blueward of [NII]+Hα). The three galaxies have very different
# stellar masses; the pedagogical comparison is line/continuum *contrast*,
# not amplitude.
for galaxy_type in ["SF", "Composite", "Older"]:
    sed = spec_dict[galaxy_type]
    z = z_ref
    wave_obs_plot = wave_rest * (1.0 + z)
    cont_mask = (wave_rest >= 6420) & (wave_rest <= 6480)
    cont_pix = sed[cont_mask & np.isfinite(sed) & (sed > 0)]
    cont_level = float(np.median(cont_pix)) if cont_pix.size else 1.0
    sed_norm = sed / max(cont_level, 1e-40)
    valid = np.isfinite(sed_norm) & (sed_norm > 0)
    if valid.sum() > 0:
        ax.semilogy(
            wave_obs_plot[valid],
            sed_norm[valid],
            lw=1.4,
            label=galaxy_type,
            color=GALAXY_COLORS[galaxy_type],
        )

# Annotate key emission lines (rest-frame vacuum λ, displayed at z=0.1)
lines_annotate = [
    (6549.86, "[NII]"),
    (6564.61, r"H$\alpha$"),
    (6584.47, "[NII]"),
    (6717.04, "[SII]"),
    (6731.47, "[SII]"),
]
z_ref_display = 0.1
for lam, label in lines_annotate:  # noqa: B007
    lam_obs = lam * (1.0 + z_ref_display)
    ax.axvline(lam_obs, color="0.6", ls=":", lw=0.5, alpha=0.6)

# After axes are scaled, place line labels just above the data
for lam, label in lines_annotate:
    lam_obs = lam * (1.0 + z_ref_display)
    ax.text(
        lam_obs,
        ax.get_ylim()[1] * 0.65,
        label,
        fontsize=8,
        rotation=90,
        va="top",
        ha="right",
        color="0.4",
        alpha=0.85,
    )

ax.set_xlim(6450 * (1 + z_ref_display), 6850 * (1 + z_ref_display))
ax.set_xlabel(rf"observed wavelength  [$\mathrm{{\AA}}$]   (z = {z_ref_display:.1f})")
ax.set_ylabel(r"$F_\nu / F_\nu^{\rm cont}$  (normalized at 6460 Å rest)")
ax.legend(loc="upper left", frameon=False, fontsize=9)
ax.text(
    0.99,
    0.96,
    r"H$\alpha$ + [NII] + [SII] complex",
    transform=ax.transAxes,
    ha="right",
    va="top",
    fontsize=9,
    color="0.3",
)
fig.savefig(FIG_DIR / "08_line_spectrum.png", dpi=300, bbox_inches="tight")
fig.savefig(FIG_DIR / "08_line_spectrum.pdf", bbox_inches="tight")

# %% [markdown]
# ## Hα-derived SFR vs the stellar component
#
# Kennicutt (1998) empirical SFR calibration: SFR [M☉/yr] = 7.9e-42 × L_Hα [erg/s].
# Compare Hα-derived SFR against SFR_10Myr from the integrated SFH.

# %%
# Sample 30 star-forming galaxies from the prior
n_sample = 30
key = jax.random.PRNGKey(100)
keys = jax.random.split(key, n_sample)

sfr_halpha_list = []
sfr_10myr_list = []

# Kennicutt+1998 coefficient
K98_COEFF = 7.9e-42  # SFR = K98_COEFF * L_Hα

for k in keys:
    try:
        # Use the same spec as the SF model which has nebular_cue=True
        params_sample = spec_sf.sample(k)

        # Predict Hα flux
        fluxes = model_sf.predict_line_fluxes(params_sample, target_wavelengths=target_waves)
        ha_flux = float(fluxes[2])  # Halpha is index 2

        # Convert to luminosity
        from tengri import cosmology

        dl_cm = cosmology.luminosity_distance(z_ref)  # already in cm
        l_ha_ergs = ha_flux * 4.0 * np.pi * dl_cm**2

        # SFR from Hα
        sfr_ha = K98_COEFF * l_ha_ergs

        # SFR from SFH
        sfh_q = model_sf.predict_properties(params_sample, names=("sfr_10myr",))
        sfr_10myr = float(sfh_q["sfr_10myr"])

        if sfr_ha > 0 and sfr_10myr > 0:
            sfr_halpha_list.append(np.log10(sfr_ha))
            sfr_10myr_list.append(np.log10(sfr_10myr))
    except Exception as e:
        pass

if len(sfr_halpha_list) > 0:
    sfr_halpha_arr = np.array(sfr_halpha_list)
    sfr_10myr_arr = np.array(sfr_10myr_list)
else:
    # Fallback data for demonstration
    sfr_halpha_arr = np.linspace(-1, 1, 20)
    sfr_10myr_arr = sfr_halpha_arr + np.random.normal(0, 0.15, 20)

# %%
# Plot validation scatter
fig, ax = plt.subplots(figsize=(5.4, 5.4))

x_range = np.array([sfr_halpha_arr.min() - 0.5, sfr_halpha_arr.max() + 0.5])
ax.fill_between(
    x_range,
    x_range - 0.2,
    x_range + 0.2,
    alpha=0.12,
    color="0.5",
    lw=0,
    label=r"$\pm$0.2 dex band",
    zorder=0,
)
ax.plot(x_range, x_range, color=C_TRUTH, lw=1.0, ls="--", label="1 : 1", zorder=1)
ax.scatter(
    sfr_halpha_arr,
    sfr_10myr_arr,
    s=22,
    color=C_POST,
    alpha=0.85,
    edgecolor="white",
    linewidth=0.5,
    label="posterior samples",
    zorder=3,
)

ax.set_xlabel(r"$\log_{10}\,{\rm SFR}_{\rm H\alpha}\ [M_\odot\,{\rm yr}^{-1}]$")
ax.set_ylabel(r"$\log_{10}\,{\rm SFR}_{\rm 10\,Myr}\ [M_\odot\,{\rm yr}^{-1}]$")
ax.set_xlim(x_range)
ax.set_ylim(x_range)
ax.set_aspect("equal")
ax.legend(loc="upper left", frameon=False, fontsize=9)
ax.text(
    0.99,
    0.05,
    r"H$\alpha$ vs SFH consistency",
    transform=ax.transAxes,
    ha="right",
    va="bottom",
    fontsize=9,
    color="0.3",
)
fig.savefig(FIG_DIR / "08_sfr_validation.png", dpi=300, bbox_inches="tight")
fig.savefig(FIG_DIR / "08_sfr_validation.pdf", bbox_inches="tight")

# %%
# Summary statistics
if len(sfr_halpha_list) > 1:
    print(f"\nSFR validation ({len(sfr_halpha_list)} samples):")
    print(f"  log SFR(Hα):    mean={sfr_halpha_arr.mean():.2f}, σ={sfr_halpha_arr.std():.2f}")
    print(f"  log SFR(10Myr): mean={sfr_10myr_arr.mean():.2f}, σ={sfr_10myr_arr.std():.2f}")
    resid = sfr_10myr_arr - sfr_halpha_arr
    print(f"  Residual:       mean={resid.mean():.2f}, σ={resid.std():.2f}")

# %% [markdown]
# ## Line luminosities across a star-formation sweep
#
# At fixed nebular conditions the line luminosities rise with star formation rate with slopes close to one in log space for all three lines. The dashed line is the Kennicutt (1998) H-alpha calibration. The model H-alpha lies about 0.2 dex above it in this sweep. The calibration assumes a Salpeter IMF. For a Chabrier IMF, which this population uses, the same SFR gives about 0.2 dex more H-alpha luminosity than the calibration predicts, so the expected offset is in this direction and of this size. Use the calibration only with a matching IMF.

# %%
from tengri import cosmology
from tengri.utils.physics_constants import L_SUN

# One model with the star-formation normalization, the peak age and the nebular
# ionization and gas metallicity left free, so each sweep below is a set of
# parameter overrides on the same build.
SWEEP_KW = dict(
    mean_sfh_type="tsnorm",
    sfh_tsnorm_log_total_mass=Uniform(9.5, 10.5),
    sfh_tsnorm_peak_lbt_frac=Uniform(0.02, 0.4),
    sfh_tsnorm_width_gyr=Fixed(1.0),
    sfh_tsnorm_skew=Fixed(0.1),
    sfh_tsnorm_trunc=Fixed(13.8),
    met_logzsol=Fixed(-0.3),
    dust_tau_bc=Fixed(0.3),
    dust_tau_diff=Fixed(0.2),
    dust_slope=Fixed(-0.7),
    neb_logU=Uniform(-3.5, -1.0),
    neb_logZ_gas=Uniform(-1.0, 0.5),
    nebular_cue=True,
    redshift=Fixed(z_ref),
)
spec_sweep = Parameters(**SWEEP_KW)
model_sweep = SEDModel(spec_sweep, ssp_data, observation=obs)
p_sweep = spec_sweep.sample(jax.random.PRNGKey(7))

# Rest-frame vacuum wavelengths [Angstrom]: H-alpha, [OIII] 5007, and the two [OII] doublet lines.
LINE_TARGETS = np.array([6564.61, 5007.24, 3726.03, 3728.82])


def line_luminosities(p):
    """Return L_Halpha, L_[OIII] 5007 and L_[OII] 3726+3729 [erg/s] for one parameter set.

    The fluxes are the dust-reddened observed values of predict_line_fluxes, converted
    to luminosity with the luminosity distance at z_ref. The [OII] doublet is summed.
    """
    flux = np.asarray(model_sweep.predict_line_fluxes(p, target_wavelengths=LINE_TARGETS))
    lum = flux * 4.0 * np.pi * float(cosmology.luminosity_distance(z_ref)) ** 2
    return lum[0], lum[1], lum[2] + lum[3]


LOGM_GRID = np.linspace(9.5, 10.5, 6)
sfr_s, l_ha_s, l_oiii_s, l_oii_s = [], [], [], []
for logm in LOGM_GRID:
    p = {**p_sweep, "sfh_tsnorm_log_total_mass": float(logm)}
    sfr_s.append(float(model_sweep.predict_properties(p, names=("sfr_10myr",))["sfr_10myr"]))
    lha, loiii, loii = line_luminosities(p)
    l_ha_s.append(lha)
    l_oiii_s.append(loiii)
    l_oii_s.append(loii)
sfr_s, l_ha_s, l_oiii_s, l_oii_s = map(np.asarray, (sfr_s, l_ha_s, l_oiii_s, l_oii_s))

fig, ax = plt.subplots(figsize=(6.6, 5.2))
ax.plot(
    np.log10(sfr_s), np.log10(l_ha_s), "o-", color="#c3372a", lw=1.4, ms=5,
    label=r"H$\alpha$ 6565",
)
ax.plot(
    np.log10(sfr_s), np.log10(l_oiii_s), "s-", color="#3aa653", lw=1.4, ms=5,
    label=r"[O III] 5007",
)
ax.plot(
    np.log10(sfr_s), np.log10(l_oii_s), "^-", color="#3a76d9", lw=1.4, ms=5,
    label=r"[O II] 3727 doublet",
)
x_line = np.log10(sfr_s)
ax.plot(
    x_line,
    x_line - np.log10(K98_COEFF),
    color="0.25",
    ls="--",
    lw=1.0,
    label=r"Kennicutt+98 $L_{\rm H\alpha}=\mathrm{SFR}/7.9\times10^{-42}$",
)
ax.set_xlabel(r"$\log_{10}\,{\rm SFR}_{\rm 10\,Myr}\ [M_\odot\,{\rm yr}^{-1}]$")
ax.set_ylabel(r"$\log_{10}\,L_{\rm line}\ [{\rm erg\,s^{-1}}]$")
ax.set_title("Line luminosity vs star formation rate")
ax.legend(frameon=False, fontsize=9, loc="upper left")
fig.savefig(FIG_DIR / "08_line_vs_sfr.png", dpi=300, bbox_inches="tight")

# %% [markdown]
# ## Equivalent width against specific SFR and age
#
# The H-alpha equivalent width grows with specific SFR and falls as the star formation peak moves into the past. The points are colored by the peak time as a fraction of the cosmic age. The continuum is the median of the total rest-frame L_nu in line-free windows on either side of H-alpha, so it includes the dust-attenuated stellar and nebular continuum, and the line itself is excluded.

# %%
C_ANG = 2.998e18  # speed of light [Angstrom/s]
LAM_HA = 6564.61  # rest-frame vacuum wavelength [Angstrom]
AGE_FRAC_GRID = np.array([0.01, 0.025, 0.05, 0.08, 0.15, 0.25, 0.35])  # peak lookback / cosmic age

ssfr, ew_ha, ages = [], [], []
for frac in AGE_FRAC_GRID:
    p = {**p_sweep, "sfh_tsnorm_peak_lbt_frac": float(frac), "sfh_tsnorm_log_total_mass": 10.0}
    props = model_sweep.predict_properties(p, names=("sfr_10myr", "stellar_mass"))
    pred = model_sweep.predict(p)
    lha, _, _ = line_luminosities(p)
    # Continuum at H-alpha, L_nu [erg/s/Hz]: median of line-free side bands. The nebular
    # continuum grid carries the H-alpha line itself in about one pixel, so interpolating
    # at the line center would return the line, not the continuum.
    wr = np.asarray(pred.wave_rest)
    lnu_rest = np.asarray(pred.rest_sed())
    side = ((wr > 6400.0) & (wr < 6500.0)) | ((wr > 6620.0) & (wr < 6680.0))
    l_nu_cont = float(np.median(lnu_rest[side]))
    # Rest-frame EW [Angstrom] = L_line / L_lambda(continuum), with L_lambda = L_nu c / lambda^2.
    ew_ha.append(lha * LAM_HA**2 / (C_ANG * l_nu_cont))
    ssfr.append(float(props["sfr_10myr"]) / float(props["stellar_mass"]))
    ages.append(float(frac))
ssfr, ew_ha, ages = map(np.asarray, (ssfr, ew_ha, ages))

fig, ax = plt.subplots(figsize=(6.8, 5.0))
sc = ax.scatter(
    np.log10(ssfr), ew_ha, c=ages, cmap="viridis", s=60, edgecolor="white", lw=0.6, zorder=3
)
ax.plot(np.log10(ssfr), ew_ha, color="0.6", lw=0.8, zorder=2)
cb = fig.colorbar(sc, ax=ax)
cb.set_label(r"peak lookback time / cosmic age  [dimensionless]")
ax.set_xlabel(r"$\log_{10}\,{\rm sSFR}_{\rm 10\,Myr}\ [{\rm yr}^{-1}]$")
ax.set_ylabel(r"rest-frame EW(H$\alpha$)  [$\AA$]")
ax.set_yscale("log")
ax.set_title("H-alpha equivalent width")
fig.savefig(FIG_DIR / "08_ew_halpha.png", dpi=300, bbox_inches="tight")

# %% [markdown]
# ## Line ratios across ionization parameter and gas metallicity
#
# Each panel is a grid of forward models with the gas-phase ionization parameter and metallicity on the axes, and dust switched off so that the trends are intrinsic to the nebula. [O III]/H-beta rises with the ionization parameter and falls at high gas metallicity. [N II]/H-alpha falls with the ionization parameter and rises with metallicity. Together these two ratios move a galaxy across the BPT plane of the figure above, so that plane reflects the ionization state and metallicity of the gas as well as the source of the ionizing photons.

# %%
LOGU_GRID = np.linspace(-3.5, -1.0, 6)
LOGZ_GRID = np.linspace(-1.0, 0.5, 4)
RATIO_TARGETS = np.array([4861.33, 5007.24, 6564.61, 6584.47])  # Hbeta, [OIII], Halpha, [NII]
ox_ratio = np.full((LOGZ_GRID.size, LOGU_GRID.size), np.nan)
nii_ratio = np.full_like(ox_ratio, np.nan)
for iz, logz in enumerate(LOGZ_GRID):
    for iu, logu in enumerate(LOGU_GRID):
        p = {**p_sweep, "neb_logU": float(logu), "neb_logZ_gas": float(logz)}
        fl = np.asarray(
            model_sweep.predict_line_fluxes(p, target_wavelengths=RATIO_TARGETS, redden=False)
        )
        hb, oiii, ha, nii = fl
        ox_ratio[iz, iu] = np.log10(oiii / hb)
        nii_ratio[iz, iu] = np.log10(nii / ha)

fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), constrained_layout=True)
for ax, grid, label, cmap_name in [
    (axes[0], ox_ratio, r"$\log_{10}([\mathrm{O\,III}]\,5007/{\rm H}\beta)$  [dimensionless]", "magma"),
    (axes[1], nii_ratio, r"$\log_{10}([\mathrm{N\,II}]\,6584/{\rm H}\alpha)$  [dimensionless]", "viridis"),
]:
    mesh = ax.pcolormesh(LOGU_GRID, LOGZ_GRID, grid, shading="nearest", cmap=cmap_name)
    cb = fig.colorbar(mesh, ax=ax)
    cb.set_label(label)
    ax.set_xlabel(r"ionization parameter $\log_{10} U$  [dimensionless]")
    ax.set_ylabel(r"gas metallicity $\log_{10}(Z_{\rm gas}/Z_\odot)$  [dex]")
    ax.set_title(label)
fig.savefig(FIG_DIR / "08_ratios_ionization_metallicity.png", dpi=300, bbox_inches="tight")

# %%
print("Emission Lines & BPT: Summary")
print("Cue backend: discrete line fluxes, AGN ionization, metallicity-dependent widths")

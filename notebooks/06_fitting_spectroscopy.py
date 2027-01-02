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
# # Fitting spectroscopy
#
# ## What you will do
# Fit an SDSS-like optical spectrum alone to constrain the stellar mass, metallicity and star-formation history. You'll see what the spectrum constrains and what it leaves broad, and check the convergence of the sampler before trusting the numbers.
#
# ## What you need
# An SSP grid at R ≳ 2000, an observed optical spectrum (for example, 3800–9200 Å). The fit uses the exact flux-conserving spectrum: at 260 pixels each pixel spans several resolution elements, so the model is integrated over every pixel rather than sampled at its center.
#
# ## What you will have
# A posterior for the metallicity, stellar mass and star-formation history, with the dust normalization left broad, and a convergence check that says whether the chains have mixed.
#
# ---
#
# Broadband photometry alone leaves stellar metallicity and dust prior-dominated. An optical spectrum carries absorption-line depths (Hβ, the Mgb triplet, the Fe blends) that constrain the stellar population. This notebook fits a spectrum alone using the same machinery as the quickstart (SEDModel.build with a fixed-length HMC sampler) and shows what it constrains and what stays degenerate. The absolute dust optical depth remains loose because a spectrum sets the continuum shape, not its normalization. Adding photometry closes that degeneracy, as shown in [`07_joint_photo_spec`](07_joint_photo_spec.py).

# %%
import os
import warnings

# Four host devices so the four chains run in parallel.
os.environ["TENGRI_HOST_DEVICES"] = "4"

from _plot_style import C_DATA, C_POST, C_TRUTH, FIG_W_SINGLE, FIG_W_WIDE, setup_style
from _setup import FIG_DIR, quiet

quiet()
setup_style()

# Notebook-specific: we pair the wNE SSP with baked-in nebular, as intended.
warnings.filterwarnings("ignore", message=".*wNE.*")

import time

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

import tengri
from tengri import (
    builders,
    Data,
    DEFAULT,
    Fixed,
    ForwardModel,
    FREE,
    Observation,
    SEDModel,
    Spectroscopy,
    Uniform,
)

# Axis labels for the parameters in the traces, corner and SFH; identical in 05 and 06.
LABELS = {
    "sfh_tsnorm_log_total_mass": r"$\log_{10}\,M_\star\ [M_\odot]$",
    "met_logzsol": r"$\log_{10}(Z_\star/Z_\odot)$",
    "dust_tau_diff": r"$\tau_{\rm diff}$",
    "dust_tau_bc": r"$\tau_{\rm bc}$",
    "sfh_tsnorm_peak_lbt_frac": r"$t_{\rm peak}/t_{\rm age}$",
    "sfh_tsnorm_width_gyr": r"$\sigma_t\ [{\rm Gyr}]$",
}
FLUX_UNIT = 1e-27  # erg s⁻¹ cm⁻² Hz⁻¹, the scale of every flux axis in this notebook

# %% [markdown]
# ## Stellar library and observation
#
# An SDSS-like R≈2000 optical spectrum (3800–9200 Å observed, which is rest-frame
# 3620–8760 Å at z = 0.05). The spectrum covers the 4000 Å break, Hβ, Mgb, the Fe blends,
# Hα, and the Ca II triplet, sampled at 260 pixels to keep the demo fast. The FSPS
# grid has nebular emission baked into the templates at fixed ionization and
# escape fraction.

# %%
SSP_NAME = "prsc_miles_chabrier_wNE"
ssp = tengri.load_ssp(SSP_NAME, download=True)

Z_GAL = 0.05
WAVE_OBS = jnp.linspace(3800.0, 9200.0, 260)  # observed Å, SDSS spectral coverage
obs = Observation(spectroscopy=Spectroscopy(wave_obs=WAVE_OBS, resolution=2000))

# %% [markdown]
# ## Build the model
#
# Truncated-skew-normal SFH (normalization plus two timescales free; skew and
# truncation fixed), free stellar metallicity, and two dust optical depths.
# This is the same physics as notebooks 05 and 07, so the three are comparable.

# %%
sed_model = SEDModel.build(
    ssp_data=ssp,
    observation=obs,
    sfh=builders.sfh.tsnorm(
        all_params=Fixed(DEFAULT), log_total_mass=FREE, peak_lbt_frac=FREE, width_gyr=FREE
    ),
    dust_attenuation=builders.dust.two_component(
        all_params=Fixed(DEFAULT),
        law="calzetti",
        tau_bc=Uniform(0.0, 1.0),
        tau_diff=Uniform(0.0, 1.0),
    ),
    neb={"type": "ssp"},
    met={"type": "delta", "logzsol": Uniform(-1.5, 0.3)},
    redshift=Fixed(Z_GAL),
)
forward = ForwardModel.build(sed=sed_model)
print(f"Free parameters ({sed_model.spec.n_free}): {', '.join(sed_model.spec.free_params)}")

# %% [markdown]
# ## Mock observation
#
# Truth with an interior metallicity; one noisy realization at S/N = 30 per
# pixel.

# %%
truth = sed_model.spec.sample(jax.random.PRNGKey(0))
truth = {
    **truth,
    "met_logzsol": jnp.array(-0.30),
    "dust_tau_bc": jnp.array(0.30),
    "dust_tau_diff": jnp.array(0.25),
    "sfh_tsnorm_log_total_mass": jnp.array(10.5),
}
truth = {k: float(v) for k, v in truth.items()}

p_spec = np.asarray(sed_model.predict_spectrum(truth, wave_obs=WAVE_OBS))
noise = p_spec / 30.0
flux = p_spec + np.random.default_rng(0).normal(size=p_spec.shape) * noise
print(f"Truth metallicity log(Z/Zsun) = {float(truth['met_logzsol']):+.2f}")
print(f"Mock: {len(flux)}-pixel R=2000 spectrum, SNR = 30/pixel")

# %% [markdown]
# ## Fit
#
# Fixed-length Hamiltonian Monte Carlo: four chains, 200 warmup and 300 draws
# each, 50 leapfrog steps per draw. The sampler is preconditioned with the
# model's curvature at the best-fit point, which enables a
# short trajectory to cross this posterior's geometry.

# %%
t0 = time.perf_counter()
posterior = forward.fit(
    Data(spectrum=(flux, noise)),
    key=jax.random.PRNGKey(1),
    verbose=False,
    method="mcmc_hmc",
    precondition=True,
    dense_mass_matrix=False,
    n_chains=4,
    n_warmup=200,
    n_samples=300,
    n_leapfrog_steps=50,
    profile_mass=False,
)
print(f"sampling wall time: {time.perf_counter() - t0:.0f} s")

# %% [markdown]
# ## Convergence and recovery
#
# The table gives each parameter's truth beside the posterior 16/50/84 percentiles. The
# offset column is the distance of the posterior median from the truth in units of the
# half-width of the 68% interval, so 1 means the median sits one posterior width away from
# the truth. `cover` marks whether the truth falls inside the 68% interval. Derived rows
# are the stellar mass and mass-weighted age of every posterior draw.
#
# Split-R̂ above 1.01 means the chains have not mixed, and the numbers should not be
# trusted until the chains run longer.

# %%
rhat = posterior.rhat()
ess = posterior.effective_sample_size()
n_chains = int(posterior.diagnostics["n_chains"])
n_div = posterior.diagnostics["n_divergent"]
props_draws = posterior.properties
truth_props = sed_model.predict(truth).properties

ROWS = [(p, np.asarray(posterior.samples[p]), float(truth[p])) for p in sed_model.spec.free_params]
ROWS += [
    ("log10 M* [Msun]", np.log10(np.asarray(props_draws["stellar_mass"])), float(np.log10(truth_props["stellar_mass"]))),
    ("mass-weighted age [Gyr]", np.asarray(props_draws["mass_weighted_age_gyr"]), float(truth_props["mass_weighted_age_gyr"])),
]
header = f"{'quantity':<26}{'truth':>10}{'p16':>10}{'p50':>10}{'p84':>10}{'offset/w':>10}{'cover':>10}{'R-hat':>8}{'ESS':>7}"
print(header)
print("-" * len(header))
misses = []
n_free = len(sed_model.spec.free_params)
for i, (name, samples, tv) in enumerate(ROWS):
    lo, med, hi = np.percentile(samples, [16, 50, 84])
    offset = (med - tv) / (0.5 * (hi - lo))
    covered = lo <= tv <= hi
    if i < n_free and not covered:
        misses.append(name)
    cover_txt = ("ok" if covered else "miss") if i < n_free else "(derived)"
    r_txt = f"{float(rhat[name]):>8.4f}" if name in rhat else f"{'—':>8}"
    e_txt = f"{float(ess[name]):>7.0f}" if name in ess else f"{'—':>7}"
    print(
        f"{name:<26}{tv:>10.3f}{lo:>10.3f}{med:>10.3f}{hi:>10.3f}{offset:>+10.2f}"
        f"{cover_txt:>10}{r_txt}{e_txt}"
    )
rmax = max(float(v) for v in rhat.values())
print(f"\n68% coverage of the free parameters: {n_free - len(misses)}/{n_free}")
print(f"missed: {', '.join(misses) if misses else 'none'}")
print(f"max split-R̂ = {rmax:.4f}   divergences = {n_div}   ({n_chains} chains)")
print(
    "R-hat criterion 1.01: "
    + ("met" if rmax <= 1.01 else "NOT met, run the chains longer before trusting these numbers")
)

# %% [markdown]
# Metallicity recovers tightly, and its truth falls inside the 68% interval. The diffuse dust
# optical depth is narrow but its median sits below the truth by about one posterior width.
# The birth-cloud dust stays broad: a spectrum fixes the continuum shape, not the overall dust
# level. Stellar mass and the peak time are narrow too, and their medians sit above the truth
# by roughly one posterior width. The SFH width is the broadest of the three timescales. For
# this noise draw the spectrum places the mass and the star-formation timing high, as the table
# shows.
#
# Four of the six free parameters miss their 68% intervals. For correlated parameters that
# many misses is not rare by chance alone, so it does not prove a bias. The R-hat line
# matters more: the maximum R-hat is above 1.01, so these chains have not mixed to the
# criterion used in notebook 05. Treat the intervals as provisional until the chains run
# longer. The sampler settings are left as they are here.

# %% [markdown]
# ## Posterior spectrum
#
# The posterior spectrum (median and 68% band) over the observed flux, with the residuals
# below. The residual panel is $(d-m)/\sigma$ per pixel, and the shaded band is the central
# 68% spread of the posterior-predictive model in the same units.

# %%
N_DRAW = 60
idx = np.linspace(0, len(next(iter(posterior.samples.values()))) - 1, N_DRAW).astype(int)
draws = [{k: float(v[i]) for k, v in posterior.samples.items()} for i in idx]
spec_draws = np.stack([np.asarray(sed_model.predict_spectrum(p, wave_obs=WAVE_OBS)) for p in draws])
sp_lo, sp_med, sp_hi = np.percentile(spec_draws, [16, 50, 84], axis=0)
resid = (flux - sp_med) / noise
chi2_dof = float(np.sum(resid**2) / len(resid))
wave_A = np.asarray(WAVE_OBS)

fig = plt.figure(figsize=(FIG_W_SINGLE + 2.0, 5.2))
gs = fig.add_gridspec(2, 1, height_ratios=[3, 1], hspace=0.05)
ax, ax_r = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
ax.plot(wave_A, flux / FLUX_UNIT, color=C_DATA, lw=0.6, alpha=0.7, label="observed")
ax.fill_between(wave_A, sp_lo / FLUX_UNIT, sp_hi / FLUX_UNIT, color=C_POST, alpha=0.35, lw=0, label="posterior 68%")
ax.plot(wave_A, sp_med / FLUX_UNIT, color=C_POST, lw=1.0, label="posterior median")
ax.set_ylabel(r"$F_\nu$ [$10^{-27}$ erg s$^{-1}$ cm$^{-2}$ Hz$^{-1}$]")
ax.set_title(rf"Posterior spectrum   ($\chi^2/N$ = {chi2_dof:.2f})", fontsize=11)
ax.legend(frameon=False, fontsize=9, loc="upper left")
plt.setp(ax.get_xticklabels(), visible=False)
ax_r.axhspan(-1, 1, alpha=0.08, color="0.5")
ax_r.axhline(0, color="0.4", lw=0.8)
ax_r.plot(wave_A, resid, color=C_DATA, lw=0.5)
ax_r.set_ylim(-3.5, 3.5)
ax_r.set_xlabel(r"observed wavelength  [$\mathrm{\AA}$]")
ax_r.set_ylabel(r"$(d-m)/\sigma$")
fig.savefig(FIG_DIR / "06_spectrum_fit.png", dpi=300, bbox_inches="tight")
plt.show()

# %%
def corner_plot(samples, names, truths):
    """Lower-triangle pair plot of posterior samples: 2D histograms, 1D marginals, truths dashed."""
    n = len(names)
    fig, axes = plt.subplots(n, n, figsize=(FIG_W_WIDE * 0.8, FIG_W_WIDE * 0.8))
    for i in range(n):
        for j in range(n):
            ax = axes[i, j]
            if j > i:
                ax.set_visible(False)
                continue
            xj = np.asarray(samples[names[j]])
            if i == j:
                ax.hist(xj, bins=30, color=C_POST, alpha=0.6, density=True)
                ax.axvline(truths[names[j]], color=C_TRUTH, ls="--", lw=1.2)
                ax.set_yticks([])
            else:
                yi = np.asarray(samples[names[i]])
                ax.hist2d(xj, yi, bins=30, cmap="Blues")
                ax.axvline(truths[names[j]], color=C_TRUTH, ls="--", lw=1.0)
                ax.axhline(truths[names[i]], color=C_TRUTH, ls="--", lw=1.0)
            ax.tick_params(labelsize=7)
            if i == n - 1:
                ax.set_xlabel(LABELS[names[j]], fontsize=9)
            if j == 0 and i > 0:
                ax.set_ylabel(LABELS[names[i]], fontsize=9)
    return fig


# %% [markdown]
# ## Corner
#
# The six free parameters, with the truth dashed.

# %%
fig_corner = corner_plot(posterior.samples, list(sed_model.spec.free_params), truth)
fig_corner.savefig(FIG_DIR / "06_corner.png", dpi=200, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## Star-formation history
#
# The posterior star-formation rate against lookback time, from 200 posterior draws, with the
# true history dashed. The x axis runs over the lookback times where the posterior allows
# star formation, and coverage is counted over that same range. Inside that range the true
# history lies within the 95% band throughout, but within the 68% band at fewer lookback times
# than the nominal level, which matches the recovery table: the spectrum constrains the recent
# and intermediate star formation better than its overall amplitude.

# %%
truth_free = {k: truth[k] for k in sed_model.spec.free_params}
post_draws = posterior.resample(jax.random.PRNGKey(3), n=200)
post_list = [{k: float(v[i]) for k, v in post_draws.items()} for i in range(200)]
sfh_list = [sed_model.predict_sfh(p, grid="native") for p in post_list]
t_sfh = np.asarray(sfh_list[0]["t_gyr"])
sfr_post = np.stack([np.asarray(s["sfr_full"]) for s in sfh_list])
sfr_q = np.percentile(sfr_post, [2.5, 16, 50, 84, 97.5], axis=0)
sfr_true = np.asarray(sed_model.predict_sfh(truth_free, grid="native")["sfr_full"])
support = sfr_q[4] > 0.01 * sfr_q[4].max()  # where the 95% band is non-negligible
t_max = float(t_sfh[support].max())
in68 = np.mean(((sfr_true >= sfr_q[1]) & (sfr_true <= sfr_q[3]))[support])
in95 = np.mean(((sfr_true >= sfr_q[0]) & (sfr_true <= sfr_q[4]))[support])
print(
    f"over lookback times 0–{t_max:.1f} Gyr: true SFH inside the 68% band at {100 * in68:.0f}%, "
    f"inside the 95% band at {100 * in95:.0f}%"
)

fig_sfh, ax_s = plt.subplots(figsize=(FIG_W_SINGLE, 4.6))
ax_s.fill_between(t_sfh, sfr_q[0], sfr_q[4], color=C_POST, alpha=0.15, lw=0, label="posterior 95%")
ax_s.fill_between(t_sfh, sfr_q[1], sfr_q[3], color=C_POST, alpha=0.35, lw=0, label="posterior 68%")
ax_s.plot(t_sfh, sfr_q[2], color=C_POST, lw=1.6, label="posterior median")
ax_s.plot(t_sfh, sfr_true, color=C_TRUTH, lw=1.3, ls="--", label="truth")
ax_s.set_xlim(t_max, 0.0)
ax_s.set_ylim(0.0, 1.1 * float(sfr_q[4][support].max()))
ax_s.set_xlabel(r"lookback time  [Gyr]")
ax_s.set_ylabel(r"SFR  [$M_\odot\,\mathrm{yr}^{-1}$]")
ax_s.legend(frameon=False, fontsize=9, loc="upper left")
ax_s.set_title("Posterior star-formation history", fontsize=11)
fig_sfh.savefig(FIG_DIR / "06_sfh_posterior.png", dpi=200, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## Derived quantities
#
# Stellar mass and mass-weighted age, each as the histogram of every posterior draw. The
# dashed line is the truth, the shaded band the central 68%. The numbers behind these
# panels are in the recovery table above.

# %%
DERIVED_PANELS = (
    ("log10 M* [Msun]", np.log10(np.asarray(props_draws["stellar_mass"])), float(np.log10(truth_props["stellar_mass"]))),
    ("mass-weighted age [Gyr]", np.asarray(props_draws["mass_weighted_age_gyr"]), float(truth_props["mass_weighted_age_gyr"])),
)
fig_d, axes_d = plt.subplots(1, 2, figsize=(FIG_W_SINGLE + 1.0, 3.4))
for ax_d, (name, x, x_t) in zip(axes_d, DERIVED_PANELS):
    lo68, med, hi68 = np.percentile(x, [16, 50, 84])
    rng_show = (min(np.percentile(x, 0.5), x_t), max(np.percentile(x, 99.5), x_t))
    ax_d.hist(x, bins=15, range=rng_show, color=C_POST, alpha=0.55, density=True)
    ax_d.axvspan(lo68, hi68, color=C_POST, alpha=0.12, lw=0)
    ax_d.axvline(med, color=C_POST, lw=1.4)
    ax_d.axvline(x_t, color=C_TRUTH, ls="--", lw=1.4)
    ax_d.set_xlabel(name)
    ax_d.set_yticks([])
fig_d.tight_layout()
fig_d.savefig(FIG_DIR / "06_derived_recovery.png", dpi=200, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## Residuals and spectral features
#
# The full normalized residual $(d-m)/\sigma$ across the spectrum, with the posterior-predictive
# spread of the model in the same units as a shaded band. The three insets zoom on the
# features that carry the stellar-population constraint: the 4000 Å break with Ca II H and
# K, the Mgb and Fe absorption blends, and H$\alpha$ with [N II]. In each inset the dots are
# the observed spectrum, the line is the posterior median and the band is the central 68%.
# Coherent residuals across a feature mean the model misses its depth or width, not that the
# noise is wrong.

# %%
spread_sig = np.percentile(spec_draws - sp_med, [2.5, 97.5], axis=0) / noise
ZOOM_REGIONS = (
    ("4000 Å break and Ca II H+K", 3900.0, 4450.0),
    ("Mgb and Fe blends", 5150.0, 5700.0),
    (r"H$\alpha$ and [N II]", 6750.0, 7050.0),
)
fig_z = plt.figure(figsize=(10.0, 7.2))
gs_z = fig_z.add_gridspec(2, 3, height_ratios=[1.0, 0.85], hspace=0.42, wspace=0.28)
for j, (title, lo_w, hi_w) in enumerate(ZOOM_REGIONS):
    axz = fig_z.add_subplot(gs_z[0, j])
    m = (lo_w <= WAVE_OBS) & (hi_w >= WAVE_OBS)
    axz.fill_between(wave_A[m], sp_lo[m] / FLUX_UNIT, sp_hi[m] / FLUX_UNIT, color=C_POST, alpha=0.35,
                     lw=0, label="posterior 68%")
    axz.plot(wave_A[m], sp_med[m] / FLUX_UNIT, color=C_POST, lw=1.4, label="posterior median")
    axz.errorbar(wave_A[m], flux[m] / FLUX_UNIT, yerr=noise[m] / FLUX_UNIT, fmt="o", ms=2.5,
                 color=C_DATA, elinewidth=0.6, capsize=0, label="observed")
    axz.set_title(title, fontsize=10)
    axz.set_xlabel(r"observed wavelength  [$\mathrm{\AA}$]", fontsize=9)
    axz.set_ylabel(r"$F_\nu$ [$10^{-27}$ erg s$^{-1}$ cm$^{-2}$ Hz$^{-1}$]", fontsize=8)
    if j == 0:
        axz.legend(frameon=False, fontsize=7, loc="lower right")

ax_f = fig_z.add_subplot(gs_z[1, :])
ax_f.fill_between(wave_A, spread_sig[0], spread_sig[1], color=C_POST, alpha=0.25, lw=0,
                  label="model spread, 95% (posterior draws)")
ax_f.axhspan(-1, 1, color="0.8", alpha=0.35, lw=0)
ax_f.axhline(0, color="0.4", lw=0.8)
ax_f.plot(wave_A, resid, "o", color=C_DATA, ms=2.2, alpha=0.8, label="(d-m)/$\\sigma$")
for _, lo_w, hi_w in ZOOM_REGIONS:
    ax_f.axvspan(lo_w, hi_w, color="0.5", alpha=0.12, lw=0)
ylim_f = max(3.5, float(np.max(np.abs(resid))) + 0.5, float(np.max(np.abs(spread_sig))) + 0.5)
ax_f.set_xlim(float(wave_A[0]), float(wave_A[-1]))
ax_f.set_ylim(-ylim_f, ylim_f)
ax_f.set_xlabel(r"observed wavelength  [$\mathrm{\AA}$]")
ax_f.set_ylabel(r"$(d-m)/\sigma$")
ax_f.legend(frameon=False, fontsize=8, loc="upper left")
ax_f.set_title(rf"Normalized residuals   ($\chi^2/N$ = {chi2_dof:.2f})", fontsize=11)
fig_z.savefig(FIG_DIR / "06_residuals_zoom.png", dpi=200, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## Summary
#
# A spectrum alone pins the metallicity well and gives tight stellar-mass and timing
# constraints. Those constraints sit about one posterior width from the truth for this noise
# draw, and the dust normalization stays broad, since a spectrum fixes the continuum shape and
# not the overall dust level. Check the R-hat line of the recovery table before using any of
# these intervals. [`07_joint_photo_spec`](07_joint_photo_spec.py) adds broadband photometry,
# which constrains the dust.

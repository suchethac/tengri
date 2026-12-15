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
# Fit an SDSS-like optical spectrum alone to constrain stellar age and metallicity. You'll see what spectroscopy constrains sharply (age, metallicity via absorption lines) and what stays loose (absolute dust optical depth).
#
# ## What you need
# An SSP grid at R ≳ 2000, an observed optical spectrum (for example, 3800–9200 Å). The fit uses the exact flux-conserving spectrum: at 260 pixels each pixel spans several resolution elements, so the model is integrated over every pixel rather than sampled at its center.
#
# ## What you will have
# A posterior with tight age and metallicity but loose dust normalization. This shows why combining spectroscopy with photometry helps.
#
# ---
#
# Broadband photometry alone leaves stellar metallicity and dust prior-dominated. An optical spectrum carries absorption-line depths (Hβ, the Mgb triplet, the Fe blends) that pin stellar age and metallicity. This notebook fits a spectrum alone using the same machinery as the quickstart (SEDModel.build with a fixed-length HMC sampler) and shows what it constrains and what stays degenerate. The absolute dust optical depth remains loose because a spectrum sets the continuum shape, not its normalization. Adding photometry closes that degeneracy, as shown in [`07_joint_photo_spec`](07_joint_photo_spec.py).

# %%
import os
import warnings

# Four host devices so the four chains run in parallel.
os.environ["TENGRI_HOST_DEVICES"] = "4"

from _setup import FIG_DIR, quiet

quiet()

# Notebook-specific: we pair the wNE SSP with baked-in nebular, as intended.
warnings.filterwarnings("ignore", message=".*wNE.*")

import time
from pathlib import Path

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
    plot,
    SEDModel,
    Spectroscopy,
    Uniform,
)

plot.setup_style()

C_POST, C_TRUTH, C_DATA = "#3a76d9", "0.15", "#c3372a"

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
WAVE_OBS = jnp.linspace(3800.0, 9200.0, 260)  # SDSS spectral coverage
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
    met={"logzsol": Uniform(-1.5, 0.3)},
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
wave_um = np.asarray(WAVE_OBS) / 1e4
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
rhat = posterior.rhat()
rmax = max(float(v) for v in rhat.values())
print(f"{time.perf_counter() - t0:.0f} s   max R-hat {rmax:.3f}")

# %% [markdown]
# ## Recovery: what a spectrum alone pins
#
# Metallicity, stellar mass, and the SFH timescales recover tightly. The
# diffuse dust optical depth is constrained (it shapes the continuum slope), but
# the birth-cloud component `tau_bc` stays broad because a spectrum fixes the
# continuum shape, not the overall dust normalization.

# %%
params = sed_model.spec.free_params
print(f"{'parameter':<28}{'truth':>9}{'p16':>9}{'p50':>9}{'p84':>9}  cover")
print("-" * 66)
n_cov = 0
for p in params:
    s = np.asarray(posterior.samples[p])
    lo, med, hi = np.percentile(s, [16, 50, 84])
    tv = float(truth[p])
    ok = lo <= tv <= hi
    n_cov += ok
    print(f"{p:<28}{tv:>9.3f}{lo:>9.3f}{med:>9.3f}{hi:>9.3f}  {'ok' if ok else 'miss'}")
print(f"\n68% coverage: {n_cov}/{len(params)}")

# %% [markdown]
# ## Posterior SED

# %%
N_DRAW = 60
idx = np.linspace(0, len(next(iter(posterior.samples.values()))) - 1, N_DRAW).astype(int)
draws = [{k: float(v[i]) for k, v in posterior.samples.items()} for i in idx]
spec_draws = np.stack(
    [np.asarray(sed_model.predict_spectrum(p, wave_obs=WAVE_OBS)) for p in draws]
)
sp_lo, sp_med, sp_hi = np.percentile(spec_draws, [16, 50, 84], axis=0)
resid = (flux - sp_med) / noise
chi2_dof = float(np.sum(resid**2) / len(resid))

fig = plt.figure(figsize=(9.2, 5.2))
gs = fig.add_gridspec(2, 1, height_ratios=[3, 1], hspace=0.05)
ax, ax_r = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
ax.plot(wave_um, flux, color=C_DATA, lw=0.6, alpha=0.7, label="observed")
ax.fill_between(wave_um, sp_lo, sp_hi, color=C_POST, alpha=0.35, lw=0, label="posterior 68%")
ax.plot(wave_um, sp_med, color=C_POST, lw=1.0, label="posterior median")
ax.set_ylabel(r"$F_\nu$  [erg s$^{-1}$ cm$^{-2}$ Hz$^{-1}$]")
ax.set_title(rf"Posterior spectrum   ($\chi^2/N$ = {chi2_dof:.2f})", fontsize=11)
ax.legend(frameon=False, fontsize=9, loc="upper left")
plt.setp(ax.get_xticklabels(), visible=False)
ax_r.axhspan(-1, 1, alpha=0.08, color="0.5")
ax_r.axhline(0, color="0.4", lw=0.8)
ax_r.plot(wave_um, resid, color=C_DATA, lw=0.5)
ax_r.set_ylim(-3.5, 3.5)
ax_r.set_xlabel(r"observed wavelength  [$\mu$m]")
ax_r.set_ylabel(r"$(d-m)/\sigma$")
fig.savefig(FIG_DIR / "06_spectrum_fit.png", dpi=300, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## Corner

# %%
labels = {
    "met_logzsol": r"$\log Z/Z_\odot$",
    "dust_tau_bc": r"$\tau_{\rm bc}$",
    "dust_tau_diff": r"$\tau_{\rm diff}$",
    "sfh_tsnorm_log_total_mass": r"$\log M_\star$",
    "sfh_tsnorm_peak_lbt_frac": r"$t_{\rm peak}/t_{\rm age}$",
    "sfh_tsnorm_width_gyr": r"$\sigma_t$",
}
fig_corner = posterior.plot_corner(truths=truth, color=C_POST)
for ax_c in fig_corner.axes:  # readable axis labels in place of parameter keys
    if ax_c.get_xlabel() in labels:
        ax_c.set_xlabel(labels[ax_c.get_xlabel()], fontsize=11)
    if ax_c.get_ylabel() in labels:
        ax_c.set_ylabel(labels[ax_c.get_ylabel()], fontsize=11)
fig_corner.savefig(FIG_DIR / "06_corner.png", dpi=200, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## Star-formation history
#
# The posterior star-formation rate against lookback time, from 200 posterior draws, with the true history dashed. The optical spectrum sets the stellar age and metallicity, so the band shows which lookback times the spectrum constrains and which it leaves open.

# %%
truth_free = {k: truth[k] for k in sed_model.spec.free_params}
post_draws = posterior.resample(jax.random.PRNGKey(3), n=200)
post_list = [{k: float(v[i]) for k, v in post_draws.items()} for i in range(200)]
sfh_list = [sed_model.predict_sfh(p, grid="native") for p in post_list]
t_sfh = np.asarray(sfh_list[0]["t_gyr"])
sfr_post = np.stack([np.asarray(s["sfr_full"]) for s in sfh_list])
sfr_q = np.percentile(sfr_post, [2.5, 16, 50, 84, 97.5], axis=0)
sfr_true = np.asarray(sed_model.predict_sfh(truth_free, grid="native")["sfr_full"])
in68 = np.mean((sfr_true >= sfr_q[1]) & (sfr_true <= sfr_q[3]))
in95 = np.mean((sfr_true >= sfr_q[0]) & (sfr_true <= sfr_q[4]))
print(f"true SFH inside the 68% band at {100 * in68:.0f}% of lookback times, 95% band at {100 * in95:.0f}%")

fig_sfh, ax_s = plt.subplots(figsize=(8.0, 4.6))
ax_s.fill_between(t_sfh, sfr_q[0], sfr_q[4], color=C_POST, alpha=0.15, lw=0, label="posterior 95%")
ax_s.fill_between(t_sfh, sfr_q[1], sfr_q[3], color=C_POST, alpha=0.35, lw=0, label="posterior 68%")
ax_s.plot(t_sfh, sfr_q[2], color=C_POST, lw=1.6, label="posterior median")
ax_s.plot(t_sfh, sfr_true, color=C_TRUTH, lw=1.3, ls="--", label="truth")
ax_s.set_xlim(t_sfh.max(), 0.0)
ax_s.set_ylim(0.0, 1.1 * float(sfr_q[4].max()))
ax_s.set_xlabel(r"lookback time  [Gyr]")
ax_s.set_ylabel(r"SFR  [$M_\odot\,\mathrm{yr}^{-1}$]")
ax_s.legend(frameon=False, fontsize=9, loc="upper left")
ax_s.set_title("Posterior star-formation history", fontsize=11)
fig_sfh.savefig(FIG_DIR / "06_sfh_posterior.png", dpi=200, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## Derived quantities
#
# Stellar mass, 100 Myr SFR, specific SFR and mass-weighted age, each as the distribution of the 200 posterior draws (the histograms show the central 96% of them, plus the truth). The dashed line is the truth and the shaded band is the central 68%. The spectrum pins the mass-weighted age and metallicity most directly, so read the age panel first; the panel titles report whether the truth falls inside the 68% and 95% intervals.

# %%
DERIVED_NAMES = ("stellar_mass", "sfr_100myr", "ssfr", "mass_weighted_age_gyr")
props_list = [sed_model.predict(p).properties for p in post_list]
derived_draws = {k: np.asarray([float(d[k]) for d in props_list]) for k in DERIVED_NAMES}
truth_props = sed_model.predict(truth_free).properties
DERIVED_PANELS = (
    ("stellar_mass", r"$\log_{10}\,M_\star$  [$M_\odot$]", True),
    ("sfr_100myr", r"$\log_{10}\,\mathrm{SFR}_{100\,\mathrm{Myr}}$  [$M_\odot\,\mathrm{yr}^{-1}$]", True),
    ("ssfr", r"$\log_{10}\,\mathrm{sSFR}$  [yr$^{-1}$]", True),
    ("mass_weighted_age_gyr", "mass-weighted age  [Gyr]", False),
)
fig_d, axes_d = plt.subplots(2, 2, figsize=(8.6, 6.4))
print(f"{'quantity':<24}{'truth':>12}{'in 68%':>8}{'in 95%':>8}")
for i, (ax_d, (name, xlabel, log_scale)) in enumerate(zip(axes_d.ravel(), DERIVED_PANELS)):
    vals = derived_draws[name]
    ok = np.isfinite(vals) & (vals > 0) if log_scale else np.isfinite(vals)
    x = np.log10(vals[ok]) if log_scale else vals[ok]
    tv = float(truth_props[name])
    x_t = np.log10(tv) if log_scale else tv
    lo68, med, hi68 = np.percentile(x, [16, 50, 84])
    lo95, hi95 = np.percentile(x, [2.5, 97.5])
    in68_d, in95_d = lo68 <= x_t <= hi68, lo95 <= x_t <= hi95
    print(f"{name:<24}{tv:>12.3e}{'yes' if in68_d else 'no':>8}{'yes' if in95_d else 'no':>8}")
    lo_show, hi_show = np.percentile(x, [2, 98])
    rng_show = (min(lo_show, x_t), max(hi_show, x_t))
    x_show = x[(x >= rng_show[0]) & (x <= rng_show[1])]
    ax_d.hist(x_show, bins=30, range=rng_show, color=C_POST, alpha=0.55, density=True,
              label="posterior draws")
    ax_d.axvspan(lo68, hi68, color=C_POST, alpha=0.12, lw=0)
    ax_d.axvline(med, color=C_POST, lw=1.4, label="posterior median")
    ax_d.axvline(x_t, color=C_TRUTH, ls="--", lw=1.4, label="truth")
    ax_d.set_xlabel(xlabel)
    ax_d.set_yticks([])
    ax_d.set_title(
        f"truth in 68%: {'yes' if in68_d else 'no'},  in 95%: {'yes' if in95_d else 'no'}",
        fontsize=9,
    )
    if i == 0:
        ax_d.legend(frameon=False, fontsize=8, loc="upper left")
fig_d.tight_layout()
fig_d.savefig(FIG_DIR / "06_derived_recovery.png", dpi=200, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## Residuals and spectral features
#
# The full normalized residual $(d-m)/\sigma$ across the spectrum, with the posterior-predictive spread of the model in the same units as a shaded band. The three insets zoom on the features that carry the age and metallicity constraint: the 4000 Å break with Ca II H and K, the Mgb and Fe absorption blends, and H$\alpha$ with [N II]. In each inset the dots are the observed spectrum, the line is the posterior median and the band is the central 68%. Coherent residuals across a feature mean the model misses its depth or width, not that the noise is wrong.

# %%
r_full = (flux - sp_med) / noise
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
    m = (WAVE_OBS >= lo_w) & (WAVE_OBS <= hi_w)
    fscale = 10.0 ** np.floor(np.log10(np.median(flux[m])))
    axz.fill_between(WAVE_OBS[m], sp_lo[m] / fscale, sp_hi[m] / fscale, color=C_POST, alpha=0.35,
                     lw=0, label="posterior 68%")
    axz.plot(WAVE_OBS[m], sp_med[m] / fscale, color=C_POST, lw=1.4, label="posterior median")
    axz.errorbar(WAVE_OBS[m], flux[m] / fscale, yerr=noise[m] / fscale, fmt="o", ms=2.5,
                 color=C_DATA, elinewidth=0.6, capsize=0, label="observed")
    axz.set_title(title, fontsize=10)
    axz.set_xlabel(r"observed wavelength  [Angstrom]", fontsize=9)
    axz.set_ylabel(
        rf"$F_\nu$  [{fscale:.0e} erg s$^{{-1}}$ cm$^{{-2}}$ Hz$^{{-1}}$]", fontsize=8
    )
    if j == 0:
        axz.legend(frameon=False, fontsize=7, loc="lower right")

ax_f = fig_z.add_subplot(gs_z[1, :])
ax_f.fill_between(WAVE_OBS, spread_sig[0], spread_sig[1], color=C_POST, alpha=0.25, lw=0,
                  label="model spread, 95% (posterior draws)")
ax_f.axhspan(-1, 1, color="0.8", alpha=0.35, lw=0)
ax_f.axhline(0, color="0.4", lw=0.8)
ax_f.plot(WAVE_OBS, r_full, "o", color=C_DATA, ms=2.2, alpha=0.8, label="(d-m)/$\\sigma$")
for _, lo_w, hi_w in ZOOM_REGIONS:
    ax_f.axvspan(lo_w, hi_w, color="0.5", alpha=0.12, lw=0)
ylim_f = max(3.5, float(np.max(np.abs(r_full))) + 0.5, float(np.max(np.abs(spread_sig))) + 0.5)
ax_f.set_xlim(float(WAVE_OBS[0]), float(WAVE_OBS[-1]))
ax_f.set_ylim(-ylim_f, ylim_f)
ax_f.set_xlabel(r"observed wavelength  [Angstrom]")
ax_f.set_ylabel(r"$(d-m)/\sigma$")
ax_f.legend(frameon=False, fontsize=8, loc="upper left")
ax_f.set_title(rf"Normalized residuals   ($\chi^2/N$ = {chi2_dof:.2f})", fontsize=11)
fig_z.savefig(FIG_DIR / "06_residuals_zoom.png", dpi=200, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## Summary
#
# The fit takes several minutes on a CPU; the diagnostics printed above give its R-hat. Spectroscopy
# alone constrains stellar age, metallicity, and mass sharply from the absorption
# features, but dust normalization remains loose.
# [`07_joint_photo_spec`](07_joint_photo_spec.py) adds broadband
# photometry, which fixes dust and tightens convergence.

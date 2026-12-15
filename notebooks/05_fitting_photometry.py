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

# %%
import os

os.environ["TENGRI_HOST_DEVICES"] = "4"  # four CPU devices, one per chain

# %% [markdown]
# # Fitting photometry
#
# ## What you will do
# Extend the quickstart model to eight free parameters, adding stellar metallicity and diffuse dust optical depth. You'll fit a mock galaxy and verify that the posterior is trustworthy through convergence diagnostics, chain traces, and posterior predictive checks.
#
# ## What you need
# An SSP grid, a panchromatic photometric filter set (UV through mid-infrared), and a clear understanding of degeneracies between age, metallicity, and dust.
#
# ## What you will have
# A posterior sample with per-parameter convergence statistics, chain traces, posterior-predictive residuals, and confidence in the credible intervals.
#
# ---
#
# [`00_quickstart`](00_quickstart.py) ran a minimal fit. This notebook keeps the same machinery — `SEDModel.build` with the `WavePrecomp` lookup table, MCMC sampling — and extends it in the two ways that matter for real work. First, we add free parameters: stellar metallicity and diffuse dust optical depth, opening the classic age–metallicity–dust degeneracy that broadband photometry struggles with. Second, we verify the posterior using per-parameter split-R̂, effective sample size, divergence counts, chain traces, and posterior-predictive χ². These diagnostics let you know whether a credible interval actually means something.

# %%
from _setup import FIG_DIR, effective_wavelengths_um, quiet

quiet()

# Notebook-specific: we pair the wNE SSP with baked-in nebular, as intended.
import warnings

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
    cosmology,
    DEFAULT,
    Fixed,
    ForwardModel,
    FREE,
    generate_mock,
    Observation,
    Photometry,
    plot,
    SEDModel,
    Uniform,
    WavePrecomp,
)
from tengri.utils.conversions import lnu_to_fnu

plot.setup_style()

C_POST, C_TRUTH, C_DATA = "#3a76d9", "0.15", "#c3372a"

# %% [markdown]
# ## Stellar library and observation
#
# The same UV–MIR bandset as the quickstart (GALEX → WISE) and the same SSP grid, which carries its nebular emission (lines and continuum), so no separate nebular model is needed.

# %%
SSP_NAME = "prsc_miles_chabrier_wNE"
ssp = tengri.load_ssp(SSP_NAME, download=True)

FILTERS = [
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
    "wise_w3",
    "wise_w4",
]
obs = Observation(photometry=Photometry.from_names(FILTERS))

# %% [markdown]
# ## Build the model
#
# The quickstart's model, plus two extra free parameters: stellar metallicity
# and diffuse dust optical depth. Eight free parameters in all. `approx=WavePrecomp()`
# precomputes the SSP × filter integrals for efficiency.

# %%
sed_model = SEDModel.build(
    ssp_data=ssp,
    observation=obs,
    approx=WavePrecomp(),
    sfh=builders.sfh.tsnorm(all_params=FREE),
    dust_attenuation=builders.dust.two_component(
        all_params=Fixed(DEFAULT),
        law="calzetti",
        tau_bc=Uniform(0.0, 1.0),
        tau_diff=Uniform(0.0, 1.0),
    ),
    dust_emission=builders.dust.emission.modified_blackbody(all_params=Fixed(DEFAULT)),
    neb=builders.neb.ssp(),
    met={"logzsol": Uniform(-1.5, 0.3)},
    redshift=Fixed(0.05),
)
forward = ForwardModel.build(sed=sed_model)
print(sed_model.summary())
print(f"\nFree parameters ({sed_model.spec.n_free}): {', '.join(sed_model.spec.free_params)}")

# %% [markdown]
# ## Mock observation
#
# One draw from the prior is the truth (so the truth is always inside the
# prior — no chance of the broken "truth outside the prior" setup). S/N = 20 is
# realistic for a survey source.

# %%
key = jax.random.PRNGKey(7)
key_truth, key_mock, key_fit = jax.random.split(key, 3)

truth = sed_model.spec.sample(key_truth)
mock = generate_mock(sed_model, truth, key=key_mock, snr=20.0)
flux_obs = np.asarray(mock["flux_obs"])
noise = np.asarray(mock["noise"])

phot = obs.photometry
wave_eff_um = effective_wavelengths_um(phot)
print(f"Mock: {len(flux_obs)} bands, SNR = 20")

# %% [markdown]
# ## Fit
#
# The no-argument default is tuned for a 15–20 s posterior; this notebook asks for stricter convergence with 300 warmup steps and 600 draws per chain, about 30 s on this machine. The sampler runs four NUTS chains in parallel and marginalizes the stellar mass analytically, so it never has to be drawn.

# %%
map_result = forward.fit(flux_obs, noise, method="map", key=key_fit, n_steps=200)

t = time.perf_counter()
posterior = forward.fit(flux_obs, noise, key=key_fit, n_warmup=300, n_samples=600)
wall_mcmc = time.perf_counter() - t
print(f"  NUTS fast posterior wall: {wall_mcmc:6.2f} s")
posterior.summary()

# %% [markdown]
# ## Convergence
#
# Before any science: did the chains converge? Split-R̂ should be < 1.01,
# effective sample size (ESS) a healthy fraction of the draws, and
# divergences few. Anything failing here means the credible intervals are not
# trustworthy. A divergence count of a few percent means the integrator could not follow part of the posterior; read the widths of the worst-R̂ parameters as approximate. It also means the tails are under-explored, so quote medians and 68% intervals and do not lean on the extreme quantiles.

# %%
rhat = posterior.rhat()
ess = posterior.effective_sample_size()
n_div = posterior.diagnostics.get("n_divergent", "n/a")

print(f"{'parameter':<28}{'R̂':>8}{'ESS':>9}")
print("-" * 45)
for p in rhat:
    e = ess.get(p)
    estr = "—" if e is None else f"{float(e):.0f}"
    print(f"{p:<28}{float(rhat[p]):>8.4f}{estr:>9}")
rhat_max = max(float(v) for v in rhat.values())
n_chains = max(int(posterior.diagnostics.get("n_chains", 1)), 1)
n_total = int(next(iter(posterior.samples.values())).shape[0])
n_per_chain = n_total // n_chains
print(
    f"\nmax split-R̂ = {rhat_max:.4f}   divergences = {n_div}   min ESS = {min(float(v) for v in ess.values()):.0f}   ({n_chains} chains × {n_per_chain} draws = {n_total})"
)

# %% [markdown]
# <!-- docs-voice: criterion -->
# Chain traces for the three parameters driving the age–metallicity–dust
# degeneracy. Well-mixed chains overlap and look like white noise; chains
# that separate or wander indicate poor mixing.

# %%
trace_params = [
    p
    for p in ("sfh_tsnorm_log_total_mass", "met_logzsol", "dust_tau_diff")
    if p in posterior.samples
]
fig_tr, axes_tr = plt.subplots(
    len(trace_params), 1, figsize=(8.0, 1.7 * len(trace_params)), sharex=True
)
if len(trace_params) == 1:
    axes_tr = [axes_tr]
for ax_t, p in zip(axes_tr, trace_params):
    chains = np.asarray(posterior.samples[p])
    if chains.ndim == 1:  # flat (n_total,) → reshape to (n_chains, n_draws)
        chains = chains.reshape(2, -1)
    for ci in range(chains.shape[0]):
        ax_t.plot(chains[ci], lw=0.5, alpha=0.7)
    if p in truth:
        ax_t.axhline(float(truth[p]), color=C_TRUTH, ls="--", lw=1.2)
    ax_t.set_ylabel(p.replace("sfh_tsnorm_", "").replace("dust_", ""), fontsize=9)
axes_tr[-1].set_xlabel("draw")
axes_tr[0].set_title("Chain traces (dashed = truth)", fontsize=11)
fig_tr.tight_layout()
fig_tr.savefig(FIG_DIR / "05_traces.png", dpi=200, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## Recovery
#
# Stellar mass, SFR, sSFR rolled up from the SFH integral, with the input truth
# alongside the posterior 16/50/84 percentiles.

# %%
N_DRAWS = 200
draws = posterior.resample(jax.random.PRNGKey(11), n=N_DRAWS)


def draw_dicts(n):
    for i in range(n):
        yield {k: float(v[i]) for k, v in draws.items()}


DERIVED_KEYS = ("stellar_mass", "sfr_100myr", "sfr_10myr", "ssfr")
dsamples = {k: [] for k in DERIVED_KEYS}
for p in draw_dicts(N_DRAWS):
    pred = sed_model.predict(p)
    d = pred.properties
    for k in DERIVED_KEYS:
        v = d.get(k)
        dsamples[k].append(float("nan") if v is None else float(v))

pred_truth = sed_model.predict(truth)
truth_derived = pred_truth.properties
print(f"{'quantity':<14}{'truth':>14}{'p16':>14}{'p50':>14}{'p84':>14}")
print("-" * 70)
for k in DERIVED_KEYS:
    lo, med, hi = np.percentile(dsamples[k], [16, 50, 84])
    tv = truth_derived.get(k)
    tstr = "—" if tv is None else f"{float(tv):.3e}"
    print(f"{k:<14}{tstr:>14}{lo:>14.3e}{med:>14.3e}{hi:>14.3e}")

# %% [markdown]
# ## Posterior SED
#
# Posterior spectrum (median + 68% band), truth dashed, observed photometry
# with error bars, residuals below. The residual panel is the
# posterior-predictive check: a good fit scatters $(d-m)/\sigma$ within ±2 with
# a reduced χ² near 1.

# %%
WAVE_OBS = np.geomspace(1300.0, 3e5, 1200)  # 0.13–30 μm, GALEX → WISE W4
z_obs = float(sed_model._get_redshift(truth))
dl_cm = cosmology.luminosity_distance(z_obs)


def obs_fnu(params):
    pred = sed_model.predict(params)
    lnu_interp = np.interp(
        WAVE_OBS / (1.0 + z_obs), np.asarray(sed_model.wavelengths), np.asarray(pred.rest_sed())
    )
    return np.asarray(lnu_to_fnu(jnp.asarray(lnu_interp), dl_cm, z_obs))


spec_draws = np.stack([obs_fnu(p) for p in draw_dicts(60)])
spec_lo, spec_med, spec_hi = np.percentile(spec_draws, [16, 50, 84], axis=0)
spec_truth = obs_fnu(truth)

# Use predict_photometry (the WavePrecomp LUT path the mock was generated with)
# for the model fluxes, so the posterior photometry is consistent with the fit
# and the residuals aren't inflated by a mismatched forward path.
phot_draws = np.stack([np.asarray(sed_model.predict_photometry(p)) for p in draw_dicts(N_DRAWS)])
phot_med = np.median(phot_draws, axis=0)

resid = (flux_obs - phot_med) / noise
chi2_dof = float(np.sum(resid**2) / len(resid))

fig = plt.figure(figsize=(8.6, 5.4))
gs = fig.add_gridspec(2, 1, height_ratios=[3, 1], hspace=0.04)
ax, ax_res = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
wave_um = WAVE_OBS / 1e4

band_palette = plt.cm.viridis(np.linspace(0.05, 0.95, len(phot.filter_waves)))
ymin, ymax = 0.3 * spec_truth.min(), 3 * spec_truth.max()
for fw, ft, color in zip(phot.filter_waves, phot.filter_trans, band_palette):
    fw_um = np.asarray(fw) / 1e4
    ft_norm = np.asarray(ft) / np.max(ft)
    band = ymin * (ymax / ymin) ** (0.12 * ft_norm)
    ax.fill_between(fw_um, ymin, band, color=color, alpha=0.35, lw=0)

ax.fill_between(wave_um, spec_lo, spec_hi, color=C_POST, alpha=0.30, lw=0, label="posterior 68%")
ax.plot(wave_um, spec_med, color=C_POST, lw=1.4, label="posterior median")
ax.plot(wave_um, spec_truth, color=C_TRUTH, lw=1.1, ls="--", label="truth")
ax.errorbar(
    wave_eff_um,
    flux_obs,
    yerr=noise,
    fmt="o",
    color=C_DATA,
    ms=5.5,
    capsize=2,
    elinewidth=1.0,
    mec="white",
    mew=0.6,
    label="observed",
    zorder=5,
)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_ylim(ymin, ymax)
ax.set_xlim(wave_um.min(), wave_um.max())
ax.set_ylabel(r"$F_\nu$  [erg s$^{-1}$ cm$^{-2}$ Hz$^{-1}$]")
ax.legend(frameon=False, fontsize=9, loc="upper left")
ax.set_title(rf"Posterior-predictive SED   ($\chi^2/N$ = {chi2_dof:.2f})", fontsize=11)
plt.setp(ax.get_xticklabels(), visible=False)

ax_res.axhspan(-1, 1, alpha=0.08, color="0.5")
ax_res.axhline(0, color="0.4", lw=0.8)
ax_res.bar(
    wave_eff_um,
    resid,
    width=wave_eff_um * 0.12,
    color=C_DATA,
    alpha=0.85,
    edgecolor="white",
    linewidth=0.5,
)
ax_res.set_xscale("log")
ax_res.set_xlim(wave_um.min(), wave_um.max())
ax_res.set_ylim(-3.5, 3.5)
ax_res.set_xlabel(r"observed wavelength  [$\mu$m]")
ax_res.set_ylabel(r"$(d-m)/\sigma$")
fig.savefig(FIG_DIR / "05_posterior_sed.png", dpi=300, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## Corner — the age–metallicity–dust degeneracy
#
# Free parameters plus derived quantities, truth dashed. Read the
# `met_logzsol`–`dust_tau_diff`–`sfh_tsnorm_*` block: broadband photometry
# constrains the stellar mass and the broad SED shape tightly, but the SFH
# *shape* parameters and the metallicity–dust split stay correlated and
# prior-dominated. That residual degeneracy — not a fitting failure — is
# exactly what an optical spectrum
# ([`06_fitting_spectroscopy`](06_fitting_spectroscopy.py)) breaks.

# %%
fig_corner = posterior.plot_corner(truths=truth, color=C_POST)
fig_corner.savefig(FIG_DIR / "05_corner.png", dpi=200, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## Star-formation history
#
# The posterior star-formation rate against lookback time: median, 68% and 95% bands from 200 posterior draws, with the true history dashed. The bands widen where the photometry constrains the history least, typically the oldest epochs and the last few hundred megayears. Read the band against the dashed truth to see which part of the history is recovered and which part is left to the prior.

# %%
truth_free = {k: truth[k] for k in sed_model.spec.free_params}
sfh_list = [sed_model.predict_sfh(p, grid="native") for p in draw_dicts(N_DRAWS)]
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
fig_sfh.savefig(FIG_DIR / "05_sfh_posterior.png", dpi=200, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## Derived quantities
#
# Stellar mass, 100 Myr SFR, specific SFR and mass-weighted age, each as the distribution of the 200 posterior draws (the histograms show the central 96% of them, plus the truth). The dashed line is the truth and the shaded band is the central 68%. A truth outside the band is a calibration signal to check, and the panel titles report whether the truth falls inside the 68% and 95% intervals.

# %%
mwa_draws = [float(sed_model.predict(p).properties["mass_weighted_age_gyr"]) for p in draw_dicts(N_DRAWS)]
derived_draws = {
    "stellar_mass": np.asarray(dsamples["stellar_mass"]),
    "sfr_100myr": np.asarray(dsamples["sfr_100myr"]),
    "ssfr": np.asarray(dsamples["ssfr"]),
    "mass_weighted_age_gyr": np.asarray(mwa_draws),
}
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
    tv = float(truth_derived[name])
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
fig_d.savefig(FIG_DIR / "05_derived_recovery.png", dpi=200, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## Residuals by band
#
# The normalized residual $(d-m)/\sigma$ in each band, bands ordered by effective wavelength. The dot is the observed flux minus the posterior-median model, in units of the photometric error. The vertical bar is the central 68% spread of the posterior-predictive model in that band, in the same units. A dot outside its bar marks a band the model does not reproduce. Several neighboring bands on the same side of zero point to a shape error in the SED, not to noise.

# %%
band_order = np.argsort(wave_eff_um)
bands_sorted = [FILTERS[i] for i in band_order]
m_lo, m_hi = np.percentile(phot_draws, [16, 84], axis=0)
spread_sig = (m_hi - m_lo) / (2.0 * noise)
r_sorted = resid[band_order]
spread_sorted = spread_sig[band_order]
xb = np.arange(len(band_order))
ylim_b = max(3.0, float(np.max(np.abs(r_sorted))) + 0.5, float(np.max(spread_sorted)) + 0.5)

fig_b, ax_b = plt.subplots(figsize=(9.0, 4.6))
ax_b.axhspan(-1, 1, color="0.8", alpha=0.35, lw=0, label=r"$\pm 1\sigma$")
ax_b.axhline(0, color="0.4", lw=0.8)
ax_b.vlines(xb, -spread_sorted, spread_sorted, color=C_POST, lw=7, alpha=0.45,
            label="posterior-predictive spread (68%)")
ax_b.plot(xb, r_sorted, "o", color=C_DATA, ms=6, mec="white", mew=0.6,
          label="(data - median model) / $\\sigma$", zorder=5)
ax_b.set_xticks(xb)
ax_b.set_xticklabels(bands_sorted, rotation=45, ha="right", fontsize=9)
ax_b.set_xlabel("photometric band  (ordered by effective wavelength)")
ax_b.set_ylabel(r"$(d-m)/\sigma$")
ax_b.set_ylim(-ylim_b, ylim_b)
ax_b.legend(frameon=False, fontsize=8, loc="upper left", ncol=3)
ax_b.set_title(
    rf"Per-band residuals   (max $|(d-m)/\sigma|$ = {np.max(np.abs(r_sorted)):.2f})", fontsize=11
)
fig_b.savefig(FIG_DIR / "05_residuals_by_band.png", dpi=200, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## Summary
#
# Same workflow as the quickstart, two more free parameters, and the part that
# turns "a fit ran" into "a fit you can publish": split-R̂ and ESS per
# parameter, a divergence count, chain traces, and a posterior-predictive χ².
# Where the posterior stays broad — the SFH shape, the metallicity–dust split —
# that is the physics of broadband photometry, and the diagnostics are what let
# you tell that apart from a sampler that simply failed.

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
from _plot_style import C_DATA, C_POST, C_TRUTH, FIG_W_SINGLE, FIG_W_WIDE, setup_style
from _setup import FIG_DIR, effective_wavelengths_um, quiet

quiet()
setup_style()

# Notebook-specific: we pair the wNE SSP with baked-in nebular, as intended.
import warnings

warnings.filterwarnings("ignore", message=".*wNE.*")

import time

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
    SEDModel,
    Uniform,
    WavePrecomp,
)
from tengri.utils.conversions import lnu_to_fnu

# Axis labels for the parameters in the traces, corner and SFH; identical in 05 and 06.
LABELS = {
    "sfh_tsnorm_log_total_mass": r"$\log_{10}\,M_\star\ [M_\odot]$",
    "met_logzsol": r"$\log_{10}(Z_\star/Z_\odot)$",
    "dust_tau_diff": r"$\tau_{\rm diff}$",
    "dust_tau_bc": r"$\tau_{\rm bc}$",
    "sfh_tsnorm_peak_lbt_frac": r"$t_{\rm peak}/t_{\rm age}$",
    "sfh_tsnorm_width_gyr": r"$\sigma_t\ [{\rm Gyr}]$",
}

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
    met={"type": "delta", "logzsol": Uniform(-1.5, 0.3)},
    redshift=Fixed(0.05),
)
forward = ForwardModel.build(sed=sed_model)
print(sed_model.summary())
print(f"\nFree parameters ({sed_model.spec.n_free}): {', '.join(sed_model.spec.free_params)}")

# %% [markdown]
# ## Mock observation
#
# One draw from the prior is the truth, so every truth value lies inside its prior
# bounds. S/N = 20 is realistic for a survey source.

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
# This notebook sets 200 MAP steps, then runs four NUTS chains with 300 warmup steps and
# 600 draws each. The stellar mass is one of the free parameters and is sampled with the
# rest.

# %%
map_result = forward.fit(flux_obs, noise, method="map", key=key_fit, n_steps=200)

t = time.perf_counter()
posterior = forward.fit(flux_obs, noise, key=key_fit, n_warmup=300, n_samples=600)
print(f"NUTS posterior wall time: {time.perf_counter() - t:.1f} s")

# %% [markdown]
# ## Convergence and recovery
#
# Before any science: did the chains converge? Split-R̂ should be below 1.01, and
# effective sample size (ESS) should be a healthy fraction of the draws. The table gives each free parameter, then each derived quantity, with the truth beside the
# posterior 16/50/84 percentiles. Derived quantities are computed from every posterior
# draw. `in 68%` marks whether the truth falls inside the central 68% interval. The
# divergence count is printed below the table. A divergent transition means the integrator
# did not follow part of the posterior, so quote medians and 68% intervals, and do not lean
# on the extreme quantiles of the worst-mixing parameters.

# %%
rhat = posterior.rhat()
ess = posterior.effective_sample_size()
n_chains = int(posterior.diagnostics["n_chains"])
n_div = posterior.diagnostics["n_divergent"]
n_total = int(posterior.samples[sed_model.spec.free_params[0]].shape[0])
props_draws = posterior.properties
truth_props = sed_model.predict(truth).properties

DERIVED = (
    ("log10 M* [Msun]", np.log10(np.asarray(props_draws["stellar_mass"])), np.log10(float(truth_props["stellar_mass"]))),
    ("log10 SFR100 [Msun/yr]", np.log10(np.asarray(props_draws["sfr_100myr"])), np.log10(float(truth_props["sfr_100myr"]))),
    ("log10 sSFR [1/yr]", np.log10(np.asarray(props_draws["ssfr"])), np.log10(float(truth_props["ssfr"]))),
    ("mass-weighted age [Gyr]", np.asarray(props_draws["mass_weighted_age_gyr"]), float(truth_props["mass_weighted_age_gyr"])),
)


def in_68(draws, truth_value):
    lo, hi = np.percentile(draws, [16, 84])
    return "yes" if lo <= truth_value <= hi else "no"


header = f"{'quantity':<26}{'truth':>12}{'p16':>12}{'p50':>12}{'p84':>12}{'in 68%':>8}{'R-hat':>8}{'ESS':>7}"
print(header)
print("-" * len(header))
for p in sed_model.spec.free_params:
    samples_p = np.asarray(posterior.samples[p])
    lo, med, hi = np.percentile(samples_p, [16, 50, 84])
    tv = float(truth[p])
    print(
        f"{p:<26}{tv:>12.4f}{lo:>12.4f}{med:>12.4f}{hi:>12.4f}{in_68(samples_p, tv):>8}"
        f"{float(rhat[p]):>8.4f}{float(ess[p]):>7.0f}"
    )
for name, draws, tv in DERIVED:
    lo, med, hi = np.percentile(draws, [16, 50, 84])
    print(f"{name:<26}{tv:>12.4f}{lo:>12.4f}{med:>12.4f}{hi:>12.4f}{in_68(draws, tv):>8}{'—':>8}{'—':>7}")
rhat_max = max(float(v) for v in rhat.values())
print(
    f"\nmax split-R̂ = {rhat_max:.4f}   divergences = {n_div}   ({n_chains} chains × {n_total // n_chains} draws = {n_total})"
)

# %% [markdown]
# ## Chain traces
#
# Log stellar mass, stellar metallicity and diffuse dust optical depth, one panel each,
# with the four chains overlaid and the truth dashed. Chains that overlap and look like
# white noise are mixed. Chains that sit at different levels disagree.

# %%
TRACE_PARAMS = ("sfh_tsnorm_log_total_mass", "met_logzsol", "dust_tau_diff")
fig_tr, axes_tr = plt.subplots(len(TRACE_PARAMS), 1, figsize=(FIG_W_SINGLE, 1.7 * len(TRACE_PARAMS)), sharex=True)
for ax_t, p in zip(axes_tr, TRACE_PARAMS):
    chains = np.asarray(posterior.samples[p]).reshape(n_chains, -1)
    for ci in range(n_chains):
        ax_t.plot(chains[ci], lw=0.5, alpha=0.7)
    ax_t.axhline(float(truth[p]), color=C_TRUTH, ls="--", lw=1.2)
    ax_t.set_ylabel(LABELS[p], fontsize=10)
axes_tr[-1].set_xlabel("draw")
axes_tr[0].set_title("Chain traces (dashed = truth)", fontsize=11)
fig_tr.tight_layout()
fig_tr.savefig(FIG_DIR / "05_traces.png", dpi=200, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## Posterior SED
#
# Posterior spectrum (median + 68% band), truth dashed, observed photometry with error bars.
# The lower panel is the posterior-predictive check: each point is $(d-m)/\sigma$ for one
# band, where $m$ is the posterior-median model, and the bar is the central 68% spread of
# the posterior-predictive model in that band, in the same units. A good fit places the
# points within ±2 with a reduced χ² near 1.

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


N_DRAWS = 200
draws = posterior.resample(jax.random.PRNGKey(11), n=N_DRAWS)


def draw_dict(i):
    return {k: float(v[i]) for k, v in draws.items()}


spec_draws = np.stack([obs_fnu(draw_dict(i)) for i in range(60)])
spec_lo, spec_med, spec_hi = np.percentile(spec_draws, [16, 50, 84], axis=0)
spec_truth = obs_fnu(truth)

# predict_photometry is the WavePrecomp path the mock was generated with, so the model
# fluxes are consistent with the fit.
phot_draws = np.stack([np.asarray(sed_model.predict_photometry(draw_dict(i))) for i in range(N_DRAWS)])
phot_med = np.median(phot_draws, axis=0)
m_lo, m_hi = np.percentile(phot_draws, [16, 84], axis=0)
spread_sig = (m_hi - m_lo) / (2.0 * noise)

resid = (flux_obs - phot_med) / noise
chi2_dof = float(np.sum(resid**2) / len(resid))

fig = plt.figure(figsize=(FIG_W_SINGLE + 1.4, 5.4))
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
ax_res.errorbar(
    wave_eff_um,
    resid,
    yerr=spread_sig,
    fmt="o",
    color=C_DATA,
    ms=4.5,
    capsize=2,
    elinewidth=1.2,
    mec="white",
    mew=0.5,
)
ax_res.set_xscale("log")
ax_res.set_xlim(wave_um.min(), wave_um.max())
ax_res.set_ylim(-3.5, 3.5)
ax_res.set_xlabel(r"observed wavelength  [$\mu$m]")
ax_res.set_ylabel(r"$(d-m)/\sigma$")
fig.savefig(FIG_DIR / "05_posterior_sed.png", dpi=300, bbox_inches="tight")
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
# ## Corner: the age–metallicity–dust degeneracy
#
# The six parameters that matter for the degeneracy: stellar mass, metallicity, both dust
# optical depths, and the peak time and width of the star-formation history. Truth dashed.
# The two remaining SFH shape parameters (skew and truncation) are left out of the corner
# and are in the table above. The sharpest feature is the anticorrelation between the two dust
# depths, which trade off along a narrow ridge. Stellar mass and metallicity both move with the
# diffuse dust term. The SFH peak and width stay broad, which is the photometry's limit on
# the shape of the history.

# %%
CORNER_PARAMS = [
    "sfh_tsnorm_log_total_mass",
    "met_logzsol",
    "dust_tau_diff",
    "dust_tau_bc",
    "sfh_tsnorm_peak_lbt_frac",
    "sfh_tsnorm_width_gyr",
]
fig_corner = corner_plot(posterior.samples, CORNER_PARAMS, truth)
fig_corner.savefig(FIG_DIR / "05_corner.png", dpi=200, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## Star-formation history
#
# The posterior star-formation rate against lookback time: median, 68% and 95% bands from
# 200 posterior draws, with the true history dashed. The bands are narrowest at lookback
# zero, where the photometry pins the recent star formation, and widest at intermediate
# lookback times. The true history leaves the 68% band on its steep rise at older lookback
# times, which the photometry constrains least. Coverage is counted only over lookback times
# where the 95% band is non-zero, that is, where the posterior allows star formation at all.

# %%
truth_free = {k: truth[k] for k in sed_model.spec.free_params}
sfh_list = [sed_model.predict_sfh(draw_dict(i), grid="native") for i in range(N_DRAWS)]
t_sfh = np.asarray(sfh_list[0]["t_gyr"])
sfr_post = np.stack([np.asarray(s["sfr_full"]) for s in sfh_list])
sfr_q = np.percentile(sfr_post, [2.5, 16, 50, 84, 97.5], axis=0)
sfr_true = np.asarray(sed_model.predict_sfh(truth_free, grid="native")["sfr_full"])
active = sfr_q[4] > 0.0
in68 = np.mean(((sfr_true >= sfr_q[1]) & (sfr_true <= sfr_q[3]))[active])
in95 = np.mean(((sfr_true >= sfr_q[0]) & (sfr_true <= sfr_q[4]))[active])
print(
    f"over {active.sum()} active lookback times: true SFH inside the 68% band at {100 * in68:.0f}%, "
    f"inside the 95% band at {100 * in95:.0f}%"
)

fig_sfh, ax_s = plt.subplots(figsize=(FIG_W_SINGLE, 4.6))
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
# Stellar mass, 100 Myr SFR, specific SFR and mass-weighted age, each as the histogram of
# every posterior draw. The dashed line is the truth, the shaded band the central 68%, and
# the panel titles report whether the truth falls inside the 68% and 95% intervals.

# %%
fig_d, axes_d = plt.subplots(2, 2, figsize=(FIG_W_SINGLE, 5.6))
for ax_d, (name, x, x_t) in zip(axes_d.ravel(), DERIVED):
    lo68, med, hi68 = np.percentile(x, [16, 50, 84])
    lo95, hi95 = np.percentile(x, [2.5, 97.5])
    in95_d = "yes" if lo95 <= x_t <= hi95 else "no"
    rng_show = (min(np.percentile(x, 0.5), x_t), max(np.percentile(x, 99.5), x_t))
    ax_d.hist(x, bins=15, range=rng_show, color=C_POST, alpha=0.55, density=True)
    ax_d.axvspan(lo68, hi68, color=C_POST, alpha=0.12, lw=0)
    ax_d.axvline(med, color=C_POST, lw=1.4)
    ax_d.axvline(x_t, color=C_TRUTH, ls="--", lw=1.4)
    ax_d.set_xlabel(name)
    ax_d.set_yticks([])
    ax_d.set_title(f"truth in 68%: {in_68(x, x_t)},  in 95%: {in95_d}", fontsize=9)
fig_d.tight_layout()
fig_d.savefig(FIG_DIR / "05_derived_recovery.png", dpi=200, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## Summary
#
# The workflow is the quickstart's with two more free parameters, plus the checks that
# decide whether a credible interval means anything: split-R̂ and ESS per parameter, the
# divergence count, chain traces, and a posterior-predictive χ². The posterior stays broad
# in the SFH shape and in the metallicity–dust split, which is the limit of broadband
# photometry. The diagnostics tell that apart from a sampler that failed.
# [`06_fitting_spectroscopy`](06_fitting_spectroscopy.py) breaks part of that degeneracy with
# an optical spectrum.

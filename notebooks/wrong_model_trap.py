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
# # Can a smooth SFH prior hide a recent burst?
#
# > ⚠️ **Experimental.** A research demonstration using experimental APIs that may change between releases.
#
# A galaxy whose true star-formation history is bursty is fitted twice: once with a
# smooth delayed-tau prior and once with the matched stochastic (dpl + field) prior.
# The data, noise, redshift, dust, metallicity, SSP library, and the time at which star
# formation began are identical in the two fits; only the SFH prior differs. Any difference
# in the recovered stellar mass, recent SFR, or mass-weighted age comes from the prior.

# %%
# _setup silences the XLA log, which only takes effect if it is imported before jax.
from _plot_style import readable_log, setup_style
from _setup import FIG_DIR, effective_wavelengths_um, quiet

quiet()
setup_style()

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

import matplotlib.pyplot as plt
import numpy as np

import tengri
from tengri import DEFAULT, FREE, Fixed, builders
from tengri.plot import plot_sfh
from tengri.utils.cosmology import age_at_z

# NUTS budget, per chain.
N_WARMUP = 500
N_SAMPLES = 1000
N_CHAINS = 4
TARGET_ACCEPT = 0.95  # smaller steps than the default, for fewer divergent transitions

# Fixed design constants.
SEED = 3  # truth: field amplitude, timescale and realization
MOCK_KEY = 0  # noise draw for the mock observation
FIT_KEY_A = 1  # NUTS key for the delayed-tau fit
FIT_KEY_B = 2  # NUTS key for the stochastic fit
CAL_FLOOR = 0.01  # calibration floor of the noise model, as a fraction of the model flux
SNR = 30.0  # per-band photometric signal-to-noise of the mock
Z = 0.05  # fixed redshift of the mock galaxy
ONSET_GYR = 12.0  # lookback time at which star formation began [Gyr], fixed in both fits
N_GRID = 16  # field latents of the stochastic SFH

BANDS = [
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
]

# %% [markdown]
# ## 1. The galaxy: one bursty history, injected
#
# The truth is a double-power-law backbone modulated by a stochastic field,
# SFR(t) = SFR_DPL(t) x exp(GP(t) - 1/2 K0), with a damped-random-walk power
# spectrum. The backbone is a star-forming galaxy that has formed 10^10.5 Msun. The field
# amplitude, timescale, and realization are one prior draw, the first seed whose history has
# a recent burst: an SFR over the last 10 Myr at least twice the average over the last
# 100 Myr. About one prior draw in ten passes that cut, so the galaxy is a selected case, and
# the selection uses the injected history only.
#
# The observation is photometry only: GALEX FUV and NUV, SDSS ugriz, and 2MASS JHKs,
# at a per-band signal-to-noise of 30, with Gaussian noise drawn from a fixed key.
# Dust (two-component Calzetti), metallicity, redshift, and the onset of star formation
# are fixed at the injected values in both fits, so the only difference between Fit A and
# Fit B is the SFH prior. In a real fit the onset is unknown and has to be fitted, so the
# uncertainties below leave out that contribution.

# %%
ssp = tengri.load_ssp("mist_c3k_hr_chabrier_wNE")
phot = tengri.Photometry.from_names(BANDS)
noise_model = tengri.NoiseModel(noise_frac_cal=CAL_FLOOR, student_t_dof=None)
observation = tengri.Observation(photometry=phot, noise=noise_model)

DUST = {
    "type": "two_component",
    "law": "calzetti",
    "tau_bc": Fixed(0.3),
    "tau_diff": Fixed(0.15),
    "all_params": Fixed(DEFAULT),
}
MET = {"type": "delta", "logzsol": Fixed(-0.3), "all_params": Fixed(DEFAULT)}
ONSET_FRAC = ONSET_GYR / float(age_at_z(Z))  # onset as a fraction of the age of the universe


def build_stochastic(observation):
    """Matched prior: dpl backbone times a stochastic field."""
    return tengri.SEDModel.build(
        ssp_data=ssp,
        observation=observation,
        sfh={"type": ["dpl", "field"], "age_frac": Fixed(ONSET_FRAC), "all_params": FREE},
        met=MET,
        dust_attenuation=DUST,
        neb=builders.neb.ssp(),
        redshift=Fixed(Z),
        igm={"type": "none"},
        n_grid=N_GRID,
    )


def build_delayed_tau(observation):
    """Wrong model: smooth delayed-tau SFH, everything else identical."""
    return tengri.SEDModel.build(
        ssp_data=ssp,
        observation=observation,
        sfh={"type": "dexp", "start_frac": Fixed(ONSET_FRAC), "all_params": FREE},
        met=MET,
        dust_attenuation=DUST,
        neb=builders.neb.ssp(),
        redshift=Fixed(Z),
        igm={"type": "none"},
        n_grid=N_GRID,
    )


model_stoch = build_stochastic(observation)
spec = model_stoch.spec

# Draw one field realization and pin the dpl backbone.
draw = spec.sample(jax.random.PRNGKey(SEED))
dpl = {
    "sfh_dpl_alpha": 1.0,
    "sfh_dpl_beta": 1.0,
    "sfh_dpl_tau_gyr": 6.0,
    "sfh_dpl_log_total_mass": 10.5,
}
truth = {**draw, **{k: jnp.array(v) for k, v in dpl.items()}}

QUANTITIES = {
    "stellar_mass": "stellar mass formed [Msun]",
    "sfr_10myr": "SFR, last 10 Myr [Msun/yr]",
    "sfr_100myr": "SFR, last 100 Myr [Msun/yr]",
    "mass_weighted_age_gyr": "mass-weighted age [Gyr]",
}
properties = model_stoch.predict(truth).properties
truth_q = {k: float(properties[k]) for k in QUANTITIES}
for k, label in QUANTITIES.items():
    print(f"{label:28s} {truth_q[k]:10.4g}")
assert truth_q["sfr_10myr"] >= 2 * truth_q["sfr_100myr"], "the injected history has no recent burst"

# The mock observation: one noise realization at fixed SNR and key.
mock = model_stoch.mock(truth, snr=SNR, key=jax.random.PRNGKey(MOCK_KEY))
flux_obs = np.asarray(mock.flux_obs)
noise = np.asarray(mock.noise)

# %% [markdown]
# ## 2. Fit the same mock twice
#
# Fit A: delayed-tau (dexp), a smooth parametric SFH with no burstiness.
# Fit B: the matched stochastic prior (dpl + field).
#
# Both fits run NUTS with four chains and the same budget. The mock data, noise, dust,
# metallicity, redshift, onset, and SSP library are identical; only the SFH prior differs.

# %%
fits = {}
for name, model, key in (
    ("A — delayed-tau", build_delayed_tau(observation), jax.random.PRNGKey(FIT_KEY_A)),
    ("B — stochastic", model_stoch, jax.random.PRNGKey(FIT_KEY_B)),
):
    posterior = tengri.ForwardModel.build(sed=model).fit(
        flux_obs,
        noise,
        method="mcmc_nuts",
        target_accept_rate=TARGET_ACCEPT,
        n_warmup=N_WARMUP,
        n_samples=N_SAMPLES,
        n_chains=N_CHAINS,
        key=key,
        verbose=False,
    )
    fits[name] = (model, posterior)
    rhat = posterior.rhat()
    finite = {k: v for k, v in rhat.items() if np.isfinite(v)}
    worst = max(finite, key=finite.get) if finite else None
    n_div = int(posterior.diagnostics.get("n_divergent", 0))
    rhat_show = float("nan") if worst is None else finite[worst]
    print(
        f"{name}: max R-hat {rhat_show:.3f} ({worst})  "
        f"divergent transitions {n_div}"
    )

# %% [markdown]
# ## 3. What the posteriors recover
#
# The table gives the posterior median and half the 16-84 percentile range of each
# quantity, then the offset of the median from the injected truth in units of that range
# and in dex.
#
# The fit quality is chi2 divided by the number of bands, at the posterior median of the
# predicted fluxes. Its errors include the 1% calibration floor, added in quadrature to
# the photometric noise as in the likelihood.

# %%
summary = {}
for name, (_, posterior) in fits.items():
    summary[name] = {}
    for k in QUANTITIES:
        p16, p50, p84 = np.percentile(np.asarray(posterior.properties[k]), [16, 50, 84])
        half = (p84 - p16) / 2
        summary[name][k] = {
            "median": p50,
            "half": half,
            "n_sigma": (p50 - truth_q[k]) / half,
            "dex": np.log10(p50 / truth_q[k]),
        }

print(f"{'':28s} {'truth':>10s} {'median':>10s} {'half 68%':>10s} {'sigma':>7s} {'dex':>7s}")
for name, rows in summary.items():
    print(name)
    for k, label in QUANTITIES.items():
        r = rows[k]
        print(
            f"  {label:26s} {truth_q[k]:10.4g} {r['median']:10.4g} {r['half']:10.2g} "
            f"{r['n_sigma']:+7.2f} {r['dex']:+7.3f}"
        )

residuals = {}
for name, (_, posterior) in fits.items():
    draws = posterior.posterior_predictive(flux_obs, noise)["predictions"]
    flux_model = np.median(np.asarray(draws), axis=0)
    residuals[name] = (flux_obs - flux_model) / np.hypot(noise, CAL_FLOOR * flux_model)
    print(f"{name:16s} chi2 / N_bands = {np.sum(residuals[name] ** 2) / len(BANDS):.2f}")

# %% [markdown]
# ## 4. Figures
#
# (i) The injected truth and both recovered SFHs with 68% credible bands, on a
# log lookback-time axis so the recent, bursty part of the history is readable.
# The dotted line is the smooth backbone of the injected history.
# (ii) Photometric residuals (data - model) / sigma per band for each fit.
# (iii) Recovered minus true, in units of half the 68% range and in dex, for the four integrated
# quantities, for both fits.

# %%
COLORS = {"A — delayed-tau": "0.5", "B — stochastic": "#2f7d3f"}
fig, ax = plt.subplots(figsize=(7.2, 4.4))
model_b, posterior_b = fits["B — stochastic"]
model_a, posterior_a = fits["A — delayed-tau"]
plot_sfh(
    model_b,
    posterior_b,
    true_params=truth,
    ax=ax,
    color=COLORS["B — stochastic"],
    label="Fit B — stochastic dpl + field",
    method="NUTS",
    xscale="log",
    show_draws=False,
)
plot_sfh(
    model_a,
    posterior_a,
    ax=ax,
    color=COLORS["A — delayed-tau"],
    label="Fit A — delayed-tau",
    method="NUTS",
    xscale="log",
    show_draws=False,
)
ax.set_xlabel("lookback time [Gyr]")
ax.set_ylabel("SFR [Msun/yr]")
ax.legend(fontsize=8.5, framealpha=0.92)
ax.grid(alpha=0.2, which="both", lw=0.4)
fig.tight_layout()
fig.savefig(FIG_DIR / "wrong_model_trap_sfh.png", dpi=150, bbox_inches="tight")
plt.show()

# %%
wave_um = effective_wavelengths_um(phot)
fig, axes = plt.subplots(2, 1, figsize=(7.2, 5.6), sharex=True, sharey=True)
for ax, (name, resid) in zip(axes, residuals.items()):
    ax.axhline(0.0, color="0.4", lw=0.6)
    ax.axhspan(-1.0, 1.0, color="0.85", alpha=0.4, zorder=0)
    ax.plot(wave_um, resid, "o", ms=6, color=COLORS[name])
    ax.set_xscale("log")
    ax.set_ylabel("(data - model) / sigma")
    ax.set_title(name, fontsize=10)
readable_log(axes[-1], axis="x")
axes[-1].set_xlabel("observed wavelength [micron]")
fig.tight_layout()
fig.savefig(FIG_DIR / "wrong_model_trap_residuals.png", dpi=150, bbox_inches="tight")
plt.show()

# %%
x = np.arange(len(QUANTITIES))
width = 0.36
fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6))
for ax, column, ylabel in zip(
    axes,
    ("n_sigma", "dex"),
    ("(median - truth) / half 68% range", "log10(median / truth) [dex]"),
):
    for i, (name, rows) in enumerate(summary.items()):
        ax.bar(x + (i - 0.5) * width, [rows[k][column] for k in QUANTITIES], width, label=name, color=COLORS[name])
    ax.axhline(0, color="0.4", lw=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(["mass formed", "SFR 10 Myr", "SFR 100 Myr", "mass-wtd age"], fontsize=8)
    ax.set_ylabel(ylabel)
axes[0].legend(fontsize=8, framealpha=0.92)
fig.tight_layout()
fig.savefig(FIG_DIR / "wrong_model_trap_comparison.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 5. What to check in your own fits
#
# Neither fit finds the burst. The injected SFR over the last 10 Myr is 3.0 times the average
# over the last 100 Myr; the ratio of the posterior medians is 1.0 for the delayed-tau fit and
# 1.2 for the stochastic fit. In dex, the two fits miss the truth by similar amounts: about 0.1
# too low in mass and age, 0.14 to 0.22 too low in the 10 Myr SFR, and 0.26 to 0.27 too high in the
# 100 Myr SFR.
#
# What the prior changes most is the stated uncertainty. The delayed-tau medians are 14 to 49
# times their own half 68% range from the truth; the stochastic medians are 1.3 to 2.8 times
# theirs. The stochastic ranges are still too narrow for this galaxy, which was selected for a
# recent burst that is uncommon under the prior.
#
# The usual checks do not show the problem. The delayed-tau fit has a maximum R-hat of 1.000,
# no divergent transitions, chi2 / N_bands of 1.18, and no band more than 2 sigma from the data.
# The stochastic fit has 8 divergent transitions out of 4000 and the same maximum R-hat.
#
# For your own fits:
#
# - Do not read a good chi2 or R-hat as evidence that the SFH prior is right. They test the
#   match to the data and the sampling, not the shape of the history.
# - Refit with a more flexible SFH prior. If the uncertainties grow by a large factor, as they
#   do here, the smooth prior was setting them, not the data.
# - Do not expect a flexible prior to recover a recent burst from broadband photometry alone.
#   Ten bands at a signal-to-noise of 30 did not recover this one.
#
# This is one galaxy and one noise realization, so it shows that the failure can happen, not how
# often it does.

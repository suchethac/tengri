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
# # Why JAX
#
# Traditional SED (spectral energy distribution) fitting with codes like emcee, Prospector, BAGPIPES, or CIGALE is gradient-free: at every step, the sampler queries the likelihood and proposes the next move. In 10–30 dimensions with 10,000 likelihood calls per chain step, fitting a single galaxy takes hours.
#
# Tengri builds the same physics (stellar populations, dust, nebular emission, active galactic nucleus, intergalactic medium) entirely from JAX primitives, making the model differentiable. The likelihood and its gradient are computed together at no additional cost. Gradient-based samplers (No-U-Turn Sampler, Hamiltonian Monte Carlo, variational inference) then use that gradient to efficiently explore the posterior.
#
# The figures below illustrate this concretely: an astronomer-readable visualization of the posterior gradient, and how that translates into wall-clock time.

# %%
import os
import warnings

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"  # suppress XLA/PjRt C++ INFO+WARNING logs
os.environ["TENGRI_HOST_DEVICES"] = "4"  # enable parallel chain execution on 4 devices

from _setup import quiet

quiet()

# The wNE grid states that its nebular emission is baked in; that is the intent here.
warnings.filterwarnings("ignore", message=".*wNE.*")

# Keep the rendered tutorial clean: silence framework notices that do not
# change the science shown here (baked-in nebular, the WavePrecomp blue-band
# approximation, and recipe/parameter-provenance notices). Genuine
# deprecations in user-facing
# calls are fixed in the code, not hidden.
warnings.filterwarnings("ignore", message=".*BakedInBackend.*")
warnings.filterwarnings("ignore", message=".*WavePrecomp.*")
warnings.filterwarnings("ignore", message=".*states no 'all_params' disposition.*")
warnings.filterwarnings("ignore", message=".*Composable AGN.*")
warnings.filterwarnings("ignore", message=".*before the Big Bang.*")
warnings.filterwarnings("ignore", category=RuntimeWarning)

from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from _setup import FIG_DIR
import tengri
from tengri import (
    ForwardModel,
    Observation,
    Photometry,
    SEDModel,
    generate_mock,
    plot,
    recipes,
)

plot.setup_style()

# %% [markdown]
# ## A minimal star-forming galaxy
#
# `recipes.mock_recovery_minimal()` is the lightest stable model: a truncated-skew-normal SFH, single dust optical depth, and baked-in nebular emission. Seven free parameters yield inference in seconds.

# %%
SSP_NAME = "prsc_miles_chabrier_wNE"
ssp = tengri.load_ssp(SSP_NAME, download=True)

obs = Observation(
    photometry=Photometry.from_names(["sdss_u", "sdss_g", "sdss_r", "sdss_i", "sdss_z", "wise_w1"])
)
cfg = {**recipes.mock_recovery_minimal(), "neb": {"type": "ssp"}}  # the wNE grid carries its nebular emission; the recipe's "no nebular" entry is replaced
model = SEDModel.build(ssp_data=ssp, observation=obs, **cfg)

truth = model.spec.sample(jax.random.PRNGKey(0))
mock = generate_mock(model, truth, key=jax.random.PRNGKey(1), snr=20.0)
flux_obs, noise = mock["flux_obs"], mock["noise"]

# %% [markdown]
# ## Figure 1: the posterior gradient
#
# Two free parameters are varied on a 20×20 grid with the rest fixed at the truth: the total stellar mass formed and the birth-cloud optical depth. The left panel shows the log-posterior surface with contours at 1σ / 2σ / 3σ significance. The right panel shows `jax.grad` of the same quantity, plotted as a vector field.
#
# A gradient-free sampler explores by trial-and-error, while a gradient-based sampler reads the arrows. In one or two dozen dimensions, that is the difference between hours and seconds.

# %%
base = dict(truth)
free_keys = ("sfh_tsnorm_log_total_mass", "dust_tau_bc")

m0 = float(truth[free_keys[0]])
t0 = float(truth[free_keys[1]])
log_m_grid = np.linspace(m0 - 0.15, m0 + 0.15, 20)
tau_grid = np.linspace(max(0.0, t0 - 0.4), t0 + 0.4, 20)
LOGM, TAU = np.meshgrid(log_m_grid, tau_grid, indexing="ij")


def neg_log_post(log_m, tau):
    p = dict(base)
    p[free_keys[0]] = log_m
    p[free_keys[1]] = tau
    flux_pred = model.predict_photometry(p)  # canonical lean JIT/vmap-safe path
    chi2 = jnp.sum(((flux_pred - flux_obs) / noise) ** 2)
    return 0.5 * chi2  # uniform priors → χ²/2 = -ln posterior up to const


# Sequentialize: call scalar functions in a loop, each JIT-compiled to its own kernel. Vmapping over the grid would trace the entire orchestrator state pytree (n_age × n_wave × n_grid), exhausting memory; scalar calls reuse the same kernel and stay well under a gigabyte.
neg_log_post_jit = jax.jit(neg_log_post)
grad_jit = jax.jit(jax.grad(neg_log_post, argnums=(0, 1)))

nll_grid = np.zeros_like(LOGM)
g_log_m = np.zeros_like(LOGM)
g_tau = np.zeros_like(LOGM)
for i in range(LOGM.shape[0]):
    for j in range(LOGM.shape[1]):
        nll_grid[i, j] = float(neg_log_post_jit(LOGM[i, j], TAU[i, j]))
        gx, gy = grad_jit(LOGM[i, j], TAU[i, j])
        g_log_m[i, j] = float(gx)
        g_tau[i, j] = float(gy)

log_post = -(nll_grid - nll_grid.min())  # peak at zero
step_x, step_y = -g_log_m, -g_tau  # ascend the posterior
mag = np.hypot(step_x, step_y)
step_x = step_x / (mag + 1e-12)
step_y = step_y / (mag + 1e-12)

fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), constrained_layout=True)
levels = -np.array([0.5 * s * s for s in (1.0, 2.0, 3.0)])[::-1]
cs = axes[0].contourf(LOGM, TAU, log_post, levels=20, cmap="magma")
axes[0].contour(LOGM, TAU, log_post, levels=levels, colors="white", linewidths=0.8)
axes[0].scatter(
    [truth[free_keys[0]]],
    [truth[free_keys[1]]],
    marker="*",
    s=140,
    c="white",
    edgecolor="k",
    zorder=5,
    label="truth",
)
axes[0].set_xlabel(r"$\log_{10} M_\star\ [M_\odot]$")
axes[0].set_ylabel(r"birth-cloud $\tau_V$")
axes[0].set_title("log posterior")
axes[0].legend(loc="lower right", frameon=False)
fig.colorbar(cs, ax=axes[0], shrink=0.85, label=r"$\ln \mathcal{P}$")

stride = 4
axes[1].contour(LOGM, TAU, log_post, levels=levels, colors="0.5", linewidths=0.8)
axes[1].quiver(
    LOGM[::stride, ::stride],
    TAU[::stride, ::stride],
    step_x[::stride, ::stride],
    step_y[::stride, ::stride],
    mag[::stride, ::stride],
    cmap="viridis",
    pivot="middle",
    scale=35,
    width=0.003,
    alpha=0.9,
)
axes[1].scatter(
    [truth[free_keys[0]]],
    [truth[free_keys[1]]],
    marker="*",
    s=140,
    c="white",
    edgecolor="k",
    zorder=5,
)
axes[1].set_xlabel(r"$\log_{10} M_\star\ [M_\odot]$")
axes[1].set_ylabel(r"birth-cloud $\tau_V$")
axes[1].set_title(r"$-\nabla\, \chi^2 / 2$  (NUTS follows these arrows)")
fig.savefig(FIG_DIR / "01_gradient_map.png", dpi=300, bbox_inches="tight")

# %% [markdown]
# Three lines of code carry that whole picture:


# %%
def loss(p):
    return 0.5 * jnp.sum(((model.predict_photometry(p) - flux_obs) / noise) ** 2)


grad_at_truth = jax.grad(loss)(truth)
{k: float(v) for k, v in grad_at_truth.items() if k in free_keys}

# %% [markdown]
# ## Figure 2: forward-model throughput
#
# A single forward call is compared with `vmap` over 100 parameter draws. The batched call is far below 100 times the single-call cost. This scaling enables gradient samplers, population fits, and posterior-predictive sweeps to run on a laptop.

# %%
# Trigger the first JIT compile on a single call (cold cache).
_ = model.predict_photometry(truth).block_until_ready()

t0 = perf_counter()
for _ in range(50):
    # Warm cache: all 50 calls reuse the same compiled kernel.
    _ = model.predict_photometry(truth).block_until_ready()
t_single = (perf_counter() - t0) / 50

tengri.clear_shared_caches()  # free graphs from the gradient figure
n_batch = 100
keys = jax.random.split(jax.random.PRNGKey(5), n_batch)
batch_params = jax.vmap(model.spec.sample)(keys)
forward = jax.jit(jax.vmap(lambda p: model.predict_photometry(p)))

_ = forward(batch_params).block_until_ready()  # cold-compile: triggers JIT trace+compile
t0 = perf_counter()
_ = forward(batch_params).block_until_ready()
t_batch = perf_counter() - t0

t0 = perf_counter()
# The default fit: four NUTS chains on the mass-profiled posterior with a dense metric. Seven parameters matches the emcee comparison dimensionality for fair comparison.
fwd_model = ForwardModel.build(sed=model)
posterior = fwd_model.fit(flux_obs, noise, key=jax.random.PRNGKey(2), verbose=False)
t_nuts = perf_counter() - t0

print(f"NUTS posterior, 4 chains x 300 draws: {t_nuts:.1f} s")

bars = {
    "single forward\n(JIT warm)": t_single,
    f"vmap of {n_batch}\nforwards": t_batch,
    "NUTS posterior\n(7-D, 4 chains)": t_nuts,
    "emcee, 7-D\ngalaxy (lit.)": 3600.0,
}
fig2, ax = plt.subplots(figsize=(6.8, 4.0))
colors = ["#3b7dd8", "#3b7dd8", "#c3372a", "0.6"]
ax.barh(list(bars), list(bars.values()), color=colors, edgecolor="k", linewidth=0.6)
ax.set_xscale("log")
ax.set_xlabel("wall-clock time [s]")
for i, v in enumerate(bars.values()):
    if v < 1.0:
        label = f"{v * 1e3:.1f} ms"
    elif v < 120:
        label = f"{v:.1f} s"
    else:
        label = f"{v / 60:.0f} min"
    ax.text(v * 1.4, i, label, va="center", fontsize=10)
fig2.tight_layout()
fig2.savefig(FIG_DIR / "01_wallclock.png", dpi=300, bbox_inches="tight")

# %% [markdown]
# ## Figure 3: autodiff against finite differences
#
# A hand-written derivative is easy to get wrong, so the gradient that `jax.grad` returns is checked against a central finite difference for every free parameter, evaluated at the truth. The left panel shows both values for each parameter; the right panel shows their relative difference on a log scale.
#
# Every parameter agrees to better than 1e-4 in relative terms, so the gradient the sampler follows is the derivative of the likelihood it samples. The largest relative difference is printed in the cell.

# %%
PARAM_LABELS = {
    "dust_tau_bc": r"$\tau_{\rm BC}$",
    "met_logzsol": r"$\log_{10}(Z/Z_\odot)$",
    "sfh_tsnorm_log_total_mass": r"$\log_{10} M_\star$",
    "sfh_tsnorm_peak_lbt_frac": r"peak time / $t_{\rm age}$",
    "sfh_tsnorm_skew": "skew",
    "sfh_tsnorm_trunc": r"truncation [Gyr]",
    "sfh_tsnorm_width_gyr": r"width [Gyr]",
}
free_names = list(model.spec.free_params)
labels = [PARAM_LABELS.get(k, k) for k in free_names]

loss_jit = jax.jit(loss)
grad_all = jax.jit(jax.grad(loss))(truth)
grad_ad = np.array([float(grad_all[k]) for k in free_names])


def _central_difference(name):
    step = 1e-5 * max(abs(float(truth[name])), 1.0)
    plus = {**truth, name: truth[name] + step}
    minus = {**truth, name: truth[name] - step}
    return (float(loss_jit(plus)) - float(loss_jit(minus))) / (2.0 * step)


grad_fd = np.array([_central_difference(k) for k in free_names])
scale = np.maximum(np.abs(grad_ad), np.abs(grad_fd))
rel_diff = np.where(scale > 0, np.abs(grad_ad - grad_fd) / np.where(scale > 0, scale, 1.0), 0.0)
print(f"largest relative difference over {len(free_names)} parameters: {rel_diff.max():.1e}")

y = np.arange(len(free_names))
fig3, (ax_g, ax_e) = plt.subplots(
    1, 2, figsize=(11, 4.6), constrained_layout=True, gridspec_kw={"width_ratios": [1.6, 1.0]}
)
linthresh = float(np.min(scale[scale > 0])) / 10.0
ax_g.scatter(grad_ad, y, s=70, color="#3b7dd8", zorder=3, label="autodiff (jax.grad)")
ax_g.scatter(
    grad_fd,
    y,
    s=170,
    facecolor="none",
    edgecolor="#c3372a",
    linewidths=1.5,
    zorder=2,
    label="central finite difference",
)
ax_g.axvline(0.0, color="0.6", lw=0.8)
ax_g.set_xscale("symlog", linthresh=linthresh)
ax_g.set_yticks(y, labels)
ax_g.set_ylim(-0.7, len(free_names) - 0.3)
ax_g.set_xlabel(r"$\partial (\chi^2/2)\,/\,\partial\theta$  [per parameter unit]")
ax_g.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=10)
ax_e.barh(y, np.maximum(rel_diff, 1e-16), color="0.55", edgecolor="k", linewidth=0.5)
ax_e.axvline(1e-4, color="#c3372a", ls="--", lw=1.0)
ax_e.text(1.2e-4, len(free_names) - 0.5, r"$10^{-4}$", color="#c3372a", fontsize=10, va="top")
ax_e.set_xscale("log")
ax_e.set_xlim(1e-16, 1.0)
ax_e.set_yticks(y, [])
ax_e.set_ylim(-0.7, len(free_names) - 0.3)
ax_e.set_xlabel("relative difference  [dimensionless]")
ax_e.set_title("autodiff vs finite difference")
fig3.savefig(FIG_DIR / "01_gradient_check.png", dpi=300, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## Figure 4: which bands constrain which parameters
#
# The Jacobian of the photometry with respect to the free parameters comes from one forward-mode pass. Each cell is the change in the log flux of one band when one parameter moves by one standard deviation of its prior, with every other parameter held at the truth. A parameter's standard deviation is taken from prior draws, so the columns are comparable even though the parameters have different units.
#
# Read down a column to see which bands respond to that parameter. A column with small entries is a parameter the photometry barely constrains, and its posterior will stay close to the prior. Bands whose rows are nearly empty add little information about the free parameters.

# %%
BAND_LABELS = {
    "sdss_u": "SDSS u",
    "sdss_g": "SDSS g",
    "sdss_r": "SDSS r",
    "sdss_i": "SDSS i",
    "sdss_z": "SDSS z",
    "wise_w1": "WISE W1",
}
band_names = list(BAND_LABELS)


def log10_flux(x):
    p = {**truth, **{k: x[i] for i, k in enumerate(free_names)}}
    return jnp.log10(model.predict_photometry(p))


x0 = jnp.array([truth[k] for k in free_names])
jacobian = np.asarray(jax.jacfwd(log10_flux)(x0))  # shape (n_bands, n_free)

prior_draws = jax.vmap(model.spec.sample)(jax.random.split(jax.random.PRNGKey(7), 2000))
prior_sd = np.array([float(np.std(np.asarray(prior_draws[k]))) for k in free_names])
sensitivity = jacobian * prior_sd[None, :]

fig4, ax = plt.subplots(figsize=(8.2, 4.8), constrained_layout=True)
vmax = float(np.max(np.abs(sensitivity)))
im = ax.imshow(sensitivity, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
for i in range(sensitivity.shape[0]):
    for j in range(sensitivity.shape[1]):
        ax.text(j, i, f"{sensitivity[i, j]:+.2f}", ha="center", va="center", fontsize=9)
ax.set_xticks(np.arange(len(free_names)), labels, rotation=30, ha="right")
ax.set_yticks(np.arange(len(band_names)), [BAND_LABELS[b] for b in band_names])
ax.set_xlabel("free parameter")
ax.set_ylabel("photometric band")
fig4.colorbar(im, ax=ax, shrink=0.9, label=r"$\Delta \log_{10} F_\nu$ per prior $\sigma$  [dex]")
fig4.savefig(FIG_DIR / "01_sensitivity.png", dpi=300, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## Figure 5: batch scaling under `vmap`
#
# Each point is the warm wall time of one call that evaluates a batch of parameter draws under `jax.vmap`: the forward photometry, or the gradient of the chi-squared likelihood. Batch sizes are powers of two from 1 to 1024. Models per second (left) and time per model (right) are plotted against batch size on log-log axes. The dashed line in each panel is ideal linear scaling from the batch-of-one point; a perfectly batched code would stay on it.
#
# For each batch size, each kernel runs once to compile, then twice untimed, then seven times with the result blocked to completion. The solid line is the minimum of the seven times, the standard microbenchmark statistic, because background load can only add time. The shaded band runs from the minimum to the median, so the spread is visible. Saturation, marked by the dotted line, is the first batch size whose minimum-time throughput reaches 90 % of the highest such throughput.
#
# The figure title gives the platform and device count: this notebook runs on the host CPU with four JAX devices (`TENGRI_HOST_DEVICES=4`). Other work on the same machine widens the band.

# %%
SIZES = [2**k for k in range(11)]  # 1 to 1024
N_WARM = 2
N_TIMED = 7


def _chi2_half(p):
    return 0.5 * jnp.sum(((model.predict_photometry(p) - flux_obs) / noise) ** 2)


kernels = {
    "forward": jax.jit(jax.vmap(model.predict_photometry)),
    "gradient": jax.jit(jax.vmap(jax.grad(_chi2_half))),
}
min_s = {name: [] for name in kernels}
med_s = {name: [] for name in kernels}
compile_s = {name: [] for name in kernels}
for n in SIZES:
    batch = jax.vmap(model.spec.sample)(jax.random.split(jax.random.PRNGKey(100 + n), n))
    for name, fn in kernels.items():
        t0 = perf_counter()
        jax.block_until_ready(fn(batch))  # first call for this batch shape compiles
        compile_s[name].append(perf_counter() - t0)
        for _ in range(N_WARM):
            jax.block_until_ready(fn(batch))
        runs = []
        for _ in range(N_TIMED):
            t0 = perf_counter()
            jax.block_until_ready(fn(batch))
            runs.append(perf_counter() - t0)
        min_s[name].append(float(np.min(runs)))
        med_s[name].append(float(np.median(runs)))

device = jax.devices()[0]
print(f"device: {device.device_kind}  ({len(jax.devices())} device)")
sizes_arr = np.array(SIZES, dtype=float)
style = {"forward": ("#3b7dd8", "o"), "gradient": ("#c3372a", "s")}
fig5, (ax_rate, ax_per) = plt.subplots(1, 2, figsize=(11.5, 4.9), constrained_layout=True)
for name, (color, marker) in style.items():
    t_min = np.array(min_s[name])
    t_med = np.array(med_s[name])
    rate_best = sizes_arr / t_min
    rate_med = sizes_arr / t_med
    ax_rate.fill_between(sizes_arr, rate_med, rate_best, color=color, alpha=0.2, lw=0)
    ax_rate.loglog(sizes_arr, rate_best, marker=marker, color=color, label=name)
    ax_rate.loglog(sizes_arr, rate_best[0] * sizes_arr, ls="--", color=color, alpha=0.5, lw=1.0)
    ax_per.fill_between(sizes_arr, t_min / sizes_arr, t_med / sizes_arr, color=color, alpha=0.2, lw=0)
    ax_per.loglog(sizes_arr, t_min / sizes_arr, marker=marker, color=color, label=name)
    ax_per.axhline(t_min[0], ls="--", color=color, alpha=0.5, lw=1.0)
    b_sat = SIZES[int(np.flatnonzero(rate_best >= 0.9 * rate_best.max())[0])]
    for ax in (ax_rate, ax_per):
        ax.axvline(b_sat, color=color, ls=":", lw=1.2)
    ax_rate.text(b_sat, rate_best.min(), f" {name} saturates\n at batch {b_sat}", color=color,
                 fontsize=9, va="bottom")
    print(f"{name}: saturation at batch {b_sat}")
    print(f"{name}: compile (first call) s = {np.round(compile_s[name], 2).tolist()}")
ax_rate.set_xlabel("batch size  [models]")
ax_rate.set_ylabel("throughput  [models/s]")
ax_rate.legend(frameon=False, loc="upper left")
ax_per.set_xlabel("batch size  [models]")
ax_per.set_ylabel("time per model  [s]")
ax_per.legend(frameon=False, loc="lower left")
fig5.suptitle(
    f"warm timings (minimum of {N_TIMED}; band: minimum to median), {device.device_kind}, "
    f"{len(jax.devices())} JAX device (dashed: ideal linear scaling from batch 1)",
    fontsize=10,
)
fig5.savefig(FIG_DIR / "01_batch_scaling.png", dpi=300, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## Two switches worth knowing
#
# **`compile=`** controls how the forward model is JIT-wrapped at build time. `per_component` (the default) compiles each `SEDComponent` independently, giving fast cold start and friendliness to notebook iteration. `fused` compiles the full pipeline as one graph, slower on first call but fastest in steady state, which is what a population fit needs.

# %%
cfg = {**recipes.mock_recovery_minimal(), "neb": {"type": "ssp"}}  # the wNE grid carries its nebular emission; the recipe's "no nebular" entry is replaced
model_fused = SEDModel.build(
    ssp_data=ssp,
    observation=obs,
    compile="fused",
    **cfg,
)

# %% [markdown]
# **Persistent JAX cache.** Importing `tengri` enables an on-disk JIT cache at `~/.cache/tengri_jax_cache`. Kernel restarts and new Slurm worker launches do not trigger recompilation of unchanged components; the first forward pass of a fresh process is already warm. Cache management has four modes: `tengri.lean` (default, drops the engine after each fit), `tengri.persistent` (keeps it for repeated same-shape fits), `tengri.gc` (one-shot garbage collection), and `tengri.clear_shared_caches()` (full reset for clean benchmarking).
#
# ## What this enables
#
# Population fits across thousands of galaxies become tractable on a laptop rather than a cluster. Hierarchical priors, where each galaxy's posterior informs a shared parent distribution, are sampled jointly instead of post-hoc. High-dimensional non-parametric SFHs (30 or more bins) are sampled in minutes. The next notebooks build the model component by component.

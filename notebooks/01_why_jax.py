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
# Traditional SED (spectral energy distribution) fitting with codes like emcee, Prospector, BAGPIPES, or CIGALE is gradient-free: at every step, the sampler queries the likelihood and proposes the next move, so the cost grows with the number of likelihood calls.
#
# Tengri builds the same physics (stellar populations, dust, nebular emission, active galactic nucleus, intergalactic medium) entirely from JAX primitives, making the model differentiable. The likelihood and its gradient are computed together at no additional cost. Gradient-based samplers (No-U-Turn Sampler, Hamiltonian Monte Carlo, variational inference) then use that gradient to efficiently explore the posterior.
#
# The figures below show the posterior gradient, the throughput of the batched forward model, a posterior from the fast fit, and a check of the autodiff gradient against finite differences.

# %%
import logging
import os
import warnings

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"  # suppress XLA/PjRt C++ INFO+WARNING logs
os.environ["TENGRI_HOST_DEVICES"] = "4"  # enable parallel chain execution on 4 devices


class _DropCacheRepairNotice(logging.Filter):
    """Drop the one-line JAX cache repair notice emitted at import; other records pass."""

    def filter(self, record):
        return not record.getMessage().startswith("Repaired ")


# The repair runs once per process when tengri is imported; this notebook filters that
# one housekeeping record and nothing else.
logging.getLogger("tengri.utils.jax_cache").addFilter(_DropCacheRepairNotice())

from _setup import quiet

quiet()

# The wNE grid carries its nebular emission by design.
warnings.filterwarnings("ignore", message=".*wNE.*")

from time import perf_counter

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from _plot_style import (
    C_DATA,
    C_POST,
    C_TRUTH,
    FIG_W_SINGLE,
    FIG_W_WIDE,
    machine_label,
    setup_style,
)
from _setup import FIG_DIR

import tengri
from tengri import (
    ForwardModel,
    Observation,
    Photometry,
    SEDModel,
    generate_mock,
    recipes,
)

setup_style()

# %% [markdown]
# ## A minimal star-forming galaxy
#
# `recipes.mock_recovery_minimal()` is the lightest stable model: a truncated-skew-normal SFH, single dust optical depth, and baked-in nebular emission. It has seven free parameters.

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

PARAM_LABELS = {
    "dust_tau_bc": r"$\tau_{\rm BC}$",
    "met_logzsol": r"$\log_{10}(Z/Z_\odot)$",
    "sfh_tsnorm_log_total_mass": r"$\log_{10} M_\star$",
    "sfh_tsnorm_peak_lbt_frac": r"peak time / $t_{\rm age}$",
    "sfh_tsnorm_skew": "skew",
    "sfh_tsnorm_trunc": r"truncation [Gyr]",
    "sfh_tsnorm_width_gyr": r"width [Gyr]",
}

# %% [markdown]
# ## Figure 1: the posterior gradient
#
# Two free parameters are varied with the rest fixed at the truth: the total stellar mass formed and the birth-cloud optical depth. The grid is centered on the peak of that two-parameter slice, found with one Newton step from the truth, and spans three Laplace standard deviations on each side. The left panel shows the log posterior relative to the grid maximum, with 2-D contours at Δln P = −1.15, −3.09 and −5.9 (the 1σ, 2σ and 3σ regions of a two-parameter posterior).
#
# The right panel draws the direction of steepest ascent, −∇(χ²/2), inside the 3σ contour. Arrow length is log-scaled so that the weak-gradient regions stay visible.

# %%
base = dict(truth)
free_keys = ("sfh_tsnorm_log_total_mass", "dust_tau_bc")
m0 = float(truth[free_keys[0]])
t0 = float(truth[free_keys[1]])


def neg_log_post(log_m, tau):
    p = dict(base)
    p[free_keys[0]] = log_m
    p[free_keys[1]] = tau
    flux_pred = model.predict_photometry(p)  # canonical lean JIT/vmap-safe path
    chi2 = jnp.sum(((flux_pred - flux_obs) / noise) ** 2)
    return 0.5 * chi2  # uniform priors → χ²/2 = -ln posterior up to const


# Scalar calls in a loop, each JIT-compiled to one kernel. Vmapping over the grid would
# trace the whole orchestrator state for every grid point and exhaust memory.
neg_log_post_jit = jax.jit(neg_log_post)
grad_jit = jax.jit(jax.grad(neg_log_post, argnums=(0, 1)))
hess_jit = jax.jit(jax.hessian(neg_log_post, argnums=(0, 1)))

hh = hess_jit(m0, t0)
H = np.array([[float(hh[0][0]), float(hh[0][1])], [float(hh[1][0]), float(hh[1][1])]])
gx0, gy0 = grad_jit(m0, t0)
peak = np.array([m0, t0]) - np.linalg.solve(H, np.array([float(gx0), float(gy0)]))
sigma = np.sqrt(np.diag(np.linalg.inv(H)))
half_m, half_t = 3.0 * sigma[0], 3.0 * sigma[1]
log_m_grid = np.linspace(peak[0] - half_m, peak[0] + half_m, 25)
tau_grid = np.linspace(max(0.0, peak[1] - half_t), peak[1] + half_t, 25)
LOGM, TAU = np.meshgrid(log_m_grid, tau_grid, indexing="ij")

nll_grid = np.zeros_like(LOGM)
g_log_m = np.zeros_like(LOGM)
g_tau = np.zeros_like(LOGM)
for i in range(LOGM.shape[0]):
    for j in range(LOGM.shape[1]):
        nll_grid[i, j] = float(neg_log_post_jit(LOGM[i, j], TAU[i, j]))
        gx, gy = grad_jit(LOGM[i, j], TAU[i, j])
        g_log_m[i, j] = float(gx)
        g_tau[i, j] = float(gy)

log_post = -(nll_grid - nll_grid.min())  # relative to the grid maximum
LOG_FLOOR = -20.0
log_post_clip = np.clip(log_post, LOG_FLOOR, 0.0)
CONTOURS = -np.array([5.9, 3.09, 1.15])  # 3σ, 2σ, 1σ for two parameters

# Ascent direction of ln P is -∇(χ²/2); unit vectors in data coordinates, log-scaled length.
step_x, step_y = -g_log_m, -g_tau
mag = np.hypot(step_x, step_y)
dir_x, dir_y = step_x / mag, step_y / mag
log_mag = np.log10(mag)
frac = np.clip((log_mag - np.percentile(log_mag, 5)) / (log_mag.max() - np.percentile(log_mag, 5)), 0.2, 1.0)
inside = log_post >= CONTOURS[-1]
span_m, span_t = log_m_grid[-1] - log_m_grid[0], tau_grid[-1] - tau_grid[0]
ARROW = 0.09  # longest arrow as a fraction of the grid span

fig, axes = plt.subplots(1, 2, figsize=(FIG_W_WIDE, 4.6), constrained_layout=True)
cs = axes[0].contourf(LOGM, TAU, log_post_clip, levels=np.linspace(LOG_FLOOR, 0.0, 21), cmap="magma")
axes[0].contour(LOGM, TAU, log_post, levels=CONTOURS, colors="white", linewidths=0.8)
axes[0].scatter([truth[free_keys[0]]], [truth[free_keys[1]]], marker="*", s=140, c="white",
                edgecolor="k", zorder=5, label="truth")
axes[0].legend(loc="lower right", frameon=False, labelcolor="white")
axes[0].set_xlabel(r"$\log_{10} M_\star\ [M_\odot]$")
axes[0].set_ylabel(r"birth-cloud $\tau_V$")
axes[0].set_title("log posterior relative to the grid maximum")
fig.colorbar(cs, ax=axes[0], shrink=0.85, label=r"$\Delta \ln \mathcal{P}$")

axes[1].contour(LOGM, TAU, log_post, levels=CONTOURS, colors="0.5", linewidths=0.8)
axes[1].quiver(
    LOGM[inside],
    TAU[inside],
    dir_x[inside] * frac[inside] * ARROW * span_m,
    dir_y[inside] * frac[inside] * ARROW * span_t,
    color=C_POST,
    angles="xy",
    scale_units="xy",
    scale=1.0,
    pivot="middle",
    width=0.004,
    headwidth=4.0,
    label="ascent direction",
)
axes[1].scatter([truth[free_keys[0]]], [truth[free_keys[1]]], marker="*", s=140, c="white",
                edgecolor="k", zorder=5, label="truth")
axes[1].legend(loc="lower right", frameon=False)
axes[1].set_xlabel(r"$\log_{10} M_\star\ [M_\odot]$")
axes[1].set_ylabel(r"birth-cloud $\tau_V$")
axes[1].set_title(r"arrows: $-\nabla_\theta\,(\chi^2/2)$, log-scaled length")
fig.savefig(FIG_DIR / "01_gradient_map.png", dpi=300, bbox_inches="tight")

# %% [markdown]
# The same gradient at the truth, for the two free parameters:


# %%
def loss(p):
    return 0.5 * jnp.sum(((model.predict_photometry(p) - flux_obs) / noise) ** 2)


grad_at_truth = jax.grad(loss)(truth)
{k: float(v) for k, v in grad_at_truth.items() if k in free_keys}

# %% [markdown]
# ## Figure 2: forward-model throughput and the NUTS fit
#
# Each single forward call is timed warm. The batched call evaluates 100 parameter draws under `vmap` after its own compile. The NUTS fit runs four chains with a dense metric. Its first call includes compilation; a second call on the same model reuses the compiled kernels and measures sampling alone. The bars use the wall-clock time of each, and the difference between the first and the warm call is the compile cost.

# %%
# Trigger the first JIT compile on a single call (cold cache).
_ = model.predict_photometry(truth).block_until_ready()

t0 = perf_counter()
for _ in range(50):
    _ = model.predict_photometry(truth).block_until_ready()
t_single = (perf_counter() - t0) / 50

tengri.clear_shared_caches()
n_batch = 100
keys = jax.random.split(jax.random.PRNGKey(5), n_batch)
batch_params = jax.vmap(model.spec.sample)(keys)
forward = jax.jit(jax.vmap(lambda p: model.predict_photometry(p)))

_ = forward(batch_params).block_until_ready()  # cold-compile: triggers JIT trace+compile
t0 = perf_counter()
_ = forward(batch_params).block_until_ready()
t_batch = perf_counter() - t0

fwd_model = ForwardModel.build(sed=model)
t0 = perf_counter()
posterior = fwd_model.fit(flux_obs, noise, key=jax.random.PRNGKey(2), verbose=False)
t_nuts_first = perf_counter() - t0
t0 = perf_counter()
posterior_warm = fwd_model.fit(flux_obs, noise, key=jax.random.PRNGKey(3), verbose=False)
t_nuts_warm = perf_counter() - t0
t_compile = t_nuts_first - t_nuts_warm

n_chains = int(posterior.diagnostics.get("n_chains", 1))
n_draws = int(next(iter(posterior.samples.values())).shape[0]) // n_chains
print(f"NUTS, first call (compile + sample): {t_nuts_first:.1f} s")
print(f"NUTS, warm call (sample only): {t_nuts_warm:.1f} s")
print(f"NUTS compile overhead (first minus warm): {t_compile:.1f} s")
print(f"NUTS posterior: {n_chains} chains x {n_draws} draws")

bars = [
    ("single forward\n(JIT warm)", t_single, C_POST),
    (f"vmap of {n_batch}\nforwards (warm)", t_batch, C_POST),
    (f"NUTS sampling\n({n_chains} chains, warm)", t_nuts_warm, C_DATA),
    ("NUTS compile\n(first minus warm)", t_compile, "0.6"),
]
fig2, ax = plt.subplots(figsize=(FIG_W_SINGLE, 3.8))
labels = [b[0] for b in bars]
values = [b[1] for b in bars]
ax.barh(labels, values, color=[b[2] for b in bars], edgecolor="k", linewidth=0.6)
ax.set_xscale("log")
ax.set_xlabel("wall-clock time [s]")
ax.invert_yaxis()
for i, v in enumerate(values):
    if v < 1.0:
        text = f"{v * 1e3:.1f} ms"
    elif v < 120:
        text = f"{v:.1f} s"
    else:
        text = f"{v / 60:.1f} min"
    ax.text(v * 1.25, i, text, va="center", fontsize=9)
ax.set_xlim(min(values) / 5, max(values) * 12)
fig2.tight_layout()
fig2.savefig(FIG_DIR / "01_wallclock.png", dpi=300, bbox_inches="tight")

# %% [markdown]
# ## Figure 3: posterior from the fast fit
#
# One-dimensional marginals of the free parameters from the NUTS fit above, with the median and 16–84 % interval in each title and the truth as a dashed line. Parameters the fit marginalizes analytically are not drawn.
#
# Five broad bands constrain the light, not the history behind it. The truncation and width of the star-formation history stay broad, and the stellar mass trades against the shape of the history: an earlier, broader history holds more old, faint stars per unit light, so mass rises with the peak time and the width. The cell below prints where each truth falls in its marginal and how strongly the mass correlates with each history parameter. When the truth of the mass and of the width sit in the same tail, the offset comes from that trade, not from the sampler. Adding a spectrum is what breaks it (notebooks 06 and 07).

# %%
free_names = list(model.spec.free_params)
post_keys = [k for k in free_names if k in posterior.samples]
ncol = 4
nrow = int(np.ceil(len(post_keys) / ncol))
fig3, axes3 = plt.subplots(nrow, ncol, figsize=(FIG_W_WIDE, 2.5 * nrow), constrained_layout=True)
for ax, k in zip(axes3.flat, post_keys):
    x = np.asarray(posterior.samples[k]).ravel()
    lo, med, hi = np.percentile(x, [16, 50, 84])
    ax.hist(x, bins=20, color=C_POST, alpha=0.75, density=True)
    ax.axvline(float(truth[k]), color=C_TRUTH, ls="--", lw=1.2, label="truth")
    ax.axvline(med, color=C_POST, lw=1.2)
    ax.set_title(f"{PARAM_LABELS.get(k, k)}\n{med:.3g} (+{hi - med:.2g} / -{med - lo:.2g})", fontsize=9)
    ax.set_yticks([])
for ax in axes3.flat[len(post_keys):]:
    ax.set_visible(False)
axes3.flat[0].legend(frameon=False, fontsize=8)
fig3.savefig(FIG_DIR / "01_posterior_marginals.png", dpi=300, bbox_inches="tight")
plt.show()

# Where each truth falls in its marginal (50 % is the median; below 2.5 % or above 97.5 % is outside
# the 95 % interval), and how stellar mass moves with the star-formation-history shape.
for k in post_keys:
    x = np.asarray(posterior.samples[k]).ravel()
    print(f"{PARAM_LABELS.get(k, k):>28s}: truth at the {100 * np.mean(x < float(truth[k])):4.1f} percentile")
flat = {k: np.asarray(posterior.samples[k]).ravel() for k in post_keys}
mass_key = next(k for k in post_keys if k.endswith("log_total_mass"))
for k in post_keys:
    if k != mass_key and "sfh" in k:
        print(f"posterior correlation of {PARAM_LABELS.get(mass_key, mass_key)} with "
              f"{PARAM_LABELS.get(k, k)}: {np.corrcoef(flat[mass_key], flat[k])[0, 1]:+.2f}")

# %% [markdown]
# ## Figure 4: autodiff against finite differences
#
# A hand-written derivative is easy to get wrong, so the gradient that `jax.grad` returns is checked against a central finite difference for every free parameter, evaluated at the truth. The left panel compares the two on a log scale; points on the dashed line agree. The right panel shows their relative difference, one bar per parameter, and the largest value is printed in the cell.

# %%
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
fig4, (ax_g, ax_e) = plt.subplots(
    1, 2, figsize=(FIG_W_WIDE, 4.6), constrained_layout=True, gridspec_kw={"width_ratios": [1.3, 1.0]}
)
log_fd = np.log10(np.abs(grad_fd))
log_ad = np.log10(np.abs(grad_ad))
ax_g.scatter(log_fd, log_ad, s=70, color=C_POST, zorder=3)
for xi, yi, lab in zip(log_fd, log_ad, labels):
    ax_g.annotate(lab, (xi, yi), xytext=(6, -3), textcoords="offset points", fontsize=8)
lo_v = min(log_fd.min(), log_ad.min()) - 0.5
hi_v = max(log_fd.max(), log_ad.max()) + 0.5
ax_g.plot([lo_v, hi_v], [lo_v, hi_v], color=C_TRUTH, ls="--", lw=1.0, label="y = x")
ax_g.set_xlim(lo_v, hi_v)
ax_g.set_ylim(lo_v, hi_v)
ax_g.set_xlabel(r"$\log_{10}|\partial(\chi^2/2)/\partial\theta|$, finite difference  [per parameter unit]")
ax_g.set_ylabel(r"$\log_{10}|\partial(\chi^2/2)/\partial\theta|$, autodiff  [per parameter unit]")
ax_g.legend(frameon=False, loc="upper left")
ax_g.set_title("autodiff against finite difference")
ax_e.barh(y, np.maximum(rel_diff, 1e-16), color="0.55", edgecolor="k", linewidth=0.5)
ax_e.set_xscale("log")
ax_e.set_xlim(1e-16, 1.0)
ax_e.set_yticks(y, labels)
ax_e.set_ylim(-0.7, len(free_names) - 0.3)
ax_e.set_xlabel("relative difference")
ax_e.set_title("relative difference per parameter")
fig4.savefig(FIG_DIR / "01_gradient_check.png", dpi=300, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## Figure 5: which bands constrain which parameters
#
# The Jacobian of the photometry with respect to the free parameters comes from one forward-mode pass. Each cell is the change in one band's flux, in units of that band's noise, when one parameter moves by one standard deviation of its prior, with every other parameter held at the truth. A value of 1 means one prior standard deviation moves that band by one noise standard deviation. The mass normalization shifts every band by the same amount in dex, so its column is left out.
#
# Read down a column to see which bands respond to that parameter. A column with small entries is a parameter the photometry barely constrains, and its posterior will stay close to the prior.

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
jacobian = np.asarray(jax.jacfwd(log10_flux)(x0))  # shape (n_bands, n_free), d log10 F / d theta

prior_draws = jax.vmap(model.spec.sample)(jax.random.split(jax.random.PRNGKey(7), 2000))
prior_sd = np.array([float(np.std(np.asarray(prior_draws[k]))) for k in free_names])
flux_truth = np.asarray(model.predict_photometry(truth))
noise_arr = np.asarray(noise)
# dF/dθ = F ln10 d log10 F/dθ; divide by the per-band noise to get data sigma per prior sigma.
sensitivity = jacobian * prior_sd[None, :] * (flux_truth * np.log(10.0))[:, None] / noise_arr[:, None]

shown = [i for i, k in enumerate(free_names) if k != "sfh_tsnorm_log_total_mass"]
grid = sensitivity[:, shown]
fig5, ax = plt.subplots(figsize=(FIG_W_SINGLE + 0.8, 4.6), constrained_layout=True)
vmax = float(np.max(np.abs(grid)))
im = ax.imshow(grid, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
for i in range(grid.shape[0]):
    for j in range(grid.shape[1]):
        val = grid[i, j]
        color = "white" if abs(val) > 0.6 * vmax else "black"
        ax.text(j, i, f"{val:+.2f}", ha="center", va="center", fontsize=9, color=color)
ax.set_xticks(np.arange(len(shown)), [labels[i] for i in shown], rotation=30, ha="right")
ax.set_yticks(np.arange(len(band_names)), [BAND_LABELS[b] for b in band_names])
ax.set_xlabel("free parameter")
ax.set_ylabel("photometric band")
fig5.colorbar(im, ax=ax, shrink=0.9, label=r"$\Delta F_\nu / \sigma_{\rm data}$ per prior $\sigma$")
fig5.savefig(FIG_DIR / "01_sensitivity.png", dpi=300, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## Figure 6: batch scaling under `vmap`
#
# Each point is the warm wall time of one call that evaluates a batch of parameter draws under `jax.vmap`: the forward photometry, or the gradient of the chi-squared likelihood. Batch sizes are powers of two from 1 to 1024. Throughput (models per second, left) and time per model (right) are plotted against batch size on log-log axes. The dashed line in each panel is ideal linear scaling from the batch-of-one point.
#
# For each batch size, each kernel runs once to compile, then twice untimed, then seven times with the result blocked to completion. The solid line is the minimum of the seven times, the standard microbenchmark statistic, because background load can only add time. The shaded band runs from the minimum to the median. The legend gives the batch size at which each kernel's throughput peaks.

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

sizes_arr = np.array(SIZES, dtype=float)
style = {"forward": (C_POST, "o"), "gradient": (C_DATA, "s")}
fig6, (ax_rate, ax_per) = plt.subplots(1, 2, figsize=(FIG_W_WIDE, 4.9), constrained_layout=True)
for name, (color, marker) in style.items():
    t_min = np.array(min_s[name])
    t_med = np.array(med_s[name])
    rate_best = sizes_arr / t_min
    rate_med = sizes_arr / t_med
    peak = int(np.argmax(rate_best))
    drop_at_largest = float(rate_best[-1] / rate_best[peak])
    ax_rate.fill_between(sizes_arr, rate_med, rate_best, color=color, alpha=0.2, lw=0)
    ax_rate.loglog(sizes_arr, rate_best, marker=marker, color=color,
                   label=f"{name}: peak at batch {SIZES[peak]}")
    ax_rate.loglog(sizes_arr, rate_best[0] * sizes_arr, ls="--", color=color, alpha=0.5, lw=1.0)
    ax_rate.axvline(SIZES[peak], color=color, ls=":", lw=1.2)
    ax_per.fill_between(sizes_arr, t_min / sizes_arr, t_med / sizes_arr, color=color, alpha=0.2, lw=0)
    ax_per.loglog(sizes_arr, t_min / sizes_arr, marker=marker, color=color, label=name)
    ax_per.axhline(t_min[0], ls="--", color=color, alpha=0.5, lw=1.0)
    ax_per.axvline(SIZES[peak], color=color, ls=":", lw=1.2)
    print(f"{name}: throughput peaks at batch {SIZES[peak]}; at batch {SIZES[-1]} it is "
          f"{drop_at_largest:.2f} of the peak")
    print(f"{name}: compile (first call) s = {np.round(compile_s[name], 2).tolist()}")
ax_rate.set_xlabel("batch size  [models]")
ax_rate.set_ylabel("throughput  [models/s]")
ax_rate.legend(frameon=False, loc="upper left")
ax_per.set_xlabel("batch size  [models]")
ax_per.set_ylabel("time per model  [s]")
ax_per.legend(frameon=False, loc="lower left")
fig6.suptitle(
    f"warm timings (minimum of {N_TIMED}; band: minimum to median; dashed: ideal linear scaling "
    f"from batch 1; dotted: throughput peak)\n{machine_label()}, {len(jax.devices())} JAX devices",
    fontsize=10,
)
fig6.savefig(FIG_DIR / "01_batch_scaling.png", dpi=300, bbox_inches="tight")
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
# ## Batch size in practice
#
# Figure 6 gives the batch size at which each kernel's throughput peaks on the machine that built this page. Batched samplers and population fits should choose a batch size near that peak, measured on their own hardware, rather than the largest batch that fits in memory. The next notebooks build the model component by component.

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
# # Running tengri on the Apple GPU (MPS)
#
# **Status: experimental.** This is a feasibility study on one machine, not a supported
# configuration. It runs in pure float32, and parts of the model have not been checked at
# that precision. On CPU with float64, nothing below applies.
#
# The one-line summary, measured on an Apple M4 Pro:
#
# ```text
#     one galaxy at a time    ->  CPU, by roughly 60x to 90x. Large and stable.
#     ~256 a batch            ->  CPU still ahead for the gradient (about 1.2x).
#     ~1000 a batch           ->  MPS ahead, and the margin grows with N.
#     4096 a batch            ->  MPS about 3x faster for the gradient.
# ```
#
# So the useful question is not "GPU or CPU" but "how many galaxies at once".
# Below roughly a thousand, stay on the CPU. Above it, the GPU wins on throughput and
# on whether a catalog-scale job completes at all.
#
# The reason is that tengri moves a lot of memory and does little arithmetic per byte.
# A GPU needs far more arithmetic per byte before its ALUs matter. For one galaxy there
# is nothing for the GPU to win with; it wins only by having enough galaxies in flight to
# hide its dispatch latency.
#
# **How to read the numbers here:**
#
# 1. **Timings move with machine load, MPS more than CPU.** Trust ratios measured side by
#    side in one sitting, and treat absolute values as indicative. Re-measure on your own
#    hardware.
# 2. **They also depend on the tengri version.** The ratio between the two devices is a
#    property of the code as well as the hardware.
# 3. **Benchmark one shape per process.** Running a forward pass, a gradient and a fit in
#    one process makes the later ones look slower than they are.

# %% [markdown]
# ## 1. Install
#
# The backend is [`jax-mps`](https://github.com/tillahoffmann/jax-mps), a
# community PJRT plugin built on MLX. It is not Apple's `jax-metal`, which last
# released in October 2024.
#
# **Use a separate environment.** Installing `jax-mps` makes the Apple GPU the
# default JAX device for every process in that environment, and the GPU has no
# float64, so an ordinary float64 tengri fit there fails. Keep it apart from the
# environment you fit in.
#
# ```bash
# python3.12 -m venv ~/.venvs/tengri-mps
# source ~/.venvs/tengri-mps/bin/activate
# pip install -e "/path/to/tengri[all,mps]"
# ```
#
# The `mps` extra installs `jax-mps` 0.11.0 or later, which needs Python 3.12 or
# later and JAX 0.11, the same JAX tengri installs. Do not use a `jax-mps` release
# below 0.11.0: earlier releases compute some expressions on reversed arrays
# incorrectly on the GPU.

# %% [markdown]
# ## 2. The two rules
#
# **Rule 1: MPS has no float64.** Not "slower"; absent. A float64 array
# does not get downcast, it raises:
#
# ```text
# MLX does not support float64 (F64).
# ```
#
# That is a loud failure rather than a silent one, but it means the whole process
# must be float32.
#
# **Rule 2: select float32 in the environment, before Python starts.** Setting
# it after `import tengri` is too late: constants allocated during the import are
# already on the device.
#
# ```bash
# export JAX_ENABLE_X64=0
# export JAX_PLATFORMS=mps
# ```
#
# tengri honors that and holds it for the whole import. It warns once that you are in
# float32 and that cosmological distances are the known hazard. That warning is expected
# on this path.
#
# Optional: `JAX_MPS_ASYNC_DISPATCH=1` turns on asynchronous dispatch in `jax-mps`. The
# backend marks it experimental, so leave it off if you need synchronous behavior.

# %%
import os

# Must be set before jax/tengri are imported. In a notebook that means the very
# first cell, before any other import touches JAX.
os.environ["JAX_ENABLE_X64"] = "0"
os.environ["JAX_PLATFORMS"] = "mps"
os.environ["JAX_MPS_ASYNC_DISPATCH"] = "1"

import jax
import jax.numpy as jnp
import numpy as np

import tengri

print("device :", jax.devices())
print("x64    :", jax.config.jax_enable_x64)
print("dtype  :", jnp.zeros(1).dtype)

# %% [markdown]
# You should see `[MpsDevice(id=0)]`, `False`, `float32`. If `x64` is `True`,
# something imported JAX before the `os.environ` lines ran. Restart the kernel
# and put that cell first.

# %% [markdown]
# ## 3. Predicting on the GPU
#
# Nothing about the model API changes. Build and predict exactly as on CPU.

# %%
from tengri import DEFAULT, Fixed, FREE, load_ssp, SEDModel, Uniform
from tengri.observation import Observation, Photometry

# load_ssp resolves a short alias and walks parent dirs for data/, so this works
# whatever the working directory is. Do not hand-build a cwd-relative data/...
# path in a notebook: it only resolves from the repo root, and the executor
# runs from notebooks/.
ssp = load_ssp("prsc_miles_chabrier_wNE")
obs = Observation(
    photometry=Photometry.from_names(
        ["galex_fuv", "sdss_u", "sdss_g", "sdss_r", "wise_w1", "wise_w4"]
    )
)

model = SEDModel.build(
    ssp_data=ssp,
    observation=obs,
    sfh={"type": "dpl", "all_params": FREE},
    dust_attenuation={"law": "power_law", "type": "two_component", "all_params": Fixed(DEFAULT)},
    redshift=Uniform(0.01, 2.0, "redshift"),
    approx=tengri.WavePrecomp(),  # the path fits use; also the cheaper one here
)

params = model.spec.sample(jax.random.PRNGKey(0))
flux = model.predict_photometry(params)

print("photometry [erg/s/cm2/Hz]:", np.asarray(flux))
print("on device                :", flux.devices())
print("dtype                    :", flux.dtype)

# %% [markdown]
# ## 4. Batching: the only thing that moves the needle
#
# A single galaxy is the worst case for MPS by a wide margin. Batching with
# `jax.vmap` closes most of that gap. On a quiet machine it can reverse it. This is
# the same call, mapped over a leading axis.

# %%
import time


def timed(fn, arg, reps=5):
    """Warm-time a jitted callable. Returns milliseconds per call."""
    jitted = jax.jit(fn)
    jax.block_until_ready(jitted(arg))  # compile
    t0 = time.perf_counter()
    for _ in range(reps):
        jax.block_until_ready(jitted(arg))
    return (time.perf_counter() - t0) / reps * 1e3


def grad_one(p):
    return jax.grad(lambda q: jnp.sum(model.predict_photometry(q)))(p)


# Confirms the batched gradient runs on the GPU and returns finite numbers.
#
# It deliberately prints no timings. Timings taken inline in a notebook do not
# agree with the tables below -- inline is roughly 20x slower than the same
# model in a plain process, for reasons that are not the Jupyter kernel, machine
# load, or the attenuation law. Benchmark from a script, not from a cell.
for n in (1, 32):
    batch = {k: jnp.broadcast_to(v, (n, *jnp.shape(v))) for k, v in params.items()}
    out = jax.vmap(grad_one)(batch) if n > 1 else grad_one(params)
    finite = bool(np.isfinite(np.asarray(out["sfh_dpl_log_total_mass"])).all())
    print(f"batch={n:4d}  gradient finite={finite}  device={jax.devices()[0]}")

# %% [markdown]
# ### M4 Pro, float32, `WavePrecomp`, 6 bands
#
# Gradient of `sum(predict_photometry)`, warm, one shape per process.
#
# | batch | CPU per galaxy | MPS per galaxy | |
# |---|---|---|---|
# | 1 | **0.79 ms** | 46.65 ms | CPU 59x |
# | 32 | **0.30** | 1.83 | CPU 6.1x |
# | 256 | **0.246** | 0.294 | CPU 1.2x |
# | 1024 | 0.244 | **0.124** | MPS 2.0x |
# | 4096 | ~0.30 | **0.094** | MPS 3.2x |
#
# The shape of it: **CPU plateaus and MPS does not.** From batch 256 upward the
# CPU sits at 0.24 to 0.30 ms per galaxy however many you give it, while MPS keeps
# falling. MPS pays a large fixed dispatch cost once and then amortizes it; the CPU has
# nothing left to amortize.
#
# The batch size decides. At batch 256 the CPU is ahead; at batch 4096 the GPU is
# ahead. For catalog-scale work, the device that keeps up with a large batch matters more
# than the per-galaxy numbers.

# %% [markdown]
# ### Batching and compile time
#
# Compile time favors the CPU for a single fit, as the table in Section 5 shows.
# The timings in the sweep above are warm.

# %% [markdown]
# ### The same numbers, as a picture
#
# Two views of one dataset. Left: per-galaxy cost (where the lines cross is the
# only number that decides which backend to use). Right: total wall clock. MPS is
# nearly horizontal, which is the whole explanation.

# %%
import matplotlib.pyplot as plt

# Gradient shape, medians of independent runs. The 1 and 32 rows predate the
# CPU perf work on main, so the CPU column there is an upper bound.
BATCH = np.array([1, 32, 256, 1024, 4096])
CPU_PER = np.array([0.79, 0.30, 0.246, 0.244, 0.300])  # ms per galaxy
MPS_PER = np.array([46.65, 1.83, 0.294, 0.124, 0.094])
CPU_TOT = CPU_PER * BATCH
MPS_TOT = MPS_PER * BATCH

print("Measured per-batch timings (ms):")
print(f"  BATCH sizes: {BATCH.tolist()}")
print(f"  CPU per-batch: {CPU_TOT.tolist()}")
print(f"  MPS per-batch: {MPS_TOT.tolist()}")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))

ax1.loglog(BATCH, CPU_PER, "o-", label="CPU (float32)", color="#1f77b4")
ax1.loglog(BATCH, MPS_PER, "s-", label="Apple MPS", color="#d62728")
cross = BATCH[np.argmax(MPS_PER < CPU_PER)]
ax1.axvline(cross, ls=":", color="0.4")
ax1.annotate(
    f"crossover\n~{cross} galaxies",
    xy=(cross, 1.0),
    xytext=(1.6, 8),
    fontsize=9,
    color="0.3",
)
ax1.set_xlabel("galaxies per batch")
ax1.set_ylabel("gradient time per galaxy [ms]")
ax1.set_title("Per galaxy: lower is better")
ax1.legend(frameon=False)
ax1.grid(alpha=0.3, which="both")

ax2.loglog(BATCH, CPU_TOT, "o-", label="CPU (float32)", color="#1f77b4")
ax2.loglog(BATCH, MPS_TOT, "s-", label="Apple MPS", color="#d62728")
ax2.set_xlabel("galaxies per batch")
ax2.set_ylabel("total gradient time [ms]")
ax2.set_title("Total: MPS is almost flat — it is all fixed overhead")
ax2.legend(frameon=False)
ax2.grid(alpha=0.3, which="both")

fig.suptitle("tengri photometry gradient, float32, WavePrecomp, M4 Pro", fontsize=11)
fig.tight_layout()
plt.show()

# %% [markdown]
# The right-hand panel is the point. MPS goes from 46.7 ms to ~385 ms while doing
# 4096x more work; CPU goes from 0.8 ms to ~1230 ms. The GPU is not getting faster
# as N grows; it is finally being given enough work to be worth waking up.

# %% [markdown]
# ## 5. Fitting on MPS
#
# Forward prediction working does not mean fitting works. A fit goes through the inference
# backends, with their own compiled kernels. Fitting does run on MPS. Whether you *want* it
# to is another matter.
#
# A fit resolves the approximation settings itself, and can add the precompute table even
# when the model was built without one. The resolved approximation is printed below; check
# it before comparing timings, because a fit that lost its precompute benchmarks a
# different computation.

# %%
from tengri import Fitter

truth = model.spec.sample(jax.random.PRNGKey(0))
flux64 = np.asarray(model.predict_photometry(truth), dtype=np.float64)
sigma = 0.05 * np.abs(flux64)
data = flux64 + sigma * np.random.default_rng(0).standard_normal(flux64.shape)

fitter = Fitter(
    model,
    jnp.asarray(data, jnp.float32),
    jnp.asarray(sigma, jnp.float32),
    data_type="photometry",
)
print("resolved approx:", fitter.model.approx)  # expect wave_precomp=True, ztable=True

posterior = fitter.run("map", n_steps=100, verbose=False)
print("MAP fit completed on", jax.devices()[0])

# %% [markdown]
# ### One galaxy, MAP, 300 Adam steps (`optimizer="adam"`)
#
# | run | CPU | MPS |
# |---|---|---|
# | 1 (includes compile) | 4.73 s | 20.07 s |
# | 2 | **0.22 s** | 18.80 s |
# | 3 | **0.22 s** | 19.43 s |
#
# The default MAP optimizer is L-BFGS-B, a loop on the host that dispatches one gradient per
# iteration. It has the same sequential shape as the Adam loop above, so the conclusions
# carry over.
#
# Two things to read here.
#
# **On CPU the warm fit takes about a fifth of a second.** The first run includes XLA
# compilation. If you see seconds on a warm run, you are measuring the compile. tengri
# keeps a compile cache across processes, which shortens that first run.
#
# **On MPS the warm time does not improve.** About 19 s is execution, not compilation. A
# single-galaxy fit is 300 sequential steps, each one a dispatch, which is the worst
# possible shape for this backend. It is roughly 85 to 90 times slower than the CPU here.
#
# So **do not fit one galaxy on the GPU.**
#
# Batching recovers the GPU only when the batch is large. A fit multiplies per-step dispatch
# by the number of steps, so it needs a bigger batch than a bare gradient before the GPU
# pays off.
#
# The honest position: a catalog fit over hundreds of galaxies, with a vmapped backend
# (`mcmc_nuts`, `mcmc_hmc` or `mcmc_chees`), is the case with the best chance, because it is
# the widest. It is not measured end to end in this notebook. The default single-galaxy
# posterior, with four NUTS chains, has the same sequential shape and stays on the CPU.

# %% [markdown]
# ## 6. Is the backend healthy?
#
# The matmul check above is the reference for raw arithmetic. A float32 matmul reaches
# several TFLOP/s on the GPU, so the backend is working for arithmetic-heavy kernels.
#
# tengri's per-galaxy gradient is a chain of small dispatches rather than one large matmul.
# That is why the single-galaxy numbers look poor on MPS even when the backend is healthy.

# %%
a = jnp.asarray(np.random.default_rng(0).standard_normal((2048, 2048)), jnp.float32)
mm = timed(lambda x: x @ x, a)
print(f"matmul 2048^2: {mm:.2f} ms  ->  {2 * 2048**3 / (mm * 1e-3) / 1e9:.0f} GFLOP/s")

# %% [markdown]
# ## 7. Known limitations
#
# * **float32 only.** Parts of the model have not been validated at that precision. Check
#   anything important against a CPU float64 run.
# * **Single device.** MPS is one GPU; there is no sharding to do.
# * **JAX version drift.** `jax-mps` tracks JAX closely and pins a narrow range.
#   Expect to bump both together.
# * **Not in the test suite.** Nothing here is covered by automated tests.
# * **The numbers depend on the machine and the tengri version.** Re-run before relying
#   on them.
#
# For a fit that must be right, use the default: CPU, float64. This path is for
# large batches and for iterating quickly, not for final science.

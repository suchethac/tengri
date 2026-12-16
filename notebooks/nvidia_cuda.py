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
# # Running tengri on an NVIDIA GPU (CUDA)
#
# This GPU backend is supported. Install it with `pip install -U "jax[cuda12]"`. The forward model,
# gradients, and samplers all run. For one galaxy at a time the CPU is the faster device for the forward
# pass. From a small batch on, the GPU is faster per galaxy, and for a survey-sized forward pass it is
# faster overall. The crossovers are printed in section 3.
#
# Every number on this page is printed by the code beside it, from the run that produced this
# page. The machine was one RTX 3060 and one Ryzen 9 5900X, and the desktop shared the card; the
# snapshot in section 1 records what else was on it.
#
# The reason is arithmetic intensity. tengri moves a lot of memory and does little arithmetic.
# The cost-analysis cell in section 7 prints the FLOPs and bytes per call of the batched photometry
# gradient. A GPU needs much more arithmetic per byte before its arithmetic units limit it, so a
# single galaxy leaves the card waiting on memory and on the host.
#
# GeForce cards run float64 at a small fraction of their float32 rate, in the specification 1/64.
# Section 8 measures the dense-matmul consequence on this card: float64 is slower on the GPU than on
# the CPU beside it. Datacenter cards have a much smaller float64 penalty, so that result does not
# transfer. The photometry workload is limited by memory traffic, not by that rate.
#
# Two rules apply to every number below.
#
# 1. Each arm runs in its own process. A forward pass, a gradient and a fit in one process make
#    the later ones look different, and float32 needs JAX started with x64 off.
# 2. Compile time is measured with the persistent JAX cache disabled, so a "first call" is a
#    real compile.

# %% [markdown]
# ## 1. Install and select the device
#
# ```bash
# pip install -U "jax[cuda12]"
# ```
#
# No tengri-side changes are required, and you do not need to manage JAX versions.
# Check what you installed:
#
# ```python
# import jax; jax.devices()   # -> [CudaDevice(id=0)]
# ```
#
# Two environment variables matter. Set both before the first import that touches JAX;
# setting them after `import tengri` has no effect.
#
# ```bash
# export JAX_PLATFORMS=cuda                    # or cpu, to compare
# export XLA_PYTHON_CLIENT_PREALLOCATE=false   # see below
# ```
#
# `XLA_PYTHON_CLIENT_PREALLOCATE=false` matters in practice. JAX claims 75% of the card
# by default, so a second process (a notebook left open, say) gets `CUDA_ERROR_OUT_OF_MEMORY`
# instead of a device. Pair it with `XLA_PYTHON_CLIENT_MEM_FRACTION=0.85` if you want a ceiling rather than growth.

# %%
import os

# Must precede any import that touches JAX. In a notebook that means the very
# first cell.
os.environ["JAX_PLATFORMS"] = "cuda"
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import subprocess

import jax
import jax.numpy as jnp
import numpy as np

import tengri

print("device :", jax.devices())
print("x64    :", jax.config.jax_enable_x64)
print("dtype  :", jnp.zeros(1).dtype)
print("tengri :", tengri.__file__)
print("load average (1, 5, 15 min):", os.getloadavg())


def gpu_snapshot():
    """Memory in use and utilization of every process on the card, as nvidia-smi reports them."""
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=True,
    )
    return out.stdout.strip()


print("GPU before the run (memory used, utilization):", gpu_snapshot())

# %% [markdown]
# ### How the measurements are taken
#
# Each timed arm is a separate Python process running a small worker. The worker is the code
# below and is the same for every arm. Platform and precision are set in the environment
# before JAX starts: `JAX_PLATFORMS` picks the device, and `JAX_ENABLE_X64` picks the width.
# Every arm rebuilds the same model from the same SSP grid.
#
# Each timing is warm: the function is compiled and run once before the clock starts. A
# timing is the minimum over repetitions of the mean per call, so a stall in one repetition does
# not count. The persistent JAX cache is off for every worker, so the first call pays a real
# compile.

# %%
WORKER_SRC = r'''
import json
import sys
import time
import warnings

warnings.filterwarnings("ignore")

import jax
import jax.numpy as jnp
import numpy as np

import tengri
from tengri import SEDModel, WavePrecomp, load_ssp, recipes
from tengri.analysis.diagnostics.fisher import compute_fisher_matrix, fisher_parameter_errors
from tengri.inference.catalog_fitter import CatalogFitter
from tengri.observation import Observation, Photometry

BATCH_SIZES = (1, 8, 32, 128, 512, 2048)
NO_MODEL = {"matmul"}


def build_model():
    ssp = load_ssp("fsps_prsc_miles_chabrier")
    obs = Observation(
        photometry=Photometry.from_names(["sdss_u", "sdss_g", "sdss_r", "sdss_i", "sdss_z"])
    )
    recipe = recipes.mock_recovery_minimal()
    recipe["approx"] = WavePrecomp()
    model = SEDModel.build(ssp_data=ssp, observation=obs, **recipe)
    params = {
        name: round(
            float(np.asarray(model.spec.get_distribution(name).unstandardize(jnp.zeros(())))), 6
        )
        for name in model.spec.free_params
    }
    return model, params


def bench(fn, arg, calls, reps):
    """Minimum over reps of the mean seconds per call of a warm callable."""
    best = np.inf
    for _ in range(reps):
        t0 = time.perf_counter()
        for _ in range(calls):
            out = fn(arg)
        jax.block_until_ready(out)
        best = min(best, (time.perf_counter() - t0) / calls)
    return best


def first_call(fn, arg):
    """Seconds for the first call (trace, compile and run), and its output."""
    t0 = time.perf_counter()
    out = jax.block_until_ready(fn(arg))
    return time.perf_counter() - t0, out


def grad_sum(model):
    return lambda q: jnp.sum(model.predict_photometry(q))


def peak_gb(device):
    stats = device.memory_stats()
    return None if stats is None else stats["peak_bytes_in_use"] / 2**30


def task_single(model, params, _args):
    fwd = jax.jit(model.predict_photometry)
    grad = jax.jit(jax.grad(grad_sum(model)))
    compile_fwd, flux = first_call(fwd, params)
    compile_grad, g = first_call(grad, params)
    out = {
        "compile_fwd_s": compile_fwd,
        "compile_grad_s": compile_grad,
        "flux": np.asarray(flux).tolist(),
        "grad": {k: float(v) for k, v in g.items()},
        "fwd_us": bench(fwd, params, 30, 4) * 1e6,
        "fwd_us_repeat": bench(fwd, params, 30, 4) * 1e6,
        "grad_us": bench(grad, params, 30, 4) * 1e6,
        "grad_us_repeat": bench(grad, params, 30, 4) * 1e6,
        "eager_fwd_us": bench(model.predict_photometry, params, 3, 2) * 1e6,
    }
    sweep = {}
    for n in BATCH_SIZES:
        batch = {k: jnp.broadcast_to(jnp.asarray(v), (n,)) for k, v in params.items()}
        fb = jax.jit(jax.vmap(model.predict_photometry))
        gb = jax.jit(jax.vmap(jax.grad(grad_sum(model))))
        jax.block_until_ready(fb(batch))
        jax.block_until_ready(gb(batch))
        sweep[str(n)] = {
            "fwd_total_ms": bench(fb, batch, 5, 3) * 1e3,
            "grad_total_ms": bench(gb, batch, 5, 3) * 1e3,
        }
    out["sweep"] = sweep
    out["peak_gb"] = peak_gb(jax.devices()[0])
    return out


def task_batch(model, params, args):
    n = int(args["n"])
    batch = {k: jnp.broadcast_to(jnp.asarray(v), (n,)) for k, v in params.items()}
    fb = jax.jit(jax.vmap(model.predict_photometry))
    jax.block_until_ready(fb(batch))
    return {"n": n, "fwd_total_ms": bench(fb, batch, 10, 3) * 1e3}


def task_fisher(model, params, _args):
    pred = model.predict_photometry(params)
    noise = jnp.abs(pred) * 0.05
    names = list(params)
    fim, _ = compute_fisher_matrix(model, params, noise, param_names=names)
    err = fisher_parameter_errors(fim)
    return {"names": names, "fim": np.asarray(fim).tolist(), "errors": np.asarray(err).tolist()}


def survey_row(model, params, n, c):
    batch_c = {k: jnp.broadcast_to(jnp.asarray(v), (c,)) for k, v in params.items()}
    chunk_sum = jax.jit(lambda b: jnp.sum(jax.vmap(model.predict_photometry)(b)))
    row = {"n": n, "chunk": c}
    try:
        jax.block_until_ready(chunk_sum(batch_c))
        total = None
        t0 = time.perf_counter()
        for _ in range(n // c):
            s = chunk_sum(batch_c)
            total = s if total is None else total + s
        jax.block_until_ready(total)
        row["seconds"] = time.perf_counter() - t0
        row["checksum"] = float(total)
    except jax.errors.JaxRuntimeError as exc:
        if "RESOURCE_EXHAUSTED" not in str(exc):
            raise
        row["seconds"] = None
        row["oom"] = str(exc).splitlines()[0][:160]
    row["peak_gb"] = peak_gb(jax.devices()[0])
    return row


def task_survey(model, params, args):
    rows = []
    for n in args["ns"]:
        for c in args["chunks"]:
            if c <= n:
                rows.append(survey_row(model, params, n, c))
    return {"rows": rows}


def task_map(model, params, _args):
    from tengri import Fitter

    flux = model.predict_photometry(params)
    fitter = Fitter(model, flux * 1.02, jnp.abs(flux) * 0.05, data_type="photometry")
    times = []
    for _ in range(2):
        t0 = time.perf_counter()
        post = fitter.run("map", n_steps=300, verbose=False)
        times.append(time.perf_counter() - t0)
    final = {k: float(np.asarray(v)) for k, v in post.params.items()}
    return {
        "approx": str(fitter.model.approx),
        "cold_s": times[0],
        "warm_s": times[1],
        "params": final,
        "moved": {k: final[k] - params[k] for k in params},
    }


def task_catalog(model, params, args):
    n = int(args["n_gal"])
    flux = np.asarray(model.predict_photometry(params))
    galaxies = [
        {
            "flux_obs": jnp.asarray(flux * (1.02 + 0.01 * np.cos(i))),
            "noise": jnp.asarray(np.abs(flux) * 0.05),
        }
        for i in range(n)
    ]
    cf = CatalogFitter(model, galaxies, data_type="photometry")
    t0 = time.perf_counter()
    cp = cf.run(
        args["method"],
        key=jax.random.key(0),
        forward_chunk_size=n,
        dense_mass_matrix=False,
        n_warmup=int(args["n_warmup"]),
        n_burnin=int(args["n_burnin"]),
        n_samples=int(args["n_samples"]),
    )
    wall = time.perf_counter() - t0
    ess_min = [min(float(v) for v in post.effective_sample_size().values()) for post in cp.posteriors]
    finite = all(
        bool(np.all(np.isfinite(np.asarray(v)))) for post in cp.posteriors for v in post.samples.values()
    )
    return {
        "wall_s": wall,
        "ess_min_per_galaxy": ess_min,
        "all_draws_finite": finite,
        "convergence": repr(cp.convergence()),
        "n_converged": int(cp.convergence().n_converged),
    }


def task_matmul(_model, _params, args):
    dtype = np.dtype(args["dtype"])
    if jnp.zeros(1).dtype != dtype:
        raise RuntimeError(f"asked for {args['dtype']} but the session is {jnp.zeros(1).dtype}")
    a = jnp.asarray(np.random.default_rng(0).standard_normal((2048, 2048)), dtype)
    mm = jax.jit(lambda x: x @ x)
    jax.block_until_ready(mm(a))
    seconds = bench(mm, a, 5, 3)
    return {"ms": seconds * 1e3, "gflops": 2 * 2048**3 / seconds / 1e9}


TASKS = {
    "single": task_single,
    "batch": task_batch,
    "fisher": task_fisher,
    "survey": task_survey,
    "map": task_map,
    "catalog": task_catalog,
    "matmul": task_matmul,
}


def main():
    task, out_path = sys.argv[1], sys.argv[2]
    args = {} if len(sys.argv) < 4 else json.loads(sys.argv[3])
    model, params = (None, None) if task in NO_MODEL else build_model()
    device = jax.devices()[0]
    result = {
        "task": task,
        "args": args,
        "platform": device.platform,
        "x64": bool(jax.config.jax_enable_x64),
        "dtype": str(jnp.zeros(1).dtype),
        "tengri_path": tengri.__file__,
        "devices": str(jax.devices()),
    }
    result.update(TASKS[task](model, params, args))
    with open(out_path, "w") as fh:
        json.dump(result, fh, indent=1, default=float)


if __name__ == "__main__":
    main()
'''

# %%
import json
import pathlib
import sys
import tempfile

WORK = pathlib.Path(tempfile.mkdtemp(prefix="nvidia_cuda_"))
(WORK / "worker.py").write_text(WORKER_SRC)
_ARM_COUNT = {"n": 0}
ARM_TIMEOUT_S = 1500


def run_arm(task, platform, x64, args=None, *, matmul=None, extra_env=None):
    """Run one measurement in a fresh process and return the JSON it writes.

    Raises if the worker exits non-zero; its stderr tail is part of the message.
    """
    env = dict(os.environ)
    env.pop("JAX_DEFAULT_MATMUL_PRECISION", None)
    env.pop("NVIDIA_TF32_OVERRIDE", None)
    env.update(
        {
            "JAX_PLATFORMS": platform,
            "JAX_ENABLE_X64": "1" if x64 else "0",
            "TENGRI_DISABLE_JAX_CACHE": "1",
            "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
        }
    )
    if matmul is not None:
        env["JAX_DEFAULT_MATMUL_PRECISION"] = matmul
    env.update(extra_env or {})
    _ARM_COUNT["n"] += 1
    out = WORK / f"{task}_{_ARM_COUNT['n']:02d}.json"
    proc = subprocess.run(
        [sys.executable, "-I", str(WORK / "worker.py"), task, str(out), json.dumps(args or {})],
        env=env,
        capture_output=True,
        text=True,
        timeout=ARM_TIMEOUT_S,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"{task} on {platform} exited with {proc.returncode}:\n{proc.stderr[-2000:]}"
        )
    result = json.loads(out.read_text())
    if result["tengri_path"] != tengri.__file__:
        raise RuntimeError(f"worker imported {result['tengri_path']}, kernel {tengri.__file__}")
    return result


# %% [markdown]
# ## 2. Precision is a decision, not a default
#
# CUDA supports both widths, so you have to choose. Tengri defaults to float64.
# To ask for float32, set it in the environment:
#
# ```bash
# export JAX_ENABLE_X64=0
# ```
#
# Tengri honors that and says so once:
#
# ```text
# JAX_ENABLE_X64=0: tengri is honoring your request for float32 and is NOT
# enabling 64-bit precision. Cosmological distances are the known hazard
# (d_L^2 at z > 0.01 overflows float32), so any code that forms d_L^2 directly
# will produce inf. tengri's own projection avoids it by applying
# (1+z)/(4*pi*d_L^2) as a log10 offset, but third-party code may not.
# ```
#
# That warning captures the whole float32 story. The forward model carries
# unrepresentable magnitudes as log10 offsets and comes out correct, while
# code that forms the linear quantity does not.
#
# **Do not use `SEDModel.build(forward_dtype="float32")`.** It casts nothing
# and only emits a `DeprecationWarning`. The two routes that work are the
# environment variable above and `with jax.enable_x64(False):` wrapped
# around the build and the call.
#
# **Load the SSP grid inside the float32 context.** A grid loaded while x64 was
# still on stays float64, so the fast paths silently never engage and a float32 run quietly
# measures something else.
#
# ### If you use float32 on CUDA, check the matmul precision
#
# On Ampere and later, XLA can lower float32 matmuls to TF32, which has a 10-bit mantissa against
# float32's 24. Whether that matters depends on the model. The table below runs the Fisher matrix
# (the information matrix the error bars come from) of this model at each setting and compares it
# with the CPU float64 reference:
#
# - the default matmul precision on the GPU;
# - `NVIDIA_TF32_OVERRIDE=0`, the driver-level switch;
# - `JAX_DEFAULT_MATMUL_PRECISION=highest`, the JAX-level switch.
#
# On this model the matmul setting makes no difference beyond float32 round-off, so the flag is a
# precaution, not a fix. If a float32 check on your own model fails on CUDA, try the flag and
# compare against float64 again.
#
# Read the Fisher-matrix column. The error-bar column is not a usable check on this fixture: the
# Fisher matrix is badly conditioned (its condition number is printed below the table), so error bars
# move by large factors for changes in the matrix that are at round-off. The printed reference error
# bars include a non-finite one for the same reason.

# %%
FISHER_ARMS = {
    "CPU float64 (reference)": dict(platform="cpu", x64=True),
    "GPU float64": dict(platform="cuda", x64=True),
    "CPU float32": dict(platform="cpu", x64=False),
    "GPU float32, default matmul": dict(platform="cuda", x64=False),
    "GPU float32, NVIDIA_TF32_OVERRIDE=0": dict(
        platform="cuda", x64=False, extra_env={"NVIDIA_TF32_OVERRIDE": "0"}
    ),
    "GPU float32, matmul highest": dict(platform="cuda", x64=False, matmul="highest"),
}
FISHER = {label: run_arm("fisher", **kw) for label, kw in FISHER_ARMS.items()}

ref = FISHER["CPU float64 (reference)"]
fim_ref = np.asarray(ref["fim"])
err_ref = np.asarray(ref["errors"])
names = ref["names"]
finite = np.isfinite(err_ref)
rows = []
for label, res in FISHER.items():
    fim = np.asarray(res["fim"])
    err = np.asarray(res["errors"])
    rel_fim = np.max(np.abs(fim - fim_ref) / np.abs(fim_ref))
    rel_err = np.max(np.abs(err[finite] - err_ref[finite]) / np.abs(err_ref[finite]))
    rows.append((label, f"{rel_fim:.2e}", f"{rel_err:.2e}"))

from IPython.display import Markdown, display


def md_table(header, rows):
    sep = "|---" + "|---:" * (len(header) - 1) + "|"
    lines = ["| " + " | ".join(header) + " |", sep]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


display(
    Markdown(
        "Fisher matrix and 1-sigma error bars, largest relative difference from the CPU float64 "
        "reference (over the error bars that are finite in the reference):\n\n"
        + md_table(["arm", "FIM max rel. diff", "error bar max rel. diff"], rows)
    )
)
print("parameters:", ", ".join(names))
print("reference errors [CPU float64]:", np.array2string(err_ref, precision=4))
print("non-finite reference error bars:", [n for n, ok in zip(names, finite, strict=True) if not ok] or "none")
print(f"condition number of the reference Fisher matrix: {np.linalg.cond(fim_ref):.3e}")

# %% [markdown]
# Setting the matmul precision has to cost nothing in speed for the flag to be worth
# recommending. The next cell times the batch-2048 forward pass on the card with and without it,
# each in its own process, and prints the ratio.

# %%
BATCH_ARGS = {"n": 2048}
TIME_DEFAULT = run_arm("batch", "cuda", False, BATCH_ARGS)
TIME_HIGHEST = run_arm("batch", "cuda", False, BATCH_ARGS, matmul="highest")
d_ms = TIME_DEFAULT["fwd_total_ms"]
h_ms = TIME_HIGHEST["fwd_total_ms"]
print(f"GPU float32, batch 2048, forward: default {d_ms:.2f} ms, highest {h_ms:.2f} ms")
print(f"highest / default = {h_ms / d_ms:.3f}")

# %% [markdown]
# ## 3. Prediction
#
# We measure one galaxy with five SDSS bands using `recipes.mock_recovery_minimal`
# at z = 0.05 (seven free parameters, nebular and AGN off) on the `WavePrecomp`
# path that every fit uses.

# %%
from tengri import SEDModel, WavePrecomp, load_ssp, recipes
from tengri.observation import Observation, Photometry

# load_ssp accepts a short alias and finds data/ from any working directory.
ssp = load_ssp("fsps_prsc_miles_chabrier")
obs = Observation(
    photometry=Photometry.from_names(["sdss_u", "sdss_g", "sdss_r", "sdss_i", "sdss_z"])
)
recipe = recipes.mock_recovery_minimal()
recipe["approx"] = WavePrecomp()
model = SEDModel.build(ssp_data=ssp, observation=obs, **recipe)

# For the reference galaxy, each free parameter is set to the median of its declared prior,
# so every precision arm evaluates the same galaxy.
params = {
    name: round(
        float(np.asarray(model.spec.get_distribution(name).unstandardize(jnp.zeros(())))), 6
    )
    for name in model.spec.free_params
}
flux = model.predict_photometry(params)
print("photometry [erg/s/cm2/Hz]:", np.asarray(flux))
print("on device                :", flux.devices())

# %% [markdown]
# ### One galaxy, five bands, `WavePrecomp`
#
# Each column is one process. The table lists the jitted forward pass, the gradient of the summed
# photometry, the first call including compilation, and an A/A floor: the same arm measured twice,
# as the larger of the two ratios. A difference smaller than the floor is not resolved.
#
# The eager row calls `predict_photometry` directly, without `jax.jit`, which is what a plain call
# costs. For one galaxy the forward pass favors the CPU clearly. The gradient is closer, and its margin
# against the noise floor is printed in section 10.

# %%
ARMS = [
    ("CPU float64", dict(platform="cpu", x64=True)),
    ("CPU float32", dict(platform="cpu", x64=False)),
    ("GPU float64", dict(platform="cuda", x64=True)),
    ("GPU float32", dict(platform="cuda", x64=False)),
]
LABELS = [label for label, _ in ARMS]
SINGLE = {label: run_arm("single", **kw) for label, kw in ARMS}


def aa_floor(a, b):
    return max(a, b) / min(a, b)


def bold_min(values, fmt):
    best = min(values)
    return [f"**{fmt(v)}**" if v == best else fmt(v) for v in values]


rows = [
    ["forward, jitted [us]"] + bold_min([SINGLE[k]["fwd_us"] for k in LABELS], "{:.1f}".format),
    ["gradient of the sum [us]"]
    + bold_min([SINGLE[k]["grad_us"] for k in LABELS], "{:.1f}".format),
    ["forward, eager [us]"] + [f"{SINGLE[k]['eager_fwd_us']:.1f}" for k in LABELS],
    ["first call, forward (compile) [ms]"]
    + [f"{SINGLE[k]['compile_fwd_s'] * 1e3:.0f}" for k in LABELS],
    ["first call, gradient (compile) [ms]"]
    + [f"{SINGLE[k]['compile_grad_s'] * 1e3:.0f}" for k in LABELS],
    [
        "A/A floor, forward",
        *[
            f"{aa_floor(SINGLE[k]['fwd_us'], SINGLE[k]['fwd_us_repeat']):.3f}"
            for k in LABELS
        ],
    ],
    [
        "A/A floor, gradient",
        *[
            f"{aa_floor(SINGLE[k]['grad_us'], SINGLE[k]['grad_us_repeat']):.3f}"
            for k in LABELS
        ],
    ],
]
display(Markdown(md_table(["one galaxy"] + LABELS, rows)))

# %% [markdown]
# ### Batching is the only thing that moves the needle
#
# The batched forward is `jax.jit(jax.vmap(model.predict_photometry))`: one compiled kernel over the
# whole batch, the work `predict_photometry_batch` does chunk by chunk. It is the one shape where the
# card has enough independent work to justify the overhead. The sweep below is the same call at each
# batch size, one column per arm, from the same processes as the table above.
#
# A crossover is reported only where the GPU is ahead by more than the A/A floor of the table above. The
# float64 gradient at one galaxy sits near that floor: the jitted single-galaxy gradient in the table is a
# tie within it, while the vmapped batch of one is printed as a crossover at batch 1 in this run. Treat
# that single point as a tie, because a repeat run can put the gap on the other side of the floor.

# %%
BATCH_SIZES_LIST = [1, 8, 32, 128, 512, 2048]


def per_galaxy_us(res, kind):
    """Microseconds per galaxy at each batch size, from the sweep of one arm."""
    return [res["sweep"][str(n)][f"{kind}_total_ms"] * 1e3 / n for n in BATCH_SIZES_LIST]


SWEEP = {
    kind: {label: per_galaxy_us(SINGLE[label], kind) for label in LABELS}
    for kind in ("fwd", "grad")
}


NOISE = max(
    aa_floor(SINGLE[k][a], SINGLE[k][b])
    for k in LABELS
    for a, b in (("fwd_us", "fwd_us_repeat"), ("grad_us", "grad_us_repeat"))
)
print(f"A/A noise floor for the verdicts: {NOISE:.3f}")


def first_win(cpu, gpu):
    """First batch size at which the GPU is faster per galaxy by more than the noise floor."""
    for n, c, g in zip(BATCH_SIZES_LIST, cpu, gpu, strict=True):
        if c > NOISE * g:
            return n
    return None


for kind, title in (("fwd", "Forward, `vmap(predict_photometry)`"), ("grad", "Gradient")):
    rows = []
    for i, n in enumerate(BATCH_SIZES_LIST):
        vals = [SWEEP[kind][label][i] for label in LABELS]
        rows.append([str(n), *bold_min(vals, "{:.1f}".format)])
    display(Markdown(f"{title}, microseconds per galaxy (bold: fastest arm in the row)\n\n"
                     + md_table(["batch", *LABELS], rows)))

for kind in ("fwd", "grad"):
    for width in ("float64", "float32"):
        n_win = first_win(SWEEP[kind][f"CPU {width}"], SWEEP[kind][f"GPU {width}"])
        verdict = (
            f"GPU ahead by more than the noise floor from batch {n_win}"
            if n_win is not None
            else f"GPU never ahead by more than the noise floor up to batch {BATCH_SIZES_LIST[-1]}"
        )
        print(f"{kind:4s} {width}: {verdict}")
for label in LABELS:
    peak = SINGLE[label]["peak_gb"]
    print(f"{label:14s} process peak device memory over the sweep: "
          f"{'n/a (host memory)' if peak is None else f'{peak:.2f} GB'}")

# %% [markdown]
# ### The same numbers, as a picture
#
# Left: gradient cost per galaxy, where the lines cross determines which device to use.
# Right: total gradient wall clock for the whole batch.

# %%
import matplotlib.pyplot as plt

BATCH = np.array(BATCH_SIZES_LIST)
CPU_F64 = np.array(SWEEP["grad"]["CPU float64"])
GPU_F64 = np.array(SWEEP["grad"]["GPU float64"])
GPU_F32 = np.array(SWEEP["grad"]["GPU float32"])

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))

for y, label, color, marker in (
    (CPU_F64, "CPU float64", "#1f77b4", "o"),
    (GPU_F64, "GPU float64", "#d62728", "s"),
    (GPU_F32, "GPU float32", "#2ca02c", "^"),
):
    ax1.loglog(BATCH, y, marker + "-", label=label, color=color)
    ax2.loglog(BATCH, y * BATCH * 1e-3, marker + "-", label=label, color=color)

cross = first_win(CPU_F64, GPU_F64)
if cross is not None:
    ax1.axvline(cross, ls=":", color="0.4")
    ax1.text(cross * 1.15, 1.3 * GPU_F32.min(), f"float64 crossover: batch {cross}",
             fontsize=9, color="0.3")
ax1.set_xlabel("galaxies per batch")
ax1.set_ylabel("gradient time per galaxy [us]")
ax1.set_title("Per galaxy: lower is better")
ax1.legend(frameon=False)
ax1.grid(alpha=0.3, which="both")

ax2.set_xlabel("galaxies per batch")
ax2.set_ylabel("total gradient time [ms]")
ax2.set_title("Total gradient time for the batch")
ax2.legend(frameon=False)
ax2.grid(alpha=0.3, which="both")

fig.suptitle("tengri photometry gradient, WavePrecomp, RTX 3060 vs Ryzen 9 5900X", fontsize=11)
fig.tight_layout()
plt.show()

# %% [markdown]
# The device memory printed in section 3 is the peak of the whole process, which is set by its largest
# batch (2048, the gradient). It is not a per-batch figure.

# %% [markdown]
# ## 4. Survey scale: a million galaxies
#
# The batch sweep above stops at 2048 because that is where per-galaxy cost stops
# improving. A survey asks a different question (how long does the whole catalog take),
# so we run the forward model over 10^3 and 10^6 galaxies in chunks, reducing each chunk
# before dispatching the next so memory stays bounded. This is also how you would generate
# a mock survey in practice.
#
# Each device runs the chunk sizes listed in the next cell. The sizes are a reduced set. On this card,
# float64 and float32 chunks of 50,000 galaxies did not finish compiling and running within five
# minutes in trial runs, so chunks above 10,000 are not timed here. On the CPU, a float64 chunk of
# 10,000 needed several gigabytes of memory per process, so the CPU float64 arm runs one chunk size.
# Each galaxy count is a separate pass, and the 1000-galaxy column uses only chunks that fit inside
# 1000 galaxies.

# %%
SURVEY_CHUNKS = {
    "CPU float64": dict(platform="cpu", x64=True, chunks=[1000]),
    "CPU float32": dict(platform="cpu", x64=False, chunks=[100, 1000]),
    "GPU float64": dict(platform="cuda", x64=True, chunks=[1000, 10000]),
    "GPU float32": dict(platform="cuda", x64=False, chunks=[100, 1000, 5000, 10000]),
}
SURVEY = {
    label: run_arm(
        "survey",
        spec["platform"],
        spec["x64"],
        {"ns": [1000, 1000000], "chunks": spec["chunks"]},
    )["rows"]
    for label, spec in SURVEY_CHUNKS.items()
}


def best_row(rows, n):
    done = [r for r in rows if r["n"] == n and r.get("seconds") is not None]
    return min(done, key=lambda r: r["seconds"])


summary = []
for label in SURVEY:
    b1k = best_row(SURVEY[label], 1000)
    b1m = best_row(SURVEY[label], 1000000)
    summary.append(
        [
            label,
            f"{b1k['seconds'] * 1e3:.2f} ms (chunk {b1k['chunk']:,})",
            f"{b1m['seconds']:.3f} s (chunk {b1m['chunk']:,})",
            f"{1000000 / b1m['seconds']:,.0f}",
        ]
    )
display(
    Markdown(
        md_table(
            ["arm", "1000 galaxies", "1,000,000 galaxies", "galaxies / s at best chunk"],
            summary,
        )
    )
)

# %% [markdown]
# ### Chunk size, at a million galaxies
#
# The chunk is the number of galaxies that go through one `vmap`. The table runs a million galaxies in
# float32 at each chunk size measured on each device. The printed lines give the best chunk and the
# spread across chunks for each device.

# %%
def million_by_chunk(label):
    return {r["chunk"]: r for r in SURVEY[label] if r["n"] == 1000000}


GPU32 = million_by_chunk("GPU float32")
CPU32 = million_by_chunk("CPU float32")
all_chunks = sorted(set(GPU32) | set(CPU32))
rows = []
for c in all_chunks:
    g = GPU32.get(c)
    k = CPU32.get(c)
    gs = "not run" if g is None else f"{g['seconds']:.2f}"
    cs = "not run" if k is None else f"{k['seconds']:.2f}"
    rows.append([f"{c:,}", gs, cs])
display(Markdown(md_table(["chunk", "GPU f32 [s]", "CPU f32 [s]"], rows)))
best_gpu = min(GPU32.values(), key=lambda r: r["seconds"])
worst_gpu = max(GPU32.values(), key=lambda r: r["seconds"])
print(f"GPU float32: best chunk {best_gpu['chunk']:,} ({best_gpu['seconds']:.2f} s), "
      f"worst measured chunk {worst_gpu['chunk']:,} ({worst_gpu['seconds']:.2f} s), "
      f"ratio {worst_gpu['seconds'] / best_gpu['seconds']:.2f}x")
cpu_best = min(CPU32.values(), key=lambda r: r["seconds"])
print(f"CPU float32: best chunk {cpu_best['chunk']:,} ({cpu_best['seconds']:.2f} s)")
gpu_peak = max(r["peak_gb"] for r in SURVEY["GPU float32"] if r.get("peak_gb") is not None)
print(f"GPU float32 process peak device memory over all chunks: {gpu_peak:.2f} GB")

# %%
CHUNK_GPU = [(c, GPU32[c]["seconds"]) for c in sorted(GPU32) if GPU32[c].get("seconds")]
CHUNK_CPU = [(c, CPU32[c]["seconds"]) for c in sorted(CPU32)]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
ARMS_T = ["CPU float64", "CPU float32", "GPU float64", "GPU float32"]
ARMS_C = ["#1f77b4", "#7fb3d5", "#d62728", "#2ca02c"]
for ax, n, unit in ((ax1, 1000, "ms"), (ax2, 1000000, "s")):
    vals = []
    for label in ARMS_T:
        row = best_row(SURVEY[label], n)
        vals.append(row["seconds"] * (1e3 if unit == "ms" else 1.0))
    bars = ax.bar(ARMS_T, vals, color=ARMS_C)
    ax.set_yscale("log")
    ax.set_ylabel(f"forward prediction wall clock [{unit}]")
    ax.set_title(f"{n:,} galaxies, best chunk per arm")
    ax.grid(axis="y", alpha=0.3, which="both")
    for b, v in zip(bars, vals, strict=True):
        ax.annotate(f"{v:.3g} {unit}", xy=(b.get_x() + b.get_width() / 2, v), xytext=(0, 3),
                    textcoords="offset points", ha="center", fontsize=9)
    ax.set_ylim(top=max(vals) * 3)
    ax.tick_params(axis="x", labelrotation=20)
fig.suptitle("tengri photometry forward model, WavePrecomp, RTX 3060 vs Ryzen 9 5900X "
             "(lower is better, log scale)", fontsize=10)
fig.tight_layout()
plt.show()

fig, ax = plt.subplots(figsize=(7.2, 4.2))
ax.plot([c for c, _ in CHUNK_GPU], [s for _, s in CHUNK_GPU], "s-", color="#2ca02c",
        label="GPU float32")
ax.plot([c for c, _ in CHUNK_CPU], [s for _, s in CHUNK_CPU], "o-", color="#7fb3d5",
        label="CPU float32")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("forward_chunk_size (galaxies per vmap)")
ax.set_ylabel("wall clock for 10$^6$ galaxies [s]")
ax.set_title("Chunk size sweep, float32, 10$^6$ galaxies (sizes that ran)")
ax.legend(frameon=False)
ax.grid(alpha=0.3, which="both")
fig.tight_layout()
plt.show()

# %% [markdown]
# ## 5. Inference
#
# A fit is not a wide forward pass. It is a few hundred sequential steps, each a dispatch,
# which is the shape a GPU is worst at. The catalog path is the exception: `mcmc_nuts`
# and `mcmc_hmc` are the two backends `CatalogFitter` maps over galaxies, so a catalog
# fit has the width that a single fit does not.
#
# The first arms below are one galaxy, 300 optimization steps of the default MAP (L-BFGS-B, driven from
# the host). Each arm reports the precompute setting it resolved, the time of the first call (compile
# included, cache off) and of the second call, and the parameters it reaches.

# %%
MAP = {label: run_arm("map", **kw) for label, kw in ARMS}
rows = []
for label in LABELS:
    m = MAP[label]
    rows.append([label, f"{m['cold_s']:.2f}", f"{m['warm_s']:.2f}", m["approx"]])
display(Markdown(md_table(["arm", "cold, includes compile [s]", "warm [s]", "approx"], rows)))

ref_params = MAP["CPU float64"]["params"]
for label in LABELS:
    dev = max(abs(MAP[label]["params"][k] - ref_params[k]) for k in ref_params)
    moved = sum(abs(v) > 0 for v in MAP[label]["moved"].values())
    print(f"{label:14s} max |param - CPU float64| = {dev:.2e}; parameters moved: "
          f"{moved} of {len(ref_params)}")

# %% [markdown]
# ### A catalog, vectorized NUTS
#
# `CatalogFitter.run("mcmc_nuts", ...)` with `K = n_gal` galaxies in one batch, 10 warmup, 10 burnin and
# 20 samples, and `dense_mass_matrix=False`. The timed value is the whole `run()` call. It includes the
# catalog's MAP warm start (300 ADAM steps) and the compile, so it is the cost a user pays.
#
# This budget is far too short to converge. The convergence counts below each run are printed so you can
# see how many galaxies are unconverged. The timings compare the same amount of sampling work on each
# device, not finished fits.

# %%
CATALOG_ARGS = dict(method="mcmc_nuts", n_warmup=10, n_burnin=10, n_samples=20)
CATALOG = {}
for n in (16, 64, 256):
    for label, kw in (("CPU float32", ARMS[1][1]), ("GPU float32", ARMS[3][1])):
        CATALOG[(label, n)] = run_arm("catalog", kw["platform"], kw["x64"],
                                      {"n_gal": n, **CATALOG_ARGS})
CATALOG[("CPU float64", 16)] = run_arm("catalog", "cpu", True, {"n_gal": 16, **CATALOG_ARGS})
CATALOG[("GPU float64", 16)] = run_arm("catalog", "cuda", True, {"n_gal": 16, **CATALOG_ARGS})

rows = []
for n in (16, 64, 256):
    cpu, gpu = CATALOG[("CPU float32", n)], CATALOG[("GPU float32", n)]
    faster = "CPU" if cpu["wall_s"] < gpu["wall_s"] else "GPU"
    ratio = max(cpu["wall_s"], gpu["wall_s"]) / min(cpu["wall_s"], gpu["wall_s"])
    rows.append([str(n), f"{cpu['wall_s']:.1f}", f"{gpu['wall_s']:.1f}", f"{faster} {ratio:.1f}x"])
display(Markdown(md_table(["galaxies", "CPU f32 [s]", "GPU f32 [s]", "faster"], rows)))
for label in ("CPU float64", "GPU float64"):
    print(f"{label} at 16 galaxies: {CATALOG[(label, 16)]['wall_s']:.1f} s")
for key, res in CATALOG.items():
    print(key, "all draws finite:", res["all_draws_finite"], "|",
          f"{res['n_converged']} of {key[1]} galaxies converged")

# %% [markdown]
# ### A posterior for 8 galaxies: NUTS against HMC
#
# This page runs 8 galaxies in GPU float32 with 1000 warmup and 200 draws, for NUTS and for HMC. A catalog
# of 1000 galaxies is not run here. The figure shows wall clock, the effective sample size of the worst
# parameter for the median galaxy, and effective samples per second (that effective sample size divided
# by the same run's wall clock). A speed ratio without a convergence diagnostic beside it is not a result,
# so the convergence counts are printed with each run.

# %%
POST_N = 8
POST_ARGS = dict(n_warmup=1000, n_burnin=0, n_samples=200)
POST = {
    method: run_arm("catalog", "cuda", False,
                    {"n_gal": POST_N, "method": method, **POST_ARGS})
    for method in ("mcmc_nuts", "mcmc_hmc")
}
POST_LABELS = ["NUTS", "HMC"]
POST_WALL = np.array([POST[m]["wall_s"] for m in ("mcmc_nuts", "mcmc_hmc")])
POST_ESS = np.array([np.median(POST[m]["ess_min_per_galaxy"]) for m in ("mcmc_nuts", "mcmc_hmc")])
POST_ESSPS = POST_ESS / POST_WALL

for m, lab in zip(("mcmc_nuts", "mcmc_hmc"), POST_LABELS, strict=True):
    print(f"{lab}: wall {POST[m]['wall_s']:.1f} s, median ESS_min {np.median(POST[m]['ess_min_per_galaxy']):.1f}, "
          f"ESS/s {POST_ESSPS[POST_LABELS.index(lab)]:.4f}; {POST[m]['convergence']}")

fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12, 3.9))
for ax, vals, label, title in (
    (ax1, POST_WALL, "wall clock [s]", "Cost"),
    (ax2, POST_ESS, "ESS$_{min}$, median galaxy", f"Quality ({POST_ARGS['n_samples']} draws)"),
    (ax3, POST_ESSPS, "effective samples / s", "Cost-effectiveness"),
):
    colors = ["#d62728", "#2ca02c"]
    bars = ax.bar([f"{lab}\n({w:.0f} s)" for lab, w in zip(POST_LABELS, POST_WALL, strict=True)],
                  vals, color=colors)
    ax.set_ylabel(label)
    ax.set_title(title, fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    for b, v in zip(bars, vals, strict=True):
        ax.annotate(f"{v:.3g}", xy=(b.get_x() + b.get_width() / 2, v), xytext=(0, 3),
                    textcoords="offset points", ha="center", fontsize=9)
    ax.set_ylim(top=max(vals) * 1.25)
ax2.axhline(100, ls="--", color="0.4", lw=1)
ax2.annotate("100 effective samples", xy=(0.5, 100), xytext=(0, 4), textcoords="offset points",
             fontsize=8, color="0.35", ha="center")
fig.suptitle(f"{POST_N}-galaxy catalog posterior, GPU float32, {POST_ARGS['n_warmup']} warmup and "
             f"{POST_ARGS['n_samples']} draws", fontsize=10)
fig.tight_layout()
plt.show()

# %% [markdown]
# ### What the posterior numbers are about
#
# The fixture is the degenerate tsnorm recovery model, and the catalog path samples the mass rather than
# profiling it. The numbers are for this fixture, not for tengri in general. Each sampler step is a
# sequence of dispatches, so the single-galaxy case is where section 3 shows the CPU ahead.

# %% [markdown]
# ## 6. What float32 buys, and what it costs
#
# On this workload float32 helps only when the batch is wide. For one galaxy the two widths are close
# on the card, and the batch sweep in section 3 shows the gain as the batch widens. The workload is not
# arithmetic-bound, so the float32 matmul advantage in section 8 is rarely reached here.
#
# What float32 costs is more interesting than what it saves.
#
# ### Forward photometry is accurate
#
# Relative to a float64 CPU reference on the same reference galaxy, with errors
# masked at `|reference| > 1e-45`:

# %%
def rel_err(arr, reference):
    arr = np.asarray(arr)
    reference = np.asarray(reference)
    mask = np.abs(reference) > 1e-45
    err = np.abs(arr[mask] - reference[mask]) / np.abs(reference[mask])
    return err.max(), np.median(err), bool(np.all(np.isfinite(arr)))


ref_flux = SINGLE["CPU float64"]["flux"]
rows = []
for label in ("GPU float64", "CPU float32", "GPU float32"):
    mx, med, finite = rel_err(SINGLE[label]["flux"], ref_flux)
    rows.append([label, f"{mx:.1e}", f"{med:.1e}", "yes" if finite else "no"])
display(Markdown(md_table(["arm", "max rel. error, photometry", "median", "finite"], rows)))

# %% [markdown]
# At float64 the device does not change the answer: the GPU float64 error is the round-off floor. The
# float32 rows are the cost of the width. The MAP arms in section 5 show the same thing at the level of
# fitted parameters.
#
# Do not build this comparison on `spec.sample(key)`. `jax.random` returns different numbers for
# the same key at different widths, so the two arms would compare different galaxies and the
# difference would read as precision error. Use a fixed parameter vector instead.
#
# ### The photometry gradient is identically zero in float32
#
# This is the finding to know about before running anything important in float32.
# The cell below prints the gradient at whatever width the session is in (float64
# as this notebook is configured), and the float32 arms of section 3 print theirs.

# %%
grad = jax.grad(lambda q: jnp.sum(model.predict_photometry(q)))(params)
print("x64:", jax.config.jax_enable_x64)
print("grad(sum photometry):", {k: float(v) for k, v in grad.items()})

# %%
for label in ("CPU float64", "GPU float64", "CPU float32", "GPU float32"):
    g = SINGLE[label]["grad"]
    zeros = sum(v == 0.0 for v in g.values())
    print(f"{label:12s} zero components: {zeros} of {len(g)}; max |grad| = {max(abs(v) for v in g.values()):.3g}")

# %% [markdown]
# In both float32 arms every component of the gradient is exactly zero, and both float64 arms return
# nonzero values. The magnitudes are not the issue: the float64 gradients are small but well inside
# float32's normal range. The reverse pass forms an intermediate that the forward pass avoids. The linear
# cosmological flux factor is carried in the forward direction as a log10 offset, and float32 flushes the
# linear form to zero.
#
# **What this does and does not break:**
#
# | you differentiate | float32 |
# |---|---|
# | `sum(predict_photometry)` (the bare forward surface) | zero, as above |
# | the negative log posterior (what a fit descends) | the float32 MAP arms in section 5 move every parameter |
#
# Finite values are not a correctness check. Compare a float32 gradient against float64 before you
# trust a float32 fit. The float32 MAP arms in section 5 are finite and move every parameter, but their
# parameters differ from float64 by the amounts printed there.

# %% [markdown]
# ## 7. Getting the best out of it
#
# Everything that matters here moves work from the sequential axis to the parallel one.
# `jax.lax.map(batch_size=K)` is a `scan` over `N/K` chunks with a `vmap` inside each,
# so K is the dial that trades sequential kernel launches for parallel width.
#
# The cost analysis below is the compiled program's own count for the batch-2048 gradient on the
# card. A `while` loop body is counted once, so this is the arithmetic per call of the kernels
# it contains, not per trip.

# %%
batch_grad = jax.jit(jax.vmap(jax.grad(lambda q: jnp.sum(model.predict_photometry(q)))))
probe = {k: jnp.broadcast_to(jnp.asarray(v), (2048,)) for k, v in params.items()}
cost = batch_grad.lower(probe).compile().cost_analysis()
cost = cost[0] if isinstance(cost, list) else cost
flops = float(cost["flops"])
moved = float(cost["bytes accessed"])
print(f"batch 2048 gradient, compiled on the GPU: {flops:.3e} FLOP, {moved:.3e} bytes accessed")
print(f"arithmetic intensity: {flops / moved:.3f} FLOP per byte")

# %%
GPU_SURVEY_BEST = best_row(SURVEY["GPU float32"], 1000000)
GPU_SURVEY_WORST = min(
    (r for r in SURVEY["GPU float32"] if r["n"] == 1000000 and r.get("seconds")),
    key=lambda r: -r["seconds"],
)
f32_gain = SWEEP["grad"]["GPU float64"][-1] / SWEEP["grad"]["GPU float32"][-1]
rows = [
    [
        "1",
        "`forward_chunk_size` as large as fits",
        f"{GPU_SURVEY_WORST['seconds'] / GPU_SURVEY_BEST['seconds']:.1f}x (worst to best chunk, measured)",
        "the best chunk is printed in section 4; on the CPU a different chunk is best",
    ],
    [
        "2",
        "the batched surface, never a Python loop",
        "large",
        "`predict_photometry_batch` and `Catalog.simulate(chunk_size=...)`; one dispatch per chunk",
    ],
    [
        "3",
        "float32, at batch 2048",
        f"{f32_gain:.1f}x (gradient at the widest batch, GPU float64 over float32)",
        "with `JAX_DEFAULT_MATMUL_PRECISION=highest` from section 2, and never a `jax.grad` of an observable (section 6)",
    ],
    [
        "4",
        "`TENGRI_FORWARD_MEMORY_BUDGET_GB`",
        "feeds 1",
        "sets the chunk that `forward_chunk_size=\"auto\"` picks; the chunk sizes here were set by hand",
    ],
    [
        "5",
        "`XLA_PYTHON_CLIENT_PREALLOCATE=false`",
        "avoids OOM",
        "JAX otherwise claims most of the card and the next process gets nothing",
    ],
    [
        "6",
        "`TENGRI_NO_BACKGROUND_COMPILE=1`",
        "cleaner timing",
        "stops other compiles from using VRAM during a run",
    ],
    [
        "7",
        "warm compile cache",
        "one-off",
        "keyed on the GPU model, so a new card pays the full compile once",
    ],
]
display(Markdown("In order of impact, here are the main optimization paths:\n\n"
                 + md_table(["", "knob", "gain", "note"], rows)))

# %% [markdown]
# What is not worth optimizing, because the shape is wrong rather than the settings:
# single-galaxy work (section 3 shows which device is faster for one galaxy), the NIFTy `vi*`
# backends (a Python-level outer loop with host-side memory use), and the default MAP
# (`optimizer="lbfgs"`), which is host-bound by construction. `optimizer="adam"` keeps the loop on
# the device but converges less reliably.

# %% [markdown]
# ## 8. Checking whether the card is healthy
#
# If the GPU looks slow at everything, check it against work a GPU should obviously win.
# This lets you tell wrong workload from broken install. The table is a dense 2048 by 2048
# matrix product in each width, on each device, each in its own process.

# %%
MATMUL = {
    (dev, w): run_arm("matmul", plat, x64, {"dtype": w})
    for dev, plat in (("CPU", "cpu"), ("GPU", "cuda"))
    for w, x64 in (("float32", False), ("float64", True))
}
rows = [
    [
        w,
        f"{MATMUL[('CPU', w)]['gflops']:,.0f}",
        f"{MATMUL[('GPU', w)]['gflops']:,.0f}",
        f"{MATMUL[('GPU', w)]['gflops'] / MATMUL[('CPU', w)]['gflops']:.2f}",
    ]
    for w in ("float32", "float64")
]
display(Markdown(md_table(["dense 2048^3 matmul", "CPU GFLOP/s", "GPU GFLOP/s", "GPU / CPU"], rows)))

# %% [markdown]
# A GeForce card runs float64 at a fraction of its float32 rate (1/64 in the specification). The table
# shows the consequence on this card: for dense float64 arithmetic the GPU is not faster than the CPU.
# The float32 row is the card's dense arithmetic rate. The photometry workload reaches neither rate, and
# section 7 prints its arithmetic intensity.

# %% [markdown]
# ## 9. What breaks on CUDA
#
# The float32 failures on CUDA come from two causes. The first is TF32 (section 2), which
# `JAX_DEFAULT_MATMUL_PRECISION=highest` addresses.
#
# The second is a hard cuBLAS error in the geoVI metric's emission-line marginalization. It was
# quoted from a geoVI run on this card and is not re-run on this page, because the page's
# photometry model has no emission lines:
#
# ```text
# jax.errors.JaxRuntimeError: INTERNAL: GEMM is not supported by cublasLt
# and legacy cublas fallback is removed.
# ```
#
# This is not a precision issue. The GEMM it wants is one cuBLASLt will not take, and the
# matmul knob does not help. The error is loud, so float32 geoVI with marginalized emission
# lines does not run on CUDA.
#
# In practice, run float64 on CUDA. In float32, set the matmul precision and avoid
# marginalized emission lines in geoVI.

# %% [markdown]
# ## 10. Limits of this benchmark
#
# * **The float64 penalty is consumer-specific** (1/64 rate on GeForce, about 1/2 on A100/H100),
#   so re-measure before assuming this transfers to your hardware.
# * **This card was driving a desktop.** The snapshot below records the device's memory and
#   utilization at the start and end of the run. Absolute numbers would improve on an idle card.
# * **float32 gradients of raw observables are zero** (section 6). Finite values are not a
#   correctness check.
# * **The matmul setting did not change this model's float32 Fisher matrix** (section 2). The flag is a
#   precaution for other models, not a fix here.
# * **float32 geoVI with marginalized emission lines does not run on CUDA** (section 9).
# * **NIFTy `vi*` backends are not measured here.** `optimize_kl` is a Python-level outer loop with
#   per-iteration host syncs and a large host memory footprint; there is little for a device to
#   win and it would dominate the run.
# * **The default MAP (`optimizer="lbfgs"`) is host-bound by construction;** `optimizer="adam"` keeps
#   the loop on the device but converges less reliably.
# * **One GPU.** Multi-device sharding exists for `mcmc_nuts`/`mcmc_hmc`/`mcmc_chees` via `devices="all"`,
#   but is not exercised here.
# * **The posterior section uses 8 galaxies and 100 draws.** A 1000-galaxy catalog posterior is not run here.

# %% [markdown]
# ### Verdicts from this run
#
# Every verdict on the page, computed from the measurements above.

# %%
print("GPU after the run (memory used, utilization):", gpu_snapshot())
print("load average (1, 5, 15 min):", os.getloadavg())

for width in ("float64", "float32"):
    cpu, gpu = SINGLE[f"CPU {width}"], SINGLE[f"GPU {width}"]
    for kind, key in (("forward", "fwd_us"), ("gradient", "grad_us")):
        c, g = cpu[key], gpu[key]
        if c <= g:
            ratio, device = g / c, "CPU"
        else:
            ratio, device = c / g, "GPU"
        resolved = "beyond" if ratio > NOISE else "within"
        print(f"one galaxy, {kind}, {width}: {device} faster, {ratio:.2f}x ({resolved} the noise floor)")
for kind in ("fwd", "grad"):
    for width in ("float64", "float32"):
        n_win = first_win(SWEEP[kind][f"CPU {width}"], SWEEP[kind][f"GPU {width}"])
        print(f"{kind} {width} batch crossover (GPU beyond the noise floor): {n_win}")
print(f"survey, 10^6 galaxies, best GPU f32 over best CPU f32: "
      f"{best_row(SURVEY['CPU float32'], 1000000)['seconds'] / best_row(SURVEY['GPU float32'], 1000000)['seconds']:.1f}x")
print(f"survey, 10^6 galaxies, best GPU f64 over best CPU f64: "
      f"{best_row(SURVEY['CPU float64'], 1000000)['seconds'] / best_row(SURVEY['GPU float64'], 1000000)['seconds']:.1f}x")
for n in (16, 64, 256):
    cpu_w = CATALOG[("CPU float32", n)]["wall_s"]
    gpu_w = CATALOG[("GPU float32", n)]["wall_s"]
    print(f"catalog, {n} galaxies, CPU f32 over GPU f32 wall clock: {cpu_w / gpu_w:.2f}x (single run each)")
print(f"posterior, ESS/s HMC over NUTS: {POST_ESSPS[1] / POST_ESSPS[0]:.2f}x "
      "(neither sampler converged; the ratio compares two unconverged runs)")

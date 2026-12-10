"""2-D Gaussian through the flat driver (run_sampler), as hmc_is' chain half. No population fit."""

import sys

import jax
import jax.numpy as jnp
import numpy as np

import tengri.inference.sampling.families as fam
from tengri.inference.sampling.driver import run_sampler
from tengri.inference.sampling.target import FlatTarget, LatentLayout
from tests.contract.test_sampler_sweep import _ess
from tests.contract.test_sampler_sweep_correlated import _ld

seen = {}
_orig = fam.run_chain_family


def _spy(*a, **k):
    draws, params = _orig(*a, **k)
    seen["p"] = params
    return draws, params


fam.run_chain_family = _spy
import tengri.inference.sampling.samplers as smp

if hasattr(smp, "run_chain_family"):
    smp.run_chain_family = _spy


def run(seed, metric, init=0.0):
    t = FlatTarget(
        logdensity=_ld,
        layout=LatentLayout.vector(2),
        init=jnp.full(2, init),
        item_args={"y": jnp.zeros(1)},
    )
    r = run_sampler(
        "hmc_is",
        t,
        key=jax.random.PRNGKey(seed),
        metric=metric,
        n_warmup=400,
        n_burnin=100,
        n_samples=4000,
        n_leapfrog=10,
        is_n_draws=100,
        health_warnings=False,
    )
    d = np.asarray(r.draws)
    eps, imm = seen["p"]
    return float(_ess(d).min() / d.shape[1]), float(eps), np.asarray(imm)


def line(tag, seed, init=0.0):
    a, ea, _ = run(seed, "diag", init)
    b, eb, m = run(seed, "dense", init)
    ok = b / a >= 1.4 or b >= 0.5
    print(
        f"{tag} seed={seed} init={init:g} ess_diag={a:.4f} eps_diag={ea:.4f} ess_dense={b:.4f} "
        f"eps_dense={eb:.10f} imm={m.ravel().round(4).tolist()} gain={b / a:.3f} ok={ok}",
        flush=True,
    )
    return a, b, ok


print(jax.__version__)
for init in (0.0, 1e-15, -1e-15, 1e-14, 1e-13, 1e-12):
    line("PERT", 5, init)
res = [line("SEED", s) for s in range(int(sys.argv[1]))]
d = np.array([r[1] for r in res])
print("dense ess quantiles", np.quantile(d, [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1]).round(3))
print("fail", sum(not r[2] for r in res), "/", len(res))

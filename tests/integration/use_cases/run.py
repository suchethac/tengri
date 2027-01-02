# SPDX-License-Identifier: BSD-3-Clause
"""Use-case verification: each row recovers its truth, judged by a fit test and a posterior test.

Run from the repository root::

    python -m tests.integration.use_cases.run [--case NAME ...] [--json PATH]

Every row runs in its own child process with an empty JAX compilation cache. The parent reads the
child's CPU seconds from ``os.wait4`` and its peak RSS from the child's payload. :func:`check_fit`
and :func:`check_posterior` are the only places bars are compared.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.stats import chi2 as chi2_dist

from tests.integration.use_cases.cases import CASES, FREE, UseCase

REPO = Path(__file__).resolve().parents[3]
PULL_PERCENTILES = (16, 50, 84)
PULL_BAR = 4.0
INERT_BAR = 1e-3
CHI2_QUANTILE = 0.999
KILL_WAIT_S = 60
KILL_CODES = (-9, 137)
TAIL_LINES = 20
IMPORTANCE_DRAWS = 8000
IMPORTANCE_KEYS = 3
RHAT_BAR = 1.01
ESS_BAR = 400
IMPORTANCE_ESS_BAR = 400
MAX_DIVERGENCE_FRACTION = 0.01
EDGE_WIDTH = 0.05
CHILD_ENV_KEYS = (
    "PATH", "HOME", "USER", "LANG", "TMPDIR", "TENGRI_DATA_DIR",
    "JAX_PLATFORMS", "XLA_FLAGS", "CUDA_VISIBLE_DEVICES",
)  # fmt: skip


def case_named(name: str) -> UseCase:
    return next(case for case in CASES if case.name == name)


def _sentinels(value):
    from tengri.parameters.sentinels import FREE as sentinel

    if isinstance(value, dict):
        return {k: _sentinels(v) for k, v in value.items()}
    return sentinel if value == FREE else value


def _child(name: str, seeds: tuple[int, ...], truth_shift: float) -> dict:
    """Build the model once, fit every seed on it, and return the JSON payload."""
    import jax

    import tengri

    case = case_named(name)
    sed, forward, _ = _model(case, _load_ssp(case))
    runs = [
        _seed(case, sed, forward, seed, truth_shift, probe=i == 0) for i, seed in enumerate(seeds)
    ]
    return {
        "jax_version": jax.__version__,
        "tengri_file": tengri.__file__,
        "peak_rss_gb": _self_peak_rss_gb(),
        **runs[0][1],
        "seeds": [record for record, _ in runs],
    }


def _load_ssp(case: UseCase):
    import tengri

    if case.ssp is None:
        return tengri.load_ssp_data(tengri.download_ssp("mist_c3k_hr_chabrier_wNE"))
    return tengri.load_ssp(case.ssp)


def _notebook_common() -> dict:
    from tengri import DEFAULT, FREE as SENTINEL, Fixed, Uniform, builders

    return dict(
        sfh=builders.sfh.tsnorm(
            all_params=Fixed(DEFAULT),
            log_total_mass=SENTINEL,
            peak_lbt_frac=SENTINEL,
            width_gyr=SENTINEL,
        ),
        dust_attenuation=builders.dust.two_component(
            all_params=Fixed(DEFAULT),
            law="calzetti",
            tau_bc=Uniform(0.0, 1.0),
            tau_diff=Uniform(0.0, 1.0),
        ),
        met={"type": "delta", "logzsol": Uniform(-1.5, 0.3)},
    )


def _nb06_spectrum() -> dict:
    return {**_notebook_common(), "neb": {"type": "ssp"}}


def _nb07_joint() -> dict:
    from tengri import DEFAULT, Fixed, builders

    return {
        **_notebook_common(),
        "dust_emission": builders.dust.emission.modified_blackbody(all_params=Fixed(DEFAULT)),
        "neb": builders.neb.ssp(),
    }


def _sf_photometry(**changes) -> dict:
    from tengri import recipes

    return {**recipes.star_forming_photometry(), **changes}


def _met_ramp() -> dict:
    from tengri import FREE as SENTINEL

    return _sf_photometry(met={"type": "ramp", "logzsol_0": SENTINEL, "logzsol_final": SENTINEL})


def _radio_sf() -> dict:
    from tengri import DEFAULT, FREE as SENTINEL, Fixed, builders

    return _sf_photometry(
        dust_emission=builders.dust.emission.dale2014_cigale(all_params=Fixed(DEFAULT)),
        radio={"sf": {"type": "bell2003"}, "agn": {"type": "none"}, "all_params": SENTINEL},
    )


def _xray_sf() -> dict:
    from tengri import DEFAULT, FREE as SENTINEL, Fixed

    # Only the galaxy X-ray binary terms are free; the AGN-only terms stay at DEFAULT.
    return _sf_photometry(
        xray={
            "type": "simple",
            "all_params": Fixed(DEFAULT),
            "det_hmxb": SENTINEL,
            "det_lmxb": SENTINEL,
        }
    )


#: Model configurations taken as written in the docs/spine notebooks,
#: or composed from tengri recipes.
NOTEBOOK_RECIPES = {
    "nb06_spectrum": _nb06_spectrum,
    "nb07_joint": _nb07_joint,
    "met_ramp": _met_ramp,
    "radio_sf": _radio_sf,
    "xray_sf": _xray_sf,
}


def _wave_obs(case: UseCase):
    import jax.numpy as jnp

    s = case.spectrum
    return jnp.linspace(s.rest_min, s.rest_max, s.n_pixels) * (1.0 + case.redshift)


def _observation(case: UseCase):
    import jax.numpy as jnp

    from tengri import Observation, Photometry, Spectroscopy

    phot = Photometry.from_names(list(case.bands)) if case.bands else None
    spec = None
    if case.spectrum is not None:
        wave = jnp.asarray(_wave_obs(case))
        spec = Spectroscopy(wave_obs=wave, resolution=case.spectrum.resolving_power)
    return Observation(photometry=phot, spectroscopy=spec)


def _model(case: UseCase, ssp):
    from tengri import Fixed, ForwardModel, SEDModel, recipes

    if case.recipe in NOTEBOOK_RECIPES:
        base = NOTEBOOK_RECIPES[case.recipe]()
    else:
        base = getattr(recipes, case.recipe)()
    config = {**base, **_sentinels(case.overrides)}
    if isinstance(case.redshift, float):
        config["redshift"] = Fixed(case.redshift)
    if case.approx != "auto":
        config["approx"] = case.approx
    obs = _observation(case)
    sed = SEDModel.build(ssp_data=ssp, observation=obs, **config)
    return sed, ForwardModel.build(sed=sed, observation=obs), obs


def _truth(case: UseCase, sed, key) -> dict:
    truth = sed.spec.sample(key)
    if case.true_redshift is not None:
        truth = {**truth, "redshift": case.true_redshift}
    override = case.truth or {}
    unknown = sorted(set(override) - set(truth))
    if unknown:
        raise ValueError(f"{case.name}: truth override for unknown parameter(s) {unknown}")
    return {**truth, **override}


def _mock(case: UseCase, sed, truth: dict, key):
    """Photometry via ``sed.mock``, a spectrum via ``mock_spectrum``; joint stacks phot first."""
    import jax

    if case.spectrum is None:
        return sed.mock(truth, key=key)
    wave, snr = _wave_obs(case), case.spectrum.snr
    if not case.bands:
        return sed.mock_spectrum(truth, wave, snr=snr, key=key)
    k_phot, k_spec = jax.random.split(key)
    phot = sed.mock(truth, key=k_phot)
    spec = sed.mock_spectrum(truth, wave, snr=snr, key=k_spec)
    return SimpleNamespace(
        flux_obs=np.concatenate([np.asarray(phot.flux_obs), np.asarray(spec.flux_obs)]),
        noise=np.concatenate([np.asarray(phot.noise), np.asarray(spec.noise)]),
    )


def _predicted(case: UseCase, sed, forward, params) -> np.ndarray:
    """The model vector in the same layout as the mock data."""
    if case.spectrum is None:
        return np.asarray(forward.predict(params).photometry())
    spec = np.asarray(sed.predict_spectrum(params, wave_obs=_wave_obs(case)))
    if not case.bands:
        return spec
    return np.concatenate([np.asarray(sed.predict_photometry(params)), spec])


def _probe(case: UseCase, sed, fitter, truth: dict) -> dict:
    """Engagement and checks read from the model the Fitter resolved, not the build-time model."""
    probe = _engagement(fitter.model)
    if "fast_vs_exact" in case.extra:
        probe["fast_vs_exact"] = _fast_vs_exact(case, fitter.model, truth)
    if "balmer_ratio" in case.extra:
        probe["balmer_ratio"] = _balmer_ratio(sed, truth)
    prefixes = [e.split(":", 1)[1] for e in case.extra if e.startswith("inert:")]
    if prefixes:
        probe["inert"] = _inert(sed, fitter, truth, prefixes)
    if "radio_tau_1p4ghz" in case.extra:
        band = case.bands.index("vla_l_1p4ghz")
        probe["radio_tau_change"] = _band_change(sed, truth, band, "dust_tau_bc", 0.1, 1.0)
    if "xray_sfr_response" in case.extra:
        band = case.bands.index("xray_soft")
        mass = "sfh_dpl_log_total_mass"
        lo, hi = float(truth[mass]) - 0.5, float(truth[mass]) + 0.5
        probe["xray_sfr_change"] = _band_change(sed, truth, band, mass, lo, hi)
    return probe


def _band_change(sed, truth: dict, band: int, name: str, lo: float, hi: float) -> float:
    """Relative change of one band's predicted photometry when one parameter moves lo to hi."""
    a = np.asarray(sed.predict_photometry({**truth, name: lo}))[band]
    b = np.asarray(sed.predict_photometry({**truth, name: hi}))[band]
    return float(abs(b - a) / abs(a))


def _inert(sed, fitter, truth: dict, prefixes: list[str]) -> dict:
    """Per free parameter: the Fitter objective's gradient at the truth, and the photometry
    response when the parameter moves from its 16th to its 84th prior percentile."""
    import jax

    loss_fn = fitter._get_or_build_loss_fn()
    std = _standardized(fitter, truth)
    base = np.asarray(sed.predict_photometry(truth))
    out = {}
    for prefix in prefixes:
        for p in [q for q in sed.spec.free_params if q.startswith(prefix)]:
            grad = jax.grad(lambda x, p=p: loss_fn({**std, p: x}, fitter._data_args))(std[p])
            dist = sed.spec.get_distribution(p)
            q16, q84 = (float(dist.lo + f * (dist.hi - dist.lo)) for f in (0.16, 0.84))
            moved = [np.asarray(sed.predict_photometry({**truth, p: v})) for v in (q16, q84)]
            change = max(float(np.max(np.abs(m - base) / np.abs(base))) for m in moved)
            out[p] = {"grad": float(grad), "photometry_rel_change": change}
    return out


def _fast_vs_exact(case: UseCase, fast, truth: dict) -> dict:
    """Largest relative difference between the resolved fast model and an exact model."""
    exact, _, _ = _model(dataclasses.replace(case, approx=None), _load_ssp(case))
    out = {}
    if case.bands:
        out["photometry"] = _max_rel(
            fast.predict_photometry(truth), exact.predict_photometry(truth)
        )
    if case.spectrum is not None:
        wave = _wave_obs(case)
        out["spectrum"] = _max_rel(
            fast.predict_spectrum(truth, wave_obs=wave),
            exact.predict_spectrum(truth, wave_obs=wave),
        )
    return out


def _balmer_ratio(sed, truth: dict) -> float:
    """Dust-free H-alpha over H-beta at the truth (Case B is about 2.86)."""
    dust_free = {**truth, "dust_tau_bc": 0.0, "dust_tau_diff": 0.0}
    waves = np.array([4861.33, 6564.61])
    hbeta, halpha = np.asarray(sed.predict_line_fluxes(dust_free, target_wavelengths=waves))
    return float(halpha / hbeta)


def _max_rel(fast, exact) -> float:
    fast, exact = np.asarray(fast), np.asarray(exact)
    return float(np.max(np.abs(fast - exact) / np.abs(exact)))


def _standardized(fitter, phys: dict) -> dict:
    import jax.numpy as jnp

    return {
        n: fitter.spec.get_distribution(n).standardize(jnp.asarray(phys[n], dtype=jnp.float64))
        for n in fitter._free_names
    }


def _chi2(model, flux_obs, noise) -> float:
    return float(np.sum(((np.asarray(model) - np.asarray(flux_obs)) / np.asarray(noise)) ** 2))


def _seed(case: UseCase, sed, forward, seed: int, truth_shift: float, probe: bool) -> tuple:
    """Mock one truth, fit it with one Fitter, and record what both test functions need."""
    import jax

    from tengri import Fitter

    key = jax.random.PRNGKey(seed)
    truth = _truth(case, sed, key)
    mock = _mock(case, sed, truth, key)
    mass = next(k for k in truth if k.endswith("log_total_mass"))
    truth_fit = {**truth, mass: truth[mass] + truth_shift}
    fitter = Fitter(forward, mock.flux_obs, mock.noise)
    map_post = fitter.run("map")
    diag = map_post.diagnostics
    loss_fn = fitter._get_or_build_loss_fn()
    loss_at_truth = float(loss_fn(_standardized(fitter, truth_fit), fitter._data_args))
    if case.posterior == "mcmc_hmc":
        post = fitter.run("mcmc_hmc")
        div = post.diagnostics.get("n_divergent")
        extra = {
            "rhat_max": max(float(v) for v in post.rhat().values()),
            "ess_min": min(float(v) for v in post.effective_sample_size().values()),
            "divergences": None if div is None else int(div),
            "n_draws": int(np.size(post.samples[mass])),
        }
    else:
        # init_from skips the MAP; the keys share one MAP and Hessian, so each redraws only IS.
        posts, keys = [], []
        for i, k in enumerate(jax.random.split(key, IMPORTANCE_KEYS)):
            posts.append(
                fitter.run("laplace", key=k, init_from=map_post, importance_draws=IMPORTANCE_DRAWS)
            )
            imp = posts[-1].diagnostics
            keys.append(
                {
                    "key": i,
                    "pareto_k": float(imp["pareto_k"]),
                    "pareto_k_threshold": float(imp["pareto_k_threshold"]),
                    "importance_ess": float(imp["importance_ess"]),
                }
            )
        ref = posts[0].diagnostics
        for p in posts[1:]:
            for name in ("loss_at_map", "eigenvalues", "log_evidence"):
                np.testing.assert_allclose(p.diagnostics[name], ref[name], rtol=1e-10)
        post = posts[0]
        extra = {
            "importance_keys": keys,
            "pareto_k": max(k["pareto_k"] for k in keys),
            "pareto_k_threshold": keys[0]["pareto_k_threshold"],
            "importance_ess": min(k["importance_ess"] for k in keys),
        }
    record = {
        "seed": seed,
        "map_converged": bool(diag["map_converged"]),
        "map_iters": int(diag["n_steps"]),
        "map_loss": float(diag["final_loss"]),
        "map_stop": str(diag["map_message"]),
        "map_grad_norm": float(diag["grad_norm"]),
        "map_attempts": int(diag["map_attempts"]),
        "loss_at_truth": loss_at_truth,
        "chi2": _chi2(_predicted(case, sed, forward, map_post.params), mock.flux_obs, mock.noise),
        "n_data": int(np.size(mock.flux_obs)),
        "pulls": _pulls(post.samples, truth_fit, sed.spec.free_params),
        **(_edges(sed.spec, post.samples) if case.max_edge_fraction is not None else {}),
        **extra,
    }
    return record, (_probe(case, sed, fitter, truth) if probe else {})


def _edges(spec, samples) -> dict:
    """Per free scalar with a finite prior: share of draws within EDGE_WIDTH of a bound."""
    fractions, unbounded = {}, []
    for name in spec.free_params:
        if np.ndim(samples[name]) != 1:
            continue
        lo, hi = spec.get_distribution(name).bounds
        if not (math.isfinite(lo) and math.isfinite(hi)):
            unbounded.append(name)
            continue
        x, band = np.asarray(samples[name]), EDGE_WIDTH * (hi - lo)
        fractions[name] = float(np.mean((x <= lo + band) | (x >= hi - band)))
    return {"edge_fraction": fractions, "edge_unbounded": unbounded}


def _pulls(samples, truth: dict, free: list[str]) -> dict[str, float]:
    """One-sided pull of each free scalar; NaN when the posterior width is zero."""
    pulls: dict[str, float] = {}
    for name in free:
        if np.ndim(truth[name]) != 0:
            continue
        q16, med, q84 = np.percentile(np.asarray(samples[name]), PULL_PERCENTILES)
        t = float(truth[name])
        width = float(med - q16) if t < med else float(q84 - med)
        pulls[name] = float(med - t) / width if width > 0 else math.nan
    return pulls


def _engagement(forward) -> dict:
    from tengri.forward.precompute_report import engagement_reports

    report = engagement_reports(forward)[0]
    states = {
        "energy_balance_lut": report.energy_balance_lut,
        "dust_band_response": report.dust_band_response,
        "feature_precomp": report.feature_precomp,
        **report.emitter_term_responses,
    }
    return {
        "approx_engaged": sorted(n for n, s in states.items() if s.state == "engaged"),
        "approx_declined": {
            **dict(report.declines),
            **{n: s.reason for n, s in states.items() if s.state == "declined"},
        },
    }


def _peak_rss_gb(ru_maxrss: int) -> float:
    """ru_maxrss is bytes on macOS and kilobytes on Linux."""
    bytes_used = ru_maxrss if sys.platform == "darwin" else ru_maxrss * 1024
    return bytes_used / 1024**3


def _self_peak_rss_gb() -> float:
    """Return this process's peak resident set size in GB."""
    if sys.platform.startswith("linux"):
        with open("/proc/self/status") as status:
            for line in status:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) * 1024 / 1024**3
        raise RuntimeError("VmHWM not found in /proc/self/status")
    import resource

    return _peak_rss_gb(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def _commit() -> str | None:
    done = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True, check=False
    )
    return done.stdout.strip() if done.returncode == 0 else None


def _lines(stream) -> list[str]:
    stream.seek(0)
    return stream.read().decode(errors="replace").splitlines()


def _payload(out_lines: list[str]) -> dict | None:
    try:
        return json.loads(out_lines[-1])
    except (IndexError, json.JSONDecodeError):
        return None


def _failure(exit_code: int, out_lines: list[str], err_lines: list[str]) -> str | None:
    if exit_code < 0:
        return "killed"
    if exit_code != 0:
        return "\n".join(err_lines[-TAIL_LINES:])
    if _payload(out_lines) is None:
        return "no JSON payload on the last stdout line"
    return None


def _max_abs_pull(seeds: list[dict]) -> dict | None:
    cands = [(abs(p), param, s["seed"]) for s in seeds for param, p in s["pulls"].items()]
    if not cands:
        return None
    value, param, seed = max(cands, key=lambda c: math.inf if math.isnan(c[0]) else c[0])
    return {"value": value, "param": param, "seed": seed}


def _mean_pull(seeds: list[dict]) -> dict[str, float]:
    if not seeds:
        return {}
    return {p: sum(s["pulls"][p] for s in seeds) / len(seeds) for p in seeds[0]["pulls"]}


def _record(
    case: UseCase, exit_code: int, usage, wall: float, out_lines, err_lines, truth_shift, seeds
) -> dict:
    error = _failure(exit_code, out_lines, err_lines)
    body = (_payload(out_lines) if error is None else None) or {}
    seed_records = body.get("seeds", [])
    return {
        "name": case.name,
        "commit": _commit(),
        "platform": platform.platform(),
        "jax_version": body.get("jax_version"),
        "tengri_file": body.get("tengri_file"),
        "seeds_run": list(seeds),
        "truth_shift": truth_shift,
        "exit_code": exit_code,
        "error": error,
        "wall_seconds": wall,
        "cpu_seconds": usage.ru_utime + usage.ru_stime,
        "peak_rss_gb": body.get("peak_rss_gb", _peak_rss_gb(usage.ru_maxrss)),
        "approx_engaged": body.get("approx_engaged", []),
        "approx_declined": body.get("approx_declined", {}),
        "fast_vs_exact": body.get("fast_vs_exact", {}),
        "balmer_ratio": body.get("balmer_ratio"),
        "inert": body.get("inert", {}),
        "radio_tau_change": body.get("radio_tau_change"),
        "xray_sfr_change": body.get("xray_sfr_change"),
        "seeds": seed_records,
        "max_abs_pull": _max_abs_pull(seed_records),
        "mean_pull": _mean_pull(seed_records),
    }


def _child_env(cache: str) -> dict[str, str]:
    """The environment for one use-case child process, with an empty JAX cache."""
    env = {k: os.environ[k] for k in CHILD_ENV_KEYS if k in os.environ}
    env |= {
        "PYTHONPATH": str(REPO / "src"),
        "TENGRI_JAX_CACHE_DIR": cache,
        "TENGRI_DISABLE_PRECOMP_CACHE": "1",
        "JAX_ENABLE_X64": "1",
    }
    return env


def _attempt(case: UseCase, truth_shift: float, seeds: tuple[int, ...]) -> dict:
    """One child process with an empty JAX cache; return its record."""
    cache = tempfile.mkdtemp(prefix="tengri-usecase-jax-")
    env = _child_env(cache)
    cmd = [
        sys.executable, "-m", "tests.integration.use_cases.run", "--child", case.name,
        "--seeds", ",".join(map(str, seeds)), "--truth-shift", repr(truth_shift),
    ]  # fmt: skip
    try:
        with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
            start = time.perf_counter()
            proc = subprocess.Popen(cmd, cwd=REPO, env=env, stdout=out, stderr=err)
            _, status, usage = os.wait4(proc.pid, 0)
            wall = time.perf_counter() - start
            return _record(
                case, os.waitstatus_to_exitcode(status), usage, wall,
                _lines(out), _lines(err), truth_shift, seeds,
            )  # fmt: skip
    finally:
        shutil.rmtree(cache, ignore_errors=True)


def run_case(
    case: UseCase, truth_shift: float = 0.0, seeds: tuple[int, ...] | None = None
) -> dict:
    """Run one row; rerun once after a SIGKILL, and report an error after a second kill."""
    seeds = case.seeds if seeds is None else seeds
    record = _attempt(case, truth_shift, seeds)
    if record["exit_code"] not in KILL_CODES:
        return {**record, "kills": 0}
    time.sleep(KILL_WAIT_S)
    record = _attempt(case, truth_shift, seeds)
    if record["exit_code"] not in KILL_CODES:
        return {**record, "kills": 1}
    return {**record, "kills": 2, "error": "killed twice by signal 9"}


def _child_failure(record: dict) -> list[str]:
    return [
        f"{record['name']}: child failed (exit {record['exit_code']}): "
        f"{record['error'].splitlines()[-1]}"
    ]


def check_fit(record: dict, case: UseCase) -> list[str]:
    """Fit bars: MAP converged and no less probable than the truth; chi-square; budgets."""
    name = record["name"]
    if record["error"] is not None:
        return _child_failure(record)
    base = case.baseline
    problems = []
    for seed in record["seeds"]:
        s = seed["seed"]
        if not seed["map_converged"]:
            problems.append(f"{name}: MAP did not converge on seed {s} ({seed['map_stop']})")
        if seed["map_loss"] > seed["loss_at_truth"] + 1e-6 * abs(seed["loss_at_truth"]):
            problems.append(
                f"{name}: MAP loss {seed['map_loss']:.6g} is above the loss at the truth "
                f"{seed['loss_at_truth']:.6g} on seed {s}"
            )
        limit = chi2_dist.ppf(CHI2_QUANTILE, seed["n_data"])
        if not seed["chi2"] <= limit:
            problems.append(
                f"{name}: chi-square {seed['chi2']:.4g} at the MAP is above the 99.9% bar "
                f"{limit:.4g} (n={seed['n_data']}) on seed {s}"
            )
        if base and seed["map_iters"] > 2 * base.map_iters:
            problems.append(
                f"{name}: MAP took {seed['map_iters']} iterations on seed {s}, "
                f"ceiling {2 * base.map_iters}"
            )
    missing = [p for p in case.require_engaged if p not in record["approx_engaged"]]
    if missing:
        problems.append(f"{name}: tables not engaged: {', '.join(missing)}")
    ratio = record.get("balmer_ratio")
    if "balmer_ratio" in case.extra and not 2.7 <= ratio <= 3.0:
        problems.append(f"{name}: dust-free Halpha/Hbeta {ratio:.3g} outside 2.7-3.0")
    if "radio_tau_1p4ghz" in case.extra and not record["radio_tau_change"] > INERT_BAR:
        problems.append(f"{name}: 1.4 GHz flux change {record['radio_tau_change']:.3g} with dust")
    if "xray_sfr_response" in case.extra and not record["xray_sfr_change"] > INERT_BAR:
        problems.append(f"{name}: X-ray flux change {record['xray_sfr_change']:.3g} with SFR")
    for param, bars in record.get("inert", {}).items():
        if not (math.isfinite(bars["grad"]) and bars["grad"] != 0.0):
            problems.append(f"{name}: {param} is inert: gradient {bars['grad']!r} at the truth")
        if not bars["photometry_rel_change"] > INERT_BAR:
            problems.append(
                f"{name}: {param} is inert: photometry changes {bars['photometry_rel_change']:.3g}"
                f" over the 16-84 percentile range, bar {INERT_BAR}"
            )
    if base:
        cpu, rss = record["cpu_seconds"], record["peak_rss_gb"]
        if cpu > 3 * base.cpu_seconds:
            problems.append(f"{name}: CPU {cpu:.3g} s, ceiling {3 * base.cpu_seconds:.3g} s")
        if cpu < base.cpu_seconds / 3:
            problems.append(
                f"{name}: CPU {cpu:.3g} s is under a third of the baseline "
                f"{base.cpu_seconds:.3g} s: "
                "stale budget, re-baseline"
            )
        if rss > 1.5 * base.peak_rss_gb:
            problems.append(
                f"{name}: peak RSS {rss:.3g} GB, ceiling {1.5 * base.peak_rss_gb:.3g} GB"
            )
    return problems


def check_posterior(record: dict, case: UseCase) -> list[str]:
    """Posterior bars: Pareto k (or HMC R-hat and ESS), then pulls when the Laplace is adequate."""
    name = record["name"]
    if record["error"] is not None:
        return _child_failure(record)
    problems = []
    seeds = record["seeds"]
    for seed in seeds:
        s, keys = seed["seed"], seed.get("importance_keys", [seed])
        if case.posterior == "mcmc_hmc":
            if not seed["rhat_max"] < RHAT_BAR:
                problems.append(
                    f"{name}: max R-hat {seed['rhat_max']:.4g} on seed {s}, bar {RHAT_BAR}"
                )
            if not seed["ess_min"] > ESS_BAR:
                problems.append(
                    f"{name}: min ESS {seed['ess_min']:.4g} on seed {s}, bar {ESS_BAR}"
                )
            div, n = seed["divergences"], seed["n_draws"]
            if div is None:
                problems.append(f"{name}: divergences not reported by the sampler on seed {s}")
            elif div > MAX_DIVERGENCE_FRACTION * n:
                problems.append(
                    f"{name}: {div} divergences in {n} draws ({div / n:.1%}) on seed {s}, "
                    f"bar {MAX_DIVERGENCE_FRACTION:.0%}"
                )
        elif any(k["pareto_k"] > k["pareto_k_threshold"] for k in keys):
            w = max(keys, key=lambda k: k["pareto_k"])
            problems.append(
                f"{name}: Laplace inadequate: k-hat {w['pareto_k']:.3g} > "
                f"{w['pareto_k_threshold']:.3g}, importance ESS {w['importance_ess']:.3g} "
                f"of {IMPORTANCE_DRAWS} on key {w.get('key', 0)}; pulls not judged on seed {s}"
            )
        elif any(k["importance_ess"] < IMPORTANCE_ESS_BAR for k in keys):
            w = min(keys, key=lambda k: k["importance_ess"])
            problems.append(
                f"{name}: importance ESS {w['importance_ess']:.3g} of {IMPORTANCE_DRAWS}, "
                f"bar {IMPORTANCE_ESS_BAR} on key {w.get('key', 0)}; pulls not judged on seed {s}"
            )
    judged = [
        seed
        for seed in seeds
        if case.posterior == "mcmc_hmc"
        or all(
            k["pareto_k"] <= k["pareto_k_threshold"] and k["importance_ess"] >= IMPORTANCE_ESS_BAR
            for k in seed.get("importance_keys", [seed])
        )
    ]
    for seed in judged:
        for param, pull in seed["pulls"].items():
            if math.isnan(pull):
                problems.append(f"{name}: {param} has zero posterior width on seed {seed['seed']}")
            elif abs(pull) > PULL_BAR:
                problems.append(
                    f"{name}: |pull| of {param} is {abs(pull):.3g} on seed {seed['seed']}, "
                    f"bar {PULL_BAR}"
                )
    n = len(seeds)
    if n > 1 and len(judged) == n:
        mean_bar = PULL_BAR / math.sqrt(n)
        for param, mean in record["mean_pull"].items():
            if not abs(mean) <= mean_bar:
                problems.append(
                    f"{name}: mean pull of {param} is {abs(mean):.3g} over {n} seeds, "
                    f"bar {mean_bar:.3g}"
                )
    if case.max_edge_fraction is not None:
        for seed in seeds:
            for param, frac in seed["edge_fraction"].items():
                if frac > case.max_edge_fraction:
                    problems.append(
                        f"{name}: {frac:.0%} of {param} draws within {EDGE_WIDTH:.0%} of a prior "
                        f"bound on seed {seed['seed']}, bar {case.max_edge_fraction:.0%}"
                    )
    return problems


def _verdict(problems: list[str], issue: int | None) -> str:
    if issue is None:
        return "PASS" if not problems else "FAIL"
    return f"{'XFAIL' if problems else 'XPASS'} #{issue}"


def _row(case: UseCase, record: dict, fit: list[str], posterior: list[str]) -> str:
    seeds = record["seeds"]
    converged = (
        "error" if record["error"] else ("yes" if all(s["map_converged"] for s in seeds) else "no")
    )
    worst = record["max_abs_pull"]
    worst_text = "-" if worst is None else f"{worst['value']:.2f}"
    ks = [s["pareto_k"] for s in seeds if "pareto_k" in s]
    k_text = f"{max(ks):.2f}" if ks else "-"
    iters = max((s["map_iters"] for s in seeds), default=None)
    return (
        f"{case.name:<24} {converged:>5} {worst_text:>10} {k_text:>6} "
        f"{'-' if iters is None else iters:>6} "
        f"{record['cpu_seconds']:>8.1f} {record['peak_rss_gb']:>7.2f}  "
        f"{_verdict(fit, case.fit_xfail_issue):<14} "
        f"{_verdict(posterior, case.posterior_xfail_issue)}"
    )


def _header() -> str:
    return (
        f"{'case':<24} {'conv':>5} {'max|pull|':>10} {'k-hat':>6} {'iters':>6} "
        f"{'CPU s':>8} {'RSS GB':>7}  "
        f"{'fit':<14} posterior"
    )


def _blocking(case: UseCase, fit: list[str], posterior: list[str]) -> bool:
    return (bool(fit) and case.fit_xfail_issue is None) or (
        bool(posterior) and case.posterior_xfail_issue is None
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--case", nargs="+", metavar="NAME", help="rows to run (default: all)")
    parser.add_argument("--json", type=Path, help="write the records to this path")
    parser.add_argument("--child", help=argparse.SUPPRESS)
    parser.add_argument("--seeds", help=argparse.SUPPRESS)
    parser.add_argument("--truth-shift", type=float, default=0.0, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.child:
        seeds = tuple(int(s) for s in args.seeds.split(","))
        print(json.dumps(_child(args.child, seeds, args.truth_shift)), flush=True)
        return 0
    unknown = sorted(set(args.case or []) - {case.name for case in CASES})
    if unknown:
        parser.error(f"unknown case(s): {', '.join(unknown)}")
    chosen = [case for case in CASES if args.case is None or case.name in args.case]
    results = []
    for case in chosen:
        record = run_case(case)
        results.append((case, record, check_fit(record, case), check_posterior(record, case)))
    print(_header())
    for case, record, fit, posterior in results:
        print(_row(case, record, fit, posterior))
    for _, _, fit, posterior in results:
        for problem in fit + posterior:
            print(f"  {problem}")
    if args.json:
        args.json.write_text(json.dumps([record for _, record, _, _ in results], indent=2))
    return int(any(_blocking(case, fit, posterior) for case, _, fit, posterior in results))


if __name__ == "__main__":
    sys.exit(main())

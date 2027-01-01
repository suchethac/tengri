#!/usr/bin/env python
"""Base-vs-head benchmark comparison for pull requests.

Compares ``predict_photometry`` forward and gradient wall-clock cost, exact
(``approx=None``) versus ``approx=WavePrecomp()``, between two git refs or
between two previously-written result files, and prints a comparison table.

Design (from the issue this implements):

* Separate compile time from run time: JAX's first call compiles; report both.
* Block before stopping the clock: every timed output is passed through
  ``jax.block_until_ready`` so timings measure execution, not dispatch.
* Trials x repeats, report the spread: each arm reports mean and standard
  deviation over repeated trials.
* A/A arm is base-vs-base: the base arm runs twice and the observed spread
  between the two base runs calibrates what a "real" head-vs-base delta is.
  In ``--refs`` mode ``--aa`` triggers the second base run; in ``--results``
  mode the second base run is passed with ``--aa-results FILE``.
* Liveness assertion: each knob under test is shown to change something before
  its timing is believed.

The benchmark itself is tiny and hermetic: one galaxy, five synthetic
top-hat bands, a synthetic SSP grid (no download, no network), so it runs on
a fresh checkout and both arms measure identical inputs.

Usage::

    # Compare two git refs (checks each out, installs, runs, compares).
    JAX_PLATFORMS=cpu python bench/scripts/benchmark_compare_refs.py \
        --refs base main --n-repeats 20

    # Compare two previously written result files. --aa-results names a second
    # run of the base arm; the noise band is measured from the two base files.
    JAX_PLATFORMS=cpu python bench/scripts/benchmark_compare_refs.py \
        --results bench/results/base.jsonl bench/results/head.jsonl \
        --aa-results bench/results/base-aa.jsonl

Exit status is 0 when the comparison completes; non-zero on usage errors.
The table is advisory only: nothing here blocks a merge.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import warnings

warnings.filterwarnings("ignore")

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

from tengri import DEFAULT, Fixed, SEDModel, Uniform, WavePrecomp, builders
from tengri.components.stellar.sps.dsps_wrapper import SSPData
from tengri.observation import Observation, Photometry
from tengri.observation.photometry import FilterCurve

TINY_BENCHMARK = "predict_photometry"
SCRIPT_PATH = Path(__file__).resolve()
DEFAULT_NOISE_BAND = 0.10  # 10 %: default noise band without a measured A/A band
AA_NOISE_FLOOR = 0.02  # 2 %: minimum noise band when A/A runs are identical

# Number of independent trials for the trials × repeats structure
# Each trial runs R repeats; we report the median of trial means and the
# trial-to-trial spread (stddev of the trial means).
N_TRIALS = 3

# ── Tiny, hermetic benchmark fixture ──────────────────────────────────────


def _tophat(center: float, frac: float = 0.16, n: int = 40) -> FilterCurve:
    """One broad top-hat filter whose edges taper to 0 (like a real band)."""
    wave = jnp.linspace(center * (1.0 - frac), center * (1.0 + frac), n)
    trans = jnp.sin(jnp.linspace(0.0, jnp.pi, n)) * 0.6
    return FilterCurve(wave=wave, trans=trans, name=f"b{int(center)}")


def _tiny_observation() -> Observation:
    return Observation(
        photometry=Photometry(
            filters=tuple(_tophat(c) for c in (3500.0, 4800.0, 6200.0, 9000.0, 1.0e6))
        )
    )


def _tiny_ssp() -> SSPData:
    """Synthetic SSP: 3 Z x 20 ages x 100 wavelengths, no file, no network."""
    n_met, n_age, n_wave = 3, 20, 100
    wave = jnp.linspace(3000.0, 10000.0, n_wave)
    ages_gyr = jnp.linspace(-1.0, 1.14, n_age)
    key = jax.random.PRNGKey(123)
    flux = jnp.abs(jax.random.normal(key, (n_met, n_age, n_wave))) * 1e-3 + 1e-5
    lgmet = jnp.array([-1.5, -0.5, 0.0])
    return SSPData(ssp_wave=wave, ssp_flux=flux, ssp_lg_age_gyr=ages_gyr, ssp_lgmet=lgmet)


def _build_models(approx):
    """Build the exact and precomp variants of the tiny model."""
    common = dict(
        ssp_data=_tiny_ssp(),
        observation=_tiny_observation(),
        sfh=builders.sfh.tsnorm(
            all_params=Fixed(DEFAULT),
            log_total_mass=Uniform(8.0, 12.0),
        ),
        dust_attenuation={
            "type": "two_component",
            "law": "calzetti",
            "all_params": Fixed(DEFAULT),
            "tau_bc": 0.8,
            "tau_diff": 0.3,
            "transition_width_dex": 0.3,
            "lyc_reprocessed_by": "young",
        },
        dust_emission={"type": "modified_blackbody", "all_params": Fixed(DEFAULT)},
        neb={"type": "none"},
        redshift=Fixed(0.05),
        approx=approx,
    )
    return SEDModel.build(**common)


def _stats(values):
    n = len(values)
    mean = sum(values) / n
    var = sum((v - mean) ** 2 for v in values) / max(1, n - 1)
    return mean, var**0.5


def _time_steady(fn, n_warmup: int, n_repeats: int, n_trials: int):
    """Run trials × repeats timing on a function that returns a blockable output.

    Returns (compile_ms, trial_means) where trial_means is a list of the mean
    run time (µs) for each trial.
    """
    # First call compiles
    t0 = time.perf_counter()
    jax.block_until_ready(fn())
    compile_ms = (time.perf_counter() - t0) * 1e3

    # Additional warmup calls (n_warmup - 1 because first call already ran)
    for _ in range(max(0, n_warmup - 1)):
        jax.block_until_ready(fn())

    trial_means = []
    for _ in range(n_trials):
        repeats = []
        for _ in range(n_repeats):
            t0 = time.perf_counter()
            jax.block_until_ready(fn())
            repeats.append((time.perf_counter() - t0) * 1e6)
        trial_mean, _ = _stats(repeats)
        trial_means.append(trial_mean)
    return compile_ms, trial_means


def _summarize_trials(trial_means):
    """Summarize trial-to-trial statistics.

    Returns (median_of_trial_means, trial_to_trial_spread).
    """
    sorted_means = sorted(trial_means)
    n = len(sorted_means)
    if n % 2 == 1:
        median = sorted_means[n // 2]
    else:
        median = (sorted_means[n // 2 - 1] + sorted_means[n // 2]) / 2.0
    if n > 1:
        _, spread = _stats(sorted_means)
    else:
        spread = 0.0
    return median, spread


def _engagement_report(model):
    """Precompute engagement states, or None if introspection is unavailable."""
    try:
        from tengri.forward.precompute_report import precompute_engagement_report

        return precompute_engagement_report(model)
    except Exception:
        return None


def _liveness(model) -> tuple[bool, str]:
    """Assert the knob under test changed the computation.

    Returns (live, detail). A precomp model that engages the same mechanisms
    as the exact model is a no-op and its timing is not believable.
    """
    rep = _engagement_report(model)
    if rep is None:
        return True, "engagement report unavailable"
    try:
        eb = rep.state_of("energy_balance_lut")
    except KeyError:
        return True, "no energy-balance LUT mechanism"
    detail = f"energy_balance_lut={eb.state}"
    live = eb.state == "engaged"
    return live, detail


def _run_trials(ref_label: str, approx, n_warmup: int, n_repeats: int):
    """Run T independent trials of the benchmark for one (ref, approx) arm.

    For each variant (forward, gradient), runs n_trials trials of n_repeats
    calls each. Reports the median of trial means and trial-to-trial spread
    (stddev of trial means) per variant.

    Returns a list of result records (one per variant).
    """
    model = _build_models(approx)
    params = model.spec.sample(jax.random.PRNGKey(0))
    n_free = len(model.spec.free_params)

    # Liveness check per model
    rep = _engagement_report(model)
    engaged = False
    detail = "no engagement report"
    if rep is not None:
        try:
            st = rep.state_of("energy_balance_lut")
            engaged = st.state == "engaged"
            detail = f"energy_balance_lut={st.state}"
        except KeyError:
            engaged = True
            detail = "no energy-balance LUT mechanism"

    is_precomp = approx is not None
    records = []

    for variant in ("forward", "gradient"):
        if variant == "forward":

            def fn():
                return model.predict_photometry(params)
        else:

            def loss(p):
                return jnp.sum(model.predict_photometry(p))

            grad_fn = jax.jit(jax.grad(loss))

            def fn(grad_fn=grad_fn):  # bind now: fn is called within this loop iteration
                return grad_fn(params)

        compile_ms, trial_means = _time_steady(fn, n_warmup, n_repeats, N_TRIALS)
        median_us, trial_spread = _summarize_trials(trial_means)

        records.append(
            {
                "ref": ref_label,
                "benchmark": TINY_BENCHMARK,
                "variant": variant,
                "approx": "precomp" if is_precomp else "exact",
                "compile_ms": round(compile_ms, 3),
                "run_us_mean": round(median_us, 4),
                "run_us_std": round(trial_spread, 4),
                "n_repeats": n_repeats,
                "n_trials": N_TRIALS,
                "n_free_params": n_free,
                "engaged": engaged,
                "engagement_detail": detail,
                "is_precomp": is_precomp,
            }
        )
    return records


def _noise_band_from_aa(aa_rows):
    """Compute the A/A noise band from the comparison of two base runs.

    The band is mean deviation + std of deviations across variants, with a
    floor of AA_NOISE_FLOOR (2 %).
    """
    devs = []
    for r in aa_rows:
        b, h = r["base"], r["head"]
        if b and h and b["run_us_mean"] > 0:
            devs.append(abs(h["run_us_mean"] / b["run_us_mean"] - 1.0))
    if not devs:
        return AA_NOISE_FLOOR
    mean_dev = sum(devs) / len(devs)
    _, std_dev = _stats(devs)
    band = mean_dev + std_dev
    return max(band, AA_NOISE_FLOOR)


# ── Result records ────────────────────────────────────────────────────────


def _write_results(path: Path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as fh:
        for rec in records:
            fh.write(json.dumps(rec, sort_keys=True) + "\n")
    return path


def _load_results(path: Path):
    records = []
    with path.open() as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


# ── Comparison / reporting ──────────────────────────────────────────────


def _compare_arms(base_records, head_records):
    """Pair base/head records by (benchmark, variant, approx) and compute deltas."""
    base_index = {(r["benchmark"], r["variant"], r["approx"]): r for r in base_records}
    head_index = {(r["benchmark"], r["variant"], r["approx"]): r for r in head_records}
    keys = sorted(set(base_index) | set(head_index))
    rows = []
    for key in keys:
        b = base_index.get(key)
        h = head_index.get(key)
        rows.append(
            {
                "benchmark": key[0],
                "variant": key[1],
                "approx": key[2],
                "base": b,
                "head": h,
            }
        )
    return rows


def _knob_live(records) -> tuple[bool, str]:
    """Did the precomp knob change the computation within one ref?

    For each variant (forward, gradient), compares the precomp arm's
    engagement against the exact arm's. If both engage (or both decline) the
    same mechanisms, WavePrecomp is a no-op on this model and its timing is
    not believable (#1748). The knob is live only if every variant shows a
    difference.
    """
    by_variant: dict[str, dict] = {}
    for r in records:
        by_variant.setdefault(r["variant"], {})[r["approx"]] = r
    lines = []
    live = True
    for variant, arms in sorted(by_variant.items()):
        pre = arms.get("precomp")
        exact = arms.get("exact")
        if pre is None or exact is None:
            lines.append(f"{variant}: single arm; not applicable")
            continue
        variant_live = bool(pre["engaged"]) != bool(exact["engaged"])
        live = live and variant_live
        lines.append(
            f"{variant}: precomp engaged={pre['engaged']} "
            f"({pre['engagement_detail']}), exact engaged={exact['engaged']} "
            f"({exact['engagement_detail']}) -> {'live' if variant_live else 'NO-OP'}"
        )
    return live, "; ".join(lines)


def _print_table(rows, noise_band: float, aa: bool, show_flags: bool = True):
    if show_flags:
        print(f"base-vs-head benchmark comparison ({TINY_BENCHMARK})")
        print(f"noise band: ±{noise_band:.0%}" + (" (A/A measured)" if aa else " (default)"))
        print()

    header = (
        f"{'variant':<10} {'approx':<10} {'base (µs)':>12} "
        f"{'head (µs)':>12} {'ratio':>8} {'spread (µs)':>12}"
    )
    if show_flags:
        header += f" {'flag':<14}"
    print(header)
    print("-" * len(header))
    any_flag = False
    for row in rows:
        b, h = row["base"], row["head"]
        if b is None or h is None:
            flag = "missing arm"
            ratio = spread = float("nan")
            b_us = h_us = float("nan")
        else:
            b_us = b["run_us_mean"]
            h_us = h["run_us_mean"]
            ratio = h_us / b_us if b_us else float("nan")
            # spread is the trial-to-trial stddev for each arm; take max
            spread = max(b["run_us_std"], h["run_us_std"])
            dev = abs(ratio - 1.0)
            flag = "OK"
            if dev > noise_band:
                flag = f"OUTSIDE NOISE BAND (>±{noise_band:.0%})"
                any_flag = True
        print(
            f"{row['variant']:<10} {row['approx']:<10} "
            f"{b_us:>12.2f} {h_us:>12.2f} {ratio:>8.3f} "
            f"{spread:>12.2f}" + (f" {flag:<14}" if show_flags else "")
        )
    if not show_flags:
        print()
        return 0

    print()
    # Liveness: the treatment (precomp) knob must change the computation,
    # else a 1.00x ratio measures nothing (#1748). Reported per ref.
    for label, records in (
        ("base", [r["base"] for r in rows if r["base"]]),
        ("head", [r["head"] for r in rows if r["head"]]),
    ):
        if not records:
            continue
        live, detail = _knob_live(records)
        status = "LIVE" if live else "NOT LIVE (knob may be a no-op)"
        print(f"knob liveness [{label}]: {status} — {detail}")
        if not live:
            any_flag = True
    print()
    if any_flag:
        print(
            "RESULT: at least one arm falls outside the noise band or a knob "
            "is not live — investigate before trusting the head-vs-base delta."
        )
    else:
        print(
            "RESULT: all arms within the noise band and knobs live; no "
            "regression signal from this benchmark."
        )
    return 0


def _print_arm_records(records):
    for rec in records:
        print(
            f"  {rec['ref']:<16} {rec['variant']:<10} {rec['approx']:<10} "
            f"compile={rec['compile_ms']:>8.1f} ms  "
            f"run={rec['run_us_mean']:>9.2f} ± {rec['run_us_std']:<7.2f} µs  "
            f"engaged={rec['engaged']} ({rec['engagement_detail']})"
        )


# ── Git-ref mode ──────────────────────────────────────────────────────────


def _run_cmd(cmd, cwd=None, env=None):
    return subprocess.run(cmd, cwd=cwd, env=env, text=True, capture_output=True, check=True)


def _git(ref, cwd):
    return _run_cmd(["git", "rev-parse", ref], cwd=cwd).stdout.strip()


def _run_bench_in_worktree(wt: Path, label: str, n_warmup: int, n_repeats: int, out: Path) -> Path:
    """Run the tiny benchmark against a worktree's tengri and write ``out``.

    The harness comes from this checkout; the worktree's ``src`` leads the
    import path, so only the code under test changes between arms and a ref
    that predates the harness script needs no install of its own.
    """
    env = dict(os.environ)
    env["JAX_PLATFORMS"] = env.get("JAX_PLATFORMS", "cpu")
    env["PYTHONPATH"] = os.pathsep.join([str(wt / "src"), env.get("PYTHONPATH", "")])
    _run_cmd(
        [
            sys.executable,
            str(SCRIPT_PATH),
            "--run-here",
            label,
            "--n-warmup",
            str(n_warmup),
            "--n-repeats",
            str(n_repeats),
            "--out",
            str(out),
        ],
        cwd=wt,
        env=env,
    )
    return out


def compare_refs(ref_a: str, ref_b: str, n_warmup: int, n_repeats: int, aa: bool, out_dir: Path):
    """Check out ref_a and ref_b in separate worktrees, run the tiny bench on
    each, write result files, and print the comparison table.

    With ``aa`` the base arm runs a second time and the noise band is measured
    from the two base result files.
    """
    repo = Path.cwd()
    ref_a_full = _git(ref_a, repo)
    ref_b_full = _git(ref_b, repo)

    worktrees = []
    result_files = []
    try:
        for ref, label in ((ref_a_full, "base"), (ref_b_full, "head")):
            wt = Path(tempfile.mkdtemp(prefix=f"tengri-bench-{label}-"))
            _run_cmd(["git", "worktree", "add", "--detach", str(wt), ref], cwd=repo)
            worktrees.append(wt)
            result_files.append(
                _run_bench_in_worktree(
                    wt, label, n_warmup, n_repeats, wt / "bench" / "results" / f"{label}.jsonl"
                )
            )

        base_records = _load_results(result_files[0])
        head_records = _load_results(result_files[1])

        print(f"base ref: {ref_a} ({ref_a_full[:12]})")
        print(f"head ref: {ref_b} ({ref_b_full[:12]})")
        print()
        _print_arm_records(base_records)
        print()
        _print_arm_records(head_records)
        print()

        noise_band = DEFAULT_NOISE_BAND
        if aa:
            # A/A is base-vs-base: the base arm runs a second time and the
            # band is measured from the two base result files.
            aa_file = _run_bench_in_worktree(
                worktrees[0],
                "base",
                n_warmup,
                n_repeats,
                worktrees[0] / "bench" / "results" / "base-aa.jsonl",
            )
            aa_rows = _compare_arms(base_records, _load_results(aa_file))
            print("=== A/A arm (base vs base) ===")
            # Print A/A with 0 noise band so every difference is visible;
            # the actual band is computed from the deviations.
            _print_table(aa_rows, noise_band=0.0, aa=True, show_flags=False)
            noise_band = _noise_band_from_aa(aa_rows)
            print(f"measured A/A noise band: ±{noise_band:.1%}\n")

        rows = _compare_arms(base_records, head_records)
        return _print_table(rows, noise_band, aa=aa)
    finally:
        for wt in worktrees:
            _run_cmd(["git", "worktree", "remove", "--force", str(wt)], cwd=repo)


# ── "run here" mode (used inside a worktree) ─────────────────────────────


def run_here(label: str, n_warmup: int, n_repeats: int, out: Path):
    """Run both approx arms in the current checkout and write one result file."""
    records = []
    for approx, _name in ((None, "exact"), (WavePrecomp(), "precomp")):
        records.extend(_run_trials(label, approx, n_warmup, n_repeats))
    _write_results(out, records)
    _print_arm_records(records)
    return 0


# ── Compare two result files ─────────────────────────────────────────────


def compare_results(file_a: Path, file_b: Path, noise_band: float, aa_results: Path | None = None):
    """Compare two result files and print the table.

    ``aa_results`` is a second run of the base arm (A/A): when given, the noise
    band is measured from the two base files instead of using ``noise_band``.
    """
    base_records = _load_results(file_a)
    head_records = _load_results(file_b)
    _print_arm_records(base_records)
    print()
    _print_arm_records(head_records)
    print()

    if aa_results is not None:
        aa_rows = _compare_arms(base_records, _load_results(aa_results))
        print("=== A/A arm (base vs base) ===")
        # Print A/A with 0 noise band so every difference is visible; the
        # actual band is computed from the deviations.
        _print_table(aa_rows, noise_band=0.0, aa=True, show_flags=False)
        noise_band = _noise_band_from_aa(aa_rows)
        print(f"measured A/A noise band: ±{noise_band:.1%}\n")

    rows = _compare_arms(base_records, head_records)
    return _print_table(rows, noise_band, aa=aa_results is not None)


def get_parser():
    """Create the argument parser for the benchmark script."""
    parser = argparse.ArgumentParser(
        description="Compare predict_photometry forward/gradient cost between "
        "two git refs or two result files (base-vs-head for PRs)."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--refs", nargs=2, metavar=("REF_A", "REF_B"), help="two git refs to check out and compare"
    )
    group.add_argument(
        "--results",
        nargs=2,
        metavar=("FILE_A", "FILE_B"),
        help="two result JSONL files to compare",
    )
    group.add_argument(
        "--run-here", metavar="LABEL", help="run both arms in this checkout and write results"
    )
    parser.add_argument(
        "--n-warmup", type=int, default=2, help="warmup calls before timing (default 2)"
    )
    parser.add_argument(
        "--n-repeats",
        type=int,
        default=20,
        help="steady-state timing repeats per trial (default 20)",
    )
    parser.add_argument(
        "--out",
        metavar="FILE",
        help="result JSONL path (with --run-here; default bench/results/<label>.jsonl)",
    )
    parser.add_argument(
        "--noise-band",
        type=float,
        default=DEFAULT_NOISE_BAND,
        help=f"flag head/base ratio outside ±this fraction (default {DEFAULT_NOISE_BAND:.0%})",
    )
    parser.add_argument(
        "--aa",
        action="store_true",
        help="with --refs: run the base arm a second time and measure the "
        "noise band from the two base runs",
    )
    parser.add_argument(
        "--aa-results",
        metavar="FILE",
        help="with --results: second base result file; the noise band is "
        "measured from the two base files",
    )
    return parser


def main(argv=None) -> int:
    parser = get_parser()
    args = parser.parse_args(argv)

    if args.run_here is not None and args.aa_results is not None:
        parser.error("--run-here and --aa-results are mutually exclusive")

    if args.run_here is not None:
        out = Path(args.out) if args.out else Path(f"bench/results/{args.run_here}.jsonl")
        return run_here(args.run_here, args.n_warmup, args.n_repeats, out)

    if args.results is not None:
        if args.aa:
            parser.error(
                "--aa is not valid with --results; pass the second base run with --aa-results FILE"
            )
        return compare_results(
            Path(args.results[0]),
            Path(args.results[1]),
            args.noise_band,
            aa_results=Path(args.aa_results) if args.aa_results else None,
        )

    if args.aa_results is not None:
        parser.error("--aa-results is only valid together with --results")

    # --refs mode
    out_dir = Path("bench/results")
    return compare_refs(
        args.refs[0], args.refs[1], args.n_warmup, args.n_repeats, args.aa, out_dir
    )


if __name__ == "__main__":
    raise SystemExit(main())

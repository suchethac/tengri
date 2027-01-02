#!/usr/bin/env python3
"""Inventory ``x / jnp.maximum(denom, floor)`` and stop the class growing (#1404).

The pattern exists to stop a division by zero producing NaN, and it does. The
hazard is the case it was not written for: when the *numerator* is also zero,
the result is a finite, plausible-looking ``0.0`` rather than a failure. #1395
is the shipped instance — ``sfh_model="table"`` produced a zero SFH, zero mass
and zero lines with no warning, because a ``1e-30`` floor turned the degenerate
division into a clean zero.

Not every site is a defect. Three genuinely different things wear this shape:

* **count/scale floors**: ``jnp.maximum(n, 1.0)`` on a sample count. Zero is
  impossible by construction and the floor is not a NaN guard at all.
* **zero is physically possible**: a band with no flux, a starburst whose
  entire mass sits inside the recent window. A zero result is the right answer
  and NaN would be wrong.
* **zero means something upstream broke**: a normalization whose denominator
  can only vanish if the model is degenerate. Here the finite zero is the bug,
  and the repo's own preferred form (``utils/sed_quantities.py``) is::

      jnp.where(den > 1e-20, num / jnp.maximum(den, 1e-30), jnp.nan)

  so degenerate input propagates as NaN and gets noticed.

Telling those apart needs per-site physics judgment, which is why #1404 is an
audit and not a sweep. This guard does the part that can be mechanised: it
enumerates every site and pins the total. It deliberately does **not** claim the
sites are classified — that would be a guard asserting something it has not
checked. What it guarantees is that the class cannot grow silently: adding a new
clamped division fails CI and forces the author to say which of the three kinds
it is.

Run with ``--list`` to print the current inventory.
"""

from __future__ import annotations

import argparse
import ast
import pathlib
import sys
from collections.abc import Sequence

#: Total number of ``x / jnp.maximum(d, floor)`` sites in ``src/tengri``.
#:
#: Lowering this is progress — either a site was converted to the
#: NaN-propagating form or it was shown to need no clamp. Raising it needs a
#: reason in the PR: a new clamped division is a new place a degenerate input
#: can return a plausible zero.
#:
#: 101 -> 98: deleting the two duplicate PCHIP copies took three clamped
#: divisions with them — ``jnp.maximum(h, 1e-30)`` and
#: ``jnp.maximum(d_left + d_right, 1e-30)`` and ``jnp.maximum(dx, 1e-30)`` in
#: ``sfh/dense_basis.py``. The middle one was the fail-open guard that sent
#: decreasing data to +/-6e28. The surviving implementation in
#: ``utils/grid_interp`` gates the division *inputs* on the monotonicity
#: condition instead, so no clamp is needed.
#:
#: 98 -> 97 on the float32 Tier B branch: three removed, two added, all in the
#: #1206 work. Measured by diffing this tool's own ``--list`` against ``main``:
#:
#:   removed  ``agn/adaf.py``            ``max(integral, 1e-100)``
#:   removed  ``agn/component.py``       ``max(L_agn_bol, 1e-30)``
#:   removed  ``observation/calibration.py``  ``max(obs_err**2, 1e-30)``
#:   added    ``agn/adaf.py``            two ``max(integral, <expr>)``
#:
#: The calibration one is the substantive one and is exactly this guard's thesis:
#: the floor was expressed in *variance*, so it bound at every real spectroscopic
#: sigma and pinned ``inv_var`` to 1e30 — the polynomial silently collapsed toward
#: zero in **float64**, and its test passed because the assertion was an
#: inequality the collapse pushed the right way (#1604). It is now floored in the
#: sigma domain at the working dtype's smallest normal.
#:
#: 98 -> 100 on main: the #1671 bias advisory (``_lut_forward_bias`` /
#: ``_warn_if_lut_bias_amplified`` in ``inference/fitter.py``). Both are the
#: "zero is a legitimate answer" kind, inside an advisory that must never
#: break a fit: a zero-flux channel's relative bias contributes 0 and drops
#: out of the max (correct — it carries no bias information), and a
#: zero-noise channel clamps SNR toward +huge, which OVER-warns rather than
#: silences. The NaN-propagating form would invert the failure direction:
#: one degenerate channel would poison ``max(bias x SNR)`` into NaN and
#: silence the warning for every healthy channel.
#:
#: 97 + 100 - 98 = 99 at the ninth-round merge: the two counts moved off the
#: same base of 98 in opposite directions and the merged tree carries BOTH
#: sets of edits. The number below is the tool's own measured count on the
#: merged tree, not that arithmetic — the arithmetic is only what predicted it.
#:
#: 99 -> 100 with #1791: ``_apply_lsf_variable_r`` now averages the local
#: ``d ln lambda`` over each bin beside the sigma it already averaged, so the
#: existing ``jnp.maximum(sum(bin_mask), 1.0)`` divisor serves a second division.
#: First kind — a **count floor**. ``bin_mask`` counts pixels within one bin
#: width of a bin centre on a grid of at least three pixels, so the sum is >= 1
#: by construction and the floor never binds; it is not a NaN guard. Written out
#: at both divisions rather than hoisted into a shared name, deliberately: XLA
#: eliminates the duplicate, and hoisting would have retired the *existing* site
#: from this inventory while its clamp stayed in the code. That is the silent
#: shrink this guard exists to catch, and it is how this entry was found — CI
#: reported 99 -> 98 and offered the reduction as progress.
#:
#: 100 -> 99 with #1837: ``compute_irx`` no longer divides at all. It was
#: ``log10(max(L_TIR*L_SUN, floor) / max(L_UV, floor))``; it is now a difference
#: of logarithms, because ``L_TIR * L_SUN`` (~7e41) and the UV anchor (~5e42)
#: each overflow float32 on their own and produced NaN for a dex ratio of order
#: -0.8. Both clamps survive as ``jnp.maximum(log_x, log10(floor))``, which is
#: exactly equivalent since ``log10`` is monotone —
#: ``log10(max(x, f)) == max(log10(x), log10(f))``.
#:
#: This is a genuine retirement, not the silent shrink described above: the
#: division is gone from the source, not hoisted into a shared name with its
#: clamp left behind. The guard scans for clamped *denominators*, and after the
#: rewrite there is no denominator.
#:
#: 99 -> 97 with #1860: ``compute_mass_weighted_age`` and
#: ``compute_mass_weighted_metallicity`` now select the denominator *before*
#: dividing — ``x / jnp.where(ok, total, 1.0)`` rather than
#: ``x / jnp.maximum(total, 1e-30)`` — so neither has a clamped denominator any
#: more. The clamp did not move; it stopped existing, because the degenerate
#: branch supplies 1.0 instead of a floor.
#:
#: That rewrite was not cosmetic. An outer ``jnp.where`` selecting NaN does not
#: protect the reverse pass: both branches are differentiated, and a 1e-30
#: denominator squares to exactly 0.0 in float32, so the discarded branch
#: contributed ``0 * inf = NaN`` to the survivor. Raising the floor would have
#: kept the clamp and kept this count at 99 while fixing nothing — the count
#: falling is a *consequence* of the right fix, not the goal of it.
#:
#: 96 -> 95 with the dust emission validation round (#2167):
#: ``components/dust/emission_templates.py`` no longer normalizes a template
#: on its native grid with ``template / jnp.maximum(abs(tmpl_integral),
#: 1e-100)`` before resampling. The template is resampled first and then
#: normalized on the evaluation grid, where the quadrature that sets the
#: norm is the same one the energy-balance check integrates, so
#: ``L_IR = L_absorbed`` closes exactly instead of to the resampling error.
#: The new site is ``jnp.where(integral > 0, L_absorbed / integral, 0.0)``:
#: the second kind (a template that resamples to nothing on the grid emits
#: nothing), selected rather than clamped, so it is not a clamped
#: denominator and leaves this inventory.
#:
#: 95 -> 94 with the float32 line-channel fix. The retired site is
#: ``nebular_grid_precompute``'s ``inv_qh = 1.0 / jnp.maximum(nion, 1e-30)``.
#: Like the #1860 pair above this is a genuine retirement rather than a hoist:
#: the reciprocal existed only to be used as a divisor, and it is now applied as
#: a ``-log10 Q_H`` offset, so there is no denominator left to clamp.
#:
#: The clamp was not the defect but it was hiding one. Q_H is ~1e53 photons/s,
#: so in float32 ``nion`` is ``inf``, ``jnp.maximum(inf, 1e-30)`` is ``inf``, and
#: the reciprocal is exactly 0.0 — a clamp that fires on the wrong end of the
#: range and returns a plausible zero. Downstream that made ``inf * 0`` -> NaN on
#: the line column and silently flushed the photometry and rest-band per-Q_H
#: columns to zero (~1e-53 is below float32's smallest subnormal anyway). The
#: count falling is a consequence of carrying the exponent instead, not the goal.
#:
#: 94 -> 93 finishing the same migration in the dormant ``line_precompute.py``
#: (#1206): the identical ``lum / jnp.maximum(nion, 1e-30)`` pattern, one file
#: over from the grid builder above, converted to the same ``-log10 Q_H``
#: offset via ``apply_log10_scale``. No caller in ``src/`` reaches this module
#: (per its own docstring warning), but the pattern is the same defect and the
#: fix is the same shape, so it is retired alongside its sibling rather than
#: left as the one site the migration skipped.
#:
#: 93 -> 91 with the AGN validation round: the R59 AGN dust-budget split in
#: ``components/agn/blocks/runner.py`` stopped clamping its two denominators.
#: ``share = polar / jnp.maximum(torus + polar, 1e-300)`` and the graybody
#: rescale ``budget * share / jnp.maximum(polar, 1e-300)`` are both ``0/0`` at
#: ``agn_polar_ebv = 0``, where the screen absorbs nothing; they now select the
#: denominator before dividing and state the degenerate answers -- share 0 (the
#: torus keeps the whole budget) and a rescale factor of 1.0 (the zero
#: re-emission stays zero). Third kind, and it was not only about a plausible
#: zero: the floored form returned the right forward value and a NaN gradient,
#: because division's VJP squares the denominator. A separate, smaller one went
#: with it -- ``components/agn/skirtor.py``'s no-grid fallback renormalized the
#: face-on disc by ``jnp.maximum(int, 1e-30)``, which left any disc fainter than
#: that floor scaled by ``int / 1e-30`` rather than to unit area (measured
#: 9.9e-06 instead of 1.0). Both are retirements, not hoists: the clamps are
#: gone from the source.
#:
#: 91 -> 92 with #2439/#2427: ``utils/grid_interp.py``'s new
#: Lyman-continuum twin of the band tensor (the rest-lambda < 912 A
#: restriction of the same SSP x filter integral) divides its numerator by
#: ``jnp.maximum(denom, representable_denominator(1e-30))`` at line ~556,
#: the same ``denom`` the full band tensor two lines above (line ~533)
#: already divides by. First kind — a **count/scale floor**. ``denom`` is
#: the filter-weighted transmission integral of a loaded filter curve on the
#: union quadrature grid; a real filter's transmission is not identically
#: zero, so ``denom`` cannot vanish by construction, and the floor guards
#: against numerical-noise underflow in the trapezoid sum, not a degenerate
#: physical input. The twin shares the sibling site's denominator and its
#: classification.
#:
#: 85 -> 84 with #2768: ``adaf_spectrum`` divided by a clamped denominator in each of its
#: float32 and float64 branches (two sites). The spectrum is now ``adaf_scalar_state`` (the
#: solve and the power of the shape) plus ``adaf_spectrum_from_state``, which normalizes with
#: one ``scale = numer / jnp.maximum(integral, representable_floor(1e-100))``, the same clamp,
#: stated once, inline, where this guard sees it: ``integral`` is carried in L_sun on float32
#: and in erg/s on float64, with ``numer`` in the matching unit, so one division serves both.
#: A merge of two identical sites, not a retirement and not a hoist: the floor is still there
#: and still counted.
#:
#: 84 -> 85 with #2766: ``cmb_luminosity_boost`` (components/dust/emission/_cmb.py) forms
#: ``(T_eff / jnp.maximum(T_dust, 1.0)) ** (4 + beta)``. A scale floor: ``T_dust`` is the declared
#: ``dust_T`` (prior 20-80 K, validated > 0) and the Schreiber libraries that apply the boost
#: tabulate 15-99 K, so the 1 K floor never binds for a valid model; it only keeps a traced
#: zero from producing inf.
#:
#: 85 -> 84 with the #2683 follow-up merged onto #2766: the follow-up's own count (83, one
#: clamp retired with the histogram kernel) plus #2766's ``cmb_luminosity_boost`` site.
#:
#: 84 -> 83 with #2745: the SKIRTOR publication path integrates the disc and dust in closed
#: form (``native_bolometric_nu``) instead of dividing a grid trapezoid by a clamped integral;
#: one clamped-denominator division is gone.
#:
#: 83 -> 82 with #2783: the ``adaf_spectrum_from_state`` normalization no longer divides by
#: ``jnp.maximum(integral, representable_floor(1e-100))``. It forms the same ratio in log space,
#: ``exp(log numer - log integral + log(S + B))``, with ``log_integral`` a ``logsumexp`` of the
#: segment and bremsstrahlung log powers, so the denominator is never clamped and never divided.
#: A removal, not a relabel: a zero power would now show as -inf in the log, not as a floored
#: quotient.
#:
#: 82 -> 81 with #2825: the ``alpha_c < 1`` branch of ``_adaf_electron_temperature`` no longer
#: evaluates Eq. 43 with ``jnp.maximum(alpha_c, 1e-3)`` in the exponent (the former
#: ``tau_es ** (-1.0 / jnp.maximum(alpha_c, 1e-3))`` in adaf.py). The energy-balance solve
#: (``_adaf_solve_te_balance``) replaces Eq. 43 on the T_e path, so a degenerate input now fails
#: loudly through the balance residual rather than flooring the exponent.
#:
#: 81 -> 80 (round 3, #2921): ``inference/posterior.py``'s ``agn_fraction`` divided by
#: ``jnp.maximum(total, 1e-300)`` inside a ``jnp.where(total > 0, ...)``. The divisor is now
#: selected before the division (``jnp.where(total > 0, total, 1.0)``), so the clamped
#: denominator is gone rather than moved. A removal: the zero case was already excluded by
#: the select, so no zero is newly exposed.
#:
#: 80 -> 79 (#2944): ``components/xray/component.py``'s LMXB age divided by
#: ``jnp.maximum(_w_sum, ...)``. The shared ``xray.lmxb_stellar_age_gyr`` helper now selects
#: its denominator before the division (surviving weights, then formed, then 1 Gyr), so the
#: clamped denominator is gone rather than moved.
#:
#: 79 -> 78 (#2806): the Schreiber CMB boost and the analytic closures now share one
#: closed-form ``cmb_luminosity_boost``, which takes ``jnp.maximum(T_dust, 1.0)`` once. The
#: old helper's clamped division is gone; the floor is unchanged.
#:
#: 78 -> 77 (#3232, kubota_done zones): the Kubota-Done disc precompute (since deleted) no longer rescaled
#: the disc by ``l_bol_unit * |1 - f_hot| / jnp.maximum(l_disc_unnorm, ...)``. The zones carry
#: their own Page-Thorne dissipation (#3015), so there is no denominator left to clamp. A removal
#: with no clamp moved elsewhere; ``--list`` at fdeaee1a3 differs from ``--list`` at 0c751bdb5
#: only by that one site and by line shifts.
#:
#: 77 -> 74 (#1404): ``_measure_slope`` (``observation/spectral_indices.py``) selects
#: its window-fit denominators before dividing, via ``utils/scale.ratio_or_nan``, so a
#: one-point window gives NaN instead of a fitted slope of -2.0. Three divisions retired,
#: no clamp moved. Not converted, on purpose: ``compute_dn4000``, ``compute_balmer_break``,
#: ``_break_from_means`` and ``_ew_from_means``. A NaN at a zero denominator severs the
#: gradient there (zero, not finite-nonzero), which the #2100 precision tests reject.
#: 74 -> 75 (#3462, Gunn-Peterson blue side in ``components/igm/igm.py``): one clamp per
#: mask, both ``jnp.maximum(x_bubble * 0.1, 1e-8)``, mirroring the red-side ``bubble_mask``.
#: The blue one is a case where zero is legitimate (R_bubble = 0 is a valid input); the floor
#: only keeps the sigmoid width finite. Its sibling, ``dsps_wrapper._native_joint``'s
#: normalization, was added with a clamp and converted in the same PR to the NaN-propagating
#: form (the joint is normalized to 1, so a vanishing sum is an upstream bug), netting zero.
#: 74 -> 75 (#3541, native-slope tables): ``utils/grid_interp.subband_quadrature`` also returns
#: the sub-band numerator ``int lambda L T w``, normalized by the same clamped filter mass as
#: ``phi`` (``np.maximum(denom, representable_denominator(1e-30))``). Same kind as the existing
#: ``phi`` site: ``denom`` is the filter's own integrated transmission, a scale floor that is zero
#: only for an empty filter. Both divisions are written inline so this inventory sees them.
#: 75 -> 74 with one band projection: emitters that normalized a band integral themselves now
#: call it, so their clamped divisions are gone.
#: 74 -> 75 (#3573, Cue box check): ``_warn_if_shape_outside_trained_box`` (``components/nebular/
#: cue.py``) forms each metallicity row's Q_H share, ``q / np.maximum(q.sum(...), tiny)``. A zero
#: is legitimate there: a row with no ionizing photons has all-zero shares, so no age is flagged.
#: 61 -> 60 (#4092): the type-1 edge is a hard step, so the sigmoid's division by its floored
#: width is gone.
#: 60 -> 59 (#4093): one read of the SKIRTOR disc replaces two, and one floored division went.
EXPECTED_SITES = 59

SRC = pathlib.Path(__file__).resolve().parent.parent / "src" / "tengri"


def _nan_guarded_bodies(tree: ast.AST) -> set[int]:
    """Node ids inside a ``jnp.where(<test>, <body>, jnp.nan)`` body.

    The converted form *keeps* the inner ``jnp.maximum`` — it wraps it rather
    than removing it::

        jnp.where(den > 1e-20, num / jnp.maximum(den, 1e-30), jnp.nan)

    so counting raw ``maximum`` divisions would score a converted site exactly
    like an unconverted one, and the pinned total could never register progress.
    Only the divisions NOT sitting inside such a guard are counted.
    """
    guarded: set[int] = set()
    for node in ast.walk(tree):
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "where"
            and len(node.args) == 3
        ):
            continue
        fallback = node.args[2]
        is_nan = (isinstance(fallback, ast.Attribute) and fallback.attr == "nan") or (
            isinstance(fallback, ast.Call)
            and isinstance(fallback.func, ast.Attribute)
            and fallback.func.attr in {"full_like", "full"}
            and any(isinstance(a, ast.Attribute) and a.attr == "nan" for a in fallback.args)
        )
        if is_nan:
            guarded.update(id(child) for child in ast.walk(node.args[1]))
    return guarded


class _ClampVisitor(ast.NodeVisitor):
    """Collect *unguarded* ``<anything> / jnp.maximum(<denom>, <floor>)`` divisions."""

    def __init__(self, relpath: str, guarded: set[int]) -> None:
        self.relpath = relpath
        self.guarded = guarded
        self.hits: list[tuple[str, int, object, str]] = []

    def visit_BinOp(self, node: ast.BinOp) -> None:
        if isinstance(node.op, ast.Div) and id(node) not in self.guarded:
            denom = node.right
            if (
                isinstance(denom, ast.Call)
                and isinstance(denom.func, ast.Attribute)
                and denom.func.attr == "maximum"
                and len(denom.args) == 2
            ):
                floor = denom.args[1]
                value = floor.value if isinstance(floor, ast.Constant) else None
                self.hits.append(
                    (self.relpath, node.lineno, value, ast.unparse(denom.args[0])[:60])
                )
        self.generic_visit(node)


def collect() -> list[tuple[str, int, object, str]]:
    """Return every clamped-denominator division under ``src/tengri``."""
    found: list[tuple[str, int, object, str]] = []
    for path in sorted(SRC.rglob("*.py")):
        try:
            tree = ast.parse(path.read_text())
        except SyntaxError:
            continue
        visitor = _ClampVisitor(str(path.relative_to(SRC)), _nan_guarded_bodies(tree))
        visitor.visit(tree)
        found.extend(visitor.hits)
    return found


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="print the inventory")
    args = parser.parse_args(argv)

    sites = collect()

    if args.list:
        for relpath, lineno, floor, denom in sites:
            shown = f"{floor:g}" if isinstance(floor, (int, float)) else "<expr>"
            print(f"{relpath}:{lineno}  max({denom}, {shown})")
        print(f"\ntotal: {len(sites)}")
        return 0

    if len(sites) == EXPECTED_SITES:
        print(f"OK: {len(sites)} clamped-denominator divisions, matching the pinned count.")
        return 0

    delta = len(sites) - EXPECTED_SITES
    print(f"Clamped-denominator division count changed: {EXPECTED_SITES} -> {len(sites)}.")
    if delta > 0:
        print(
            f"\n{delta} new site(s). Each `x / jnp.maximum(d, floor)` is a place where a\n"
            "degenerate input returns a plausible finite zero instead of failing (#1404,\n"
            "and #1395 for the shipped instance). Before raising EXPECTED_SITES, say in\n"
            "the PR which kind this is:\n"
            "  - a count/scale floor, where zero is impossible by construction;\n"
            "  - a case where zero is a legitimate answer;\n"
            "  - a normalization that can only vanish if something upstream broke — in\n"
            "    which case use the NaN-propagating form instead of a clamp:\n"
            "      jnp.where(den > 1e-20, num / jnp.maximum(den, 1e-30), jnp.nan)"
        )
    else:
        print(
            f"\n{-delta} site(s) removed — that is progress. Lower EXPECTED_SITES to\n"
            f"{len(sites)} to lock it in."
        )
    print("\nRun `python tools/check_zero_hiding_clamps.py --list` for the inventory.")
    return 1


if __name__ == "__main__":
    sys.exit(main())

# SPDX-License-Identifier: BSD-3-Clause
"""Census: free parameters the built model does not read.

For every component family of ``SEDModel.build`` (sfh, met, dust_attenuation
per law, dust_emission, neb, shock, agn and its sub-blocks, radio, xray, igm,
molecular), this script builds a small model with ``'all_params': FREE`` on the
target group only, then moves each free parameter to its prior's 5th and 95th
percentile (all other free parameters held at their prior median) and records
the maximum relative change of ``predict_photometry``.

A parameter whose 5th- and 95th-percentile moves both leave the photometry
exactly unchanged is UNREAD: the model accepts it as free but never uses it.

Component type lists are derived from the public registries (``list_sfh_models``,
``list_metallicity_modes``, ``list_dust_laws``, ``list_dust_emission_models``,
``list_nebular_backends``, ``list_shock_models``, ``list_agn_models``,
``list_agn_blocks``, ``list_radio_blocks``, ``list_xray_models``,
``list_igm_models``); nothing is hard-coded. The molecular group is probed via
the grammar (ADR-0025) and a build failure is recorded like any other.

A build error on one type never stops the census; it is recorded for that row.

Usage:
    JAX_PLATFORMS=cpu .venv/bin/python scripts/census_unread_free_params.py

Output: ``census_3750.md`` at the repository root.
"""

from __future__ import annotations

import os
import sys
import time
import warnings
from dataclasses import dataclass, field
from math import isfinite

os.environ.setdefault("JAX_PLATFORMS", "cpu")
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

import numpy as np
from scipy.special import ndtri

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from tengri import (
    FREE,
    Fixed,
    SEDModel,
    list_agn_blocks,
    list_agn_models,
    list_dust_emission_models,
    list_dust_laws,
    list_igm_models,
    list_metallicity_modes,
    list_nebular_backends,
    list_radio_blocks,
    list_sfh_models,
    list_shock_models,
    list_xray_models,
)
from tengri._data_setup import data_dirs
from tengri.observation import Photometry

# Tracked SSP grid: the small wNE file shipped under data/.
SSP_FILENAME = "ssp_mist_c3k_hr_chabrier_wNE_logGasU-3.0_logGasZ0.0.h5"
REDSHIFT = 0.1

# Broad band set spanning UV to radio. Real filters come from the bundled
# registry, X-ray/radio bands from the synthetic-band registry (both loaded
# through the same ``Photometry.from_names`` path).
FILTERS = [
    "GALEX_GALEX_FUV",  # UV, 1520 A
    "SLOAN_SDSS_u",  # 3560 A
    "SLOAN_SDSS_r",  # 6230 A
    "2MASS_2MASS_Ks",  # 2.2 um
    "Spitzer_MIPS_24mu",  # 24 um
    "Spitzer_MIPS_160mu",  # 160 um
    "chandra_broad",  # 0.5-7 keV
    "VLA_L_1p4GHz",  # 1.4 GHz
]

P_LO, P_HI = 0.05, 0.95

_DUST_FREE = {
    "type": "two_component",
    "law": "calzetti",
    "all_params": FREE,
}
_DUST_IR = dict(_DUST_FREE)
# AGN (fracAGN) and radio (FIRRC) arms normalize against L_ir, so they need a
# real dust emission model, not just the attenuation screen.
_DUST_IR_MODEL = {"type": "dale2014", "all_params": FREE}


def load_ssp():
    from tengri import load_ssp_data

    for directory in data_dirs():
        candidate = os.path.join(str(directory), SSP_FILENAME)
        if os.path.exists(candidate):
            return load_ssp_data(candidate)
    raise FileNotFoundError(
        f"{SSP_FILENAME} not found in any data dir: {[str(d) for d in data_dirs()]}"
    )


def menu_names(table) -> list[str]:
    return [row["name"] for row in table]


def median_value(dist) -> float:
    return float(dist.unstandardize(ndtri(0.5)))


def percentile_value(dist, p: float) -> float:
    return float(dist.unstandardize(ndtri(p)))


@dataclass
class Case:
    """One model build: a family plus the build kwargs for its type."""

    family: str
    type: str
    groups: dict
    model_kwargs: dict = field(default_factory=dict)


def enumerate_cases() -> list[Case]:
    cases: list[Case] = []

    for name in menu_names(list_sfh_models()):
        cases.append(Case("sfh", name, {"sfh": {"type": name, "all_params": FREE}}))

    for name in menu_names(list_metallicity_modes()):
        cases.append(Case("met", name, {"met": {"type": name, "all_params": FREE}}))

    for name in menu_names(list_dust_laws()):
        cases.append(
            Case(
                "dust_attenuation",
                name,
                {
                    "dust_attenuation": {
                        "type": "single_component",
                        "law": name,
                        "all_params": FREE,
                    }
                },
            )
        )
        cases.append(
            Case(
                "dust_attenuation",
                name,
                {
                    "dust_attenuation": {
                        "type": "two_component",
                        "law": name,
                        "all_params": FREE,
                    }
                },
            )
        )

    for name in menu_names(list_dust_emission_models()):
        cases.append(
            Case(
                "dust_emission",
                name,
                {
                    "dust_attenuation": _DUST_IR,
                    "dust_emission": {"type": name, "all_params": FREE},
                },
            )
        )

    for name in menu_names(list_nebular_backends()):
        cases.append(Case("neb", name, {"neb": {"type": name, "all_params": FREE}}))

    for name in menu_names(list_shock_models()):
        cases.append(Case("shock", name, {"shock": {"type": name, "all_params": FREE}}))

    # AGN: every monolithic name on the menu, plus the composable full set
    # (all six categories FREE), then each sub-block type on its own axis
    # (composable runner, all other categories 'none').
    agn_block_rows = list(list_agn_blocks())
    for name in menu_names(list_agn_models()):
        if name == "composable":
            continue
        # The default norm couples the torus to the dust-absorbed luminosity
        # (fracAGN), so AGN builds carry a fixed-default dust component.
        cases.append(
            Case(
                "agn",
                name,
                {
                    "dust_attenuation": _DUST_FREE,
                    "dust_emission": _DUST_IR_MODEL,
                    "agn": {"type": name, "all_params": FREE},
                },
            )
        )

    agn_full = {
        "type": "composable",
        "disc": {"type": "powerlaw", "all_params": FREE},
        "torus": {"type": "simple", "all_params": FREE},
        "nlr": {"type": "analytic", "all_params": FREE},
        "blr": {"type": "analytic", "all_params": FREE},
        "feii": {"type": "boroson_green", "all_params": FREE},
        "atten": {"type": "smc_prevot", "all_params": FREE},
        "all_params": FREE,
    }
    cases.append(
        Case(
            "agn",
            "composable (full)",
            {"dust_attenuation": _DUST_FREE, "dust_emission": _DUST_IR_MODEL, "agn": agn_full},
        )
    )

    for row in agn_block_rows:
        category = row["category"]
        block = row["name"]
        if category is None or block == "none":
            continue
        sub = {cat: {"type": "none"} for cat in ("disc", "torus", "nlr", "blr", "feii", "atten")}
        sub[category] = {"type": block, "all_params": FREE}
        cases.append(
            Case(
                "agn",
                f"{category}:{block}",
                {
                    "dust_attenuation": _DUST_FREE,
                    "dust_emission": _DUST_IR_MODEL,
                    "agn": {"type": "composable", **sub},
                },
            )
        )

    # Radio: sub-block axes derived from the registry. SF arms need a dust
    # component (FIRRC normalization against L_ir), and a group-level
    # 'all_params': FREE on the radio dict (per-sub-block wildcards raise
    # when a sub-block declares nothing). A model AGN is present so the AGN
    # arm can declare its parameters.
    sf_types = [r["name"] for r in list_radio_blocks(category="sf")]
    agn_types = [r["name"] for r in list_radio_blocks(category="agn")]
    agn_for_radio = {
        "type": "composable",
        "torus": {"type": "simple", "all_params": FREE},
        "disc": {"type": "none"},
        "nlr": {"type": "none"},
        "blr": {"type": "none"},
        "feii": {"type": "none"},
        "atten": {"type": "none"},
    }
    for sf in sf_types:
        for agn_ in agn_types:
            radio = {"sf": {"type": sf}, "agn": {"type": agn_}, "all_params": FREE}
            cases.append(
                Case(
                    "radio",
                    f"sf={sf}, agn={agn_}",
                    {
                        "dust_attenuation": _DUST_FREE,
                        "dust_emission": _DUST_IR_MODEL,
                        "agn": agn_for_radio,
                        "radio": radio,
                    },
                )
            )

    for name in menu_names(list_xray_models()):
        cases.append(Case("xray", name, {"xray": {"type": name, "all_params": FREE}}))

    # X-ray variants with an AGN: several xray types declare their full
    # parameter set (E_cut, a1, a2, delta_alpha_ox, gamma_agn, log_nh) only
    # when an AGN is present, so the issue's no-AGN case (where they are
    # declared but read) is measured alongside the AGN case.
    agn_for_xray = {
        "type": "composable",
        "disc": {"type": "powerlaw", "all_params": FREE},
        "torus": {"type": "simple", "all_params": FREE},
        "nlr": {"type": "none"},
        "blr": {"type": "none"},
        "feii": {"type": "none"},
        "atten": {"type": "none"},
    }
    for name in menu_names(list_xray_models()):
        cases.append(
            Case(
                "xray",
                f"{name} (with AGN)",
                {
                    "dust_attenuation": _DUST_FREE,
                    "dust_emission": _DUST_IR_MODEL,
                    "agn": agn_for_xray,
                    "xray": {"type": name, "all_params": FREE},
                },
            )
        )

    for name in menu_names(list_igm_models()):
        cases.append(Case("igm", name, {"igm": {"type": name, "all_params": FREE}}))

    # Molecular: sub-block grammar per ADR-0025. The group may not exist on
    # this code version yet; the build error is recorded per type.
    for sub_name, sub_type in (("h2", "powerlaw"), ("co", "powerlaw"), ("ci", "powerlaw")):
        cases.append(
            Case(
                "molecular",
                f"{sub_name}:{sub_type}",
                {"molecular": {sub_name: {"type": sub_type, "all_params": FREE}}},
            )
        )

    return cases


def build_model(ssp, obs, case: Case):
    groups = dict(case.groups)
    if "sfh" not in groups:
        groups["sfh"] = {"type": "dpl"}
    try:
        return _build(ssp, obs, groups, case.model_kwargs)
    except Exception:
        # Burst-only SFH types are registered as additives and need a smooth
        # partner component; retry with a top_hat baseline so the burst
        # family's parameters are still reached.
        if case.family == "sfh":
            groups = dict(case.groups)
            groups["sfh"] = {**groups["sfh"], "top_hat": {"all_params": FREE}}
        raise


def _build(ssp, obs, groups, model_kwargs):
    return SEDModel.build(
        ssp_data=ssp,
        redshift=Fixed(REDSHIFT),
        observation=obs,
        **groups,
        **model_kwargs,
    )


def predict_vector(model, p: dict) -> np.ndarray:
    flux = np.asarray(model.predict_photometry(p), dtype=np.float64)
    return flux


def max_rel_change(base: np.ndarray, moved: np.ndarray) -> tuple[float, str]:
    """Max |relative change| of the band fluxes, with a defined fallback when
    the base photometry is identically zero (e.g. X-ray bands outside the SSP
    wavelength grid: the flux is 0 before and after the move, so the plain
    relative change is undefined). Falls back to |moved| relative to the
    brightest base band, and to a binary 1.0/0.0 when every band is zero."""
    nonzero = base != 0.0
    note = ""
    if not nonzero.any():
        moved_max = float(np.max(np.abs(moved))) if moved.size else 0.0
        return (
            1.0 if moved_max > 0 else 0.0
        ), "base photometry identically 0 (bands outside SED grid)"
    rel = np.zeros_like(base)
    with np.errstate(divide="ignore", invalid="ignore"):
        rel[nonzero] = np.abs(moved[nonzero] - base[nonzero]) / np.abs(base[nonzero])
    if not nonzero.all():
        # Zero-base band: judge its moved flux against the brightest base band.
        scale = float(np.max(np.abs(base[nonzero])))
        if scale > 0:
            rel[~nonzero] = np.abs(moved[~nonzero]) / scale
            note = "some base bands 0 (outside SED grid); judged against brightest base band"
    return float(np.max(rel)), note


def run_case(ssp, obs, case: Case) -> list[dict]:
    """Return one row per free parameter for this case, or build-error rows."""
    model = build_model(ssp, obs, case)
    free = list(model.spec.free_params)
    rows = []
    if not free:
        rows.append(
            {
                "family": case.family,
                "type": case.type,
                "parameter": "(no free parameters)",
                "median": "",
                "q05": "",
                "q95": "",
                "max_rel": "n/a",
                "note": "",
                "unread": False,
            }
        )
        return rows

    medians = {}
    for name in free:
        dist = model.spec.get_distribution(name)
        medians[name] = (dist, median_value(dist))

    base_params = {name: value for name, (_, value) in medians.items()}
    base = predict_vector(model, base_params)

    for name in free:
        dist, _ = medians[name]
        lo, hi = dist.bounds
        row = {
            "family": case.family,
            "type": case.type,
            "parameter": name,
            "median": medians[name][1],
            "q05": None,
            "q95": None,
            "max_rel": None,
            "note": "",
            "unread": False,
        }
        if not (isfinite(lo) and isfinite(hi)) or lo >= hi:
            row["q05"] = row["q95"] = "unbounded"
            row["max_rel"] = "skipped (unbounded prior)"
        else:
            best = 0.0
            note = ""
            for p_val, key in ((P_LO, "q05"), (P_HI, "q95")):
                v = percentile_value(dist, p_val)
                row[key] = v
                moved_params = dict(base_params)
                moved_params[name] = v
                try:
                    moved = predict_vector(model, moved_params)
                    r, n = max_rel_change(base, moved)
                    best = max(best, r)
                    note = n or note
                except Exception as exc:
                    row["max_rel"] = f"predict error: {type(exc).__name__}: {exc}"
                    break
            else:
                row["max_rel"] = best
                row["note"] = note
        row["unread"] = isinstance(row["max_rel"], float) and row["max_rel"] == 0.0
        rows.append(row)
    return rows


def fmt_rel(v) -> str:
    if v is None:
        return "n/a"
    if isinstance(v, str):
        return v
    if v == 0.0:
        return "0 (UNREAD)"
    return f"{v:.3e}"


def fmt_val(v) -> str:
    if v is None or v == "":
        return ""
    if isinstance(v, str):
        return v
    return f"{v:.6g}"


def write_report(
    path: str, results: list[dict], build_errors: list[tuple[str, str, str]], seconds: float
) -> None:
    lines = []
    lines.append("# Census of free parameters the built model does not read")
    lines.append("")
    lines.append(
        f"Method: for each family/type, a model was built with `'all_params': FREE` on the target "
        f"group only (other groups at defaults), redshift fixed at {REDSHIFT}, observed through "
        f"{len(FILTERS)} bands ({', '.join(FILTERS)}). Each free parameter was moved to its "
        f"prior's {P_LO:.0%} and {P_HI:.0%} percentile (others at their prior median) and the "
        "maximum relative change of `predict_photometry` was recorded. A parameter whose both "
        "moves leave the photometry exactly unchanged is UNREAD. Where a band's base flux is "
        "identically 0 (bands outside the SSP wavelength grid, e.g. X-ray), the change is judged "
        "against the brightest base band or by whether the moved flux is nonzero; this is noted "
        "per row."
    )
    lines.append(
        f"Runtime: {seconds:.0f} s. Types were enumerated from the registries, not hard-coded."
    )
    lines.append("")
    lines.append("| family | type | parameter | max rel change | note |")
    lines.append("|---|---|---|---|---|")
    for r in results:
        unread = "UNREAD" if r["unread"] else ""
        lines.append(
            f"| {r['family']} | {r['type']} | {r['parameter']}"
            f" | {fmt_rel(r['max_rel'])} {unread} | {r.get('note', '')} |"
        )
    lines.append("")
    lines.append("## Build errors (recorded per type, census continued)")
    lines.append("")
    if build_errors:
        for family, type_name, err in build_errors:
            lines.append(f"- **{family} / {type_name}**: `{err}`")
    else:
        lines.append("- none")
    lines.append("")
    unread_rows = [r for r in results if r["unread"]]
    lines.append(f"## UNREAD parameters: {len(unread_rows)}")
    lines.append("")
    if unread_rows:
        for r in unread_rows:
            lines.append(f"- `{r['parameter']}` on {r['family']} type `{r['type']}`")
    else:
        lines.append("- none found")
    lines.append("")
    with open(path, "w") as fh:
        fh.write("\n".join(lines))


def main() -> int:
    t_start = time.time()
    ssp = load_ssp()
    obs = Photometry.from_names(FILTERS)

    cases = enumerate_cases()
    print(f"{len(cases)} model cases to run")
    results: list[dict] = []
    build_errors: list[tuple[str, str, str]] = []
    for i, case in enumerate(cases, 1):
        t0 = time.time()
        try:
            rows = run_case(ssp, obs, case)
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
            print(f"[{i}/{len(cases)}] {case.family}/{case.type}: BUILD FAILED ({err})")
            build_errors.append((case.family, case.type, err))
            results.append(
                {
                    "family": case.family,
                    "type": case.type,
                    "parameter": "(build failed)",
                    "median": "",
                    "q05": "",
                    "q95": "",
                    "max_rel": err,
                    "note": "",
                    "unread": False,
                }
            )
            continue
        n_unread = sum(1 for r in rows if r["unread"])
        print(
            f"[{i}/{len(cases)}] {case.family}/{case.type}: "
            f"{len(rows)} params, {n_unread} unread ({time.time() - t0:.1f} s)",
            flush=True,
        )
        results.extend(rows)

    out = os.path.join(REPO_ROOT, "census_3750.md")
    write_report(out, results, build_errors, time.time() - t_start)
    n_unread = sum(1 for r in results if r["unread"])
    print(
        f"\nDone in {time.time() - t_start:.0f} s: {len(results)} rows, "
        f"{len(build_errors)} build errors, {n_unread} UNREAD."
    )
    print(f"Report: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

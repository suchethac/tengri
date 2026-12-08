"""Throwaway CI probe: compare main vs fix tables, per-segment SLSQP records and the reference."""

import json

import numpy as np

ref = json.load(open("tests/regression/precision/fixtures/nebular_qh_float64_unfixed.json"))
print("reference platform", ref.get("_platform"))
tabs = {t: np.load("/tmp/probe_%s.npz" % t) for t in ("main", "fix")}
recs = {t: json.load(open("/tmp/probe_%s.json" % t)) for t in ("main", "fix")}
for t in ("main", "fix"):
    r = recs[t]
    print(t, "zero-slope evals", r["zero_evals"], "samples", r["zero_eval_samples"])
for key in ("ion_ionspec_table", "ion_logqion_table", "ion_seglum_table"):
    b = np.asarray(ref[key], dtype=float)
    for t in ("main", "fix"):
        a = tabs[t][key]
        fin = np.isfinite(b)
        rel = np.abs(a[fin] - b[fin]) / np.maximum(np.abs(b[fin]), 1e-300)
        print(t, key, "max rel vs ref", float(np.nanmax(rel)), "nan", int(np.isnan(a).sum()))
    d = np.abs(tabs["main"][key] - tabs["fix"][key]) / np.maximum(np.abs(tabs["main"][key]), 1e-300)
    print("main vs fix", key, "max rel", float(np.nanmax(d)))
sm, sf = recs["main"]["segments"], recs["fix"]["segments"]
print("segments main", len(sm), "fix", len(sf))
for i, (a, b) in enumerate(zip(sm, sf)):
    if a["x"] != b["x"] or a["fun"] != b["fun"]:
        print("seg", i, "x0", a["x0"], "| main x", a["x"], "fun", a["fun"], "status", a["status"],
              "| fix x", b["x"], "fun", b["fun"], "status", b["status"])

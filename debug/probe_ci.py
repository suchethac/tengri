"""Throwaway CI probe: build the Cue ionizing tables and record every segment fit.

Usage: probe_ci.py SRC_DIR DATA_ROOT TAG
Writes /tmp/probe_TAG.npz (tables) and /tmp/probe_TAG.json (per-segment SLSQP record).
"""

import json
import os
import sys

# The ionspec table cache is keyed on the SSP content and a version, not the source:
# each tree needs its own cache dir or the second run reads the first run's tables.
os.environ["TENGRI_JAX_CACHE_DIR"] = "/tmp/jc_" + sys.argv[3]
sys.path.insert(0, sys.argv[1])
import jax  # noqa: E402,F401
import numpy as np  # noqa: E402
import tengri  # noqa: E402,F401
import tengri.components.nebular.ionizing_spectrum as ion  # noqa: E402
from scipy.optimize import minimize as real_minimize  # noqa: E402
from tengri.components.stellar.sps.dsps_wrapper import load_ssp_data  # noqa: E402

print("module", ion.__file__)
record = {"segments": [], "zero_evals": 0, "zero_eval_samples": []}


def logged_minimize(fun, x0, jac=None, method=None, bounds=None, **kw):
    def f(p):
        v = fun(p)
        if p[0] == 0.0:
            record["zero_evals"] += 1
            if len(record["zero_eval_samples"]) < 5:
                record["zero_eval_samples"].append(["f", float(v)])
        return v

    def g(p):
        gv = jac(p)
        if p[0] == 0.0 and len(record["zero_eval_samples"]) < 5:
            record["zero_eval_samples"].append(["g", [float(q) for q in gv]])
        return gv

    res = real_minimize(f, x0, jac=g, method=method, bounds=bounds, **kw)
    record["segments"].append(
        {
            "x0": [float(q) for q in x0],
            "x": [float(q) for q in res.x],
            "fun": float(res.fun),
            "status": int(res.status),
            "nit": int(res.nit),
            "message": str(res.message),
        }
    )
    return res


import scipy.optimize as _so  # _fit_segment imports minimize locally: patch the source module

_so.minimize = logged_minimize
ssp = load_ssp_data(sys.argv[2] + "/data/fsps_prsc_miles_chabrier.h5", top_z="raw")
wave = np.asarray(ssp.ssp_wave)
flux = np.asarray(ssp.ssp_flux)
lgmet = np.asarray(ssp.ssp_lgmet)
log_age = np.asarray(ssp.ssp_lg_age_gyr) + 9.0
tab = ion.precompute_ionizing_params_table(
    wave, flux, lgmet, ssp_log_age_yr=log_age, max_log_age=8.0
)
tag = sys.argv[3]
res = {}
for key in ("ionspec_table", "logqion_table", "seglum_table"):
    res["ion_" + key] = np.asarray(tab[key])
np.savez("/tmp/probe_%s.npz" % tag, **res)
with open("/tmp/probe_%s.json" % tag, "w") as fh:
    json.dump(record, fh)
nonfinite = sum(1 for s in record["segments"] if not np.isfinite(s["fun"]))
print(
    tag,
    "segments",
    len(record["segments"]),
    "zero-slope evals",
    record["zero_evals"],
    "non-finite fun",
    nonfinite,
)

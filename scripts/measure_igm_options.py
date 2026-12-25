"""#4328/#4521: band and line changes of the asada25 options on a main tree. No values are saved to the repo."""
import json, sys, time
import jax, jax.numpy as jnp, numpy as np
import tengri
from tengri import DEFAULT, Fixed, Observation, Photometry, SEDModel
import tengri.components.igm.igm as igm
import os; assert os.getcwd() in tengri.__file__, tengri.__file__
OPT = sys.argv[1]
_orig = igm._cgm_damping_wing_tau
igm.CGM_WING_MIN_Z = -1.0 if OPT != "main" else igm.CGM_WING_MIN_Z
def weight(z):
    return {"main": lambda z: 1.0, "step6": lambda z: jnp.where(z >= 6.0, 1.0, 0.0),
            "ramp58": lambda z: jnp.clip((z - 5.8) / 0.2, 0.0, 1.0),
            "ramp5": lambda z: jnp.clip(z - 5.0, 0.0, 1.0)}[OPT](z)
if OPT not in ("main", "inoue14"):
    igm._cgm_damping_wing_tau = lambda w, z, *a, **k: weight(z) * _orig(w, z, *a, **k)
TYPE = "inoue" if OPT == "inoue14" else "asada25"
BANDS = ["sdss_i", "sdss_z", "jwst_f070w", "jwst_f090w", "jwst_f115w", "jwst_f150w"]
Z = [4.99, 5.01, 5.2, 5.5, 5.75, 5.85, 5.9, 5.99, 6.01, 6.5, 7.3, 9.0]
if os.environ.get("QUICK"): Z = [5.5, 7.3]
GAL = {"young": dict(tau_gyr=1.0, tau_bc=0.0, tau_diff=0.0), "dusty": dict(tau_gyr=0.3, tau_bc=1.0, tau_diff=0.3)}
ssp = tengri.load_ssp_data(os.environ["SSP"])
obs = Observation(photometry=Photometry.from_names(BANDS))
out = {}
for g, v in GAL.items():
    m = SEDModel.build(ssp_data=ssp, observation=obs, redshift=tengri.Uniform(4.5, 9.5),
        sfh={"type": "delayed", "tau_gyr": Fixed(v["tau_gyr"]), "all_params": Fixed(DEFAULT)},
        dust_attenuation={"type": "two_component", "law": "calzetti", "tau_bc": v["tau_bc"], "tau_diff": v["tau_diff"], "all_params": Fixed(DEFAULT)},
        neb={"type": "cue", "all_params": Fixed(DEFAULT)}, igm={"type": TYPE})
    f = jax.jit(m.predict_photometry)
    for z in Z:
        out[f"{g} {z}"] = np.asarray(f({"redshift": jnp.asarray(z)}), float).tolist()
w0 = igm._WL_LYA; s = 100 / 299792.458
x = np.linspace(-6, 6, 4001); wt = np.exp(-x**2 / 2); wt /= wt.sum()
out["lya"] = {str(z): float(np.sum(wt * np.asarray(igm.igm_transmission(jnp.asarray(w0 * np.exp(s * x) * (1 + z)), z, add_cgm=TYPE == "asada25")))) for z in Z}
json.dump(out, open(sys.argv[2], "w")); print(OPT, "ok")

"""
Rest-frame SED Redshift Invariance
==================================

The rest-frame SED depends only on intrinsic galaxy properties (SFH, dust,
metallicity, nebular, AGN) and is independent of redshift. Redshift only
enters via the observation (wavelength shift, distance dimming, IGM
attenuation). This diagnostic verifies that :meth:`Prediction.rest_sed` returns
the same SED across a range of redshifts for identical intrinsic parameters.

The SFH must be defined in lookback time for this to hold. A delayed or
power-law SFH defined in cosmic time is truncated by the age of the Universe at
each redshift, so its rest-frame SED changes with z by design (it is not a
test failure). The SFH here is a burst at a fixed lookback time, and the metric
is the largest difference from the z = 0 SED, relative to that SED's peak.
"""

import warnings

import jax
import matplotlib.pyplot as plt
import numpy as np

import tengri
from tengri.plot import setup_style

setup_style()
warnings.filterwarnings("ignore", message=".*BakedInBackend.*")

# Build model with free redshift parameter
ssp = tengri.load_ssp("fsps_prsc_miles_chabrier")
obs = tengri.Observation(photometry=tengri.Photometry.from_names(["sdss_g"]))

model = tengri.SEDModel.build(
    ssp,
    observation=obs,
    sfh={
        "type": "tsnorm",
        "all_params": tengri.Fixed(tengri.DEFAULT),
        "peak_lbt_gyr": 0.5,
        "width_gyr": 0.2,
        "log_total_mass": 10.0,
        "skew": 0.0,
        "trunc": 13.0,
    },
    dust_attenuation={
        "law": "power_law",
        "type": "two_component",
        "all_params": tengri.Fixed(tengri.DEFAULT),
        "tau_bc": 0.3,
    },
    neb={"type": "cue", "ionizing_combine": "per_age", "all_params": tengri.Fixed(tengri.DEFAULT)},
    redshift=tengri.Uniform(0.0, 5.0),
)

# Sample baseline parameters at z=0
key = jax.random.PRNGKey(0)
baseline = model.spec.sample(key)

# Redshifts to test
z_vals = np.array([0.0, 0.5, 1.0, 2.0, 3.0, 5.0])

# Compute rest-frame SEDs, varying only redshift
sed_0 = np.asarray(model.predict({**baseline, "redshift": 0.0}).rest_sed())
peak_0 = np.max(np.abs(sed_0))
max_rel_diffs = []
for z in z_vals[1:]:
    sed_z = np.asarray(model.predict({**baseline, "redshift": float(z)}).rest_sed())
    # Largest deviation from the z = 0 SED, as a fraction of its peak
    max_rel_diffs.append(np.max(np.abs(sed_z - sed_0)) / peak_0)

max_rel_diffs = np.array(max_rel_diffs)

# Plot: max relative difference vs redshift
fig, ax = plt.subplots(figsize=(6, 4.2))
ax.semilogy(
    z_vals[1:],
    np.maximum(max_rel_diffs, 1e-16),
    marker="o",
    markersize=8,
    lw=1.5,
    color="C0",
    markerfacecolor="white",
    markeredgewidth=1.5,
)
ax.axhline(
    1e-3, color="gray", linestyle="--", lw=1, alpha=0.5, label=r"$10^{-3}$ (warning threshold)"
)
ax.set_xlabel(r"Redshift $z$")
ax.set_ylabel(r"$\max|\Delta L_\nu| / \max L_\nu$ vs $z=0$")
ax.legend(frameon=False, fontsize=9)
ax.grid(True, alpha=0.3, which="both")

fig.tight_layout()
plt.savefig("plot_diag_redshift_rest_invariance.png", dpi=150, bbox_inches="tight")

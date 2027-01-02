"""
Autodiff gradients vs. finite-difference derivatives: diagnostic verification
==============================================================================

tengri is a differentiable JAX package. Every model gradient ∂L/∂θ computed via
`jax.grad()` should numerically match a central finite-difference approximation.
This diagnostic builds a star-forming model with several free parameters,
defines a chi-squared loss, and compares autodiff vs FD gradients for each
parameter. A mismatch (>1e-3) indicates a non-differentiable operation.
"""

import warnings

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

import tengri
from tengri.plot import setup_style

setup_style()
warnings.filterwarnings("ignore", message=".*BakedInBackend.*")
jax.config.update("jax_enable_x64", True)

# Star-forming model (DPL SFH, two-component dust) at a free redshift; nebular emission fixed.
ssp = tengri.load_ssp("fsps_prsc_miles_chabrier")
obs = tengri.Observation(
    photometry=tengri.Photometry.from_names(["sdss_u", "sdss_g", "sdss_r", "sdss_i"]),
)
model = tengri.SEDModel.build(
    ssp_data=ssp,
    observation=obs,
    sfh={"type": "dpl", "all_params": tengri.FREE},
    dust_attenuation={
        "type": "two_component",
        "law_bc": "calzetti",
        "law_diff": "calzetti",
        "all_params": tengri.FREE,
    },
    dust_emission={"type": "dale2014", "all_params": tengri.Fixed(tengri.DEFAULT)},
    neb={"type": "cue", "ionizing_combine": "per_age", "all_params": tengri.Fixed(tengri.DEFAULT)},
    # met_logzsol is free so the off-target reference point can perturb it.
    met={"type": "delta", "logzsol": tengri.Uniform(-2.0, 0.2)},
    redshift=tengri.FREE,
)

# Generate synthetic observed photometry. The redshift is pinned to a value at which
# the SDSS bands see stars: a prior draw can land beyond z ~ 10, where the Universe is
# too young for the SFH and every band is zero, so the chi-squared and its gradient vanish.
key = jax.random.PRNGKey(42)
p_true = {**model.spec.sample(key), "redshift": 0.1}
photometry_true = model.predict_photometry(p_true)
if not np.all(np.asarray(photometry_true) > 0):
    raise RuntimeError("synthetic photometry is zero in some band: the test would be vacuous")
noise = jnp.ones_like(photometry_true) * 0.05 * photometry_true
photometry_obs = photometry_true + jax.random.normal(key, photometry_true.shape) * noise

# Use off-target parameters to create non-vanishing gradients
p_ref = {**model.spec.sample(jax.random.PRNGKey(99)), "redshift": 0.15}
p_ref["sfh_dpl_log_total_mass"] += 2.0
p_ref["dust_tau_bc"] = jnp.clip(p_ref["dust_tau_bc"] + 1.5, 0, 2.0)
p_ref["met_logzsol"] = jnp.clip(p_ref["met_logzsol"] - 1.0, -2.0, 0.2)


# Objective: reduced chi-squared
def objective(params_dict):
    model_phot = model.predict_photometry(params_dict)
    # Photometry is a flux density of order 1e-27, so the residual is scaled by the
    # noise directly (no absolute offset, which would swamp the noise at this scale).
    residual = (model_phot - photometry_obs) / noise
    return jnp.sum(residual**2) / len(residual)


# Compute autodiff gradients
grad_autodiff = jax.grad(objective)(p_ref)
free_param_names = sorted(model.spec.free_params)
if not any(abs(float(grad_autodiff[k])) > 0 for k in free_param_names):
    raise RuntimeError("all autodiff gradients are zero: the check cannot fail")

# Central finite-difference: eps ~ 1e-3 for float64 (avoids round-off)
eps = 1e-3
grad_fd_dict = {}
for param_name in free_param_names:
    p_plus = {**p_ref, param_name: p_ref[param_name] + eps}
    p_minus = {**p_ref, param_name: p_ref[param_name] - eps}
    grad_fd = (objective(p_plus) - objective(p_minus)) / (2.0 * eps)
    grad_fd_dict[param_name] = float(grad_fd)

# Compute relative errors
rel_errors = {}
worst_param, worst_error = None, 0.0
for param_name in free_param_names:
    g_auto, g_fd = float(grad_autodiff[param_name]), grad_fd_dict[param_name]
    rel_err = abs(g_auto - g_fd) / max(abs(g_fd), abs(g_auto), 1e-300)
    rel_errors[param_name] = rel_err
    if rel_err > worst_error:
        worst_error, worst_param = rel_err, param_name

# Plot
fig, ax = plt.subplots(figsize=(8, 5))
log_rel_errors = np.array([np.log10(rel_errors[p]) for p in free_param_names])
colors = ["C1" if lre > np.log10(1e-3) else "C0" for lre in log_rel_errors]
ax.bar(range(len(free_param_names)), log_rel_errors, color=colors, width=0.6)
ax.axhline(np.log10(1e-3), color="red", ls="--", lw=1.5, label=r"$10^{-3}$ threshold")
ax.set_xticks(range(len(free_param_names)))
ax.set_xticklabels(free_param_names, rotation=45, ha="right")
ax.set_ylabel(r"$\log_{10}$(relative error)")
ax.set_xlabel("Parameter")
ax.legend(frameon=False, fontsize=9)
ax.grid(True, alpha=0.3, axis="y")
fig.tight_layout()
plt.savefig("plot_diag_gradient_finite_difference.png", dpi=150, bbox_inches="tight")

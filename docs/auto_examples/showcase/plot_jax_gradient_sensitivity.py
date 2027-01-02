"""
Automatic differentiation: parameter sensitivities via jax.grad
===============================================================
Compute the sensitivity d(log F) / d(theta) of each photometric band to each
parameter, using exact derivatives from JAX autodiff. A finite-difference
estimate needs one extra model evaluation per step size and is fragile at
small steps, while jax.grad gives the derivative in one reverse pass per
parameter.

Each parameter is differentiated in the units it is stored in. Mass and
metallicity are already logarithms, so their sensitivities are per dex. Each
column is normalized to its largest magnitude so the sign and the relative
size across bands are visible.

References: Bradbury+2018 (JAX); Hearin+2023 (DSPS).
"""

import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"  # suppress XLA/PjRt C++ INFO+WARNING logs

import warnings

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

import tengri
from tengri.plot import setup_style

setup_style()
warnings.filterwarnings("ignore", message=".*BakedInBackend.*")

# Build a baseline model: star-forming galaxy at z=0 with 5 SDSS filters
ssp = tengri.load_ssp("mist_c3k_hr_chabrier_wNE")
obs = tengri.Observation(
    photometry=tengri.Photometry.from_names(["sdss_u", "sdss_g", "sdss_r", "sdss_i", "sdss_z"]),
)

# Construct a realistic model with free parameters
model = tengri.SEDModel.build(
    ssp,
    observation=obs,
    sfh={
        "type": "dpl",
        "all_params": tengri.FREE,
        "alpha": tengri.Fixed(0.5),  # Fix early slope; vary peak SFR, beta, tau
    },
    met={"type": "delta", "logzsol": tengri.FREE},
    dust_attenuation={
        "type": "two_component",
        "law": "calzetti",
        "all_params": tengri.FREE,  # Allow dust parameters to vary
    },
    redshift=tengri.Fixed(0.0),
)

baseline_params = dict(model.spec.sample(jax.random.PRNGKey(42)))

# Four parameters of interest, with labels in the units they are stored in
param_names = [
    "sfh_dpl_log_total_mass",
    "met_logzsol",
    "dust_tau_diff",
    "sfh_dpl_tau_gyr",
]
param_labels = [
    r"$\log_{10}(M_\star / M_\odot)$ [dex]",
    r"$\log_{10}(Z/Z_\odot)$ [dex]",
    r"$\tau_{\rm diff}$",
    r"$\tau_{\rm DPL}$ [Gyr]",
]
band_names = ["sdss_u", "sdss_g", "sdss_r", "sdss_i", "sdss_z"]


def photometry_for_param(param_key, param_value):
    """Band fluxes with one parameter replaced by a (traceable) value."""
    test_params = {**baseline_params, param_key: param_value}
    return jnp.asarray(model.predict_photometry(test_params))


def sensitivity_matrix(params):
    """Return d(log F_band) / d(theta) as an array of shape (n_bands, n_params).

    Each entry is the gradient of the log band flux with respect to the stored
    parameter value, so a column reads as change per unit of that parameter.
    """
    columns = []
    for param_key in param_names:
        value = jnp.asarray(float(params[param_key]))
        column = []
        for band_idx in range(len(band_names)):

            def log_flux_band(x, band_idx=band_idx, param_key=param_key):
                """Log flux of one band as a function of the stored parameter value."""
                return jnp.log(photometry_for_param(param_key, x)[band_idx])

            column.append(float(jax.grad(log_flux_band)(value)))
        columns.append(column)
    return np.array(columns).T


sensitivities = sensitivity_matrix(baseline_params)

# Normalize each column to [-1, 1] for visibility
sensitivity_normalized = sensitivities.copy()
for col in range(sensitivity_normalized.shape[1]):
    col_max = np.max(np.abs(sensitivity_normalized[:, col]))
    if col_max > 0:
        sensitivity_normalized[:, col] /= col_max

fig, ax = plt.subplots(figsize=(6.5, 4.0))
im = ax.imshow(sensitivity_normalized, aspect="auto", cmap="RdBu_r", vmin=-1.0, vmax=1.0)
ax.set_xticks(np.arange(len(param_labels)))
ax.set_yticks(np.arange(len(band_names)))
ax.set_xticklabels(param_labels, fontsize=9)
ax.set_yticklabels(band_names, fontsize=9)
plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
fig.colorbar(
    im, ax=ax, label=r"$\partial \log F / \partial \theta$ (each column scaled to $\pm 1$)"
)
ax.set_ylabel("Photometric band", fontsize=10)
fig.tight_layout()
plt.savefig("plot_jax_gradient_sensitivity.png", dpi=150, bbox_inches="tight")

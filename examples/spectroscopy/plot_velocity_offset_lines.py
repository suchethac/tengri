"""
Emission-line velocity dispersion: narrow [NII] to broad Hα
===========================================================

Narrow-line regions sit at σ_v ≈ 50–300 km/s; a broad Hα component from the
AGN accretion disk reaches thousands of km/s. The [NII] doublet is separated
by 35.4 Å (6549.86 and 6585.28 Å vacuum), which corresponds to σ_v ≈ 1600
km/s — above that the two lines merge into the wing of Hα.
"""

import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import warnings

import jax
import jax.numpy as jnp
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

import tengri
from tengri.plot import setup_style

setup_style()
warnings.filterwarnings("ignore", message=".*BakedInBackend.*")


# ─── Setup ───────────────────────────────────────────────────────────
SIGMA_GRID = np.array([50.0, 200.0, 500.0, 1500.0, 5000.0])
Z = 0.05  # Avoid NaN in the spectrum at z=0
WAVE_OBS = jnp.linspace(6450.0 * (1 + Z), 6700.0 * (1 + Z), 800)

C_AA_PER_S = 2.998e18


def spectrum_flux_lambda(pred, wave_obs):
    """Observed-frame F_lambda [erg/s/cm^2/A] from the prediction's F_nu spectrum."""
    f_nu = np.asarray(pred.spectrum(wave_obs))
    return f_nu * C_AA_PER_S / np.asarray(wave_obs) ** 2


WAVE_REST = np.asarray(WAVE_OBS) / (1 + Z)

# Load SSP and build model with Cue nebular component (bare-stellar SSP)
ssp = tengri.load_ssp("fsps_prsc_miles_chabrier")
spec = tengri.Spectroscopy(wave_obs=WAVE_OBS, resolution=3000.0)
obs = tengri.Observation(spectroscopy=spec)

# ``sigma_v_kms`` is a "shared" parameter (parameters/_shared.py) with no
# nested-dict-grammar key of its own -- unlike redshift/met_logzsol it is
# reachable through neither a top-level ``SEDModel.build(...)`` kwarg nor any
# group's wildcard, only through the flat ``Parameters`` escape hatch. It is
# swept below, so it must be free: a params-dict key the spec declared Fixed
# is refused. Build the spec via ``parse_groups`` as ``.build()`` would
# internally, then free it explicitly with ``merge_observation_params`` before
# constructing the model. Declared bounds are capped at the parameter's own
# physical constraint (sigma_v_kms in [0, 2000] km/s); SIGMA_GRID's 5000 km/s
# point is a direct value override at predict time, not bounded by the prior.
param_spec = tengri.parse_groups(
    sfh={
        "type": "const",
        "all_params": tengri.Fixed(tengri.DEFAULT),
        "start_gyr": 0.1,  # star formation over the last 100 Myr
        "end_gyr": 0.0,
        "log_total_mass": 8.48,
    },
    dust_attenuation={
        "law": "power_law",
        "type": "two_component",
        "all_params": tengri.Fixed(tengri.DEFAULT),
        "tau_bc": 0.0,
        "tau_diff": 0.05,
    },
    neb={
        "type": "cue",
        "all_params": tengri.Fixed(tengri.DEFAULT),
        "logU": tengri.Fixed(-2.5),
        "fesc": tengri.Fixed(0.0),
    },
    redshift=tengri.Fixed(Z),
).merge_observation_params(sigma_v_kms=tengri.Uniform(0.0, 2000.0))
model = tengri.SEDModel(param_spec, ssp, observation=obs)

baseline = dict(model.spec.sample(jax.random.PRNGKey(0)))

# ─── Sweep emission-line sigma_v ──────────────────────────────────
norm = mpl.colors.Normalize(vmin=SIGMA_GRID.min(), vmax=SIGMA_GRID.max())
cmap = plt.get_cmap("viridis")

fig, ax = plt.subplots(figsize=(7.0, 4.6))
for sigma in SIGMA_GRID:
    params = {**baseline, "sigma_v_kms": jnp.float64(sigma)}
    flux = spectrum_flux_lambda(model.predict(params), WAVE_OBS)

    # Continuum normalization at 6600 Å
    cont_mask = (WAVE_REST >= 6600) & (WAVE_REST <= 6650)
    f_cont = np.median(flux[cont_mask])
    ax.plot(WAVE_REST, flux / f_cont, color=cmap(norm(sigma)), lw=1.2)

# Mark emission lines
ax.axvline(6549.86, color="0.55", lw=0.4, ls=":")  # [NII] 6548
ax.axvline(6564.61, color="0.55", lw=0.4, ls=":")  # Hα 6565
ax.axvline(6585.28, color="0.55", lw=0.4, ls=":")  # [NII] 6584
ax.text(6564.61, 1.20, "Hα", fontsize=8, color="0.4", ha="center")
ax.text(6549.86, 1.27, "[NII]", fontsize=7, color="0.4", ha="center")

ax.set(
    xlim=(6480, 6680),
    yscale="log",
    xlabel=r"Rest-frame wavelength $\lambda$ [$\mathrm{\AA}$]",
    ylabel=r"$F_\lambda\,/\,F_{\rm cont}$ (normalized at 6600-6650 Å)",
)
cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, pad=0.01)
cb.set_label(r"$\sigma_v$  [km s$^{-1}$]")

fig.tight_layout()
plt.savefig("plot_velocity_offset_lines.png", dpi=150, bbox_inches="tight")

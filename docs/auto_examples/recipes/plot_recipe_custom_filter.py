"""
Register and use a custom photometric filter
==============================================
Build a FilterCurve from a Gaussian transmission profile and combine it
with standard filters. The Photometry object merges them, then SEDModel
predicts photometry on all bands at once. Custom filters compose naturally
with the standard library.

The model SED is shown in the observed frame as flux density, the same
quantity as the photometry points.
"""

import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"  # suppress XLA/PjRt C++ INFO+WARNING logs

import warnings

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

import tengri
from tengri import FilterCurve
from tengri.plot import setup_style

setup_style()
warnings.filterwarnings("ignore", message=".*BakedInBackend.*")

REDSHIFT = 0.05
ssp = tengri.load_ssp("mist_c3k_hr_chabrier_wNE")

# Build a synthetic Gaussian filter at 2 μm (20000 Å with 2000 Å FWHM)
wave_center = 20000.0
fwhm = 2000.0
sigma = fwhm / (2 * np.sqrt(2 * np.log(2)))
wave_grid = np.linspace(wave_center - 5 * sigma, wave_center + 5 * sigma, 200)
trans_curve = np.exp(-0.5 * ((wave_grid - wave_center) / sigma) ** 2)
custom_filter = FilterCurve(
    wave=jnp.array(wave_grid), trans=jnp.array(trans_curve), name="custom_2um"
)

# Combine with standard SDSS
sdss_phot = tengri.Photometry.from_names(["sdss_g", "sdss_r", "sdss_i"])
all_filters = [*sdss_phot.filters, custom_filter]
all_names = [*sdss_phot.names, "custom_2um"]
phot = tengri.Photometry(filters=tuple(all_filters), names=tuple(all_names))

# Build model using the nested-dict API
obs = tengri.Observation(photometry=phot)
model = tengri.SEDModel.build(
    ssp,
    observation=obs,
    sfh={
        "type": "tsnorm",
        "all_params": tengri.Fixed(tengri.DEFAULT),
        "log_total_mass": 10.0,
        "peak_lbt_gyr": 2.0,
        "width_gyr": 1.5,
        "skew": 0.2,
        "trunc": 5.0,
    },
    dust_attenuation={
        "law": "power_law",
        "type": "two_component",
        "all_params": tengri.Fixed(tengri.DEFAULT),
        "tau_bc": 0.1,
        "tau_diff": 0.2,
        "slope": -0.7,
    },
    redshift=tengri.Fixed(REDSHIFT),
)

# Predict photometry (F_nu, erg/s/cm^2/Hz) and the observed-frame model SED
params = dict(model.spec.sample(jax.random.PRNGKey(0)))
pred = model.predict(params)
phot_fnu = np.asarray(pred.photometry())
phot_wave = np.array([float(jnp.mean(w)) for w in phot.filter_waves])

# obs_sed is L_nu on the observed grid. Dimming to F_nu uses (1+z)/(4 pi d_L^2).
wave_obs = np.geomspace(2e3, 3e4, 600)
d_l_cm = float(tengri.cosmology.luminosity_distance(REDSHIFT))
model_fnu = np.asarray(pred.obs_sed(wave_obs)) * (1.0 + REDSHIFT) / (4.0 * np.pi * d_l_cm**2)

# Flux density in microjansky: 1 μJy = 1e-29 erg/s/cm^2/Hz
UJY = 1e29

fig, (ax_sed, ax_filters) = plt.subplots(
    2, 1, figsize=(8.0, 5.5), sharex=False, gridspec_kw={"height_ratios": [2, 1], "hspace": 0.35}
)

ax_sed.loglog(wave_obs, model_fnu * UJY, color="C0", lw=1.4, label="Model (IGM included)")
ax_sed.plot(phot_wave, phot_fnu * UJY, "o", color="C3", ms=7, label="Photometry", zorder=10)
ax_sed.set_ylabel(r"$F_\nu$ [μJy]")
ax_sed.set_xlim(2e3, 3e4)
ax_sed.legend(frameon=False, fontsize=8, loc="upper left")

colors = plt.cm.viridis(np.linspace(0, 1, len(phot.names)))
for i, (fname, wave_filt, trans_filt) in enumerate(
    zip(phot.names, phot.filter_waves, phot.filter_trans)
):
    ax_filters.plot(wave_filt, trans_filt, color=colors[i], lw=1.4, label=fname)
ax_filters.set_xlabel(r"Observed wavelength [Å]")
ax_filters.set_ylabel("Transmission")
ax_filters.legend(frameon=False, ncol=2, fontsize=7)
ax_filters.set_xlim(2e3, 2.5e4)
plt.savefig("plot_recipe_custom_filter.png", dpi=150, bbox_inches="tight")

"""
Dust attenuation across the SED: intrinsic, attenuated, and absorbed
====================================================================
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

ssp = tengri.load_ssp("mist_c3k_hr_chabrier_wNE")
obs = tengri.Observation(
    photometry=tengri.Photometry.from_names(["sdss_r"]),
)
model = tengri.SEDModel.build(
    ssp,
    observation=obs,
    sfh={
        "type": "tsnorm",
        "all_params": tengri.Fixed(tengri.DEFAULT),
        "log_total_mass": 10.0,
        "peak_lbt_gyr": 5.0,
        "width_gyr": 2.0,
        "skew": 0.5,
        "trunc": 3.0,
    },
    # dust_tau_bc and dust_tau_diff are zeroed below for the no-dust comparison,
    # so both are declared free.
    dust_attenuation={
        "type": "two_component",
        "law": "calzetti",
        "all_params": tengri.Fixed(tengri.DEFAULT),
        "tau_bc": tengri.Uniform(0.0, 2.0),
        "tau_diff": tengri.Uniform(0.0, 1.0),
    },
    redshift=tengri.Fixed(0.0),
)

params = dict(model.spec.sample(jax.random.PRNGKey(0)))
# dust_tau_bc/dust_tau_diff are free (see build() above), so pin them
# explicitly to the figure's documented baseline (1.0 / 0.5) rather than
# leaving them at whatever spec.sample() drew.
params = {**params, "dust_tau_bc": jnp.array(1.0), "dust_tau_diff": jnp.array(0.5)}
sed_total = np.array(model.predict(params).rest_sed())
sed_intrinsic = np.array(
    model.predict(
        {**params, "dust_tau_bc": jnp.array(0.0), "dust_tau_diff": jnp.array(0.0)}
    ).rest_sed()
)

wave_aa = np.asarray(model.predict(params).wave_rest)
wave_um = wave_aa / 1e4
# rest_sed() is L_nu [erg/s/Hz]; the figure shows nu L_nu.
nu_hz = 2.998e18 / wave_aa
sed_intrinsic = nu_hz * sed_intrinsic
sed_total = nu_hz * sed_total
mask = (wave_um > 0.09) & (wave_um < 3.0)

fig, ax = plt.subplots(figsize=(7.0, 4.2))
ax.plot(wave_um[mask], sed_intrinsic[mask], color="C0", lw=1.4, label="Intrinsic (no dust)")
ax.plot(wave_um[mask], sed_total[mask], color="C3", lw=1.4, label="Attenuated (total)")
ax.fill_between(
    wave_um[mask],
    sed_total[mask],
    sed_intrinsic[mask],
    alpha=0.2,
    color="C3",
    label="Dust absorbed",
)

ax.set(
    xlabel=r"Wavelength [$\mu$m]",
    ylabel=r"$\nu L_\nu$ [erg s$^{-1}$]",
    xscale="log",
    yscale="log",
    xlim=(0.09, 3.0),
)
ax.legend(frameon=False, fontsize=8)
fig.tight_layout()
plt.savefig("plot_sed_components.png", dpi=150, bbox_inches="tight")

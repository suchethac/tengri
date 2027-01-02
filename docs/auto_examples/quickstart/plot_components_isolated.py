"""
Each tengri SED component shown in isolation
==============================================

Six physics blocks added cumulatively to the same star-forming host
so the contribution of each is visible at every wavelength.

Reading order: stellar continuum (gray), then nebular (HII region
lines added at the source), then dust (UV attenuated, reprocessed
into the FIR), then AGN (disc + torus + NLR), then radio, then X-ray.
The color at each wavelength tells you which block matters most.
"""

import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"  # suppress XLA/PjRt C++ INFO+WARNING logs

import warnings

import jax
import matplotlib.pyplot as plt
import numpy as np

import tengri
from tengri.plot import setup_style

setup_style()
warnings.filterwarnings("ignore", message=".*BakedInBackend.*")


SSP = tengri.load_ssp("fsps_prsc_miles_chabrier")
HOST = dict(
    sfh={
        "type": "dpl",
        "all_params": tengri.Fixed(tengri.DEFAULT),
        "tau_gyr": 1.5,
        "log_total_mass": 10.0,
        "alpha": 2.5,
        "beta": 2.0,
    },
    redshift=tengri.Fixed(0.05),
)
DUST_ON = {
    "law": "power_law",
    "type": "two_component",
    "all_params": tengri.Fixed(tengri.DEFAULT),
    "tau_diff": 0.4,
    "tau_bc": 0.6,
}
# The CIGALE variant of Dale 2014 is used because plain dale2014 already
# includes a star-formation radio continuum.
DUST_EMISSION = {"type": "dale2014_cigale", "all_params": tengri.Fixed(tengri.DEFAULT)}
DUST_OFF = {
    "law": "power_law",
    "type": "two_component",
    "all_params": tengri.Fixed(tengri.DEFAULT),
    "tau_diff": 0.0,
    "tau_bc": 0.0,
}


def _nuLnu(**blocks):
    model = tengri.SEDModel.build(SSP, **HOST, **blocks)
    p = dict(model.spec.sample(jax.random.PRNGKey(0)))
    out = model.predict(p)
    wave = np.asarray(model.wavelengths)
    return wave, 2.998e18 / wave * np.asarray(out.rest_sed())


RUNS = [
    ("stellar", "#666666", dict(dust_attenuation=DUST_OFF)),
    (
        "+ nebular",
        "#33aa55",
        dict(
            dust_attenuation=DUST_OFF,
            neb={
                "type": "cue",
                "ionizing_combine": "per_age",
                "all_params": tengri.Fixed(tengri.DEFAULT),
            },
        ),
    ),
    ("+ dust", "#cc6633", dict(dust_attenuation=DUST_ON, dust_emission=DUST_EMISSION)),
    (
        "+ AGN",
        "#cc3399",
        dict(
            dust_attenuation=DUST_ON,
            dust_emission=DUST_EMISSION,
            agn={
                "type": "composable",
                "disc": {"type": "multicolor", "all_params": tengri.Fixed(tengri.DEFAULT)},
                "torus": {"type": "skirtor", "all_params": tengri.Fixed(tengri.DEFAULT)},
                "nlr": {"type": "analytic", "all_params": tengri.Fixed(tengri.DEFAULT)},
                "blr": {"type": "none", "all_params": tengri.Fixed(tengri.DEFAULT)},
                "all_params": tengri.Fixed(tengri.DEFAULT),
                "log_lbol": 11.5,
                "lum_ratio": 0.5,
            },
        ),
    ),
    (
        "+ radio",
        "#3377cc",
        dict(
            dust_attenuation=DUST_ON,
            dust_emission=DUST_EMISSION,
            radio={
                "sf": {"type": "bell2003"},
                "agn": {"type": "powerlaw"},
                "all_params": tengri.Fixed(tengri.DEFAULT),
            },
        ),
    ),
    (
        "+ X-ray (XRBs)",
        "#9933cc",
        dict(
            dust_attenuation=DUST_ON,
            dust_emission=DUST_EMISSION,
            xray={"type": "simple", "all_params": tengri.Fixed(tengri.DEFAULT)},
        ),
    ),
]

fig, ax = plt.subplots(figsize=(8.0, 5.0))
for label, color, blocks in RUNS:
    wave, nuL = _nuLnu(**blocks)
    # The X-ray run differs from the dust run only below about 100 Angstrom, so
    # it is dashed to keep the run beneath it visible.
    ax.loglog(wave, nuL, color=color, lw=1.4, ls="--" if "X-ray" in label else "-", label=label)

for x, name in [(1000, "UV"), (5500, "optical"), (1e5, "MIR"), (1e8, "radio")]:
    ax.text(x, 4e44, name, fontsize=7, color="0.5", ha="center", alpha=0.7)

ax.set(
    xlim=(10, 1e10),
    ylim=(1e35, 1e45),
    xlabel=r"Rest-frame wavelength $\lambda$ [$\mathrm{\AA}$]",
    ylabel=r"$\nu L_\nu$  [erg s$^{-1}$]",
)
ax.legend(frameon=False, fontsize=8, loc="upper right")

fig.tight_layout()
plt.savefig("plot_components_isolated.png", dpi=150, bbox_inches="tight")

# SPDX-License-Identifier: BSD-3-Clause
"""Subprocess probe: d log(sum of the AGN band fluxes) / d parameter, in the process's precision.

Run as ``python _float32_agn_grad_probe.py`` under ``JAX_ENABLE_X64=1`` or ``0``. The point is
written out here rather than drawn: a draw is keyed by parameter name, so renaming a parameter
would move it, possibly to where a gradient is too close to zero for a relative comparison.
"""

import json

import jax
import jax.numpy as jnp

import tengri
from tengri import Observation, Photometry, SEDModel, recipes

BANDS = ["wise_w1", "wise_w2", "wise_w3"]
PARAMS = ("agn_a_spin", "agn_inc_deg", "agn_log_mbh", "agn_log_lbol", "agn_ir_frac")
#: Value of every free parameter of the recipe.
POINT = {
    "agn_a_spin": 0.3454,
    "agn_ebv_disc": 0.1841,
    "agn_inc_deg": 72.87,
    "agn_ir_frac": 0.08993,
    "agn_log_lbol": 12.46,
    "agn_log_mbh": 6.897,
    "agn_lum_ratio": 2.027,
    "agn_nlr_cf": 0.256,
    "agn_nlr_line_efficiency": 0.1547,
    "agn_oa_skirtor": 16.03,
    "agn_p_skirtor": 0.3612,
    "agn_q_skirtor": 0.331,
    "agn_radius_ratio": 21.78,
    "agn_tau_skirtor": 5.792,
    "agn_torus_frac": 0.1456,
    "dust_tau_bc": 1.126,
    "dust_tau_diff": 0.8552,
    "met_logzsol": -0.9165,
    "redshift": 3.72,
    "sfh_dpl_age_frac": 0.5542,
    "sfh_dpl_alpha": 0.9062,
    "sfh_dpl_beta": 1.915,
    "sfh_dpl_log_total_mass": 7.667,
    "sfh_dpl_tau_gyr": 2.065,
}


def main():
    model = SEDModel.build(
        ssp_data=tengri.load_ssp("fsps_prsc_miles_chabrier"),
        observation=Observation(photometry=Photometry.from_names(BANDS)),
        **recipes.agn_panchromatic(),
    )
    free = set(model.spec.free_params)
    assert free == set(POINT), f"POINT must name the free parameters: {free ^ set(POINT)}"
    dtype = jnp.asarray(0.0).dtype
    params = {k: jnp.asarray(v, dtype) for k, v in POINT.items()}

    def log_agn(q):
        return jnp.log(jnp.sum(model.predict_state(q).derived["agn_phot_lnu_precomp"]))

    grad = jax.grad(log_agn)(params)
    print("GRAD_JSON " + json.dumps({k: float(grad[k]) for k in PARAMS}))


if __name__ == "__main__":
    main()

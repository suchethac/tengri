# SPDX-License-Identifier: BSD-3-Clause
"""Subprocess probe: d log(sum of the AGN band fluxes) / d parameter, in the process's precision.

Run as ``python _float32_agn_grad_probe.py <params.json>`` under ``JAX_ENABLE_X64=1`` or ``0``;
the first run writes the parameter draw the second reads, so both precisions see one draw.
"""

import json
import pathlib
import sys

import jax
import jax.numpy as jnp

import tengri
from tengri import Observation, Photometry, SEDModel, recipes

BANDS = ["wise_w1", "wise_w2", "wise_w3"]
PARAMS = ("agn_a_spin", "agn_inc_deg", "agn_log_mbh", "agn_log_lbol", "agn_ir_frac")


def main(params_path):
    model = SEDModel.build(
        ssp_data=tengri.load_ssp("fsps_prsc_miles_chabrier"),
        observation=Observation(photometry=Photometry.from_names(BANDS)),
        **recipes.agn_panchromatic(),
    )
    path = pathlib.Path(params_path)
    if not path.exists():
        draw = dict(model.spec.sample(jax.random.PRNGKey(1)))
        path.write_text(
            json.dumps({k: float(v) for k, v in draw.items() if k in model.spec.free_params})
        )
    dtype = jnp.asarray(0.0).dtype
    params = {k: jnp.asarray(v, dtype) for k, v in json.loads(path.read_text()).items()}

    def log_agn(q):
        return jnp.log(jnp.sum(model.predict_state(q).derived["agn_phot_lnu_precomp"]))

    grad = jax.grad(log_agn)(params)
    print("GRAD_JSON " + json.dumps({k: float(grad[k]) for k in PARAMS}))


if __name__ == "__main__":
    main(sys.argv[1])

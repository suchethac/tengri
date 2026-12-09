import os

import jax
import jax.numpy as jnp
import numpy as np

from tengri.components.agn.blocks._protocol import collect_block_templates
from tengri.components.agn.blocks.runner import composable_agn_l_nu

X64 = os.environ.get("JAX_ENABLE_X64", "1") == "1"
SEL = {
    "agn_disc_block": "none",
    "agn_nlr_block": "none",
    "agn_blr_block": "none",
    "agn_feii_block": "none",
    "agn_torus_block": "fritz",
    "agn_attenuation_block": "none",
}
templates = collect_block_templates(
    {k[len("agn_") : -len("_block")]: v for k, v in SEL.items()}
).templates
dt = jnp.float64 if X64 else jnp.float32
wave = jnp.asarray(np.geomspace(100.0, 1.0e7, 400), dtype=dt)


def total(cos_inc, lbol):
    sed, _ = composable_agn_l_nu(
        wave,
        lbol,
        return_components=True,
        template_state=templates,
        strict_keys=False,
        agn_cos_inc=cos_inc,
        **SEL,
    )
    return jnp.sum(sed)


grad = jax.jit(jax.value_and_grad(total, argnums=0))
for lbol in (6.0, 11.0, 14.0):
    for c in (0.05, 0.3, 0.6, 0.9, 1.0):
        v, g = grad(jnp.asarray(c, dt), jnp.asarray(lbol, dt))
        print(
            f"x64={int(X64)} lbol={lbol:5.1f} cos={c:4.2f} "
            f"value={float(v):.9e} grad={float(g):.9e}"
        )

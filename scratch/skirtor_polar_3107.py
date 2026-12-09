"""Scratch probe for #3107 failure 1 (not committed).

Prints, for the four SKIRTOR cases of test_skirtor_other_disc_types_published_match_emitted,
the published polar power, the reference polar absorbed power and their relative mismatch,
with the current native_bolometric_nu and with the pre-fix chord version swapped in by
monkeypatching the name skirtor_model imports (no source edit).
"""

import sys

import jax

jax.config.update("jax_enable_x64", True)
import numpy as np  # noqa: E402

import tengri.components.agn._template_grid as tg  # noqa: E402
import tengri.components.agn.skirtor_model as sm  # noqa: E402
from tengri.utils.grid_interp import loglog_integral  # noqa: E402
from tengri.utils.physics_constants import C_AA  # noqa: E402

import jax.numpy as jnp  # noqa: E402

CURRENT = tg.native_bolometric_nu


def old_native(lnu_native, wave_native, *, floor=1e-100):
    """Pre-fix native_bolometric_nu: loglog_integral alone (chord on non-positive segments)."""
    wave = jnp.asarray(wave_native)
    integrand = jnp.asarray(lnu_native) * (C_AA / wave**2)
    return jnp.maximum(jnp.abs(loglog_integral(wave, integrand)), floor)


def run(label, native):
    from tests.physics import test_agn_template_grid_independence as T

    sm.native_bolometric_nu = native
    tg.native_bolometric_nu = native
    for disk_type in (1, 2):
        for overrides in (
            {"delta": 0.3, "polar_ebv": 0.0},
            {"delta": 0.3, "polar_ebv": 0.2, "cos_inc": 0.3},
        ):
            comp, params = T._skirtor_with_disk_type(disk_type, overrides)
            pub = {
                key: T._publisher(comp, params, key)(T._PUB_COARSE)
                for key in ("log_L_agn_disc_los", "log_L_agn_torus_los", "log_L_agn_polar_dust_los")
            }
            pieces = T._skirtor_emitted_pieces(comp, params, T._WIDE, disk_type=disk_type)
            ebv = float(params["polar_ebv"])
            if ebv > 0.0:
                ref = float(pieces["polar_absorbed"])
                pubv = float(pub["log_L_agn_polar_dust_los"])
                print(
                    f"{label} disk_type={disk_type} ebv={ebv}: "
                    f"pub_polar_log={pubv:.10g} ref_polar_absorbed={ref:.10g} "
                    f"rel={abs(pubv / ref - 1.0):.4e}"
                )
            else:
                disc = abs(
                    pub["log_L_agn_disc_los"]
                    / T._ln_nu_integral(pieces["disc"], T._WIDE)
                    - 1.0
                )
                print(
                    f"{label} disk_type={disk_type} ebv=0: disc_los_rel={disc:.4e}"
                )


if __name__ == "__main__":
    which = sys.argv[1]
    run(which, CURRENT if which == "fixed" else old_native)

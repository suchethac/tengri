# SPDX-License-Identifier: BSD-3-Clause
r"""The SKIRTOR tie's fine integration grid spans the library template exactly (#3829).

The CIGALE tie integrates the disc on a fine grid over the library range and resamples the
inclination template onto it with zero fill outside that range. The fill is a step, so a
grid end node that lands one ulp outside the template's first or last wavelength takes the
zero, not the template value, and the disc integral loses that node. ``jnp.geomspace`` does
not return its endpoints exactly on every jax version (jax 0.11.1 does, jax 0.12.1 returns
``9.999999999999998`` for ``10.0``), so the runner sets the two end nodes itself. The test
intercepts the runner's own resample of the fine grid and asserts the physical statement:
the fine grid's first and last nodes equal the template's first and last wavelengths.
"""

import jax.numpy as jnp
import numpy as np
import pytest

from tengri.components.agn.blocks import runner as runner_module
from tengri.components.agn.blocks.runner import compose_l_nu as _compose_l_nu

pytestmark = pytest.mark.regression_bug

_WAVE = jnp.asarray(np.geomspace(8.0, 1.0e8, 40000))  # [A]


@pytest.mark.parametrize("cos_inc", [1.0, float(np.cos(np.radians(30.0)))])
def test_tie_fine_grid_end_nodes_are_the_template_end_nodes(monkeypatch, cos_inc):
    """The tie's fine grid starts and ends on the template's exact first and last wavelength.

    Every node of the fine grid must lie inside the template range, or the zero fill beyond
    it drops the node's disc contribution; this pins the two end nodes to the template's.
    """
    real_resample = runner_module.resample_template
    seen = []

    def spy(x, xp, fp, *args, **kwargs):
        if (
            kwargs.get("left") == 0.0
            and kwargs.get("right") == 0.0
            and np.size(x) == runner_module._TIE_FINE_NODES
        ):
            seen.append((np.asarray(x, float), np.asarray(xp, float)))
        return real_resample(x, xp, fp, *args, **kwargs)

    monkeypatch.setattr(runner_module, "resample_template", spy)
    kwargs = dict(
        agn_disc_block="kubota_done",
        agn_torus_block="skirtor",
        agn_nlr_block="none",
        agn_blr_block="none",
        agn_feii_block="none",
        agn_attenuation_block="none",
        agn_norm="cigale_joint",
        agn_tau_skirtor=7.0,
        agn_p_skirtor=1.0,
        agn_q_skirtor=1.0,
        agn_oa_skirtor=40.0,
        agn_torus_frac=0.5,
    )
    _compose_l_nu(
        _WAVE,
        11.0,
        agn_ir_frac=0.1,
        agn_cos_inc=cos_inc,
        agn_log_mbh=8.0,
        strict_keys=False,
        **kwargs,
    )

    assert len(seen) == 1, f"expected one fine tie resample, saw {len(seen)}"
    fine, template = seen[0]
    assert fine[0] == template[0], f"fine first node {fine[0]!r} != template {template[0]!r}"
    assert fine[-1] == template[-1], f"fine last node {fine[-1]!r} != template {template[-1]!r}"

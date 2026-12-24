# SPDX-License-Identifier: BSD-3-Clause
"""An error about a noise option names the option as the user types it.

``NoiseModel(student_t_dof=...)`` becomes the parameter ``noise_dof``: a message gives the
option and, in parentheses, the parameter name that appears in ``spec.free_params``.
``noise_frac_cal`` is one name for both.
"""

from __future__ import annotations

import pytest

from tengri import Parameters, Uniform

pytestmark = pytest.mark.contract


@pytest.mark.parametrize(
    ("parameter", "named"),
    (
        ("noise_frac_cal", "noise_frac_cal bounds"),
        ("noise_dof", r"student_t_dof \(parameter noise_dof\) bounds"),
    ),
)
def test_a_bound_error_names_the_option_and_its_parameter(parameter, named):
    with pytest.raises(ValueError, match=named):
        Parameters(
            redshift=0.1, sfh_dpl_alpha=Uniform(0.5, 4.0), **{parameter: Uniform(-1.0, 1.0)}
        )

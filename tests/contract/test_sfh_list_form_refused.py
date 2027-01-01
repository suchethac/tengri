# SPDX-License-Identifier: BSD-3-Clause
"""A list of SFH members is refused with the composite spelling, and that spelling builds.

Before the non-dict group guard, ``sfh=[{'type': 'const', ...}, {'type': 'field', ...}]``
was skipped without a word: the model fell back to the default ``dpl`` + ``field`` with
every parameter free, and the user's fixed values were dropped. Two gallery examples
were built that way. The composite spellings are one dict with a type list, or the
stochastic field as a sub-block of the mean SFH.
"""

from __future__ import annotations

import pytest

from tengri import DEFAULT, Fixed, SEDModel, Uniform, load_ssp
from tengri.config.exceptions import ParameterError

pytestmark = pytest.mark.contract


@pytest.fixture(scope="module")
def ssp():
    return load_ssp("mist_c3k_hr_chabrier_wNE")


_LIST_FORM = [
    {"type": "const", "all_params": Fixed(DEFAULT), "log_total_mass": 10.5},
    {"type": "field", "all_params": Fixed(DEFAULT), "psd_sigma": Uniform(0.1, 3.5)},
]


@pytest.mark.parametrize("container", [list, tuple])
def test_list_of_sfh_members_raises_naming_the_composite_spelling(ssp, container):
    with pytest.raises(ParameterError, match=r"'field': \{'psd_sigma'"):
        SEDModel.build(ssp, sfh=container(_LIST_FORM), redshift=Fixed(0.1))


def test_field_sub_block_builds_the_intended_composition(ssp):
    model = SEDModel.build(
        ssp,
        sfh={
            "type": "const",
            "all_params": Fixed(DEFAULT),
            "log_total_mass": 10.5,
            "field": {
                "all_params": Fixed(DEFAULT),
                "psd_sigma": Uniform(0.1, 3.5),
                "psd_tau_myr": 100.0,
            },
        },
        redshift=Fixed(0.1),
    )
    assert list(model.spec.mean_sfh_type) == ["const", "field"]
    assert model.spec.free_params == ["sfh_field_psd_sigma"]
    assert float(model.spec.fixed_value("sfh_const_log_total_mass")) == 10.5
    assert float(model.spec.fixed_value("sfh_field_psd_tau_myr")) == 100.0

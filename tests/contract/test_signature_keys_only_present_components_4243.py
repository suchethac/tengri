# SPDX-License-Identifier: BSD-3-Clause
"""A component-specific setting enters the compile signature only when the component is present.

#4118 keyed THEMIS's dust-to-H ratio, and #4061 the molecular H2 settings, on EVERY model, so
every model's digest moved and persisted compile caches of models without THEMIS or H2 were
invalidated (#4243). Each is now keyed in the signature tail (and in ``Parameters.cache_key``)
only when the component that reads it is in the model.
"""

from __future__ import annotations

import warnings

import pytest

from tengri import DEFAULT, Fixed, SEDModel
from tengri.components.dust.emission.templates.themis import MD_OVER_MH_MODELS
from tengri.forward.component_factory import _REGISTRY

pytestmark = pytest.mark.contract


def _model(ssp, emission, **extra):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return SEDModel.build(
            ssp_data=ssp,
            sfh={"type": "dpl", "all_params": Fixed(DEFAULT)},
            dust_attenuation={
                "type": "two_component",
                "law": "calzetti",
                "all_params": Fixed(DEFAULT),
            },
            dust_emission={"type": emission, "all_params": Fixed(DEFAULT), **extra},
            redshift=Fixed(0.1),
        )


def test_the_md_over_mh_readers_are_the_classes_that_carry_the_field():
    carriers = {name for name, cls in _REGISTRY.items() if hasattr(cls, "md_over_mh")}
    assert carriers == set(MD_OVER_MH_MODELS)


def test_a_themis_signature_changes_with_the_dust_to_h_ratio(ssp_data_fsps):
    a = _model(ssp_data_fsps, "themis", md_over_mh="jones2017")
    b = _model(ssp_data_fsps, "themis", md_over_mh="hensley_draine2023")
    assert a.compile_signature() != b.compile_signature()
    assert a.spec.cache_key() != b.spec.cache_key()


def test_a_model_without_themis_has_no_dust_to_h_ratio_in_its_signature(ssp_data_fsps):
    model = _model(ssp_data_fsps, "casey2012")
    assert "dust_ir_md_over_mh" not in repr(model.compile_signature())
    assert "dust_ir_md_over_mh" not in repr(model.spec.cache_key())
    assert "uses_molecular" not in repr(model.compile_signature())
    assert "h2_t_low" not in repr(model.spec.cache_key())

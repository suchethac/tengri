# SPDX-License-Identifier: BSD-3-Clause
"""The public StudentTLikelihood names are retired (#3547 D7).

Each raises an AttributeError naming ``NoiseModel(student_t_dof=nu)``.
"""

import pytest

import tengri
from tengri import pipeline

pytestmark = pytest.mark.contract


def test_student_t_removed_top_level():
    with pytest.raises(AttributeError) as excinfo:
        _ = tengri.StudentTLikelihood
    assert "NoiseModel(student_t_dof=nu)" in str(excinfo.value)


def test_student_t_removed_pipeline():
    with pytest.raises(AttributeError) as excinfo:
        _ = pipeline.StudentTLikelihood
    assert "NoiseModel(student_t_dof=nu)" in str(excinfo.value)

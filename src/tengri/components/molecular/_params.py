# SPDX-License-Identifier: BSD-3-Clause
"""Parameter registry entry of the H2 component.

The declaration is the class attributes of
:class:`~tengri.components.molecular.h2_model.H2SEDComponent`; this module only hands them
to the parameter registry, which reads ``_params.py`` modules (ADR-0008, ADR-0011).
"""

from __future__ import annotations

from tengri.components.molecular.h2_model import H2SEDComponent

__all__ = ["PARAMS"]

PARAMS = tuple(H2SEDComponent().declared_parameters())

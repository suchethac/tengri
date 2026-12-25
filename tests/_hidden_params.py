# SPDX-License-Identifier: BSD-3-Clause
"""Note each parameter a component asks for but the prefix rule hides from it (#4418).

``slice_params_for_component`` hands a component the keys with its own prefixes. A
``params.get(key, default)`` of any other key returns the default without a word.
"""

from __future__ import annotations

import contextlib

import tengri.forward.orchestrator as orchestrator

#: Read by the observation or the likelihood, so no component is given them.
OBSERVATION_LEVEL = frozenset(
    {"line_flux_scaling", "lsf_scale", "noise_dof", "noise_frac_cal", "sigma_v_kms"}
)


class _Recorder(dict):
    """The parameters a component is given, noting each read of a key hidden from it."""

    def __init__(self, visible, every, seen):
        super().__init__(visible)
        self._every, self._seen = every, seen

    def _note(self, key):
        if key in self._every and not super().__contains__(key):
            self._seen.add(key)

    def get(self, key, default=None):
        self._note(key)
        return super().get(key, default)

    def __contains__(self, key):
        self._note(key)
        return super().__contains__(key)


@contextlib.contextmanager
def recorded_hidden_reads(monkeypatch):
    """Yield ``(hidden, unseen)``, filled in as forward passes run.

    ``hidden``: keys a component asked for and was not given. ``unseen``: keys of the
    model that no component was given, except the observation-level ones and the
    ``dust_*`` defaults that a model without a dust component still carries.
    """
    visible = orchestrator.slice_params_for_component
    hidden, every, given = set(), set(), set()
    has_dust = False

    def recording(component, params):
        nonlocal has_dust
        has_dust = has_dust or component.name.startswith("dust")
        mine = visible(component, params)
        every.update(params)
        given.update(mine)
        return _Recorder(mine, params, hidden)

    unseen = set()
    with monkeypatch.context() as patch:
        patch.setattr(orchestrator, "slice_params_for_component", recording)
        yield hidden, unseen
    unseen.update(
        k for k in every - given - OBSERVATION_LEVEL if not k.startswith("dust_") or has_dust
    )

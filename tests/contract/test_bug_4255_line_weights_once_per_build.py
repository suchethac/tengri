# SPDX-License-Identifier: BSD-3-Clause
"""The per-age grid computes the line sub-band weights once per frame, not once per node (#4255).

The weights depend on the line list, the filters, the redshift and the sub-band count, none of
which is a grid axis. Computing them inside the node loop made a build take minutes.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from tengri.components.nebular.nebular_grid_per_age import _sed_channels
from tengri.utils import band_projection
from tengri.utils.filter_convention import FilterConvention

pytestmark = pytest.mark.regression_bug


def _setup():
    wave_rest = np.linspace(1000.0, 9000.0, 401)
    fw = np.linspace(3000.0, 7000.0, 41)
    return SimpleNamespace(
        filters=((fw, np.ones_like(fw)),),
        convention=FilterConvention.ENERGY,
        ref_z=0.1,
        wave_rest=wave_rest,
        n_subbands=3,
        eb_weights=None,
        line_weights={},
    )


def _node(setup, seed, sigma=100.0):
    """A per-photon node with two age rows and two lines."""
    sed = (1.0 + seed) * np.ones((2, setup.wave_rest.size))
    lines = {
        "dep_pp": 0.25 * sed,
        "lum_pp": (1.0 + seed) * np.ones((2, 2)),
        "line_waves": np.array([4861.0, 6563.0]),
        "line_sigma_kms": np.full(2, sigma),
    }
    return sed, lines


@pytest.fixture()
def calls(monkeypatch):
    seen = []
    real = band_projection.line_subband_weights

    def counted(*args, **kwargs):
        seen.append(args[3])
        return real(*args, **kwargs)

    monkeypatch.setattr(band_projection, "line_subband_weights", counted)
    return seen


def test_weights_are_computed_once_per_frame_for_all_nodes(calls):
    setup = _setup()
    for seed in range(4):
        _sed_channels(setup, *_node(setup, seed))
    assert calls == [0.1, 0.0]


def test_reused_weights_give_the_same_channels(calls):
    setup = _setup()
    _sed_channels(setup, *_node(setup, 0))
    reused = _sed_channels(setup, *_node(setup, 1))
    fresh = _sed_channels(_setup(), *_node(setup, 1))
    for name, value in fresh.items():
        np.testing.assert_array_equal(reused[name], value)


def test_other_lines_are_not_served_from_the_earlier_weights(calls):
    setup = _setup()
    _sed_channels(setup, *_node(setup, 0))
    _sed_channels(setup, *_node(setup, 0, sigma=300.0))
    assert len(calls) == 4

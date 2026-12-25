# SPDX-License-Identifier: BSD-3-Clause
"""``Channel`` carries only fields something reads (Refs #3547).

``Channel.gaussian_linear`` was set on every registered channel and read by none, so it was
deleted. Each remaining field must be read by the registry or by the likelihood assembly.
"""

import dataclasses

import pytest

from tengri.inference.channels import CHANNELS, Channel

pytestmark = pytest.mark.contract


def test_channel_fields_are_exactly_the_read_ones():
    names = [f.name for f in dataclasses.fields(Channel)]
    assert names == [
        "name",
        "keys",
        "loglik",
        "optional_keys",
        "applies",
        "supersedes",
        "log_norm",
        "marginal",
        "n_log_sigma",
    ]


def test_registered_channels_still_have_unique_names_and_resolvable_supersedes():
    names = [c.name for c in CHANNELS]
    assert len(names) == len(set(names))
    for channel in CHANNELS:
        assert set(channel.supersedes) <= set(names)

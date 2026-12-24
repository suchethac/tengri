# SPDX-License-Identifier: BSD-3-Clause
"""Grid-free pins for the explicit-key refusal and its cross-block exemption.

The refusal is pure Python over the consumes table, so these tests need no
Synthesizer grid and no SSP. They pin three things: a key another selected
block reads is accepted, a key no selected block reads is refused and names its
readers, and the explicit ``nlr`` and ``blr`` keys drive the selection the
refusal sees.

Tier: contract.
"""

import pytest

from tengri.config.exceptions import ParameterError
from tengri.parameters.agn_ownership import _AGN_PARTITION, _agn_param_group
from tengri.parameters.groups import _agn_block_selection, _reject_inert_agn_subblock_keys

pytestmark = pytest.mark.contract

PARTITION = {name: _agn_param_group(name) for name in _AGN_PARTITION}
DISC_LOG_LEDD = {"type": "powerlaw", "log_ledd": -1.0}


def test_key_read_by_another_selected_block_is_accepted():
    """The Synthesizer NLR reads agn_log_ledd (#2634), so disc log_ledd is live.

    On a disc that does not derive the ratio; kubota_done and multicolor refuse it (#3750).
    """
    selection = {"disc": "powerlaw", "nlr": "synthesizer"}
    _reject_inert_agn_subblock_keys("disc", dict(DISC_LOG_LEDD), selection, PARTITION)


@pytest.mark.parametrize("nlr", ["analytic", "grahsp"])
def test_key_read_by_no_selected_block_is_refused_and_names_its_readers(nlr):
    selection = {"disc": "powerlaw", "nlr": nlr}
    with pytest.raises(ParameterError, match=r"does not read the key 'log_ledd'") as info:
        _reject_inert_agn_subblock_keys("disc", dict(DISC_LOG_LEDD), selection, PARTITION)
    assert "read by 'kd18_agnfitter'" in str(info.value)


def test_selection_without_a_nlr_or_blr_refuses_the_key():
    """Omitting the NLR and BLR leaves no other reader, so the key is refused."""
    selection = {"disc": "powerlaw"}
    with pytest.raises(ParameterError, match=r"does not read the key 'log_ledd'"):
        _reject_inert_agn_subblock_keys("disc", dict(DISC_LOG_LEDD), selection, PARTITION)


def test_explicit_nlr_and_blr_keys_select_synthesizer():
    """Explicit 'nlr' and 'blr' keys, both 'synthesizer', reach the block selection."""
    agn_top = {
        "disc": {"type": "powerlaw"},
        "nlr": {"type": "synthesizer"},
        "blr": {"type": "synthesizer"},
    }
    assert _agn_block_selection(agn_top) == {
        "disc": "powerlaw",
        "nlr": "synthesizer",
        "blr": "synthesizer",
    }


def test_disc_log_ledd_is_accepted_with_an_explicit_synthesizer_pair():
    """Regression: an explicit nlr/blr Synthesizer pair must exempt disc log_ledd."""
    agn_top = {
        "disc": dict(DISC_LOG_LEDD),
        "nlr": {"type": "synthesizer"},
        "blr": {"type": "synthesizer"},
    }
    _reject_inert_agn_subblock_keys(
        "disc", dict(DISC_LOG_LEDD), _agn_block_selection(agn_top), PARTITION
    )

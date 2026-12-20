"""#3750 instance 3: the agn_log_ledd warning fires only when no active block reads it.

The kubota_done and multicolor discs derive their Eddington ratio from agn_log_lbol and
agn_log_mbh, so agn_log_ledd does not move them. The Synthesizer NLR/BLR line grids read
agn_log_ledd as their log_eddington axis, so on a build that selects one, agn_log_ledd is
live and a warning telling the user to remove it is wrong.
"""

import warnings

import pytest

import tengri
from tengri import Parameters
from tengri.parameters import Uniform

pytestmark = pytest.mark.regression_bug

_MESSAGE = "agn_log_ledd has no effect"


def _ledd_warnings(build):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        build()
    return [w for w in caught if _MESSAGE in str(w.message)]


def _flat(nlr_block):
    return Parameters(
        agn_model="composable",
        agn_disc_block="kubota_done",
        agn_nlr_block=nlr_block,
        agn_blr_block="analytic",
        agn_log_ledd=Uniform(-2.0, 0.0),
        redshift=tengri.Fixed(0.1),
    )


def test_warns_when_no_active_block_reads_agn_log_ledd():
    """kubota_done with an analytic NLR: nothing reads agn_log_ledd, so it warns."""
    assert _ledd_warnings(lambda: _flat("analytic"))


@pytest.mark.parametrize("nlr_block", ["synthesizer", "synthesizer_spectra"])
def test_silent_when_a_line_grid_reads_agn_log_ledd(nlr_block):
    """A Synthesizer NLR reads agn_log_ledd as log_eddington: no 'no effect' warning."""
    assert not _ledd_warnings(lambda: _flat(nlr_block))


def test_grammar_build_with_a_reader_does_not_warn():
    """The nested grammar accepts disc log_ledd when a line grid reads it, without the warning."""
    assert not _ledd_warnings(
        lambda: tengri.parse_groups(
            redshift=tengri.Fixed(0.1),
            agn={
                "type": "composable",
                "disc": {"type": "kubota_done", "log_ledd": Uniform(-2.0, 0.0)},
                "nlr": {"type": "synthesizer_spectra"},
                "blr": {"type": "analytic"},
            },
        )
    )

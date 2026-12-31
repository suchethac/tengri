# SPDX-License-Identifier: BSD-3-Clause
"""Two Cue builds whose outputs pin the default line-kinematics pair (width 100 km/s, offset 0).

One photometry-only model and one spectroscopy model (lines marginalized), both on the
bare-stellar FSPS SSP with every parameter pinned. The golden stores the free-parameter set,
the photometry and the spectrum, and the platform, jax version and CPU that captured them. To
recapture, run ``python -m tests.contract._line_kinematics_cases`` on a tree known to be
correct.
"""

from __future__ import annotations

import json
import platform as _platform
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from tengri import DEFAULT, Fixed, LineTreatment, Observation, Photometry, SEDModel, Spectroscopy
from tests._cpu import cpu_model

FIXTURE_DIR = Path(__file__).resolve().parent.parent / "fixtures" / "line_kinematics_parity"
_SSP = "fsps_prsc_miles_chabrier.h5"
_BANDS = ("sdss_g", "sdss_r", "galex_fuv", "2mass_ks")
_N_PIXELS = 600


def environment() -> str:
    """Platform and jax version: the pair under which an exact comparison is meaningful."""
    return f"{sys.platform}-{_platform.machine()}-jax{jax.__version__}"


def build(observation, *, redshift=None, full_catalog=False, neb=None, **priors):
    from tengri._data_setup import find_data_str
    from tengri.components.stellar.sps.dsps_wrapper import load_ssp_data

    return SEDModel.build(
        ssp_data=load_ssp_data(find_data_str(_SSP)),
        observation=observation,
        sfh={"type": "delayed", "all_params": Fixed(DEFAULT)},
        dust_attenuation={
            "type": "two_component",
            "law": "calzetti",
            "all_params": Fixed(DEFAULT),
        },
        neb=neb
        or {
            "type": "cue",
            "ionizing_combine": "composite",
            "all_params": Fixed(DEFAULT),
            "full_catalog": full_catalog,
        },
        redshift=Fixed(0.1) if redshift is None else redshift,
        **priors,
    )


def photometry_model():
    return build(Observation(photometry=Photometry.from_names(list(_BANDS))))


def photometry_model_full_catalog():
    return build(Observation(photometry=Photometry.from_names(list(_BANDS))), full_catalog=True)


def spectroscopy_model():
    spectroscopy = Spectroscopy(
        wave_obs=jnp.linspace(4500.0, 7500.0, _N_PIXELS), resolution=1500.0
    )
    return build(
        Observation(
            spectroscopy=spectroscopy,
            line_treatment=LineTreatment(mode="marginalized", prior_sigma=1.0e-14),
        )
    )


CASES = {"cue_photometry": photometry_model, "cue_spectroscopy": spectroscopy_model}


def capture(name: str) -> tuple[dict, dict]:
    """The record (environment, free parameters) and the output arrays of one case."""
    model = CASES[name]()
    params = model.spec.sample(jax.random.PRNGKey(1))
    arrays = {}
    if name == "cue_photometry":
        arrays["photometry"] = np.asarray(model.predict_photometry(params))
    else:
        arrays["spectrum"] = np.asarray(model.predict_spectrum(params))
    record = {
        "environment": environment(),
        "cpu": cpu_model(),
        "free_params": sorted(model.spec.free_params),
    }
    return record, arrays


def write_golden(name: str) -> None:
    record, arrays = capture(name)
    FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
    (FIXTURE_DIR / f"{name}.json").write_text(json.dumps(record, indent=1, sort_keys=True))
    np.savez(FIXTURE_DIR / f"{name}.npz", **arrays)


def load_golden(name: str) -> tuple[dict, dict]:
    record = json.loads((FIXTURE_DIR / f"{name}.json").read_text())
    with np.load(FIXTURE_DIR / f"{name}.npz") as stored:
        return record, {key: stored[key] for key in stored.files}


if __name__ == "__main__":
    for case in CASES:
        write_golden(case)

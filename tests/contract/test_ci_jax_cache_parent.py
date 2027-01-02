# SPDX-License-Identifier: BSD-3-Clause
"""CI caches the parent of the JAX compile cache, never the folder that holds the files.

``actions/cache`` lists a cached folder with ``stack.push(...children)``, which overflows the
call stack at about 125,000 files. The save step then only warns, and nothing is stored (#4726).
"""

from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.contract

_WORKFLOWS = Path(__file__).resolve().parents[2] / ".github" / "workflows"
_PARENT = "~/.cache/tengri_jax"
_EXPORT = 'echo "TENGRI_JAX_CACHE_DIR=$HOME/.cache/tengri_jax/cache" >> "$GITHUB_ENV"'


def _jobs_with_a_compile_cache():
    for path in sorted(_WORKFLOWS.glob("*.yml")):
        for name, job in yaml.safe_load(path.read_text(encoding="utf-8"))["jobs"].items():
            steps = job.get("steps", [])
            cached = [
                i
                for i, s in enumerate(steps)
                if "tengri_jax" in str(s.get("with", {}).get("path"))
            ]
            if cached:
                yield pytest.param(steps, cached, id=f"{path.stem}-{name}")


_JOBS = list(_jobs_with_a_compile_cache())


def test_the_jobs_are_found():
    """The parametrized test below is not empty."""
    assert {p.id for p in _JOBS} >= {"tests-test", "tests-slow", "tests-gallery", "tests-crossval"}


@pytest.mark.parametrize(("steps", "cached"), _JOBS)
def test_the_parent_folder_is_cached(steps, cached):
    """Every cache step names the parent, and the job points tengri at its child first."""
    assert {steps[i]["with"]["path"] for i in cached} == {_PARENT}
    export = [i for i, s in enumerate(steps) if _EXPORT in s.get("run", "")]
    assert len(export) == 1 and export[0] < cached[0]

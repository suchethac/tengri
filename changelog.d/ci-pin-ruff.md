Fixed
- **CI installs ruff 0.15.6, the repo's pin, so a new ruff release cannot make main red (CI only).** The unpinned `pip install ruff` in the lint job had drifted from the 0.15.6 pin in `pyproject.toml` and the local venv, which caused the format red fixed in #3825.

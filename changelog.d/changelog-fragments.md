Changed
- **CHANGELOG entries are per-PR fragments in `changelog.d/`.** A PR adds `changelog.d/<PR-number-or-slug>.md` (first line the section, then the bullet) instead of editing `CHANGELOG.md`, so merges stop conflicting; `tools/assemble_changelog.py` folds the fragments into `[Unreleased]` at release time. `tools/check_british_spelling.py` scans the fragments.

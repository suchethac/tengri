# Changelog fragments

Do not edit `CHANGELOG.md` in a PR: every merge would make the next PR conflict.
Add one file, `changelog.d/<PR-number-or-branch-slug>.md`, instead. The first line
is the section (`Added`, `Breaking`, `Changed`, `Fixed` or `Removed`); the rest is the bullet:

```
Fixed
- **What was wrong, now right (#1234).** Detail.
```

At release time, `python tools/assemble_changelog.py --write` folds every fragment into
the `[Unreleased]` section of `CHANGELOG.md` and deletes the fragments.

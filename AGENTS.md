# Working on tengri: contributors and their coding agents

This is the entry point for anyone who develops tengri, by hand or through a coding
agent (Claude Code, Codex, Cursor, Copilot). It holds the working rules and the
maintainer's standing rulings that no other file in the repository records. Code
conventions, the API and the label table stay in the files listed in section 1 and
are not repeated here.

Three facts frame everything below:

- **The maintainer (`@suchethac`) merges.** Contributors open pull requests. Nobody
  else merges, pushes to `main`, force-pushes a shared branch or cuts a release.
- **The code on `upstream/main` is the truth.** If this file, an issue or a doc
  disagrees with the code, check the code, then fix the text in the same PR.
- **A rule here is a maintainer ruling.** Follow it without re-asking. A question
  it does not cover goes to the maintainer (section 11), and the answer is added to
  this file.

## 1. Read in this order

| When | File | What it gives you |
|---|---|---|
| Always, first | this file | route of a change, fix discipline, evidence, traps, rulings |
| Always | `CLAUDE.md` | commands, units, model and prediction API, critical gotchas, labels, the CI guards |
| Before a PR | `CONTRIBUTING.md`, `.github/PULL_REQUEST_TEMPLATE.md` | setup, scientific standards, the checklist |
| Before naming anything | `docs/dev/NAMING_CONTRACT.md` | canonical names, American spelling |
| Before a docstring | `docs/dev/docstring-standard.md`, `docs/dev/style-and-voice.md` | tiers, units, shapes, no narration |
| Before a test | `tests/TESTING.md` | the physics-first taxonomy and the rejected anti-patterns |
| Before new physics | `docs/dev/verification-protocol.md`, `docs/adr/0003-ai-assisted-development.md` | primary source, reference code, regression test |
| Before touching a subsystem | `docs/dev/model-construction.md`, `docs/dev/agents.md`, the ADR for it in `docs/adr/` | architecture and the decision behind it |
| Before a changelog entry | `changelog.d/README.md` | fragments, never `CHANGELOG.md` |

An agent that has read only `CLAUDE.md` knows the code. It does not yet know how
changes are scoped, proven and landed here; that is sections 3 to 6.

## 2. Setup

```bash
gh repo fork suchethac/tengri --clone && cd tengri   # origin = your fork, upstream = this repository
python -m venv .venv
.venv/bin/pip install -e ".[dev]"
export JAX_PLATFORMS=cpu          # Apple GPU (Metal) gives wrong test results; agents whose shell
                                  # does not persist prefix each command with JAX_PLATFORMS=cpu
```

- One small SSP grid is tracked in git under `data/`. The default library,
  `mist_c3k_hr_chabrier_wNE`, is downloaded on demand; CI fetches it with
  `python -c "from tengri._data_setup import download_ssp; download_ssp('mist_c3k_hr_chabrier_wNE')"`.
  Run it once locally too: tests and examples that use the default library need it.
- Tests that need a grid you do not have skip. A skip is not a pass: say in the PR
  which tests skipped on your machine (section 6).
- Never set `JAX_ENABLE_X64=0` for pytest (`CLAUDE.md`, "Code style").
- Contributors work from a fork. In every command below `upstream` is this
  repository and `origin` is your fork, so the truth is `upstream/main`. Only
  the maintainer has branches in this repository.
- One clone is enough for one task at a time. Several agents working at once
  each get their own git worktree of that clone, created from `upstream/main`.

## 3. Route of a change

1. **Pick work that is free.** Read the whole issue thread, its last comment, and
   the open PRs that mention it. If someone else has claimed it, pick something else.
   An issue assigned to you is yours. Comment "taking this" before you start.
2. **Check the issue is still true.** Open issues lag the code, and some are
   already fixed on `main`. Reproduce the defect on current `upstream/main`
   and search `CHANGELOG.md` and `changelog.d/` for the issue number first.
3. **Read the precedent.** Search closed PRs and issues in the same area before
   designing a fix. Many conventions that look odd were decided on purpose
   (section 8).
4. **Scope the fix by mechanism** (section 4), then write the failing test, then
   the fix.
5. **Branch from `upstream/main`** (`fix/…`, `feat/…`, `docs/…`, `test/…`). Local
   `main` is often behind; always `git fetch upstream` and read `upstream/main`.
6. **Add a changelog fragment** if a user can see the change: `changelog.d/<slug>.md`,
   named after the branch, since the PR number does not exist yet. Never edit
   `CHANGELOG.md`.
7. **Open the pull request ready for review, not as a draft.** A draft runs the
   `lint`, `smoke` and `security` gates only and skips every test shard. Label it ("Labels" below).
8. **Fill the PR body with evidence** (section 5). Write one closing keyword per
   issue: `Closes #12, closes #13`. "Closes #12 and #13" closes only the first.
9. **Stay with the PR.** Read the CI result for the exact head SHA, answer review
   comments, rebase on `upstream/main` when asked. The maintainer merges.

### Filing an issue

Search first (`gh issue list --search "<words>" --state all`); add to an existing
issue instead of opening a second one. A bug issue carries a minimum reproducer,
expected against actual output with numbers, the commit of `upstream/main` it was
run on, the versions `CONTRIBUTING.md` asks for, and the file and line of the
suspected cause if you found it. One mechanism per issue.

```bash
gh issue create --repo suchethac/tengri --title "Cue neb_fesc has no effect on LyC" \
  --body-file issue.md   # first line: "Labels: bug, area:nebular, silent-failure"
```

### Opening the pull request

```bash
git fetch upstream
git switch -c fix/short-description upstream/main
# ... test first, then the fix, then changelog.d/<slug>.md ...
git push -u origin fix/short-description
gh pr create --repo suchethac/tengri --base main --title "fix: what is now right" \
  --body-file pr.md      # body follows the PR template; its first line is "Labels: bug, area:nebular"
gh pr checks --watch                                      # the verdict for this head SHA
```

The title is a conventional commit (`feat`, `fix`, `refactor`, `docs`, `test`,
`chore`, `perf`, `ci`) because the squash-merge makes it the commit on `main`; GitHub appends the PR
number. Keep `issue.md` and `pr.md` outside the repository or delete them; they
are never committed.

### Labels

Every issue and every PR is labelled. Take at least one `area:*` label, one kind
label, and every failure-class label that applies; an issue that spans areas
takes several `area:*` labels. From a fork you cannot apply labels to a PR or to an issue: write the ones you
want on the first line of the body (`Labels: bug, area:nebular`) and the
maintainer applies them. Leave "Allow edits by maintainers" on.
The reasoning and worked examples are in `CLAUDE.md` ("Issue / PR labels").

| Group | Labels |
|---|---|
| Physics area | `area:agn` `area:sfh` `area:dust` `area:nebular` `area:stellar` `area:xray` `area:radio` `area:igm` |
| Code area | `area:api` `area:forward` `area:observation` `area:inference` `area:population` `area:spatial` `area:examples` `area:notebooks` `area:docs` `area:adr` `area:ci` `area:perf` `area:tests` |
| Kind | `bug` `enhancement` `documentation` `type:refactor` (no behavior change) `type:audit` (difference found against another code) `type:parity` (match a named upstream model) |
| Failure class | `silent-failure` (silent NaN, dropped keyword, ignored config) `jit-safety` (tracer leaks) `oom` (memory) `breaking-change` (public API break) |
| CI request, PRs only | `full-tests` (whole fast suite) `run-slow-tests` (inference and integration trees) `run-crossval` (cross-code tier) `run-notebooks` (execute published notebooks) |

Do not invent labels (no per-model `area:cue`, no `priority:*`). `nightly-red`,
`dependencies` and `github_actions` are applied by automation.

Keep a PR to one mechanism. Do not stack PRs on each other: `main` is
squash-merged, a squash of the parent makes the child conflict add/add, and
resolving that conflict with "ours" silently reverts what landed in between.

## 4. How a fix is scoped

These are standing rulings. Each has cost a re-do when ignored.

- **Fix the root cause, not the reproducer.** A guard that hides the symptom is
  not a fix.
- **Fix the whole class.** Before editing, list every sibling the defect reaches:
  every caller of the function, every registered model of the same kind, every
  prediction path (exact, `WavePrecomp`, `SpectrumPrecomp`, `FeaturePrecomp`,
  batched catalog, float32), every input path (single object, catalog). Fix all
  of them in one PR. Where the siblings come from a registry, add one sweep test
  that enumerates it, so a future sibling is covered when it is registered.
- **Treat issues as symptoms.** Several issues with one mechanism get one PR that
  names the mechanism. Sweep recent issues and open PRs in the area before
  starting, and say in the PR which ones it folds in.
- **No second code path.** Never add a parallel implementation of something that
  exists: a second band integral, a second likelihood, a second sampler driver, a
  second interpolation of the same table. Extend the one path. A genuinely new
  path needs the maintainer's explicit permission before any code is written, and
  every PR is checked for duplicates it introduces.
- **Fix physically, then guard.** If a fast path gives the wrong answer for a
  case, make the fast path handle the case. Refusing the case, or adding a CI
  guard around it, is the fallback and needs a stated reason.
- **Explicit over silent.** A wrong or unsupported input raises a `TengriError`
  subclass that names the valid alternatives. No silent fallback, no dropped
  keyword, no wildcard that matches nothing without saying so. Old spellings raise
  loud errors; the API is free to break before 1.0, with a changelog fragment
  under `Breaking`.
- **One flat, consistent API.** A new option uses the grammar, the argument names
  and the registration pattern its neighbors use. No per-family special cases.
- **Classify against the reference codes before calling something a bug.** When
  tengri and another code differ, check what Prospector, BAGPIPES, CIGALE and
  Synthesizer each do. A difference shared by several codes is a convention to
  document, and it may still be right to differ.
- **Never copy upstream physics you know is wrong.** In a reproduction, do the
  physically right thing and document the difference from the published code.
- **Code is written independently.** tengri implements the published model and is
  validated against the reference code; it is never described as taken from
  another code base (`tools/check_reimplementation_language.py` enforces the
  wording). External data files are "repackaged", with attribution.
- **Never loosen a tolerance or re-record a stored reference to make a test
  pass.** First establish which side is right. If the reference is wrong, say so
  in the PR with the measurement, and let the maintainer accept the new value.
- **Least code.** Reuse the existing helper, delete instead of adding, no
  abstraction or option nobody asked for, almost no comments (only the why the
  code cannot show).
- **An audit ends in merged fixes.** A review or audit that finds defects is
  finished when each one is fixed or filed with a reproducer, not when the report
  is written.

## 5. Evidence a PR carries

The maintainer lands a PR on the evidence in its body and does not re-derive it.
A claim without its evidence is treated as not made.

- **What was run, exactly:** the commands, the test files, pass/fail/skip counts,
  and the head SHA they ran on. "Tests pass" is not evidence.
- **Before and after numbers** for any change in model output: the quantity, the
  configuration, the size of the move, and which side a primary source or
  reference code supports. A change that moves stored references lists each
  moved test and by how much.
- **Measure the objective you claim about.** A photometry timing says nothing
  about the line channel. A speed claim compares gradient FLOPs or seconds per
  effective sample on an idle machine, not wall clock under load.
- **Every number traces to a run you made.** Do not quote a number from an issue,
  a registry note, a docstring or a subagent's report without re-measuring or
  opening the output file. Registry notes and old benchmarks go stale.
- **Citations are verified against the source** (ADS, the DOI, the arXiv page),
  never written from memory, and registered as `CONTRIBUTING.md` describes.
- **Say what was not done:** tests that skipped for missing data, paths you did
  not check, follow-ups you filed. Report a failure as a failure with its output.
- **Tick the AI-use box** in the template when an agent drafted any of it, and
  read every line yourself first. You own the PR, not the agent.

## 6. Tests: what to run

The maintainer's rule is diff-scoped evidence (rulings of 2026-11-01 and
2026-11-16): run what the diff can affect, say what you ran, and let CI run the
tier for the diff. A full local `pytest tests/` before every PR is not required,
and a red test that also fails on `upstream/main` does not block your PR (report it
and check whether an issue exists).

| Diff touches | Run locally, on the branch merged with `upstream/main` |
|---|---|
| docs only | the `lint` and `smoke` steps (the two `sed` commands in the PR template print them); the Sphinx build if a docstring or published page changed |
| tests only | the changed test files, plus `ruff check src/ tests/` and `ruff format --check src/ tests/` |
| `src/` | `ruff` as above, the test files that import or exercise each changed module (`grep -rl <module_name> tests/`, e.g. `grep -rl linear_marginal tests/`), the callers of every changed function, and the registry-sweep contract tests for that area; a slow-tier file only when the diff touches what it integrates |
| a band integral, a table, an interpolation | also the exact-versus-table contract tests under `tests/contract/`: these have parallel implementations and the cheap CI tier does not run them all |

Running named files reliably:

```bash
.venv/bin/pytest tests/path/test_x.py tests/path/test_y.py -q -o addopts="--tb=short --strict-markers"
```

- `pyproject.toml` bakes `-n auto` and a marker filter into `addopts`, and a `-n`
  on the command line does not override it. The `-o addopts=…` form above runs the
  named files serially. Do not use it on the whole tree: it drops the marker
  filter and pulls in the slow and cross-validation trees. The `vi` marker means
  a test fits or samples with variational inference; it is excluded from every
  automated run until after publication (owner, 2026-12-16), run by hand with
  `-m vi`.
- Compare the collected count with `--collect-only` when a run looks short. An
  `INTERNALERROR` or an out-of-memory kill truncates a run and still prints a
  plausible summary.
- `ruff` and `pytest` are two of about forty gate steps. Run the real list with
  the two `sed` commands in the PR template; about half of `tools/check_*.py` run
  in the `smoke` job, not `lint`.
- A docstring change can pass every guard and still fail CI: the docs job runs
  Sphinx with warnings as errors. Build the docs once before the final push.
- A ready PR with no CI label runs the gates plus a cheap test tier chosen from
  the diff. Add the `full-tests` label for the whole fast suite on a PR and `run-slow-tests`
  for the slow tier (a maintainer can add them for a fork PR). A red slow tier is
  often not the PR: check for a runner shutdown (exit 143), a step time limit, or
  the same failure on `main` before debugging your diff.

What CI does not tell you:

- **A push cancels the run in flight.** A branch pushed several times can have no
  completed verdict. Check `gh run list --branch <branch>` for a completed run on
  the head SHA.
- **Tests gated on data the runners lack skip in CI.** For those, your local run
  is the only evidence; name them in the PR.
- **Exit 139 after a green pytest summary** is a crash at interpreter shutdown.
  Rerun that one job after the run completes.
- **Renaming a CI job** leaves the required check waiting forever. Do not rename
  jobs in a PR that does anything else.

Test design rules that were learned the hard way:

- A test must be able to fail. Run it once against the unfixed code and see it
  fail (or mutate the fixed line) before you rely on it.
- A new backend's build test asserts the type of the object that was built.
  "The menu entry is selectable" passes for a backend with no forward branch,
  because dispatch falls through to the default.
- When comparing float32 with float64, pin every `"auto"` option to one explicit
  value on both arms; an option that switches on dtype makes the two arms
  measure different objectives.
- `Parameters.sample` seeds each draw from the parameter name. Renaming a
  parameter moves pinned tests to new points: pin the old values, do not loosen.
- Sampler tests bound the divergence fraction (10%) and let R-hat carry the
  mixing claim. Exact divergence counts differ across runners at a fixed seed.
- A new `tools/check_*.py` takes `main(argv) -> int`, has `--list`, uses stdlib or
  declared imports, and is wired into a workflow job; tests under `tests/unit/`
  enforce this.

## 7. Git and shell traps

- Run each gate on its own line and check its exit status. `ruff … | tail -1`
  inside an `&&` chain reports the status of `tail`, and a file with conflict
  markers has been committed that way. Grep for `<<<<<<<` before `git add`.
- `rerere` may replay a recorded conflict resolution. After merging `main` into a
  branch, read the resolved hunks before committing.
- Commit with explicit paths when more than one agent shares a tree; a bare
  `git commit` takes whatever another agent staged.
- A rejected or cancelled agent task does not stop the Python process it
  started. Check for stray `python` processes and stop your own.
- One NUTS fit per process in notebooks and scripts (memory; see `CLAUDE.md`).

## 8. Model rulings: decided, do not reopen in a PR

Each line is a decision the maintainer has made. If code on `main` contradicts
one, report it in an issue; do not "fix" either side on your own.

**Parameters and configuration**

- A component class's own `Fixed`/`Uniform` declaration is the one declaration of
  a parameter. Shared tables and signature defaults follow it; read a default with
  `declared_default(...)`, never retype the number (ADR-0011).
- A `params` key that the spec declared `Fixed` is refused loudly at `predict` and
  the fitters. It is never honored and never ignored.
- `redshift=FREE` must work, with a declared default prior. It never raises.
- Attenuation laws are named explicitly and redshift is given explicitly.
- A prior on a multiplicative factor is stated in the linear quantity (for
  example a Gaussian of mean 1 truncated at 0), not on its log.
- An explicit `'all_params': FIXED` in a config is meaningful. Do not strip it.

**Stellar populations**

- `stellar_mass` is the total mass formed, not the surviving mass (a median 0.18
  dex apart). Most other codes report surviving mass; convert before comparing.
- `met_logzsol = log10(Z_total / 0.0142)` at fixed total Z on every grid and
  every [alpha/Fe] plane. Grid files on an [Fe/H] axis are refused at load.
- Library template lookups use node-exact PCHIP interpolation everywhere. A
  fixed or constant metallicity takes no metallicity-distribution scatter.
- Spectral indices are measured on the model SED broadened by `sigma_v`.
- The default SSP library is `mist_c3k_hr_chabrier_wNE`.

**Nebular emission, lines and the observation**

- Calibration and emission-line treatment belong to the `Observation`, for
  photometry too, not to the model.
- There is one emission-line profile, the exact Gaussian, in the renderer, every
  table and the line marginal.
- Example notebooks always include nebular emission; no stellar-only teaching
  examples.

**AGN**

- `agn_log_lbol` is the angle-integrated accretion power in `log10(L/Lsun)`. The
  line-of-sight isotropic luminosity is a derived output.
- Every AGN component's published luminosity pieces sum to `agn_log_lbol`, and
  each published key matches the integral of its SED to 1e-6.
- `agn_torus_frac` is a covering factor (default 0.5), not an AGN fraction.
  Parity with codes that emit into 4 pi needs 1.0.
- `agn_cos_inc` is the one inclination for every torus model.
- There are two SKIRTOR template lineages. A fix to one pins the other unchanged.

**Dust and IGM**

- Absorbed-energy terms are signed on the ascending wavelength grid. A stored
  magnitude gets subtracted at the seam.
- With CMB heating on, analytic dust applies the da Cunha contrast term, with
  `T_CMB_0 = 2.7255` K everywhere.
- Every registered precompute stage has an exact-versus-table contract test. The
  exact path stays wherever it applies; tables only fill the gaps.

**Inference**

- Samplers sample every free parameter. Newton steps are for MAP and for initial
  guesses only.
- One likelihood scorer, one sampler driver, one band projection, one build-time
  refusal class (`PrecomputeRefusal`). New capability extends these.
- Per-build self-checks belong in tests, not in `SEDModel.build`. Cheap
  structural refusals stay.
- Likelihoods for fitting start in JAX, with exact gradients.

## 9. Numerical and inference traps

`CLAUDE.md` ("Critical gotchas") has the main list. These are the additions.

- `predict()` in a loop over posterior draws caches a full SED per call and can
  exhaust memory after the fit succeeded. Use `predict_properties(properties=...)`.
- `approx=None` means exact on a single-galaxy fit but keeps the tables on for a
  catalog fit. To force exact on a batch, build without `approx=` and check the
  resolved value.
- A requested sampler setting can be replaced (dense mass matrix above D = 30
  falls back to diagonal). Confirm from the run record that it engaged.
- Zero divergences and R-hat below 1.01 do not show a chain pressed against a
  prior edge, nor a bad fit. Check each bound and a posterior-predictive chi2/n.
  Compute chi2 from posterior draws, not from `predict()` at the median.
- Cap a parametric SFH age prior at the cosmic age at that redshift. Past it the
  likelihood is flat and NUTS diverges.
- A Fixed value is part of the sampler geometry. A benchmark is void if a pinned
  value moved between its two arms.
- Rank samplers by the worst seed over at least six seeds, on seconds per
  effective sample.
- Cross-code ratios need identical anchors: evaluate analytic laws at the anchor
  wavelengths and interpolate spectra to them. Nearest-node lookup gave a fake
  0.4% residual.
- BAGPIPES' published `sfr` is a 100 Myr average. Match the timescale first.
- `np.interp` returns the fill value silently when `xp` descends, as a derived
  axis such as age minus lookback time does.
- On current JAX, `TracerArrayConversionError` is not a subclass of
  `ConcretizationTypeError`. Test the jitted surface and use
  `isinstance(x, jax.core.Tracer)`.
- A quadrature that is accurate for the integral can be too coarse for the CDF.
  Check quantiles when a result depends on them.
- Zeroing unpopulated grid cells without renormalizing dilutes the result by the
  populated weight fraction. Use a normalized convolution.
- Store templates at unit scale: float32 interpolation across values near 1e-36
  underflows.

## 10. Docs, notebooks and wording

### Building the documentation (Sphinx)

The docs job (`.github/workflows/docs.yml`) is a required check and runs Sphinx
with warnings as errors, over every docstring as well as every page. Run the same
thing before pushing any change to `docs/`, a docstring, an example or a notebook:

```bash
.venv/bin/pip install -e ".[docs]"          # once; pandoc must also be installed (brew / apt)
source .venv/bin/activate                   # the Makefile calls sphinx-build from PATH
python tools/check_component_page.py
python tools/check_model_wheel.py
python tools/check_build_listings.py        # executes every SEDModel.build listing in docs/
cd docs && make html SPHINXOPTS="-W --keep-going"
open _build/html/index.html                 # read the page you changed
```

`make livehtml` rebuilds on save while you write (needs `pip install sphinx-autobuild`). The first build executes the
gallery and is slow; later builds reuse it.

- **Where a page goes.** A page a user reads goes in the published tree and gets
  a `toctree` entry in `docs/index.md`; a page in neither a toctree nor
  `exclude_patterns` (`docs/conf.py`) builds as an orphan, which is a warning and
  so a failure. Contributor pages go in `docs/dev/`, agent plans in
  `docs/internal/`; both are excluded from the site.
- **The API reference is the docstrings.** `docs/api/` holds autodoc stubs, so a
  wrong docstring is a wrong reference page. Follow
  `docs/dev/docstring-standard.md`; malformed RST in a docstring (a bad `.. math::`
  block, an unclosed backtick, a misaligned numpydoc section) passes every guard
  and fails only in the Sphinx build.
- **Every symbol and listing is checked.** A name in a docstring or published
  page must exist (`tools/check_doc_examples.py`), and every `SEDModel.build(...)`
  listing must run. Put `<!-- no-exec -->` before a fence that is a fragment.
- **Gallery examples** live in `examples/` and render into `docs/auto_examples/`,
  which is generated: never edit it. The spine notebooks under `docs/spine/` are
  built from their jupytext sources.
- **Prose** in published pages passes `python tools/check_docs_voice.py --strict`:
  no issue numbers, no private names, standard notation, no physical constant
  retyped as a literal.

### Wording

- American English everywhere (`tools/check_british_spelling.py`).
- Published pages (`notebooks/`, `examples/`, `reproduction/`, user docs) are
  written for an astronomer using the code: no issue numbers, no "now", "used
  to", "we changed", no tuning history. The full rule is in `CLAUDE.md`.
- Edit the jupytext `.py` notebook, never the `.ipynb`. Regenerate gallery
  renders only with `tools/regen_gallery.py`.
- Design plans and specs written by agents go under `docs/internal/`;
  contributor notes under `docs/dev/`. Do not create planning or status files at
  the repository root.
- A comparison against another code files only the gaps where the other code is
  ahead, stated as what tengri adds. No direct criticism of other works.

## 11. Decisions that belong to the maintainer

Stop and ask, in the issue or the PR, before doing any of these. Give a
recommendation, the measurement behind it and the alternatives.

- a public API change, rename or removal; a new or changed default;
- a new code path next to an existing one (section 4);
- accepting an accuracy, memory or speed cost (a table error bound, a larger
  table, a slower exact path);
- re-recording stored references, or changing a tolerance or a time limit;
- a convention that differs between reference codes;
- a new dependency, a new data file, anything large (`tools/check_file_sizes.py`);
- CI workflow changes beyond wiring a new guard;
- a release: creating or publishing a `v*` GitHub release, running
  `.github/workflows/publish.yml`, approving its `pypi` deployment, or uploading
  to PyPI by hand. Merging to `main` publishes nothing; a PyPI version exists
  only when the maintainer selects one (ruling of 2027-01-01).

Everything else: decide, state the assumption in the PR, keep going. When an
issue leaves user-visible behavior open (raise or mask, which default), that is
the first item above: post the proposal on the issue before writing the fix.

## 12. Working with coding agents

- Give an agent this file, `CLAUDE.md` and the issue. Brief it with the goal, the
  files to read, what is already ruled out and the exact scope.
- An agent's report is a claim, not a result. Before it goes into a PR, open the
  diff, rerun the tests it says passed and re-measure the numbers it quotes.
  Agents report confirmed hypotheses, invented citations and tests that cannot
  fail with the same confidence as real results.
- Have a second agent that has not seen the first one's reasoning review the diff
  for wrong physics, unit errors, silent fallbacks and duplicate implementations.
- Parallel agents get disjoint files and their own worktrees.
- Corrections become checks. When a review catches a class of mistake twice, add
  a guard or a sweep test for it instead of a note.

## 13. Keeping this file current

- A new maintainer ruling is added here, dated, in the PR that applies it or by
  the maintainer. A superseded line is replaced, not kept beside the new one.
- Facts about the code live next to the code (`CLAUDE.md`, docstrings, ADRs).
  This file keeps rules and decisions only.
- If you followed this file and it led you wrong, fixing the file is part of your
  PR.

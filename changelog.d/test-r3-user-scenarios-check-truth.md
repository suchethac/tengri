Changed
- **User-scenario fits now check their answer.** Each scenario's mock is generated from its own model at a known truth; the MAP mass recovery and the chi-square per band are asserted. The C1 BPASS test (skipped on CI, data untracked) is deleted; BUG-NSS-01 stays pinned by `test_bug_nss_01_posterior_derived_none.py`.

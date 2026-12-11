Changed
- **AGN table checks: a fast subset runs in the PR gate (test-only).** The mechanism checks in `tests/contract/test_agn_precompute_table_wired.py` keep the cheap powerlaw family in the gate; the kubota_done arms, the template-block and torus-axis arms that repeat a covered outcome, the fully-Fixed graph check and the SKIRTOR preset fixed arm are marked `slow` and run in the nightly tier.

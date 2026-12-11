Fixed
- **The `test_eline_fitting` line-design double takes `fixed_values` (#3734, #3762).** `TestFittedMode` stood in for `SEDModel.line_design` with a lambda that lacked the `fixed_values=` keyword the fitter now passes, so three fitted-mode loss tests failed in the slow tier. The double merges `fixed_values` with the parameters for the redshift, as the `test_bug_2502` double does.

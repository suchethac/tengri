Changed
- **The posterior diagnostics line shows the importance effective sample size beside `pareto_k` (#3719).** A Laplace fit with `importance_ess` now prints it, flagged `(< 400, low)` below 400 draws, so a fit whose Pareto check passes but whose reweighted posterior rests on a few draws is visible. Display only; no computed value or warning changed.

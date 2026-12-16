Fixed
- **Fitting distinct models no longer accumulates per-model compiled programs (#3959).** Each model owns its runtime programs, so they can be collected with it while repeated fits on the same model can reuse them.

Fixed
- A refused FeaturePrecomp clone is remembered per model and configuration, so a second Fitter on the same model no longer rebuilds the clone (measured 2.6-5.4 s per Fitter).

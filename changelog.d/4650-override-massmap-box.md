Fixed
- `Fitter(..., approx=None, params_override=...)` refuses values that make a `massmap_box` metallicity history fall with time, as the default `approx="auto"` already did. It used to accept them and fit with a flat history (#4650).

Fixed
- **A default fit of a model with H2 lines and a free stellar mass can be built (Fixes #4410).** `Fitter(...)` raised `KeyError: 'molecular'` while explaining why the stellar mass is not profiled. The mass is now sampled, as for any model with a component of its own luminosity scale, and the reason names the H2 lines.

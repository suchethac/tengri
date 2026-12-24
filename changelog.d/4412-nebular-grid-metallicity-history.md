Fixed
- A default Cue fit with a free metallicity history (`ramp`, `two_step`, `massmap_lin`, `massmap_box`, `bins`, ...) or a free `met_logzsol_scatter` no longer takes its nebular photometry from a table built at one history; band fluxes were off by up to 2%. An explicit `FeaturePrecomp()` on such a model is now refused. (#4412)

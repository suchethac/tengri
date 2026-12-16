Fixed
- **Honor shared population prior overrides (#3643).** Explicit `PopulationSEDModel` priors apply to sampling and fitting. Omitting the overrides preserves the template's priors and seeded draws.

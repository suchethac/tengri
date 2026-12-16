Fixed
- **`prior_predictive` and `catalog_summary` no longer hide errors (#3643).** `prior_predictive` returned `flux=None` when the photometry raised; the error now propagates. `catalog_summary` left derived quantities as NaN, or out of the table, without notice; it now warns and names the galaxy.

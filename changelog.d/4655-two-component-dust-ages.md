Changed
- **Two-component dust receives the SSP ages** (`#4655`). With `age_mixture="per_node"`, and in the approximate spectral-index and line-flux measurements, the dust screen is evaluated with the SSP node ages [yr], so it can vary continuously with stellar age. `DustSEDComponent.compute_transmission` takes them as a required fourth argument, `ssp_ages_yr`. Predictions do not change.

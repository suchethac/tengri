Changed
- **`SEDModel.build` warns when `tsnorm`, `lnorm` or `continuity` has a free shape parameter and is fitted to photometry only (Refs #3871).** The build emits
  `SFHWeaklyConstrainedWarning`, since these families did not reach R-hat below 1.01
  with at most 1% divergences at the default sampler settings in the default-budget sweep. They were not tested with a spectrum.

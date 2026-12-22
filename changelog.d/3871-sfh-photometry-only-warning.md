Changed
- **`SEDModel.build` warns when `tsnorm`, `lnorm` or `continuity` is fitted to photometry only (Refs #3871).** The build emits
  `SFHWeaklyConstrainedWarning`, since these families do not reach R-hat below 1.01
  with at most 1% divergences at the default sampler settings; a spectrum, or
  `dpl`, `delayed` or `declining_exp`, avoids it.

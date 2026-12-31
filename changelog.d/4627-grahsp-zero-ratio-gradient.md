Fixed
- **The gradient in `agn_lum_ratio` at 0 is finite for `agn={'type': 'grahsp'}`.** It was NaN, so an optimizer or sensitivity calculation started at a ratio of 0 failed. Fluxes change only by rounding. (#4627)

Changed
- **Draine 2021 PAH templates are resampled onto the model grid log-log, as astrodust already was (#3613).** The linear rule laid a chord across the steep PAH-band and Wien edges, overestimating by up to 4% in L_nu at 3-20 micron (below 5e-5 at 20-1000 micron); L_IR stays exact because the template is renormalized after resampling, so band fluxes move by about 5e-4 (float64).

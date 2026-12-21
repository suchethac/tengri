Fixed
- **The AGN polar-dust re-emission integrates the absorbed power with the converged log-log rule.** `polar_dust_reemission_lnu` used a trapezoid on the native grid, while the disc-shape normalization uses the log-log integral. The two now share one rule. The trapezoid's bias was 2e-7 on a 20,000-point grid, 2e-5 on 2,000 points and 3e-4 on 500 points.

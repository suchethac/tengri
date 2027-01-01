Fixed
- The gradient was wrong, usually zero, when `agn_torus_frac` was exactly 0 or 1, or when `agn_a_spin`, `agn_blr_cf`, `agn_blr_line_efficiency`, `agn_nlr_cf` or `agn_nlr_line_efficiency` was exactly 0; fluxes change only by rounding.

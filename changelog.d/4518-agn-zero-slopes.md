Fixed
- The gradient was wrong, usually zero, when `agn_torus_frac` was exactly 0 or 1, or when `agn_a_spin`, `agn_blr_cf`, `agn_blr_line_efficiency`, `agn_nlr_cf` or `agn_nlr_line_efficiency` was exactly 0; disc fluxes move by at most 2e-7 (relative) for spins below 1e-4, where the innermost orbit was rounded, and other fluxes only by rounding.

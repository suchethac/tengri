Fixed
- **Student-t normalization is well conditioned at large degrees of freedom.** `student_t_log_norm` took the difference of two `gammaln` values near 3.8e4 at nu = 1e4, losing about 5e-12 absolute; it now uses Stirling's series (DLMF 5.11.1) above nu = 20, so the constant is accurate to round-off at every nu.

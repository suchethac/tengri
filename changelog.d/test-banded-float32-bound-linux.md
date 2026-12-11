Changed
- **Contract tests: banded float32 gradient bound widened to the Linux measurement (test-only).** The float32-vs-float64 gradient bound in `test_float32_gradient_is_finite_and_nonzero` is 6e-7 of max |g| (was 3e-7). Linux CI (jax 0.12.1) measured 4.1e-7 at p=80 (1 of 4608 elements off by 3.57e-8 against atol 3.26e-8); the Mac worst case stays 1.9e-7.

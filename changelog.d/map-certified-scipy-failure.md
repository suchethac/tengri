Fixed
- **MAP skips optimizer retries when SciPy's stopping point is already certified.** A failed line search still triggers the Hessian and Newton-decrement checks. If those checks certify the point, MAP returns it without another L-BFGS run.

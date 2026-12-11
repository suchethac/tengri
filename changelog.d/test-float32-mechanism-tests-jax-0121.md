Changed
- **Float32 floor mechanism tests no longer depend on the jax 0.11.1 division JVP (#1860).** The quotient tests use a nonzero numerator, and the Hessian test asserts a closed form in both differentiation orders; both pass under jax 0.11.1 and 0.12.1. Tests only.

Changed
- **profile_mass and background-compile tests now check what they name (test-only).** The float32 Laplace test runs the fit and checks its Hessian and mean; the planted 0.24-sigma conditional shift must be rejected by the PIT test; background-compile tests check the spawned thread and finite parameters.

Changed
- **The scipy MAP stop gate reuses the gradient already computed at the returned point (perf).** A converged L-BFGS fit no longer compiles a second value-and-gradient program of the same loss just to re-read max |grad| at scipy's stop; the gate uses the value and gradient `_run_map_scipy` already evaluated. The accept decision and the reported `final_loss` and `grad_norm` are unchanged.

Fixed
- NUTS gradient diagnostics now count the burn-in steps: a single-chain fit reports them as `n_grad_burnin` and includes them in `n_grad_total` (previously the burn-in gradients were paid in wall time but missing from the total). Multi-chain fits do not report `n_grad_burnin`, because `_vmap_chains` discards the burn-in counts before returning.

Added
- **Opt-in Hessian warmup seed for NUTS (feat).** `run_nuts(..., warmup_seed="hessian")` starts window adaptation at step size 0.5 with the inverse of the negative Hessian at the chain's start as its mass matrix, cutting warmup gradients from 19,337 to 3,213 at 150 steps and from 22,118 to 6,179 at 300 steps on a 7-D photometry posterior. The default (`warmup_seed=None`) is unchanged.

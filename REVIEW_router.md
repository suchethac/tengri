# REVIEW_router.md - Review of uncommitted diff

## Changes Summary

The uncommitted diff removes a float32/float64 branch from `src/tengri/utils/blackbody.py _planck_core` and from `src/tengri/inference/backends/mcmc/raytrace.py UpdateV`. It also shrinks `tools/dtype_branches_baseline.txt` and adds `tests/regression/precision/test_one_path_planck.py`.

### File Changes

1. **`src/tengri/utils/blackbody.py`**: `_planck_core` now always uses log-space prefactor (`exp(log_pre - x) / -expm1(-x)`) instead of having a float32-specific branch. The old code had:
   ```python
   if nu_w.dtype == jnp.float32:
       _log_pre = _LOG_PREFACTOR_AT_NU_REF + 3.0 * jnp.log(nu_w / _NU_REF)
       return jnp.exp(_log_pre - x) / -jnp.expm1(-x)
   return (2.0 * _H_PLANCK * nu_w) * ((nu_w / _C_CGS) ** 2) * jnp.exp(-x) / -jnp.expm1(-x)
   ```
   The new code unconditionally uses the log-space path.

2. **`src/tengri/inference/backends/mcmc/raytrace.py`**: `UpdateV` changed from:
   ```python
   zero = jnp.float64(0.0) if momentum.dtype == jnp.float64 else jnp.float32(0.0)
   ```
   to:
   ```python
   zero = jnp.zeros((), momentum.dtype)
   ```

3. **`tools/dtype_branches_baseline.txt`**: Removed two entries:
   - `src/tengri/inference/backends/mcmc/raytrace.py	UpdateV	1`
   - `src/tengri/utils/blackbody.py	_planck_core	1`

4. **`tests/regression/precision/test_one_path_planck.py`**: New test file with two parametrized tests:
   - `test_float64_matches_direct_product`: verifies float64 values and gradients agree with direct product to rtol 1e-12
   - `test_float32_follows_float64`: verifies float32 values are finite and match float64 where float32 can represent them (rtol 3e-5)

## Checks Performed

### (1) float64 results agree with the direct product 2h nu^3/c^2/(exp(x)-1) to ~1e-12 and gradients wrt T are correct, including x near _X_MIN and _X_MAX clamps

- **Result**: PASS. All 5 temperatures (3.0, 20.0, 300.0, 5000.0, 200000.0) show max relative difference 1.70e-14 to 4.73e-14, well within 1e-12. Gradients match to similar accuracy (1.82e-14 to 1.97e-14). x values are properly clamped to [1e-10, 500.0] in all cases.

### (2) float32 has no overflow/NaN for 10 A..1e8 A and T in the test grid

- **Result**: PASS. All temperatures (3.0, 20.0, 300.0, 5000.0, 200000.0) produce finite float32 values with 0% NaN/Inf. Wien tail underflows cleanly to 0. Worst-case float32 relative error is ~1.2e-5, within the 3e-5 bound.

### (3) the raytrace change keeps dtype and is equivalent

- **Result**: PASS. `jnp.zeros((), momentum.dtype)` preserves dtype correctly for both float32 and float64. The old conditional `jnp.float64(0.0) if momentum.dtype == jnp.float64 else jnp.float32(0.0)` and the new `jnp.zeros((), momentum.dtype)` are functionally equivalent.

### (4) the test can fail (would it catch a wrong prefactor, a dropped clamp?) and does not touch global x64 state outside a context manager

- **Result**: PASS. The test uses `with jax.enable_x64(False):` context manager, confining x64 state changes. A deliberately wrong prefactor (missing `_LOG_PREFACTOR_AT_NU_REF`) produces relative differences of 1e46+, which the test would clearly catch. The test can also detect dropped clamps since x is explicitly clipped to [1e-10, 500.0].

### (5) any other call site of _planck_core whose behaviour changes

- **Result**: PASS. All call sites delegate through `planck_bnu_nu` or `planck_bnu_wave`, which call `_planck_core`. The change affects:
  - `tengri.components.agn._phys.planck_lnu` (frequency argument)
  - `tengri.components.agn.disc` (uses blackbody internally)
  - `tengri.components.dust.emission._physics` (uses `planck_bnu_wave`)
  - All these now use the unified log-space path instead of the old float32/float64-branched path.
  - No other code path is affected since `_planck_core` is the single implementation.

## Verdict

**VERDICT: OK**

All checks pass. The log-space prefactor rewrite in `_planck_core` eliminates the float32/float64 branch, preventing the `inf * 0 = NaN` failure mode in the Wien tail (#3104) while maintaining float64 accuracy to ~1e-14 and float32 accuracy within 3e-5. The `UpdateV` dtype change is equivalent. The new test suite validates both precisions and would catch prefactor errors or dropped clamps.
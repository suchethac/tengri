Removed
- **`inference.fitter._memoized_predict_jit` is deleted (Refs #3547).** The prewarm that used it was removed earlier and nothing called it. Sequential fits on one model still compile zero functions after the first (measured, see the PR).

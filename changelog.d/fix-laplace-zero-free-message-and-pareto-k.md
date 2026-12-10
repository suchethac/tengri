Fixed
- A Laplace fit of a model with no free parameters now raises a clear `ParameterError` that names `model.spec.summary_str()` and `predict`, instead of a zero-size reduction error from the Newton polish.
- The posterior summary table shows the Pareto k-hat of a Laplace or importance-sampling fit in its diagnostics line, and flags it when it exceeds the reliability threshold.

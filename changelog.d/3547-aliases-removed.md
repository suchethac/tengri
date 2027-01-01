Breaking
- Remove deprecated class aliases: `Provenance` → `FitRecord`, `DerivedBundle` → `DerivedState`, `PipelineContractError` → `ComponentIOError`, `PipelineState` → `ForwardState`, `ModelConfig` → `SEDModelConfig` (#3547)
- Remove deprecated AGN names: `cat3d_wind_analytic` → `cat3d_wind_sed`, `fritz_analytic` → `fritz_sed`, `silva04_analytic` → `silva04_sed`, `skirtor_analytic` → `skirtor_sed` (#3547)
- A component that still defines `publishes()`, `requires()` or `requires_optional()` is refused by name; define `outputs()`, `inputs()` or `optional_inputs()` instead (#3547)
- Remove deprecated `fast=` keyword from `predict` methods; use `approx=` instead (#3547)

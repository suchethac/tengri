Fixed
- **`PopulationFitter` no longer advertises `evi_nifty` as a supported method (#4058).** The name has raised "Unknown method" since 2026-04 (`resolve_method` refuses it before dispatch), while the error text still listed it; the list now names only methods that run.

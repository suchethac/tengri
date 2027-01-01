Performance
- In float32, photometry with dust infrared emission uses the precomputed per-filter infrared table, as it does in float64. Every dust emission model was refused the table in float32 and integrated the filters on each call.

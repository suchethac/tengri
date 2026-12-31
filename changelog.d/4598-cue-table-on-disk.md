Performance
- **The Cue nebular table is kept on disk** (`#4598`). It was tabulated again in every Python process, which takes minutes when metallicity, `neb_logU` and `neb_logZ_gas` are all free. It is now saved in `~/.cache/tengri_precomp`, and a later process with the same configuration reads it back with bit-identical predictions. A message gives the number of grid nodes when a build starts.

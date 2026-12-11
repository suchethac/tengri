Changed
- **The IGM fast-grid line bound is re-measured after #3792 (owner ruling).** The fast grid interpolates Cue outputs between SSP metallicity nodes; the exact path interpolates its ionizing-table inputs (PCHIP), so they differ off-node. The off-node gap at 1549 A is 1.42e-2 (test rtol now 2e-2, was 9.5e-3); at a metallicity node it is 1.5e-3. The fast grid is unchanged.

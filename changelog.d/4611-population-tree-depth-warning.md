Fixed
- **NUTS tree-depth reporting on population and catalog fits (#4611).** Population and catalog NUTS fits now report trees that stop at the depth cap in the posterior diagnostics and convergence problems, as single-galaxy fits do. Population fits also record E-BFMI per chain (`ebfmi_per_chain`, `ebfmi_min`).

Changed
- Correct Astrodust ``log_dust_mass`` to use the luminosity that normalizes the SED when only linear ``L_ir`` is supplied; derive its per-H mass scale lazily from the resolved source table without opening HDF5 at import; register the property at module load. Delete the root scratch file ``explore_mass.py`` (#4003).

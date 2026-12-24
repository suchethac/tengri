Fixed
- `met={"type": "chem_evol", ...}` accepts its own parameters (`yield`, `eta_outflow`, `f_gas_init`, `return_frac`), and `all_params: FREE` frees them; every one was refused before, so the model always ran at its defaults. (#4379)

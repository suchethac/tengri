Fixed
- **Feltre AGN line grid after a float32 run.** In one process, a float32 load of the grid was reused by later float64 models, which then read line luminosities rounded to single precision without any message. Each precision now loads its own copy, and calling `get_feltre_backend` with a custom path no longer replaces the default grid.

Breaking
- **`Fitter.fit_batch` is removed (#3641).** Use `tengri.Catalog` / `CatalogFitter`, the one catalog engine, for many galaxies. `fit_batch` built a `Fitter` per galaxy, ignored per-galaxy presence and redshift, ignored `n_chains` on its vmap MCMC route and tuned the step size and mass matrix on galaxy 0 only.

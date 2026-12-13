Fixed
- **A redshift given through `params_override` now reaches the deferred per-age fast table (#3834).** Under the default `approx="auto"`, a Cue fit built at one redshift and overridden to another evaluated the nebular table at the build redshift, so the log-likelihood was off by about 1e-4 relative at a 0.05 to 0.2 override; the table now follows the override.

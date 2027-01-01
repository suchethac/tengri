Fixed
- Deleting a model after a Gaussian variational fit now frees its memory. The compiled ELBO optimizer and the whitened log density were held by module-level caches for the rest of the session, so every model fit this way stayed in memory. Both now belong to the log density and go with it. Fit results are unchanged. (#4499)

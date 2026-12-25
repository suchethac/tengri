Fixed
- **`sfh={"type": "bursty_continuity"}` builds, with the published prior.** It was registered but `SEDModel.build` refused it, and its declared prior was wide (1.0 dex) only for bins younger than 1 Gyr. Tacchella et al. (2022, ApJ 927, 170) put a Student-t with sigma 1.0 dex and nu 2 on every log-SFR ratio, and so does tengri now; the citation pointed at a different paper of the same year (#3547).
- **`bursty_continuity_prior_logp` is removed.** Nothing called it, and it computed the split prior; the registered priors on the ratios are the prior a fit uses (#3547).

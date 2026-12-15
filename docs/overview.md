# Overview

Galaxy SEDs encode stellar mass assembly, chemical enrichment, and dust processing. Tengri recovers these from broadband photometry and spectra, using one forward model that spans stellar populations through X-ray, all driven by shared parameters.

Tengri is built on [JAX](https://jax.readthedocs.io) and [DSPS](https://github.com/ArgonneCPAC/DSPS). Inference backends (optimizers, samplers, variational inference) plug in as registrations. `tengri.summary()` prints the live count for every registry.

## Philosophy

The forward model is the core of the library, and inference sits on top of it. Physics lives in components and instruments in observation, so you can change a dust law, an SFH family, or a sampler without changing the rest.

## What's modular

| Layer | What you can swap |
|---|---|
| Stellar SSP | BC03, BPASS, FSPS, ProGeny: any HDF5 file in the DSPS schema |
| SFH | parametric (about 15 families), non-parametric (Leja+ continuity, Dirichlet), and stochastic (IFT correlated fields with PSD-governed burstiness) |
| Dust attenuation | Calzetti, Cardelli, Charlot & Fall two-component, Salim, Kriek & Conroy, others |
| Dust emission | Draine & Li, Dale, THEMIS |
| Nebular | `ssp` (baked into the SSP grid), `cue` (emulator), `cloudy`, `cb19` |
| AGN | accretion disc, SKIRTOR torus, BLR/NLR through Cue, optional X-ray and radio |
| IGM | Madau, Inoue |
| Inference | optimizers from `optax`, samplers from `BlackJAX`, variational inference from `NIFTy.re`, plus hierarchical and population extensions |

## How the pieces fit together

A fit has four parts:

1. **Components** compute the physics: star formation history, stellar populations, dust, nebular emission, AGN, IGM, radio, and X-ray.
2. **`SEDModel`** chains the components into one SED for a galaxy.
3. **`ForwardModel`** wraps the SED with its `Parameters` and an `Observation` (photometry, spectroscopy, or imaging), and predicts the data.
4. **An inference backend** asks for the log posterior and returns a posterior.

See [The forward model](forward_model.md) for the construction API.

## Why JAX

Automatic differentiation gives the gradient of the log posterior at the cost of one extra forward pass. The gradient stays correct under interpolation and emulators, where finite differences fail.

JIT compilation makes the forward model fast, and `vmap` vectorizes it across galaxies. The same code runs on CPU, GPU, and TPU.

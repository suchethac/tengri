# Model reference

This catalog documents the physical model components of tengri, a differentiable modular framework for Bayesian galaxy spectral energy distribution (SED) fitting. It gives the exact formulation, parameters and priors of each physics block.

The tengri framework decouples physics from inference by composing independent modules: stellar populations, metallicity and alpha-element enhancement, star formation histories, dust attenuation and emission, molecular gas, nebular and AGN emission, IGM absorption, and radio/X-ray components. Each module is selectable at configuration time. The forward model is differentiable, so the same problem can be fit with point estimation, MCMC sampling or variational inference.

For the framework architecture and inference methodology, see the companion framework paper (Cooray, in prep.).

The tables in [components](../components.md) list every model variant and its configuration grammar; this section gives the physics and equations for each model block. Each section contains the mathematical formulation and the free parameters with their priors. These pages are the canonical reference.

The catalog is published for each tengri release. The version number matches the release tag and is recorded at the top of the document. For reproducible results, cite this document with its version.

```{toctree}
:maxdepth: 2

sps
metallicity
sfh
dust
nebular
molecular
agn
xray_radio
igm
observation
computation
parameters
```

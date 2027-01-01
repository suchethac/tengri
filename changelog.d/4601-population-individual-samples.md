Fixed
- Population fits with a hierarchical MCMC sampler or geoVI now return each galaxy's draws in `individual_samples`, in physical units. The field was `None`, so `properties` raised and `individual` was empty.

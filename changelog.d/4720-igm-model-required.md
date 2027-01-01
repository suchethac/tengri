Breaking
- An IGM group needs a model name: `igm={'type': 'asada25', ...}`. Without one, `SEDModel.build`, `Parameters(apply_igm=True)` and the `igm_absorption` functions raise `ParameterError` and list the valid names; they used to pick `asada25`. Leaving the whole group out still means no IGM (#4720).

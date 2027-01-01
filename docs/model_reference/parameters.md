(app-parameters)=

# Parameter Reference

(tab-params)=
The tables below list every parameter of every model in tengri, by component. They are written from the parameter declarations in the code each time this site is built.

- **Declared value or prior** is what the code declares for the parameter. `Fixed(x)` holds it at `x`.
- **Prior under `FREE`** is the prior the parameter gets when you free it with `FREE` or `'all_params': FREE`. If the model interpolates a template grid, the range of that grid can replace it. "stays fixed" means that no prior is declared, so give one yourself to fit the parameter.
- An explicit entry always wins, for example `sfh={'type': 'dpl', 'beta': Uniform(1, 3)}` in `SEDModel.build`.

`model.spec.summary()` prints the values and priors a built model uses, and where each came from. The dictionary keys that select a model or an option, rather than set a parameter, are in {doc}`../model_configuration`.

```{include} ../_generated/parameter_reference.md
```

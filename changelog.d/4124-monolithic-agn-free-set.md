Fixed
- **`agn={'type': <monolithic model>, 'all_params': FREE}` now frees the parameters that model declares (#4124).** It used to free AGN parameters the model never reads and to miss some of the model's own, so a fit could sample parameters with no effect on the prediction.

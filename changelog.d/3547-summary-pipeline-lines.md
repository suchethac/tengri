Fixed
- **`model.summary()` lists what each component reads and publishes again.** The lines disappeared, without an error, when the component methods were renamed to `inputs()`, `optional_inputs()` and `outputs()` (#3547).

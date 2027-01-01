Removed
- **`wave_chunk_size` and `compile` are no longer accepted by `SEDModel`, `SEDModel.build` and `predict_spectrum` (#3620).** Neither had any effect, so results do not change. Delete the argument from the call.

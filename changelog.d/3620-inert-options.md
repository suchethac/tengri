Breaking
- **`SEDModel` and `SEDModel.build` no longer accept `wave_chunk_size` and `compile`, and `predict_spectrum` no longer accepts `wave_chunk_size` (#3620).** None of them changed a prediction. There is no replacement: delete the argument from the call.

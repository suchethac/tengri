Fixed
- **Result and cache files are written atomically.** The filter curve cache, `FitResult.save`, the SBI training-data file and `save_config_to_file` write to a temporary file beside the target and rename it on success, so a crash or full disk keeps the previous good file and leaves no partial one (#3609).

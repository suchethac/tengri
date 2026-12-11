Fixed
- **`FitResult.save` keeps its partial file when entries are dropped.** The atomic write added in #3652 discarded the temporary file when an unwritable sample entry raised, so the writable entries and the `skipped_keys` record were lost. The error is now raised after the file is published, and only an unexpected failure of the write removes the temporary file (#3609).

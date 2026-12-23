Fixed
- The Synthesizer NLR and BLR blocks accept `logU` and `logZ`, and their `synthesizer_spectra` variants `logn`, inside their own sub-block. They were refused as unread keys although the blocks read them.

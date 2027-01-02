Fixed
- **`scripts/convert_m2005_to_h5.py` reads the Maraston (2005) `.rhb` tables and writes Lsun/Hz/Msun** (`#4386`, `#352`). It looked for files of another layout, made up ages when it found none, and wrote luminosities in the wrong unit. `--imf` and `--output` are now required.

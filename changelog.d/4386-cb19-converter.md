Fixed
- **`scripts/convert_cb19_to_h5.py` reads the released Charlot & Bruzual (2019) FITS files and writes Lsun/Hz/Msun** (`#4386`). It looked for text files the release does not have and wrote erg/s/Hz, which the loader reads as Lsun/Hz: every luminosity 3.8e33 times too high. The grid now also carries the models' own surviving mass. No hosted grid was made with the old script.

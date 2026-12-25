Fixed

- The automatic download of the Fritz torus grid failed because its host no longer serves the file; it now comes from the project's GitHub repository at a fixed commit and its SHA-256 is checked (#3148).
- A Fritz grid file tagged `erg/s/Hz` (a copy downloaded before the unit tags were corrected) is now refused with an error that says how to download the current file, instead of being read with a warning (#3148).

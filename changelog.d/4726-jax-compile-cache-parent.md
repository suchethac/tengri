Fixed
- CI stores the JAX compile cache again when it holds more than about 125,000 files. The cache action failed on such a folder with only a warning, so later runs recompiled everything; it is now given the parent folder, and each save prints the number of files (#4726).

Performance
- The exact IGM fold's stacked z-table now stores only the folded integral and numerator, the two fields the build reads, which lowers the peak RSS of a 250-node build by about 0.8 GB. The on-disk cache version moves to 6, so old entries are rebuilt, not read. (#3153)

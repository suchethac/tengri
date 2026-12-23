Fixed
- The BPT, O3Hb, R23, O32 and Balmer-decrement properties return NaN when a line they need is not emitted (for example `neb_fesc=1`), instead of 0, which read as a measured ratio of one. (#1404)

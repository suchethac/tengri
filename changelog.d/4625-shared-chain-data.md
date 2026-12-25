Fixed
- **Chains on separate CPU devices share one copy of the data and tables (#4625).** Each device got its own copy at every call. A dusty Cue fit with a 0.72 GB table peaks at 4.4 GB while sampling instead of 6.9 GB; results do not change.

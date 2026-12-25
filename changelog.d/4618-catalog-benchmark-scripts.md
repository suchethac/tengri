Fixed
- **The catalog throughput and compile benchmarks run again (#4618).** Both scripts called a sampler helper without its first argument and stopped with a `TypeError`.

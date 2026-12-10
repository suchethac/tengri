Changed
- **Golden pins re-captured under jax 0.12.1 (the CI pin).** The data-term golden is now platform- and jax-aware (`data_term_golden.json`: exact on the capturing platform and jax version, rtol 1e-11 elsewhere; largest change 1.4e-12), and the single-chain catalog NUTS golden moved by 2.1e-12. Other pins are not yet re-captured.

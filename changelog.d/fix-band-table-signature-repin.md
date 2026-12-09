Fixed
- **Band-table signature digests re-pinned for the float32 forward dtype (#3630).** compile_signature() now keys forward_dtype, so the six golden signature digests change; the stored arrays and photometry are unchanged. (#3630)

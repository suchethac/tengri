Added
- `Catalog.fit(output_dir=...)` saves each galaxy when its block of 64 is done and resumes an interrupted catalog fit from those files, for every method. A file made from other data, options, key or model raises instead of being reused (#3547).

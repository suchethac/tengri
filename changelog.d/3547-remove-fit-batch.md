Breaking
- `tengri.fit_batch` and `SEDModel.fit_batch` are removed; use `Catalog(...).fit(...)`, whose `output_dir=` saves and resumes and whose table may be a list of dicts, one per galaxy (#3547)
- `Catalog(...)` given a bare `SEDModel` raises `TypeError` and names the fix, `Catalog(ForwardModel.build(sed=model), ...)`. A redshift column used to end in an `AttributeError`, and checks that read the model's components were skipped (#3547)

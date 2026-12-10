Changed
- **Codecov uploads carry `CODECOV_TOKEN` and fail loudly; `codecov.yml` adds an informational patch target (#3287).** The scheduled `coverage` job no longer uses `continue-on-error`, so a refused upload fails the shard.

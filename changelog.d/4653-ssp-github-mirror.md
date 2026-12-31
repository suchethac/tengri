Fixed
- `tengri.download_ssp()` fetches the default grid and its bare-stellar twin from a GitHub-hosted copy first and falls back to the original host, so a new installation no longer depends on one server. Both sources pass the same SHA-256 and size check. (#4653)

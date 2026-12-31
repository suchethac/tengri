Removed
- `tengri.preprocessing.lookup_zeropoints` and `ZEROPOINT_REGISTRY` are removed. The table held placeholder entries only (zero magnitude offset, unverified systematic floors of 2 to 5 percent), so a lookup returned corrections no survey published. Build your own `ZeropointEntry` list, one entry per filter, and pass it to `apply_zeropoints`, which is unchanged. (#4574)

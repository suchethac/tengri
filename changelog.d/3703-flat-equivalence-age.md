Fixed
- **The grouped and flat build forms are compared on the same galaxy again (#3703).** The flat-form fixture pinned `sfh_dpl_age_gyr=13.81` while the grouped form uses `sfh_dpl_age_frac=1` (13.09 Gyr at z=0.05); both now use the age fraction, and the grouped mass prior is in log10(Msun) like the flat one.

Fixed
- **The AGN attenuation law form refuses a key its block does not read (#3787).** `agn={'atten': {'law': 'prevot_smc', <key>: prior}}` skipped the refusal the type form applies, so the polar-dust and GRAHSP keys were accepted and dropped silently. A sub-block naming no type is now checked as `none`.

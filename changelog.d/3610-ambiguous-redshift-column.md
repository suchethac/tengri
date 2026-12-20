Fixed: load_catalog raises when a table has several redshift columns (for example z_spec and z_phot) instead of silently taking the first name; pass redshift_col= (#3610).

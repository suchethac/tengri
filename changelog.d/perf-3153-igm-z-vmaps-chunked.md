Changed
- **IGM redshift tables are built in chunks, not one vmap over all z nodes (#3153).** `_transmission_table` and the band, blue and spectrum tables in `IGMSEDComponent` map the z axis through `vmap_chunked`. The peak transient for a 400-node, 10992-wave table drops from 3.4 GB to 0.93 GB (`_transmission_table` alone, measured); the output is unchanged.

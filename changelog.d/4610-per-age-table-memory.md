Changed
- Building the per-age Cue nebular table needs less memory: it evaluates one grid node at a time instead of eight. On 275 nodes the build's own peak falls from 1.53 to 0.67 GB for about 5 % more CPU time. The stored table agrees with the earlier one to better than 1e-7, and the line table is identical.

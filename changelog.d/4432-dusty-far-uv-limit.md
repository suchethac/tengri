Changed
- **The known-limitations page states how far fast photometry is off in bands dimmed by dust (#4432).** The error grows with the light the dust removes from the band: at most 0.2 % where dust removes less than 3 mag, 4 % at 4 to 6 mag, and 18 % at 8 to 10 mag. Use `approx=None` when a band's flux uncertainty, or an upper limit, is that small.

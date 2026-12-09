Fixed
- **The dale2014 preload test no longer fails on CI when an earlier test in the same process has already loaded the dale2014 template (#3650).** Its last assert again checks only the shape of the resolved set; the registry membership check stays in the sibling test.

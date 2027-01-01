Fixed

- `age_binned` dust now screens shock emission by the windows that cover the oldest (`'diffuse'`) or youngest (`'birth_cloud'`) stellar age, whatever the star formation history. A window with a finite upper edge no longer leaves the shock unattenuated when the oldest stellar ages hold no mass. (#4494)

# Physics reproduction studies

Component-by-component physics reproductions. tengri implements the same
models as the reference SED-fitting codes the community relies on, so every
assumption can be checked and different models compared in one framework.
Each subfolder holds one comparison.

```
reproduction/
├── cigale/                     # Boquien et al. 2019, A&A 622, A103
├── bagpipes/                   # Carnall et al. 2018, MNRAS 480, 4379
├── prospector/                 # Johnson et al. 2021, ApJS 254, 22
├── agnfitter/                  # Martínez-Ramírez et al. 2024, A&A 688, A46
├── grahsp/                     # Buchner et al. 2024, A&A 692, A161
├── prospect_r/                 # Robotham et al. 2020, MNRAS 495, 905
├── beagle/                     # Chevallard & Charlot 2016, MNRAS 462, 1415
└── synthesizer/                # Lovell et al. 2025 (OJA) + Roper et al. 2026 (JOSS), cite both
```

Each comparison has a notebook (`01_<code>.py`, jupytext percent format), the
rendered figures, and a README with its prerequisites. The AGNfitter-RX
comparison is the AGN-first member of the series: a radio-to-X-ray study of
the accretion-disk and torus libraries. It reads the external code's template
libraries directly rather than running its fitter. The ProSpect comparison
drives the R code live from its notebook through `rpy2`.

## Running a notebook

```bash
cd reproduction/<code>
jupytext --to ipynb 01_<code>.py
jupyter nbconvert --to html --execute 01_<code>.ipynb
```

Prospector also needs `SPS_HOME` pointed at an FSPS checkout. The README in
each subfolder lists the prerequisites and data setup specific to that
comparison.

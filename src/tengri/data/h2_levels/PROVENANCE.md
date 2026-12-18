# H2 level data: provenance

`h2_levels.h5` holds the v = 0, J = 0 to 15 levels of H2 and their collision rates on 33
temperatures from 100 to 3981 K. `tengri/components/molecular/h2_levels.py` solves the level
equations with them. Build it with `python scripts/build_h2_level_data.py`, which downloads the
inputs at pinned commits and checks them by SHA-256.

| dataset | content | source |
|---|---|---|
| `E_K`, `g` | energy [K], weight with the spin factor 3 for ortho | Dabrowski 1984 |
| `A`, `wave_um` | Einstein A [s^-1] and vacuum wavelength [micron] of J to J-2 | Wolniewicz et al. 1998 |
| `k_H2/wan2018` (default) | H2-H2 rates [cm^3/s], ortho-to-para 3 | Wan et al. 2018 |
| `k_H2/flower_roueff1998` | H2-H2 rates, ortho-to-para 3 | Flower & Roueff 1998, 1999 |
| `k_He` | H2-He rates | Flower et al. 1998 |
| `k_H` | H2-H rates, even J - J' only | Lique 2015 |

**Where the numbers come from.** `o-h2.dat` and `p-h2.dat` of UCLCHEM (commit ec9f78b, MIT) for
the levels, A, Flower & Roueff and He. The Wan and Lique files are those that Cloudy distributes
(zlib-style license), taken from the public copy `hanyk/cloudy`, commit 22d7a8a. Cite the papers of
the rates used.

**Interpolation.** The Flower & Roueff and He rates are tabulated at 100, 300, 500, 1000 K and up.
A cubic spline of log k in log T is used. On the dense Wan rates, thinned to those temperatures, it
changes b_J by up to 3%; a log-log linear interpolation changes it by up to 24% (J <= 9, b_J > 0.01).

## How far to trust it

Tested on S(1) to S(7) of a T^-4 temperature distribution, 100 to 2000 K:

- **Atomic hydrogen matters most.** At 1000 K an H atom de-excites J = 9 forty times faster than
  an H2 molecule. At n(H)/n(H2) = 0.1, a model without H returns log n(H2) too high by 0.7 to 0.9.
- **H2-H2 rates.** The Wan J to J-2 rates are lower than the Flower & Roueff ones by 20% (J = 2) to
  75% (J = 9) at 1000 K. This shifts log n(H2) by 0.4 without H and by 0.13 at n(H)/n(H2) = 0.1.
- **H2-H rates.** The rates of Wrathmall et al. 2007 change b_J by up to 65% at n(H)/n(H2) = 0.1
  (J <= 10, b_J > 0.1). Lique 2015 is the later calculation.
- **v > 0 levels** are left out: at most 2% on J <= 9 at 2000 K and 8% at 3000 K (n = 1e6 cm^-3).
- **Ortho-para conversion** by H is left out; the ortho-to-para ratio is an input.
- **No UV or formation pumping.**

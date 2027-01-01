(app-igm-details)=

# IGM Absorption

`igm={'type': ...}` selects the transmission of the intergalactic medium:

| `type` | Model |
|:---|:---|
| `inoue14` (alias `inoue`) | Mean transmission of Inoue et al. (2014) |
| `asada25` | Inoue et al. (2014) plus the circumgalactic damping wing of Asada et al. (2025) |
| `madau` | Mean transmission of Madau (1995) |
| `meiksin06` | Mean transmission of Meiksin (2006) |
| `none` | No IGM absorption |

## Inoue et al. (2014)

The mean transmission of Inoue et al. (2014) accounts for four optical depth components: $$\tau_{\rm IGM}(\lambda_{\rm obs}, z_s) = \tau_{\rm LS}^{\rm LAF} + \tau_{\rm LS}^{\rm DLA} + \tau_{\rm LC}^{\rm LAF} + \tau_{\rm LC}^{\rm DLA},

$$ (eq-igm-total)
 where LS denotes Lyman-series line absorption and LC denotes Lyman-continuum absorption, from the Ly-$\alpha$ forest (LAF) and damped Ly-$\alpha$ systems (DLA) respectively.

The transmission is $T_{\rm IGM} = \exp(-\tau_{\rm IGM})$. Each component is a sum over the 39 Lyman-series lines ($j = 2$ to $40$), evaluated using piecewise power-law coefficients from Inoue et al. (2014) (Tables 2--3).

The LAF line optical depth for line $j$ has three regimes: $$\tau_{j}^{\rm LAF}(\lambda_{\rm obs}) = \begin{cases}
A_{j,1}^{\rm LAF} \,(\lambda_{\rm obs}/\lambda_j)^{1.2} & \lambda_{\rm obs} < 2.2\,\lambda_j \\
A_{j,2}^{\rm LAF} \,(\lambda_{\rm obs}/\lambda_j)^{3.7} & 2.2\,\lambda_j \leq \lambda_{\rm obs} < 5.7\,\lambda_j \\
A_{j,3}^{\rm LAF} \,(\lambda_{\rm obs}/\lambda_j)^{5.5} & \lambda_{\rm obs} \geq 5.7\,\lambda_j
\end{cases}$$ for $\lambda_j < \lambda_{\rm obs} < \lambda_j(1 + z_s)$.

### CGM Damping Wing Extension

The Asada et al. (2025) CGM damping wing is an addition to the mean transmission: `igm={'type': 'asada25'}` builds the Inoue+2014 mean IGM plus the Asada+2025 Lyman-alpha damping wing of neutral gas around the galaxy; the recipes `star_forming_photometry`, `high_z`, `photoz` and `stochastic_sfh_jwst` name it. `igm={'type': 'inoue'}` selects Inoue+2014 alone; omitting the `igm` group leaves IGM off entirely.

Following Asada et al. (2025), tengri adds: $$\tau_{\rm DW}(\lambda_{\rm obs}) = N_{\rm HI}(z) \cdot \sigma_{\rm DW}(\Delta\nu),$$ where the column density follows their Eq. 2, $$\log_{10} N_{\rm HI}(z) = \frac{3.592}{1 + e^{-1.841\,(z - 6)}} + 18.001,$$ and the damping-wing cross-section is that of Miralda-Escudé (1998, Eq. 1), $$\sigma_{\rm DW}(\nu) = \frac{3 \lambda_\alpha^2 \Lambda}{8\pi} \, \frac{\Lambda \, (\nu/\nu_\alpha)^4}{4\pi^2 (\nu - \nu_\alpha)^2 + \Lambda^2 (\nu/\nu_\alpha)^6 / 4},$$ with $\Lambda = 6.265 \times 10^8\,{\rm s}^{-1}$ the Einstein coefficient of Ly-$\alpha$. The term applies only redward of Ly-$\alpha$ at the source redshift. Asada et al. calibrate the relation at $z \geq 6$ and apply it only there: tengri uses the published relation from $z = 6$, ramps it linearly from zero at $z = 5.8$ to full strength at $z = 6$ (the ramp avoids a jump in band flux), and sets it to zero at $z \leq 5.8$; $5.8 < z < 6$ is tengri's own extrapolation. The fade-in does not apply to a column density you supply (`log_nhi`, `z_mid`, `dz`): that one acts from $z = 5$ and has no effect at $z_s \leq 5$. Giving `log_nhi`, `z_mid` and `dz` together, e.g. `igm={'type': 'asada25', 'log_nhi': Uniform(17, 21), 'z_mid': 7.0, 'dz': 0.5}`, replaces it with $$N_{\rm HI}(z) = \frac{10^{\log N_0}}{1 + e^{-(z - z_{\rm mid})/\Delta z}},$$ where `log_nhi` is $\log N_0$ [$\log_{10}\,{\rm cm}^{-2}$] and `dz` is $\Delta z > 0$. This form is not part of Asada et al. (2025). Giving only one or two of the three raises an error.

The wing removes most of the Lyman-alpha line at $z > 6$; to model a strong Lyman-alpha emitter choose `igm={'type': 'inoue'}` or free `log_nhi`/`z_mid`/`dz`.

### Madau (1995) and Meiksin (2006)

`madau` sums seventeen Lyman-series lines, the photoelectric absorption below the Lyman limit (Eq. 16) and the metal-line blanketing of the forest (Eq. 15). It is provided for comparison with older work.

`meiksin06` sums the Lyman series up to $n = 30$, with line strengths relative to Ly-$\alpha$ from Table 1 of the paper, a smooth Lyman-continuum term for the forest and a term for Lyman-limit systems. Each line is evaluated at the redshift of the absorbing gas, which reproduces Table 2 of the paper. CIGALE evaluates it at the source redshift, so the two differ blueward of Ly-$\beta$, by up to 0.05 in transmission at $z = 5$.

### Patchy Reionization

At $z \gtrsim 6$ the IGM is not uniformly neutral: galaxies reside in ionized bubbles of radius $R_b$ embedded in a neutral intergalactic medium with volume-averaged neutral fraction $\bar{x}_{\rm HI}$ (Miralda-Escudé 1998; Mason et al. 2018). The Gunn--Peterson optical depth for a fully neutral IGM is $\tau_{\rm GP} \approx 7.16 \times 10^5\,[(1+z_s)/10]^{3/2}$; the damping wing redward of Ly-$\alpha$ is computed by integrating the Lorentzian cross-section over the neutral path length outside the bubble. The two free parameters $\bar{x}_{\rm HI}$ and $R_b$ are directly constrained by Ly-$\alpha$ visibility statistics at $z > 6$.

## References

Asada, Yoshihisa, Guillaume Desprez, Chris J. Willott, et al. 2025. "Improving Photometric Redshifts of Epoch of Reionization Galaxies: A New Empirical Transmission Curve with Neutral Hydrogen Damping Wing Ly$\alpha$ Absorption." 983 (1): L2. <https://doi.org/10.3847/2041-8213/adc388>.

Inoue, Akio K., Ikkoh Shimizu, Ikuru Iwata, and Masayuki Tanaka. 2014. "An updated analytic model for attenuation by the intergalactic medium." 442 (2): 1805--20. <https://doi.org/10.1093/mnras/stu936>.

Madau, Piero. 1995. "Radiative transfer in a clumpy universe: The colors of high-redshift galaxies." 441: 18. <https://doi.org/10.1086/175332>.

Mason, Charlotte A., Tommaso Treu, Mark Dijkstra, et al. 2018. "The Universe Is Reionizing at z $\sim$ 7: Bayesian Inference of the IGM Neutral Fraction Using Ly$\alpha$ Emission from Galaxies." 856: 2. <https://doi.org/10.3847/1538-4357/aab0a7>.

Meiksin, A. 2006. "Color corrections for high-redshift objects due to intergalactic attenuation." 365 (3): 807--12. <https://doi.org/10.1111/j.1365-2966.2005.09756.x>.

Miralda-Escudé, Jordi. 1998. "Reionization of the Intergalactic Medium and the Damping Wing of the Gunn-Peterson Trough." 501 (1): 15--22. <https://doi.org/10.1086/305799>.

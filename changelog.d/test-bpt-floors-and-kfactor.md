Changed
- **Ratio floor and escape-factor tests cover every line ratio and the k-factor closed form.** The zero-flux checks now run over every registered ratio property (`bpt_nii`, `bpt_sii`, `o3hb`, `r23`, `o32`, `balmer_decrement`), and the nebular line sums are checked against the closed form of `lyc_dust_escape_factor` for each escape backend.

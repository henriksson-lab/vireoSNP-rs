# Changelog

## 0.2.0 — 2027-01-02

Updated to vireoSNP commit `fca4f2c`. Single-donor fits skip pair prediction,
partial GT calls use equal probabilities, and shared genotype priors broadcast
across the full model. Tests cover the last score at convergence and at the iteration limit.

### Breaking

- `CountMatrix::row` and `select_rows` return `Option`. Invalid indices return
  `None`. Model fitting rejects non-finite, negative and inconsistent counts.
- Plot writers return `None` if no plotting backend is enabled.
- **Read counts are sparse.** Functions that took full `Array2<f64>` count
  tables (`Vireo`, `BinomMixtureVB`, `vireo_wrap`, `predict_doublet`,
  `predit_ambient`, `variant_ELBO_gain`, `get_binom_coeff`) take a
  `count_matrix::CountMatrix`. Make one with `CountMatrix::from(&table)` or
  `CountMatrix::from_entries`; `to_dense` gives the full table.
  `CountMatrix` was an enum of three layouts and is now one type.
- `read_sparse_GeneINFO` returns `CountMatrix` values, and `get_binom_coeff` an
  `Option`. `Vireo::_fit_VB` and `BinomMixtureVB::_fit_BV` are private.
- The `main` functions of the three programs return nothing.
- The probability tables are written as `prob_singlet.tsv.gz` and
  `prob_doublet.tsv.gz`, as in the original.
- `--extraDonor` defaults to 0, as in the original. It was the square root of
  the number of donors when genotypes are learned.
- A given seed leads to other random starts than before. Neighbouring seeds
  used to share nearly all of them.

### Fixes

- Corrected donor matching after pruning, ambient likelihood ratios,
  variant-specific rates and bulk likelihoods at probability boundaries.
- Replaced unchecked VCF decoding and mapped input with safe reads.
  Validate Matrix Market coordinates and dimensions before fitting.
- Check output paths, stage individual output files, and propagate write errors.
  Compressed VCF outputs use gzip, including files named with a `.bgz` suffix.
- Limit parallel fitting to the requested worker count and preserve result order.

- The source of the programs `vireoSNP`, `GTbarcode` and `synth_pool` was
  missing from the repository. It is in `src/bin`.
- The programs report errors and exit with a non-zero status. Many errors were
  silent.
- Donor genotypes are estimated again after doublet detection.
- With fewer donors than in the donor VCF, donors get the names of those they
  match.
- `--ASEmode` crashed.
- The PL field of `GT_donors.vireo.vcf.gz` could have `-0` instead of `0`.
- Equal probabilities are resolved as in the original: the first one wins.
- Genotype distances are plotted for the variants with enough reads only, and
  not for VarTrix input.
- `synth_pool` says that it writes no BAM file.

### Improvements

- Learning genotypes takes much less memory and time. For 4 donors, 20,000
  variants and 6,000 cells, skipping zeros throughout took memory from 2.8 GB
  to 0.2 GB.
- The programs have `--help` and accept `--option=value`.
- Writing gzip files does not need the `gzip` program.

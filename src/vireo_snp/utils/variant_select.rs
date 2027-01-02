use crate::vireo_snp::utils::count_matrix::{AlleleCounts, CountMatrix};
use ndarray::{Array1, Array2};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use statrs::function::gamma::digamma;
use std::collections::BTreeMap;

/// Compute Shannon entropy (base 2) for categorical barcodes.
///
/// When `y` is provided, the barcodes are formed by concatenating
/// element-wise strings from `x` and `y`; otherwise `x` is used as-is.
/// Returns the entropy together with the combined barcode strings, or
/// `None` if `x` and `y` have mismatched lengths.
pub fn barcode_entropy(x: &[String], y: Option<&[String]>) -> Option<(f64, Vec<String>)> {
    let z_str = match y {
        None => x.to_vec(),
        Some(y) if y.len() == x.len() => x
            .iter()
            .zip(y.iter())
            .map(|(a, b)| format!("{a}{b}"))
            .collect(),
        Some(_) => return None,
    };
    let mut counts = BTreeMap::<String, usize>::new();
    for z in &z_str {
        *counts.entry(z.clone()).or_insert(0) += 1;
    }
    let total = z_str.len() as f64;
    let entropy = counts.values().fold(0.0, |acc, &count| {
        let p = count as f64 / total;
        acc - p * p.log2()
    });
    Some((entropy, z_str))
}

/// Select a set of discriminatory variants by greedily maximising
/// information gain on categorical genotypes.
///
/// # Arguments
/// * `gt` - Genotype matrix of shape `(n_var, n_donor)` with categorical values.
/// * `var_count` - Optional per-variant counts of length `n_var`; when given,
///   ties are broken by keeping variants with counts at or above the median.
/// * `rand_seed` - Seed for the RNG used to break remaining ties.
///
/// # Returns
/// `Some((final_entropy, barcode_set, variant_indices))` or `None` if
/// the matrix is empty, the categories are non-finite, or the counts are invalid.
pub fn variant_select(
    gt: &Array2<f64>,
    var_count: Option<&[f64]>,
    rand_seed: u64,
) -> Option<(f64, Vec<String>, Vec<usize>)> {
    if gt.is_empty() || !gt.iter().all(|v| v.is_finite()) {
        return None;
    }
    if let Some(counts) = var_count {
        if counts.len() != gt.nrows() || counts.iter().any(|v| !v.is_finite() || *v < 0.) {
            return None;
        }
    }
    let mut rng = StdRng::seed_from_u64(rand_seed);
    let k = gt.ncols();
    let mut entropy_now = 0.0;
    let mut variant_set = Vec::new();
    let mut barcode_set = vec!["#".to_string(); k];
    let mut entropy_all = vec![0.0; gt.nrows()];

    loop {
        for (i, slot) in entropy_all.iter_mut().enumerate() {
            let y: Vec<String> = gt.row(i).iter().map(|v| v.to_string()).collect();
            let (entropy, _) = barcode_entropy(&barcode_set, Some(&y))?;
            *slot = entropy;
        }
        let max_entropy = entropy_all
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        if max_entropy <= entropy_now {
            break;
        }
        let mut idx: Vec<usize> = entropy_all
            .iter()
            .enumerate()
            .filter_map(|(i, &v)| if v == max_entropy { Some(i) } else { None })
            .collect();
        if let Some(counts) = var_count {
            let mut selected_counts: Vec<f64> = idx.iter().map(|&i| counts[i]).collect();
            selected_counts.sort_by(f64::total_cmp);
            let median = selected_counts[selected_counts.len() / 2];
            idx.retain(|&i| counts[i] >= median);
        }
        let idx_use = idx[rng.gen_range(0..idx.len())];
        variant_set.push(idx_use);
        for (code, value) in barcode_set.iter_mut().zip(gt.row(idx_use)) {
            code.push_str(&value.to_string());
        }
        entropy_now = entropy_all[idx_use];
    }
    Some((entropy_now, barcode_set, variant_set))
}

/// Score variants by the evidence lower bound gain between a multi-donor
/// model (M1) and a single-donor model (M0).
///
/// # Arguments
/// * `id_prob` - Cell assignment probability matrix of shape `(n_cell, n_donor)`.
/// * `ad` - Alternative-allele counts of shape `(n_var, n_cell)`.
/// * `dp` - Total depth counts of shape `(n_var, n_cell)`.
/// * `pseudocount` - Pseudo count used as the binomial prior.
///
/// # Returns
/// `Some(elbo_gain)` per variant (ELBO_M1 - ELBO_M0), or `None` if the
/// input shapes are inconsistent.
pub fn variant_ELBO_gain(
    id_prob: &Array2<f64>,
    ad: &CountMatrix,
    dp: &CountMatrix,
    pseudocount: f64,
) -> Option<Array1<f64>> {
    if id_prob.is_empty()
        || !id_prob.iter().all(|v| (0.0..=1.0).contains(v))
        || !pseudocount.is_finite()
        || pseudocount <= 0.
    {
        return None;
    }
    let counts = AlleleCounts::new(ad, dp)?;
    let (ad_sum, dp_sum) = counts.dot_id_prob(id_prob)?;
    let s2_m2 = &dp_sum - &ad_sum + pseudocount;
    let s1_m2 = ad_sum + pseudocount;
    let ss_m2 = dp_sum + pseudocount * 2.0;
    let mut elbo2 = Array1::<f64>::zeros(s1_m2.nrows());
    for i in 0..s1_m2.nrows() {
        let row: Vec<f64> = (0..s1_m2.ncols())
            .map(|j| {
                s1_m2[[i, j]] * digamma(s1_m2[[i, j]]) + s2_m2[[i, j]] * digamma(s2_m2[[i, j]])
                    - ss_m2[[i, j]] * digamma(ss_m2[[i, j]])
            })
            .collect();
        let max = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        elbo2[i] = max + row.iter().map(|v| (v - max).exp()).sum::<f64>().ln();
    }
    let mut elbo1 = Array1::<f64>::zeros(elbo2.len());
    for (elbo, (ad, dp)) in elbo1
        .iter_mut()
        .zip(ad.row_sums().into_iter().zip(dp.row_sums()))
    {
        let s1 = ad + pseudocount;
        let s2 = dp - ad + pseudocount;
        let ss = dp + pseudocount * 2.0;
        *elbo = s1 * digamma(s1) + s2 * digamma(s2) - ss * digamma(ss);
    }
    let gain = &elbo2 - &elbo1;
    gain.iter().all(|v| v.is_finite()).then_some(gain)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn no_empty_tie_breaks() {
        assert!(variant_select(&Array2::zeros((0, 2)), None, 0).is_none());
        let gt = ndarray::array![[0., 1.]];
        assert!(variant_select(&gt, Some(&[f64::NAN]), 0).is_none());
        assert_eq!(variant_select(&gt, None, 0).unwrap().1, ["#0", "#1"]);
    }
}
